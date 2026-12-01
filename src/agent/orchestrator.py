"""Orchestrator core for the adaptive arms: forks, legality, budgets, progress keys and the decision log.

Python computes every legal action (spec §5.2-5.3) and every budget (§8). A policy (``src.agent.policy``)
only chooses among the legal actions Python offers. ``refuse`` is always legal and always last, and every
other action needs a quota, so any sequence of legal choices terminates within ``fork_bound`` forks (§8.2).

Nothing here makes an LLM call, gathers, runs the sandbox or writes a record. Advanced and legacy
``agentic_rag`` never call this module.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType

from config.settings import OrchestratorConfig
from src.agent.gather import Key
from src.agent.solver import SolutionDraft, declared_needs
from src.agent.types import AgentConfig
from src.query_paraphrase import QueryPlan

FORKS = ("F0", "F1", "F2", "F3", "F4", "F5", "F6")
ACTIONS = ("repair_plan", "replan", "gather", "locate", "solve", "repair", "refuse")
FIRST_ATTEMPT = "first_attempt"  # the automatic first attempt of a plan version: one SolutionDraft call
DECIDERS = ("python_default", "llm")
# The refusal code of each fork (§5.3; F2 per P11). `orchestrator_invalid` (§5.5) belongs to no fork.
REFUSALS = MappingProxyType({"F0": "plan_invalid", "F1": "metric_unmapped", "F2": "facts_missing",
                             "F3": "data_not_gathered", "F4": "gates_failed", "F5": "facts_missing",
                             "F6": "evidence_omitted"})

# §5.2: the actions each fork may offer, before quotas and preconditions.
_TABLE = MappingProxyType({
    "F0": frozenset({"repair_plan", "refuse"}),
    "F1": frozenset({"replan", "refuse"}),
    "F2": frozenset({"locate", "solve", "replan", "refuse"}),
    "F3": frozenset({"gather", "repair", "replan", "refuse"}),
    "F4": frozenset({"repair", "replan", "refuse"}),
    "F5": frozenset({"gather", "repair", "replan", "refuse"}),
    "F6": frozenset({"repair", "replan", "refuse"}),
})
_QUOTAS = ("plan_repairs", "replans", "solves", "gathers")
# The quota each action spends (§5.3); locate draws on the locator cap and refuse on nothing.
_SPENDS = MappingProxyType({"repair_plan": "plan_repairs", "replan": "replans", "solve": "solves",
                            "repair": "solves", FIRST_ATTEMPT: "solves", "gather": "gathers",
                            "locate": None, "refuse": None})


def _count(value: object, name: str) -> int:
    """A non-negative int, never a bool or a float."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be ≥ 0, got {value}")
    return value


def _flag(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _fork(fork: object) -> str:
    if fork not in FORKS:
        raise ValueError(f"fork must be one of {FORKS}, got {fork!r}")
    return fork


def check_legal(legal: object) -> tuple[str, ...]:
    """A legal-action tuple as ``legal_actions`` builds it: distinct actions in ``ACTIONS`` order, ``refuse`` last."""
    if type(legal) is not tuple:
        raise TypeError(f"legal actions must be a tuple, got {type(legal).__name__}")
    if not legal or legal[-1] != "refuse" or any(a not in ACTIONS for a in legal) \
            or list(legal) != sorted(set(legal), key=ACTIONS.index):
        raise ValueError(f"legal actions must be distinct actions in {ACTIONS} order ending with refuse: {legal!r}")
    return legal


def check_key(key: object) -> Key:
    """A full Gatherer key ``(leaf, ticker, year, scope)``."""
    if type(key) is not tuple or len(key) != 4 or not all(type(k) is str for k in (key[0], key[1], key[3])) \
            or type(key[2]) is not int:
        raise ValueError(f"a key must be (leaf, ticker, year, scope), got {key!r}")
    return key


def check_targets(action: str, targets: object) -> tuple[Key, ...] | None:
    """``None`` for every action but ``locate``, which needs a non-empty tuple of distinct full keys."""
    if action != "locate":
        if targets is not None:
            raise ValueError(f"{action} takes no targets")
        return None
    if type(targets) is not tuple:
        raise TypeError(f"locate targets must be a tuple, got {type(targets).__name__}")
    if not targets or len(set(map(check_key, targets))) != len(targets):
        raise ValueError(f"locate needs a non-empty subset of distinct targets, got {targets!r}")
    return targets


# --- budgets (§8.1) ------------------------------------------------------------------------------------------
@dataclass
class Budget:
    """Quotas left for one question: ``Q_p``, ``Q_r``, ``Q_s`` and ``Q_g``. ``used()`` is the spend counter (P7)."""

    plan_repairs: int
    replans: int
    solves: int
    gathers: int
    _start: tuple[int, int, int, int] = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._start = tuple(_count(getattr(self, q), q) for q in _QUOTAS)

    @classmethod
    def initial(cls, config: AgentConfig, orchestrator: OrchestratorConfig) -> Budget:
        if not isinstance(config, AgentConfig) or not isinstance(orchestrator, OrchestratorConfig):
            raise TypeError("Budget.initial needs an AgentConfig and an OrchestratorConfig")
        return cls(config.max_plan_repairs, orchestrator.max_replans, 1 + config.max_repairs,
                   config.max_gather_rounds)

    def spend(self, action: str) -> None:
        """Spend the quota of ``action``. An unknown action or an exhausted quota raises and changes nothing."""
        if action not in _SPENDS:
            raise ValueError(f"unknown action: {action!r}")
        quota = _SPENDS[action]
        if quota is None:
            return
        if getattr(self, quota) < 1:
            raise ValueError(f"{action} needs {quota}, and none is left")
        setattr(self, quota, getattr(self, quota) - 1)

    def used(self) -> dict[str, int]:
        return {q: start - getattr(self, q) for q, start in zip(_QUOTAS, self._start)}

    def left(self) -> dict[str, int]:
        return {q: getattr(self, q) for q in _QUOTAS}


def fork_bound(config: AgentConfig, orchestrator: OrchestratorConfig) -> int:
    """§8.2: forks ≤ ``Q_p + 2·Q_r + Q_s + Q_g + 2``."""
    b = Budget.initial(config, orchestrator)
    return b.plan_repairs + 2 * b.replans + b.solves + b.gathers + 2


# --- legality (§5.2, §5.3) -----------------------------------------------------------------------------------
def locate_open(demand: int, remaining: int, taken: bool) -> bool:
    """§5.3 ``locate`` precondition: demand (invocations) exceeds the remaining cap, the remaining cap is at
    least 1, and no ``locate`` was taken for this plan version."""
    demand, remaining = _count(demand, "demand"), _count(remaining, "remaining")
    return not _flag(taken, "taken") and remaining >= 1 and demand > remaining


def legal_actions(fork: str, budget: Budget, *, gather_needs: bool, locate_open: bool,
                  failure_observed: bool) -> tuple[str, ...]:
    """The legal actions at ``fork`` in ``ACTIONS`` order, ``refuse`` last and always present.

    ``gather_needs``: a valid declared need of the latest attempt inside ``A`` is not satisfiable and has a key
    absent from the cache. ``locate_open``: see ``locate_open``. ``failure_observed``: an unresolved failure
    observation exists (``replan`` precondition). A flag matters only where the §5.2 table offers its action.
    """
    offered = _TABLE[_fork(fork)]
    if not isinstance(budget, Budget):
        raise TypeError(f"budget must be a Budget, got {type(budget).__name__}")
    gather_needs = _flag(gather_needs, "gather_needs")
    locate_open = _flag(locate_open, "locate_open")
    failure_observed = _flag(failure_observed, "failure_observed")
    allowed = {
        "repair_plan": budget.plan_repairs >= 1,
        "replan": budget.replans >= 1 and budget.solves >= 1 and failure_observed,
        "gather": budget.gathers >= 1 and gather_needs,
        "locate": fork == "F2" and locate_open,
        "solve": budget.solves >= 1,
        "repair": budget.solves >= 1,
        "refuse": True,
    }
    return tuple(a for a in ACTIONS if a in offered and allowed[a])


# --- progress (§5.4) ------------------------------------------------------------------------------------------
def plan_fingerprint(plan: QueryPlan) -> str:
    """SHA-256 of the canonical JSON of the full plan, subquery ids renamed by position (``s0, s1, …``), inside
    ``relationships`` too. Operand order, relationships and operation parameters are kept."""
    if not isinstance(plan, QueryPlan):
        raise TypeError(f"plan must be a QueryPlan, got {type(plan).__name__}")
    dumped = plan.model_dump(mode="json")
    names = {sub["id"]: f"s{i}" for i, sub in enumerate(dumped["subqueries"])}
    for sub in dumped["subqueries"]:
        sub["id"] = names[sub["id"]]
    for relationship in dumped["relationships"]:
        relationship["subquery_ids"] = [names[i] for i in relationship["subquery_ids"]]
    return hashlib.sha256(_canonical(dumped).encode("utf-8")).hexdigest()


def code_key(fingerprint: str, active: frozenset[Key], draft: SolutionDraft) -> tuple:
    """``(plan fingerprint, sorted active keys, ast.dump(code) or the raw code, claim, declared needs)``.

    The same code with new active evidence is a new key (progress). Formatting and comments are not.
    """
    return (fingerprint, tuple(sorted(active)), _code_identity(draft.code), (draft.claimed_value, draft.claimed_unit),
            declared_needs(draft))


def _code_identity(code: str) -> str:
    """``ast.dump`` of the parsed code; the raw code when parsing or dumping fails with the parser and resource
    failures ``sandbox.check_code`` treats as unparseable (an int literal too long for ``repr`` is a ``ValueError``)."""
    try:
        return _dump_ast(ast.parse(code))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return code


def _dump_ast(tree: ast.AST) -> str:
    """``ast.dump(tree)`` with its default arguments, built with an explicit stack.

    ``ast.dump`` recurses once per tree level, so on a deep program it fails at a depth that moves with the caller's
    stack, and the key would depend on where it is computed. This emits the same text at any depth: fields in
    ``_fields`` order as ``name=value``, without fields that are ``None`` by default or empty lists of list type.
    """
    parts: list[str] = []
    stack: list[tuple[bool, object]] = [(False, tree)]  # (literal text?, item), popped in output order
    while stack:
        literal, item = stack.pop()
        if literal:
            parts.append(item)
        elif isinstance(item, ast.AST):
            cls = type(item)
            fields: list[tuple[bool, object]] = []
            for name in item._fields:
                try:
                    value = getattr(item, name)
                except AttributeError:
                    continue
                if value is None and getattr(cls, name, ...) is None:
                    continue
                if value == [] and getattr(cls._field_types.get(name, object), "__origin__", ...) is list:
                    continue
                fields += [(True, f"{', ' if fields else ''}{name}="), (False, value)]
            stack += [(True, ")"), *reversed(fields), (True, f"{cls.__name__}(")]
        elif isinstance(item, list):
            elements = [(True, ", ") if i % 2 else (False, item[i // 2]) for i in range(2 * len(item) - 1)]
            stack += [(True, "]"), *reversed(elements), (True, "[")]
        else:
            parts.append(repr(item))
    return "".join(parts)


# --- decision log (P6) ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Decision:
    """One decision-log entry. ``valid``: the first reply was valid (always true for Python). ``call``: Dynamic's
    decision-call index, else ``None``. ``digest``: SHA-256 of the canonical observation."""

    fork: str
    legal: tuple[str, ...]
    action: str
    targets: tuple[Key, ...] | None
    decider: str
    valid: bool
    call: int | None
    digest: str

    def __post_init__(self) -> None:
        _fork(self.fork)
        if self.action not in check_legal(self.legal):
            raise ValueError(f"{self.action!r} is not legal at {self.fork}: {self.legal}")
        if not set(self.legal) <= _TABLE[self.fork]:
            raise ValueError(f"{self.fork} never offers {sorted(set(self.legal) - _TABLE[self.fork])}")
        check_targets(self.action, self.targets)
        if self.decider not in DECIDERS:
            raise ValueError(f"decider must be one of {DECIDERS}, got {self.decider!r}")
        _flag(self.valid, "valid")
        if self.decider == "python_default":
            if not self.valid or self.call is not None:
                raise ValueError("a python_default decision is valid and makes no decision call")
        else:
            _count(self.call, "call")
        if type(self.digest) is not str or len(self.digest) != 64 or set(self.digest) - set("0123456789abcdef"):
            raise ValueError(f"digest must be a lowercase SHA-256 hex digest, got {self.digest!r}")

    def to_record(self) -> dict[str, object]:
        return {"fork": self.fork, "legal": list(self.legal), "action": self.action,
                "targets": None if self.targets is None else [list(k) for k in self.targets],
                "decider": self.decider, "valid": self.valid, "call": self.call, "digest": self.digest}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
