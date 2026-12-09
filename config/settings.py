import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError


CONFIG_PATH = Path(__file__).resolve().with_name("config.yml")
PROJECT_ROOT = CONFIG_PATH.parent.parent


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

    return config


CONFIG = load_config()
DATABASE_CONFIG: dict[str, Any] = CONFIG["database"]
EMBEDDING_CONFIG: dict[str, Any] = CONFIG["embedding"]
CHROMA_CONFIG: dict[str, Any] = CONFIG["chroma"]
DENSE_MODEL_NAME: str = EMBEDDING_CONFIG["model_name"]
DENSE_BATCH_SIZE: int = EMBEDDING_CONFIG["batch_size"]
DENSE_MAX_SEQ_LENGTH: int = EMBEDDING_CONFIG["max_seq_length"]
CHROMA_CACHE_ROOT: Path = (PROJECT_ROOT / CHROMA_CONFIG["cache_root"]).resolve()
CHROMA_INDEX_VERSION: str = CHROMA_CONFIG["index_version"]

RRF_CONSTANT: int = 60
STRONG_CANDIDATE_DEPTH: int = 20
RERANK_MODEL_NAME: str = "BAAI/bge-reranker-base"
RERANK_BATCH_SIZE: int = 32


def postgres_connection_params() -> dict[str, Any]:
    """Resolve PostgreSQL connection settings without storing passwords in YAML."""
    password_env = DATABASE_CONFIG.get("password_env", "PGPASSWORD")
    params: dict[str, Any] = {
        "host": os.environ.get("PGHOST", DATABASE_CONFIG["host"]),
        "port": int(os.environ.get("PGPORT", DATABASE_CONFIG["port"])),
        "dbname": os.environ.get("PGDATABASE", DATABASE_CONFIG["name"]),
        "user": os.environ.get("PGUSER", DATABASE_CONFIG["user"]),
        "connect_timeout": int(DATABASE_CONFIG.get("connect_timeout", 10)),
    }
    password = os.environ.get(password_env)
    if password:
        params["password"] = password
    return params


class ParaphraseSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_subqueries: StrictInt = Field(default=8, ge=1)
    max_history_turns: StrictInt = Field(default=5, ge=0)
    max_input_chars: StrictInt = Field(default=8000, ge=1)
    default_report_scope: Literal["consolidated", "separate"] = "consolidated"
    notes_fallback: StrictBool = True


def load_paraphrase_settings(**overrides: Any) -> ParaphraseSettings:
    """Resolve paraphrase settings at call time: defaults < environment < overrides."""
    values: dict[str, Any] = {}
    for field in ("max_subqueries", "max_history_turns", "max_input_chars"):
        name = f"FINAGENT_PARAPHRASE_{field.upper()}"
        if name in os.environ:
            try:
                values[field] = int(os.environ[name].strip())
            except ValueError as error:
                raise ValueError(f"{name} must be an integer: {os.environ[name]!r}") from error
    if "FINAGENT_PARAPHRASE_DEFAULT_REPORT_SCOPE" in os.environ:
        values["default_report_scope"] = os.environ["FINAGENT_PARAPHRASE_DEFAULT_REPORT_SCOPE"].strip()
    name = "FINAGENT_PARAPHRASE_NOTES_FALLBACK"
    if name in os.environ:
        lowered = os.environ[name].strip().lower()
        if lowered not in ("true", "false", "1", "0"):
            raise ValueError(f"{name} must be true or false: {os.environ[name]!r}")
        values["notes_fallback"] = lowered in ("true", "1")
    values.update(overrides)
    return ParaphraseSettings(**values)


def recorded_paraphrase_settings(value: Any) -> ParaphraseSettings:
    """Read planner settings recorded in a manifest (its ``paraphrase`` entry), strictly.

    The one contract for every boundary that reads recorded settings (runtime binding and scorer).
    The entry must be a mapping with exactly the ``ParaphraseSettings`` fields, each of its exact
    type and within its bounds: nothing is filled from defaults, coerced (``True`` for an integer,
    ``8.0`` for 8, ``1`` for ``True``) or ignored. Raises ``ValueError`` naming the problem.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"planner settings must be a mapping, not {type(value).__name__}")
    fields = set(ParaphraseSettings.model_fields)
    missing, unknown = sorted(fields - set(value)), sorted(set(value) - fields, key=str)
    if missing or unknown:
        raise ValueError(f"planner settings must have exactly the fields {sorted(fields)}: "
                         f"missing {missing}, unknown {unknown}")
    try:
        return ParaphraseSettings.model_validate(dict(value), strict=True)
    except ValidationError as error:
        raise ValueError(f"invalid planner settings: {error}") from error


class OrchestratorConfig(BaseModel):
    """The orchestrator of an adaptive arm (spec §9.1, §10.5). No defaults: ``load_orchestrator_config``
    supplies them, and a recorded block carries every field."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: Literal["python_default", "llm"]
    max_replans: StrictInt = Field(ge=0)  # Q_r
    max_reasks: StrictInt = Field(ge=0, le=1)  # §5.5


ORCHESTRATOR_POLICIES: Mapping[str, str] = MappingProxyType(
    {"fixed_adaptive_rag": "python_default", "dynamic_agentic_rag": "llm"})
UNORCHESTRATED_SYSTEMS = ("advanced_rag", "agentic_rag")
_KNOWN_SYSTEMS = UNORCHESTRATED_SYSTEMS + tuple(ORCHESTRATOR_POLICIES)


def _orchestrated(system: Any) -> bool:
    """Whether ``system`` has an orchestrator; ``ValueError`` for anything but the four systems."""
    if not isinstance(system, str) or system not in _KNOWN_SYSTEMS:
        raise ValueError(f"system must be one of {_KNOWN_SYSTEMS}, got {system!r}")
    return system in ORCHESTRATOR_POLICIES


def load_orchestrator_config(system: str, **overrides: Any) -> OrchestratorConfig | None:
    """Resolve the orchestrator config of ``system`` at call time: defaults < environment < overrides.

    The environment sets only ``max_replans`` (``FINAGENT_ORCHESTRATOR_MAX_REPLANS``). A ``policy``
    override must be the system's own. An unorchestrated system resolves to ``None`` without reading
    the environment, and takes no override.
    """
    if not _orchestrated(system):
        if overrides:
            raise ValueError(f"{system} has no orchestrator: overrides {sorted(overrides)} are not allowed")
        return None
    policy = ORCHESTRATOR_POLICIES[system]
    if "policy" in overrides and overrides["policy"] != policy:
        raise ValueError(f"policy of {system} must be {policy!r}, got {overrides['policy']!r}")
    values: dict[str, Any] = {"policy": policy, "max_replans": 1, "max_reasks": 1}
    name = "FINAGENT_ORCHESTRATOR_MAX_REPLANS"
    if name in os.environ:
        try:
            values["max_replans"] = int(os.environ[name].strip())
        except ValueError as error:
            raise ValueError(f"{name} must be an integer: {os.environ[name]!r}") from error
    values.update(overrides)
    return OrchestratorConfig(**values)


def recorded_orchestrator_config(manifest: Mapping) -> OrchestratorConfig | None:
    """Read the ``orchestrator`` block of a run manifest strictly (spec §10.5).

    ``system`` must be one of the four systems and the ``orchestrator`` key must be present. For an
    unorchestrated system its value must be exactly ``None``. For an adaptive one it must be a mapping
    with exactly the ``OrchestratorConfig`` fields, each of its exact type and within its bounds,
    whose ``policy`` is the system's own: nothing is filled, coerced or ignored. Raises ``ValueError``
    naming the problem.
    """
    if not isinstance(manifest, Mapping):
        raise ValueError(f"manifest must be a mapping, not {type(manifest).__name__}")
    if "system" not in manifest:
        raise ValueError("manifest has no system")
    system = manifest["system"]
    orchestrated = _orchestrated(system)
    if "orchestrator" not in manifest:
        raise ValueError(f"manifest of {system} has no orchestrator entry")
    value = manifest["orchestrator"]
    if not orchestrated:
        if value is not None:
            raise ValueError(f"orchestrator of {system} must be null, got {value!r}")
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"orchestrator of {system} must be a mapping, not {type(value).__name__}")
    fields = set(OrchestratorConfig.model_fields)
    missing, unknown = sorted(fields - set(value)), sorted(set(value) - fields, key=str)
    if missing or unknown:
        raise ValueError(f"orchestrator must have exactly the fields {sorted(fields)}: "
                         f"missing {missing}, unknown {unknown}")
    try:
        config = OrchestratorConfig.model_validate(dict(value), strict=True)
    except ValidationError as error:
        raise ValueError(f"invalid orchestrator: {error}") from error
    if config.policy != ORCHESTRATOR_POLICIES[system]:
        raise ValueError(f"orchestrator policy of {system} must be {ORCHESTRATOR_POLICIES[system]!r}, "
                         f"got {config.policy!r}")
    return config
