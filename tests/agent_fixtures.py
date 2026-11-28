import os
from contextlib import contextmanager

from pydantic import BaseModel

_PLANNER_PREFIX = "FINAGENT_PARAPHRASE_"


@contextmanager
def planner_env(**values):
    """Make ``values`` the only FINAGENT_PARAPHRASE_* variables, then restore those keys alone.

    Only keys with that prefix are set, removed and restored; no other entry is touched. (On
    Windows, clearing and refilling os.environ, as ``mock.patch.dict`` does, drops entries with an
    empty value from the native environment that child processes such as git inherit.)
    """
    names = {key for key in os.environ if key.startswith(_PLANNER_PREFIX)}
    names |= {_PLANNER_PREFIX + name.upper() for name in values}
    saved = {key: os.environ.get(key) for key in names}
    try:
        for key in names:
            os.environ.pop(key, None)
        for name, value in values.items():
            os.environ[_PLANNER_PREFIX + name.upper()] = value
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def planner_cases() -> dict[str, tuple[object, bool]]:
    """Recorded planner settings (a manifest's ``paraphrase`` entry): name -> (value, valid).

    One table for every boundary that reads recorded settings (runtime binding and scorer)."""
    from config.settings import ParaphraseSettings

    good = ParaphraseSettings().model_dump()
    return {
        "valid canonical": (good, True),
        "valid non-default": (dict(good, max_subqueries=1, max_history_turns=0,
                                   default_report_scope="separate", notes_fallback=False), True),
        "unknown-only": ({"unknown": 1}, False),
        "unknown extra field": (dict(good, unknown=1), False),
        "missing field": ({k: v for k, v in good.items() if k != "max_input_chars"}, False),
        "empty": ({}, False),
        "max_subqueries 0": (dict(good, max_subqueries=0), False),
        "max_history_turns -1": (dict(good, max_history_turns=-1), False),
        "unsupported scope": (dict(good, default_report_scope="parent"), False),
        "bool for int": (dict(good, max_subqueries=True), False),
        "int for bool": (dict(good, notes_fallback=1), False),
        "float for int": (dict(good, max_subqueries=8.0), False),
        "string for int": (dict(good, max_subqueries="8"), False),
        "not a mapping": ("8", False),
        "null": (None, False),
    }


class ScriptedLlm:
    """Offline structured LLM: replays queued replies (models, or exceptions to raise)."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.prompts: list[str] = []

    def __call__(self, prompt: str, schema: type[BaseModel]) -> BaseModel:
        self.prompts.append(prompt)
        if not self._replies:
            raise AssertionError("unexpected LLM call")
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, schema), f"scripted reply {type(reply).__name__} is not {schema.__name__}"
        return reply
