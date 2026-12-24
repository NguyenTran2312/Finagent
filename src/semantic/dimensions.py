"""Business dimensions: annual-period terms, fiscal year-ends, the one date parser, period support."""
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import yaml

from src.preprocess.cleaner import fold_text

PeriodSupport = Literal["supported", "unverified", "unsupported"]

_DATE_CONNECTORS = frozenset({"vao", "den", "tai", "ngay"})
_YEAR = re.compile(r"(?:19|20|21)\d{2}")
_TOKEN = re.compile(r"[a-z]+|\d+")
_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})(?!\d)")
_WORDED_DATE = re.compile(
    r"(?<!\w)(?:(?:ngày|ngay)\s+)?(\d{1,2})\s+(?:tháng|thang)\s+(\d{1,2})\s+(?:năm|nam)\s+(\d{4})(?!\d)",
    re.IGNORECASE)
_FYE_VALUE = re.compile(r"(\d{2})-(\d{2})")


class DimensionError(ValueError):
    """A semantic dimension file is malformed."""


@dataclass(frozen=True)
class Scope:
    id: str
    label_vi: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class AnnualTerms:
    words: tuple[str, ...]
    phrases: tuple[str, ...]
    explicit: tuple[str, ...]

    def mask_explicit(self, folded: str) -> str:
        """Blank every explicit full-year phrase in folded text (letters must not abut)."""
        for phrase in self.explicit:
            folded = re.sub(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", " ", folded)
        return folded

    def is_annual_wording(self, period: str) -> bool:
        folded = fold_text(period)
        for phrase in self.phrases:
            folded = re.sub(rf"\b{re.escape(phrase)}\b", " ", folded)
        return all(token in self.words or _YEAR.fullmatch(token)
                   for token in _TOKEN.findall(folded))


@dataclass(frozen=True)
class Dimensions:
    scopes: tuple[Scope, ...]
    annual: AnnualTerms
    fiscal_year_end_dates: bool


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            try:
                hash(key)
            except TypeError:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    "found unhashable key", key_node.start_mark) from None
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _read_yaml(path: Path):
    try:
        with open(path, encoding="utf-8") as handle:
            return yaml.load(handle, Loader=_UniqueKeyLoader)
    except OSError as exc:
        raise DimensionError(f"{path}: cannot read file: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DimensionError(f"{path}: file is not valid UTF-8: {exc}") from exc
    except yaml.YAMLError as exc:
        raise DimensionError(f"{path}: invalid YAML: {exc}") from exc


def _mapping(path: Path, key: str, value, allowed: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        raise DimensionError(f"{path}: '{key}' must be a mapping")
    if allowed is not None:
        unknown = sorted(str(k) for k in value if k not in allowed)
        if unknown:
            raise DimensionError(f"{path}: '{key}' has unknown key(s) {unknown}")
        missing = sorted(allowed - set(value))
        if missing:
            raise DimensionError(f"{path}: '{key}' is missing key(s) {missing}")
    return value


def _strings(path: Path, key: str, value) -> tuple[str, ...]:
    if (not isinstance(value, list) or not value
            or not all(isinstance(item, str) and item.strip() for item in value)):
        raise DimensionError(f"{path}: '{key}' must be a non-empty list of non-empty strings")
    return tuple(value)


def _folded_terms(path: Path, key: str, value) -> tuple[str, ...]:
    terms = []
    for item in _strings(path, key, value):
        folded = fold_text(item)
        if not folded:
            raise DimensionError(f"{path}: '{key}' term {item!r} is empty after folding")
        terms.append(folded)
    return tuple(terms)


def load_dimensions(path: Path) -> Dimensions:
    path = Path(path)
    doc = _mapping(path, "<root>", _read_yaml(path),
                   {"scopes", "periods"})
    scopes = []
    for scope_id, spec in _mapping(path, "scopes", doc["scopes"]).items():
        if not isinstance(scope_id, str) or not scope_id.strip():
            raise DimensionError(f"{path}: 'scopes' key {scope_id!r} must be a non-empty string")
        name = f"scopes.{scope_id}"
        spec = _mapping(path, name, spec, {"label_vi", "aliases"})
        label = spec["label_vi"]
        if not isinstance(label, str) or not label.strip():
            raise DimensionError(f"{path}: '{name}.label_vi' must be a non-empty string")
        _folded_terms(path, f"{name}.aliases", spec["aliases"])  # rejects folded-empty aliases
        scopes.append(Scope(scope_id, label,
                            _strings(path, f"{name}.aliases", spec["aliases"])))
    if not scopes:
        raise DimensionError(f"{path}: 'scopes' must not be empty")
    periods = _mapping(path, "periods", doc["periods"],
                       {"annual", "fiscal_year_end_dates"})
    annual = _mapping(path, "periods.annual", periods["annual"],
                      {"words", "phrases", "explicit"})
    flag = periods["fiscal_year_end_dates"]
    if not isinstance(flag, bool):
        raise DimensionError(f"{path}: 'periods.fiscal_year_end_dates' must be a boolean")
    return Dimensions(
        scopes=tuple(scopes),
        annual=AnnualTerms(
            words=_folded_terms(path, "periods.annual.words", annual["words"]),
            phrases=_folded_terms(path, "periods.annual.phrases", annual["phrases"]),
            explicit=_folded_terms(path, "periods.annual.explicit", annual["explicit"])),
        fiscal_year_end_dates=flag)


def load_fiscal_year_ends(path: Path) -> dict[str, dict[int, tuple[int, int]]]:
    path = Path(path)
    doc = _mapping(path, "<root>", _read_yaml(path))
    result: dict[str, dict[int, tuple[int, int]]] = {}
    for ticker, years in doc.items():
        if not isinstance(ticker, str) or not ticker.strip():
            raise DimensionError(f"{path}: ticker key {ticker!r} must be a non-empty string")
        entries = _mapping(path, ticker, years)
        result[ticker] = {}
        for year, value in entries.items():
            where = f"{ticker}.{year}"
            if isinstance(year, bool) or not isinstance(year, int):
                raise DimensionError(f"{path}: '{where}' year must be an integer")
            match = _FYE_VALUE.fullmatch(value) if isinstance(value, str) else None
            if match is None:
                raise DimensionError(
                    f"{path}: '{where}' must be a string \"MM-DD\", got {value!r}")
            month, day = int(match.group(1)), int(match.group(2))
            try:
                date(2000, month, day)  # leap year, so 02-29 is accepted
            except ValueError:
                raise DimensionError(
                    f"{path}: '{where}' {value!r} is not a calendar date") from None
            result[ticker][year] = (month, day)
    return result


def _date_spans(text: str) -> list[tuple[int, int, tuple[int, int, int]]]:
    """Date spans over the NFC form of text, as (start, end, (year, month, day))."""
    text = unicodedata.normalize("NFC", text)
    spans = [(m.start(), m.end(), (int(m.group(4)), int(m.group(3)), int(m.group(1))))
             for m in _NUMERIC_DATE.finditer(text)]
    spans += [(m.start(), m.end(), (int(m.group(3)), int(m.group(2)), int(m.group(1))))
              for m in _WORDED_DATE.finditer(text)]
    return sorted(spans)


def find_dates(text: str) -> frozenset[tuple[int, int, int]]:
    """(year, month, day) of every date in RAW text. Syntactic only; folded text has no separators."""
    return frozenset(span[2] for span in _date_spans(text))


def mask_dates(text: str) -> str:
    """NFC text with every date span replaced by a space. Callers fold the result if needed."""
    text = unicodedata.normalize("NFC", text)
    out, pos = [], 0
    for start, end, _ in _date_spans(text):
        if start < pos:
            continue
        out.append(text[pos:start])
        out.append(" ")
        pos = end
    out.append(text[pos:])
    return "".join(out)


def date_labels(text: str) -> set[str]:
    return {f"date:{y:04d}-{m:02d}-{d:02d}" for y, m, d in find_dates(text)}


def period_support(period: str | None, ticker: str | None, year: int | None, *,
                   annual: AnnualTerms,
                   fiscal_year_ends: Mapping[str, Mapping[int, tuple[int, int]]]) -> PeriodSupport:
    if period is None:
        return "supported"
    dates = find_dates(period)
    if not dates:
        return "supported" if annual.is_annual_wording(period) else "unsupported"
    if len(dates) != 1 or not set(fold_text(mask_dates(period)).split()) <= _DATE_CONNECTORS:
        return "unsupported"
    (y, m, d), = dates
    try:
        date(y, m, d)
    except ValueError:
        return "unsupported"
    entry = fiscal_year_ends.get(ticker, {}).get(year)
    if entry is None:
        return "unverified"
    return "supported" if y == year and (m, d) == tuple(entry) else "unsupported"
