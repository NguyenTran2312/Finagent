"""Company registry built from the local ticker CSV."""
import csv
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.preprocess.cleaner import clean_text, fold_text

CSV_HEADER = ["Mã CK", "Tên công ty"]
_TICKER_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]{2,3}(?![A-Za-z0-9])")
# Period tokens such as FY23, Q123 or H124 (fiscal year, quarter, half + year) are not tickers.
_PERIOD_TOKEN_RE = re.compile(r"(?:FY|Q[1-4]|H[12])(?:\d{2}|\d{4})?")
# Finance acronyms that look like tickers but are not companies.
FINANCE_ACRONYMS = frozenset({
    "LNST", "LNTT", "BCTC", "CTCP", "TMCP", "TNDN", "ROE", "ROA", "EPS", "VND", "USD",
    "GDP", "YOY", "QOQ", "TTM", "VAT", "IFRS", "VAS", "HOSE", "HNX", "UPCOM",
    "TNHH", "MTV", "EBIT", "ROIC", "NIM", "NPL", "CASA", "GTGT", "KQKD", "LCTT", "VCSH",
})

# Legal-form wording that a question may omit: a trailing "- CTCP" / "- Công ty Cổ phần" and a
# leading "CTCP" / "Công ty Cổ phần" / "Công ty CP" (optionally followed by a dash). Business
# words such as "Tổng Công ty", "Tập đoàn" or "Ngân hàng" are never stripped.
_LEGAL_SUFFIX_RE = re.compile(r"\s*[-–—]\s*(?:CTCP|Công ty Cổ phần)$", re.IGNORECASE)
_LEGAL_PREFIX_RE = re.compile(r"^(?:CTCP|Công ty Cổ phần|Công ty CP)(?:\s*[-–—])?\s+",
                              re.IGNORECASE)
_MIN_VARIANT_WORDS = 2
# Equivalent spellings of the joint-stock legal form added around a stripped core name.
_LEGAL_PREFIXES = ("CTCP ", "Công ty Cổ phần ", "Công ty CP ")
_LEGAL_SUFFIXES = (" - CTCP", " - Công ty Cổ phần")

Aliases = Mapping[str, str | Sequence[str]]


def legal_form_variants(name: str) -> set[str]:
    """Shorter spellings of a company name without its legal-form wording.

    A variant must keep at least two words, so "CTCP FPT" never registers a bare "FPT".
    """
    text = unicodedata.normalize("NFC", clean_text(name))
    without_suffix = _LEGAL_SUFFIX_RE.sub("", text)
    candidates = {without_suffix, _LEGAL_PREFIX_RE.sub("", text),
                  _LEGAL_PREFIX_RE.sub("", without_suffix)}
    cores = {candidate for candidate in candidates if candidate != text
             and len(fold_text(candidate).split()) >= _MIN_VARIANT_WORDS}
    spellings = set(cores)
    for core in cores:
        spellings.update(prefix + core for prefix in _LEGAL_PREFIXES)
        spellings.update(core + suffix for suffix in _LEGAL_SUFFIXES)
    spellings.discard(text)
    return spellings


class EntityRegistry:
    def __init__(self, companies: Mapping[str, str], aliases: Aliases | None = None):
        self._names = dict(companies)
        self._keys: dict[str, set[str]] = {}
        for ticker, name in self._names.items():
            self._add(ticker, ticker)
            self._add(name, ticker)
            # A variant shared by several companies stays ambiguous through the key set.
            for variant in legal_form_variants(name):
                self._add(variant, ticker)
        for alias, targets in (aliases or {}).items():
            if isinstance(targets, str):
                targets = [targets]
            if not isinstance(targets, Sequence) or not targets:
                raise ValueError(f"alias {alias!r} needs one or more ticker targets")
            for target in targets:
                normalized = clean_text(target).upper() if isinstance(target, str) else None
                if normalized not in self._names:
                    raise ValueError(f"alias {alias!r} targets unknown ticker {target!r}")
                self._add(alias, normalized)
        # Longest key first so the most specific name wins at any position.
        self._pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(k) for k in sorted(self._keys, key=len, reverse=True))
            + r")(?!\w)")

    def _add(self, key: object, ticker: str) -> None:
        folded = fold_text(key)
        if not folded:
            raise ValueError(f"empty registry key for ticker {ticker!r}")
        self._keys.setdefault(folded, set()).add(ticker)

    @classmethod
    def from_csv(cls, path: str | Path, aliases: Aliases | None = None) -> "EntityRegistry":
        companies: dict[str, str] = {}
        with Path(path).open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            if next(reader, None) != CSV_HEADER:
                raise ValueError(f"{path}: header must be exactly {','.join(CSV_HEADER)}")
            for line, row in enumerate(reader, start=2):
                if len(row) != 2:
                    raise ValueError(f"{path}:{line}: expected 2 columns")
                ticker, name = clean_text(row[0]).upper(), clean_text(row[1])
                if not ticker or not name:
                    raise ValueError(f"{path}:{line}: empty ticker or company name")
                if ticker in companies:
                    raise ValueError(f"{path}:{line}: duplicate ticker {ticker}")
                companies[ticker] = name
        return cls(companies, aliases)

    def definition(self) -> dict[str, list]:
        """Deterministic, JSON-serializable snapshot of companies and lookup keys."""
        return {
            "companies": [[ticker, name] for ticker, name in sorted(self._names.items())],
            "keys": [[key, sorted(tickers)] for key, tickers in sorted(self._keys.items())],
        }

    def resolve(self, name: str) -> set[str]:
        return set(self._keys.get(fold_text(name), ()))

    def mention_spans(self, text: str) -> list[tuple[int, int, frozenset[str]]]:
        """Return (start, end, tickers) per registry match, offsets into fold_text(text)."""
        return [(match.start(), match.end(), frozenset(self._keys[match.group()]))
                for match in self._pattern.finditer(fold_text(text))]

    def find_mentions(self, text: str) -> set[str]:
        found: set[str] = set()
        for _, _, tickers in self.mention_spans(text):
            found |= tickers
        return found

    def company_name(self, ticker: str) -> str | None:
        return self._names.get(clean_text(ticker).upper())

    def unknown_ticker_candidates(self, text: str) -> set[str]:
        return {c for c in _TICKER_CANDIDATE_RE.findall(clean_text(text))
                if c not in self._names and c not in FINANCE_ACRONYMS
                and not _PERIOD_TOKEN_RE.fullmatch(c)}
