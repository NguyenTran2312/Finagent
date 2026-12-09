"""Manual, read-only proposal of verified fiscal year-ends from the corpus.

Not imported by the application. Run from the repository root:

    python -I -X utf8 scripts/extract_fiscal_year_ends.py --db DB_PATH [--out FILE] [--report FILE]

Reads "kết thúc ngày D tháng M năm Y" from documents.source_text (matched on folded
text). Entries are keyed by (ticker, Y), where Y is the year of the matched date, not
report_year. An entry is written only when every document of that ticker and year that
states an end date agrees on MM-DD. Conflicts, documents with no parseable end date and
documents whose report_year matches none of their dates go to the report, never to the
YAML. A bare date without the "kết thúc" marker is not a fiscal year-end.

The YAML goes to --out (default: stdout); this script never writes
config/semantic/fiscal_year_ends.yaml unless --out names it. The database is opened
read-only (mode=ro) and is never written. The output is for Data team review.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from src.preprocess.cleaner import fold_text  # noqa: E402

END_DATE_RE = re.compile(r"ket thuc ngay (\d{1,2}) thang (\d{1,2}) nam (\d{4})")


def _connect(db: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)


def _end_dates(text: str) -> list[tuple[int, str]]:
    """(year, "MM-DD") of every valid end-date marker in text."""
    found = []
    for m in END_DATE_RE.finditer(fold_text(text)):
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            date(year, month, day)  # 02-29 is valid only in a leap year
        except ValueError:
            continue
        found.append((year, f"{month:02d}-{day:02d}"))
    return found


def extract(db: Path) -> tuple[dict[str, dict[int, str]], list[str]]:
    con = _connect(Path(db))
    try:
        rows = con.execute(
            "SELECT ticker, report_year, source_text FROM documents "
            "ORDER BY ticker, report_year").fetchall()
    finally:
        con.close()
    seen: dict[tuple[str, int], set[str]] = defaultdict(set)
    report: list[str] = []
    for ticker, report_year, text in rows:
        dates = _end_dates(text or "")
        if not dates:
            report.append(f"{ticker} {report_year}: no parseable end date")
            continue
        for year, mmdd in dates:
            seen[(ticker, year)].add(mmdd)
        if report_year not in {year for year, _ in dates}:
            stated = ", ".join(f"{y}-{d}" for y, d in sorted(set(dates)))
            report.append(f"{ticker} {report_year}: report_year differs from stated end "
                          f"date(s) {stated}")
    entries: dict[str, dict[int, str]] = {}
    for (ticker, year), values in sorted(seen.items()):
        if len(values) == 1:
            entries.setdefault(ticker, {})[year] = next(iter(values))
        else:
            report.append(f"{ticker} {year}: conflicting end dates {', '.join(sorted(values))}")
    return entries, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, required=True, help="corpus SQLite file")
    parser.add_argument("--out", type=Path, default=None, help="YAML output (default: stdout)")
    parser.add_argument("--report", type=Path, default=None,
                        help="text report of conflicts and unparseable documents")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error(f"database not found: {args.db}")
    entries, report = extract(args.db)
    text = yaml.safe_dump(entries, allow_unicode=True, sort_keys=True,
                          default_flow_style=False)
    if args.out is None:
        sys.stdout.write(text)
    else:
        args.out.write_text(text, encoding="utf-8", newline="\n")
    summary = (f"entries: {sum(len(v) for v in entries.values())}, "
               f"report lines: {len(report)}")
    if args.report is None:
        print(summary, file=sys.stderr)
    else:
        args.report.write_text("\n".join([*report, summary]) + "\n",
                               encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
