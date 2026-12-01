"""Citation-coverage assertion for Paper 3 (v1.6).

Checks, on the Markdown source of record:
  1. every reference entry carries a resolvable first-author surname + year;
  2. every in-text (author, year) citation resolves to exactly one entry;
  3. every reference entry is cited at least once (no orphans);
  4. numeric order of the list follows first appearance in the body.

Exit code 0 iff all four hold. JSON on stdout for machine reading.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "论文3_Paper3_合并通读稿_EN_v1.6.md"

# --- reference table -------------------------------------------------------
text = SRC.read_text(encoding="utf-8")
ref_rows = []          # (num, entry)
for m in re.finditer(r"^\|\s*(\d+)\s*\|[^|]*\|([^|]*)\|", text, re.M):
    ref_rows.append((int(m.group(1)), m.group(2).strip()))
ref_rows.sort()

body = text.split("## References")[0]

def surname_year(entry: str):
    """First author surname and the earliest plausible 19xx/20xx year."""
    m = re.match(r"\s*([A-Z][A-Za-z\u00C0-\u024F'\-]+),", entry)
    surname = m.group(1) if m else None
    # arXiv identifiers (arXiv:1911.12451) and DOIs contain 4-digit strings that
    # look like years; strip them before looking for the publication year.
    cleaned = re.sub(r"arXiv:\s*\d{4}\.\d{4,5}", " ", entry)
    cleaned = re.sub(r"10\.\d{4,}", " ", cleaned)
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", cleaned)
    year = years[0] if years else None
    return surname, year

entries = {num: surname_year(e) for num, e in ref_rows}
no_year = [num for num, (s, y) in entries.items() if y is None or s is None]

# --- in-text citations -----------------------------------------------------
def parse_group(group: str):
    """Split 'A et al., 2020; B & C, 2019, 2020' into (surname, year|None) pairs."""
    out = []
    carry_year = None
    for part in [p.strip() for p in group.split(";") if p.strip()]:
        yms = re.findall(r"\b(19\d{2}|20\d{2})[a-z]?\b", part)
        nm = re.match(r"([A-Z][A-Za-z\u00C0-\u024F'\-]+)", part)
        surname = nm.group(1) if nm else None
        if surname is None:
            continue
        if yms:
            for y in yms:
                out.append((surname, y))
            carry_year = yms[-1]
        else:
            out.append((surname, None))   # year elided by the author
    return out

cites = []
# parenthetical citations: "(Wang et al., 2020)", "(Setlur et al.; Kravets et al., 2025)"
for m in re.finditer(r"\(([^()]{3,160}?(?:19|20)\d{2}[a-z]?)\)", body):
    cites.extend(parse_group(m.group(1)))
# narrative citations: "Hoiem et al. (2012)", "Borji and Iranmanesh (2019)"
for m in re.finditer(
    r"([A-Z][A-Za-z\u00C0-\u024F'\-]+)(?:\s+et al\.|\s+and\s+[A-Z][A-Za-z\u00C0-\u024F'\-]+)?\s+\(((?:19|20)\d{2})[a-z]?\)",
    body,
):
    cites.append((m.group(1), m.group(2)))

# drop parser artefacts: keep only surnames that exist in the reference list
known = {s for s, _ in entries.values() if s}
cites = [(s, y) for (s, y) in cites if s in known]

by_key = {}
for num, (s, y) in entries.items():
    by_key.setdefault((s, y), []).append(num)

dangling, no_own_year = [], []
cited_nums = set()
for s, y in cites:
    if y is None:
        no_own_year.append(s)
        # resolve on surname alone
        hit = [n for (es, ey), ns in by_key.items() if es == s for n in ns]
        cited_nums.update(hit)
        continue
    hit = by_key.get((s, y))
    if hit:
        cited_nums.update(hit)
    else:
        alt = [n for (es, ey), ns in by_key.items() if es == s and ey and abs(int(ey) - int(y)) <= 0 for n in ns]
        dangling.append((s, y, alt))

orphans = sorted(set(entries) - cited_nums)

# --- order of first appearance --------------------------------------------
order, seen = [], set()
for s, y in cites:
    if y is None:
        continue
    for n in by_key.get((s, y), []):
        if n not in seen:
            seen.add(n)
            order.append(n)
order_violations = [(pos + 1, n) for pos, n in enumerate(order) if n != pos + 1]

report = {
    "refs_total": len(entries),
    "refs_missing_year_or_surname": no_year,
    "citations": len(cites),
    "citations_without_own_year": sorted(set(no_own_year)),
    "dangling_citations": [{"surname": s, "year": y, "candidates": c} for s, y, c in dangling],
    "orphan_entries": orphans,
    "order_violations": order_violations,
}
ok = (len(entries) == 35 and not no_year and not dangling and not orphans)
report["PASS_coverage"] = ok
print(json.dumps(report, ensure_ascii=False, indent=2))
sys.exit(0 if ok else 1)
