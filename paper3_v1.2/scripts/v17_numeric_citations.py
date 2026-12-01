"""
v1.7 format revision, step 1: author-year -> numeric bracket citations,
and reference list reordered by order of first appearance.

Pattern Recognition (Guide for Authors): in-text citations must give the
reference number in square brackets, and references must be numbered in the
order in which they are first cited.  Both were violated in v1.6.

This script is deterministic and idempotent-by-assertion: every replacement
declares its expected occurrence count, so a silent partial match fails loudly
instead of leaving half the manuscript in the old style.

Run from the workspace root:
    python <this file>
"""
import re
from pathlib import Path

ROOT = Path(r"E:\WorkBuddy\spaces\2026_11_18_08-47-15")
SRC = ROOT / "论文3_Paper3_合并通读稿_EN_v1.7.md"

# ---------------------------------------------------------------- mapping
# old number (v1.6 table order) -> new number (first-appearance order)
OLD2NEW = {
    6: 1, 13: 2, 15: 3, 16: 4, 19: 5, 17: 6, 18: 7, 20: 8,
    1: 9, 2: 10, 3: 11, 4: 12, 5: 13, 7: 14, 8: 15, 9: 16,
    10: 17, 11: 18, 12: 19, 14: 20,
    24: 21, 25: 22, 26: 23, 27: 24, 28: 25, 29: 26, 30: 27, 31: 28,
    21: 29, 22: 30, 23: 31,
    32: 32, 33: 33, 34: 34, 35: 35,
}
assert sorted(OLD2NEW) == list(range(1, 36))
assert sorted(OLD2NEW.values()) == list(range(1, 36))

# --------------------------------------------------- in-text replacements
# Order matters: the long multi-cite groups are consumed before the
# single-cite patterns they contain.
REPL = [
    # §1.1 -- first citations of the manuscript
    ("(Wang et al., 2020)", "[1]", 1),
    ("(Jung et al., 2024; Radford et al., 2021)", "[2,3]", 1),
    # §1.3
    ("(Setlur et al., 2021; Kravets et al., 2025)", "[4,5]", 2),
    ("(Chen et al., 2019; Tian et al., 2020)", "[6,7]", 3),
    # §1.5
    ("(Yan et al., 2024)", "[8]", 2),
    # §2.1
    ("(Köhler et al., 2023; Antonelli et al., 2022; Huang et al., 2022, 2023; "
     "Zhang et al., 2025)", "[9–13]", 1),
    ("(Lü et al., 2023)", "[14]", 1),
    ("(Yang et al., 2022)", "[15]", 1),
    ("(Zhang et al., 2024)", "[16]", 1),
    ("(Zhao et al., 2021; Li et al., 2022)", "[17,18]", 1),
    ("Wang et al. (2020) showed", "Wang et al. [1] showed", 1),
    ("(Wu et al., 2024; Jung et al., 2024; Trehan et al., 2026)", "[2,19,20]", 1),
    # §2.2
    ("CLIP (Radford et al., 2021) supplies", "CLIP [3] supplies", 1),
    ("baselines (Setlur et al.)", "baselines [4]", 1),
    ("(Kravets et al., 2025)", "[5]", 1),
    ("Jung et al. (2024) re-score", "Jung et al. [2] re-score", 1),
    ("Yan et al. (2024) analyse", "Yan et al. [8] analyse", 1),
    # §2.3
    ("Hoiem et al. (2012) decomposed", "Hoiem et al. [21] decomposed", 1),
    ("Bolya et al. (2020) made", "Bolya et al. [22] made", 1),
    ("Borji and Iranmanesh (2019) estimated",
     "Borji and Iranmanesh [23] estimated", 1),
    ("Yan et al. (2024) is the closest", "Yan et al. [8] is the closest", 1),
    # §2.3 subpopulation paragraph
    ("(Koh et al., 2021)", "[24]", 1),
    ("(Sagawa et al., 2020)", "[25]", 1),
    ("(Yang et al., 2023)", "[26]", 1),
    ("(Li et al., 2021)", "[27]", 1),
    ("(Zhang et al., 2025)", "[28]", 1),
    # §2.4
    ("(Lu et al., 2023; Wu et al., 2025; Jung et al., 2026)", "[29–31]", 1),
    ("(Guo et al., 2017)", "[32]", 1),
    ("(Zhang et al., 2021)", "[33]", 1),
    ("(Fan et al., 2024)", "[34]", 1),
    ("(Kuzucu et al., 2024)", "[35]", 1),
]

text = SRC.read_text(encoding="utf-8")
marker = "## 2.6 Reference verification table"
head, tail = text.split(marker, 1)

for old, new, expect in REPL:
    got = head.count(old)
    if got != expect:
        raise SystemExit(f"[FAIL] expected {expect} of {old!r}, found {got}")
    head = head.replace(old, new)

# no author-year citation may survive in the body
leftover = re.findall(r"\((?:[A-Z][^()]{0,80}?(?:19|20)\d{2}[^()]{0,40}?)\)", head)
ALLOW = ("SHA-256", "2026-11-29", "Grant No.", "2025KY0905")
leftover = [x for x in leftover if not any(a in x for a in ALLOW)]
if leftover:
    raise SystemExit(f"[FAIL] surviving author-year groups: {leftover}")

# ------------------------------------------------------- reference table
rows, order = [], []
for line in tail.splitlines():
    m = re.match(r"^\| (\d+) \|(.*)$", line)
    if m:
        old = int(m.group(1))
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append((old, cells))
        order.append(old)

if len(rows) != 35:
    raise SystemExit(f"[FAIL] parsed {len(rows)} reference rows, expected 35")

rows.sort(key=lambda r: OLD2NEW[r[0]])
new_lines = []
for old, cells in rows:
    cells = list(cells)
    cells[0] = str(OLD2NEW[old])
    if cells[1].startswith("Setlur"):
        cells[1] = "Setlur et al. 2021 (fix-ml)"
    new_lines.append("| " + " | ".join(cells) + " |")

tail_lines = tail.splitlines()
out_tail, k, replaced = [], 0, 0
for line in tail_lines:
    if re.match(r"^\| \d+ \|", line):
        out_tail.append(new_lines[k]); k += 1; replaced += 1
    else:
        out_tail.append(line)
assert replaced == 35 and k == 35

SRC.write_text(head + marker + "\n".join(out_tail), encoding="utf-8")

# ------------------------------------------------------------- verification
new_text = SRC.read_text(encoding="utf-8")
body = new_text.split(marker)[0]
cites = re.findall(r"\[(\d+(?:\s*[,\u2013-]\s*\d+)*)\]", body)
seen = set()
for tok in cites:
    for part in re.split(r"[,\u2013-]", tok):
        part = part.strip()
        if part.isdigit():
            seen.add(int(part))
missing = sorted(set(range(1, 36)) - seen)
extra = sorted(seen - set(range(1, 36)))
print(f"in-text citation tokens : {len(cites)}")
print(f"distinct references cited: {len(seen)}")
print(f"never cited (orphans)    : {missing}")
print(f"cited but not in list    : {extra}")
print(f"numeric markers          : {len(re.findall(r'\[\d', body))}")
