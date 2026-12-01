# -*- coding: utf-8 -*-
"""v1.7 citation coverage for a NUMERIC (square-bracket) manuscript.

Checks the three things PR's Guide for Authors states about references:
  1. every in-text [n] resolves to an existing entry (no dangling numbers);
  2. every entry is cited at least once (no orphan entries);
  3. references are numbered in the order of first appearance.

Prints JSON.  Exit code is 0 even on failure; the audit reads PASS_coverage.
"""
import json
import re
from pathlib import Path

ROOT = Path(r"E:\WorkBuddy\spaces\2026_11_18_08-47-15")
MASTER = ROOT / "论文3_Paper3_合并通读稿_EN_v1.7.md"
MARKER = "## 2.6 Reference verification table"

md = MASTER.read_text(encoding="utf-8")
body, tail = md.split(MARKER, 1)

entries = [int(m.group(1)) for m in re.finditer(r"^\| (\d+) \|", tail, re.M)]
labels = {}
for m in re.finditer(r"^\| (\d+) \| ([^|]+?) \|", tail, re.M):
    labels[int(m.group(1))] = m.group(2).strip()

tokens = list(re.finditer(r"\[(\d+(?:\s*[,\u2013-]\s*\d+)*)\]", body))
first_pos, counts = {}, {}
for m in tokens:
    for part in re.split(r",", m.group(1)):
        part = part.strip()
        rng = re.match(r"^(\d+)\s*[\u2013-]\s*(\d+)$", part)
        ids = list(range(int(rng.group(1)), int(rng.group(2)) + 1)) if rng else \
              ([int(part)] if part.isdigit() else [])
        for n in ids:
            first_pos.setdefault(n, m.start())
            counts[n] = counts.get(n, 0) + 1

cited = set(first_pos)
listed = set(entries)
dangling = sorted(cited - listed)
orphans = sorted(listed - cited)

seq = [n for n, _ in sorted(first_pos.items(), key=lambda kv: kv[1])]
order_violations = [(a, b) for a, b in zip(seq, seq[1:]) if b < a]

# a bracket that looks like a citation must not swallow a table/figure number
stray = [m.group(0) for m in re.finditer(r"\[[^\]]*\]", body)
         if not re.fullmatch(r"\[\d+(?:\s*[,\u2013-]\s*\d+)*\]", m.group(0))]

out = {
    "entries_total": len(entries),
    "entries_contiguous": entries == list(range(1, len(entries) + 1)),
    "citation_tokens": len(tokens),
    "distinct_cited": len(cited),
    "dangling_citations": dangling,
    "orphan_entries": orphans,
    "orphans_with_label": {n: labels.get(n) for n in orphans},
    "first_appearance_sequence": seq,
    "order_violations": order_violations,
    "non_numeric_brackets": stray,
    "PASS_coverage": (not dangling and not orphans and not order_violations
                      and entries == list(range(1, len(entries) + 1))),
}
print(json.dumps(out, indent=2, ensure_ascii=False))
