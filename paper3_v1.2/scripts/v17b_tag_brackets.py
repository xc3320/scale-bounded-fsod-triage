# -*- coding: utf-8 -*-
"""v1.7 format revision, step 2: de-ambiguate the pre-registration tags.

The manuscript labels each criterion with a status tag in square brackets,
e.g. "Hypothesis H3[pre-registered v1.3]".  In an author-year manuscript those
brackets were unambiguous; in a numeric-citation manuscript a bracket in the
running text reads as a citation marker, and these tags are additionally glued
to the preceding word (the build joins source lines without inserting a space).

Fix: "[tag]" -> " (tag)"  -- parentheses, with a space when the tag abuts text.
Punctuation only; no word is added or removed beyond the space that separates
two tokens.  Covered tags:
    [pre-registered …]  [decisive measurement]  [exploratory]
    [reporting control; zero new model fits]
"""
import re
from pathlib import Path

SRC = Path(r"E:\WorkBuddy\spaces\2026_11_18_08-47-15\论文3_Paper3_合并通读稿_EN_v1.7.md")
MARKER = "## 2.6 Reference verification table"

TAG = re.compile(
    r"\[(pre-registered[^\]]*|decisive measurement|exploratory|reporting control[^\]]*)\]")

md = SRC.read_text(encoding="utf-8")
head, tail = md.split(MARKER, 1)

stats = {"glued": 0, "spaced": 0}


def repl(m):
    start = m.start()
    prev = head[start - 1] if start else "\n"
    glued = prev not in " \n\t(—–"
    stats["glued" if glued else "spaced"] += 1
    return (" " if glued else "") + "(" + m.group(1) + ")"


new_head, n = TAG.subn(repl, head)
if n == 0:
    raise SystemExit("[FAIL] no tags matched")

leftover = TAG.findall(new_head)
if leftover:
    raise SystemExit(f"[FAIL] tags left: {leftover[:3]}")

SRC.write_text(new_head + MARKER + tail, encoding="utf-8")
print(f"tags converted: {n}  (glued {stats['glued']}, already spaced {stats['spaced']})")
