# -*- coding: utf-8 -*-
"""v1.6 submission-surface audit (no Word COM needed for these checks)."""
import json
import re
from pathlib import Path

from docx import Document

ROOT = Path(r"E:\WorkBuddy\spaces\2026_11_18_08-47-15")
D = ROOT / "导师送审_论文3_语义定位错位现象分析_PR一区主攻" / "v1.2_送审" / "v1.6_补丁窗"
DOCX = D / "01_投稿稿_PR单栏_v1.6.docx"
MASTER = ROOT / "论文3_Paper3_合并通读稿_EN_v1.6.md"
FRONT = ROOT / "论文3_投稿frontmatter_草稿_v0.6.md"

doc = Document(DOCX)
text = "\n".join(p.text for p in doc.paragraphs)
md = MASTER.read_text(encoding="utf-8")
front = FRONT.read_text(encoding="utf-8")
abstract = front.split("## Abstract")[1].split("## Keywords")[0].strip()

nonblack = 0
for para in doc.paragraphs:
    for r in para.runs:
        if r.font.color.rgb is not None and str(r.font.color.rgb) != "000000":
            nonblack += 1
for t in doc.tables:
    for row in t.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                for r in para.runs:
                    if r.font.color.rgb is not None and str(r.font.color.rgb) != "000000":
                        nonblack += 1

supp = (D / "03b_补充材料_v1.6.md").read_text(encoding="utf-8")
sec = doc.sections[0]
margins_cm = {a: round(getattr(sec, a).cm, 2) for a in ("top_margin", "bottom_margin", "left_margin", "right_margin")}

# citation coverage: every in-text citation resolves to an entry, every entry is cited
import subprocess
import sys as _sys
_cov = subprocess.run(
    [_sys.executable, str(D / "scripts" / "v16_citation_coverage.py")],
    capture_output=True, text=True, encoding="utf-8",
)
try:
    _cov_json = json.loads(_cov.stdout)
except json.JSONDecodeError:
    _cov_json = {"PASS_coverage": False, "dangling_citations": ["<parse error>"]}
_coverage_pass = bool(_cov_json.get("PASS_coverage")) and not _cov_json.get("dangling_citations") \
    and not _cov_json.get("orphan_entries") and not _cov_json.get("refs_missing_year_or_surname")

checks = {
    "abstract_words_le_250": len(abstract.split()) <= 250,
    "abstract_words": len(abstract.split()),
    "new_title_unique": md.count("Quantifying a Repair Ceiling") == 1 and text.count("Quantifying a Repair Ceiling") == 1,
    "old_title_zero": md.count("Quantifying the Repair Ceiling") == 0 and text.count("Quantifying the Repair Ceiling") == 0,
    "measured_implication_zero": md.count("measured implication") == 0 and text.count("measured implication") == 0,
    "CI_in_abstract": "95% CI 58–84%" in abstract and "95% CI 28–37%" in abstract,
    "forced_page_breaks_zero": doc.element.xml.count('w:type="page"') == 0,
    "nonblack_runs_zero": nonblack == 0,
    "fig_citations_2_each": all(len(re.findall(r"Fig\. " + str(n) + r"\b", text)) == 2 for n in range(1, 5)),
    "refs_35": len(re.findall(r"^\| \d+ \|", md, re.M)) == 35,
    "self_citation_zero": ("Xu, C." not in md and "PRLETTERS" not in md
                           and "Pattern Recognition Letters" not in md and "Xu, C." not in text),
    "CI_placement_count": md.count("58.3–84.1") >= 4 and text.count("58.3–84.1") >= 4,
    "nonoverlap_stated": "do not overlap" in md or "non-overlapping" in md,
    "delong_downgrade": "comparable to, only slightly higher than" in md,
    "openset_table": "Table S6.1" in supp,
    # v1.6 patch-window close-out checks
    "abstract_auroc_0_73": "(AUROC 0.73)" in abstract,
    "auroc_0_785_not_in_abstract": "0.785" not in abstract,
    "gh_esd_arxiv_form": "arXiv preprint* arXiv:2512.24592, 2025" in md
                         and "accepted at ECCV 2026" in md
                         and "*ECCV 2026*; arXiv:2512.24592" not in md,
    "gh_esd_cite_year_2025": "(Zhang et al., 2025)" in md,
    "s6_orientation_defined": "reads a lower objectness value as evidence of misalignment" in supp,
    "margins_at_least_2_54cm": min(margins_cm.values()) >= 2.54,
    "margins_cm": margins_cm,
    # v1.6 close-out round 2
    "page_number_field": "PAGE" in doc.sections[0].footer.paragraphs[0]._p.xml,
    "setlur_year": "arXiv:2102.11503, 2021" in md and md.count("(Setlur et al., 2021") == 2,
    "citation_coverage_pass": _coverage_pass,
}
print(json.dumps(checks, indent=2, ensure_ascii=False))
assert all(v for k, v in checks.items() if isinstance(v, bool)), "AUDIT FAILED"
print("AUDIT PASS")
