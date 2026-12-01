# -*- coding: utf-8 -*-
"""v1.7 submission-surface audit (no Word COM needed).

Everything is asserted against the *delivered* artifacts, not against the build
script: if the docx and the markdown disagree, this fails.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

from docx import Document

ROOT = Path(r"E:\WorkBuddy\spaces\2026_11_18_08-47-15")
D = ROOT / "导师送审_论文3_语义定位错位现象分析_PR一区主攻" / "v1.2_送审" / "v1.7_格式版"
DOCX = D / "01_投稿稿_PR单栏_v1.7.docx"
MASTER = ROOT / "论文3_Paper3_合并通读稿_EN_v1.7.md"
FRONT = ROOT / "论文3_投稿frontmatter_草稿_v0.6.md"
SUPP = D / "03b_补充材料_v1.7.md"

doc = Document(DOCX)
text = "\n".join(p.text for p in doc.paragraphs)
md = MASTER.read_text(encoding="utf-8")
front = FRONT.read_text(encoding="utf-8")
supp = SUPP.read_text(encoding="utf-8")
abstract = front.split("## Abstract")[1].split("## Keywords")[0].strip()

# ---- colour, spacing, table rules -------------------------------------------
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

body_paras = [p for p in doc.paragraphs if p.text.strip()]
single_spaced = [p.text[:40] for p in body_paras if p.paragraph_format.line_spacing not in (None, 2.0)]
normal_ls = doc.styles["Normal"].paragraph_format.line_spacing

tbl_checks = []
for t in doc.tables:
    x = t._tbl.tblPr.xml
    tbl_checks.append(("tblStyle" not in x) and ("insideV" in x) and ('w:val="nil"' in x))

# ---- margins, footer --------------------------------------------------------
sec = doc.sections[0]
margins_cm = {a: round(getattr(sec, a).cm, 2) for a in
              ("top_margin", "bottom_margin", "left_margin", "right_margin")}

# ---- citation coverage ------------------------------------------------------
cov = subprocess.run([sys.executable, str(D / "scripts" / "v17_citation_coverage.py")],
                     capture_output=True, text=True, encoding="utf-8")
try:
    cov_json = json.loads(cov.stdout)
except json.JSONDecodeError:
    cov_json = {"PASS_coverage": False, "dangling_citations": ["<parse error>"]}

# ---- page count measured by Word COM, cached next to the audit --------------
pages_file = D / "data" / "v17_pages.json"
pages = json.loads(pages_file.read_text(encoding="utf-8-sig")) if pages_file.exists() else {}

# ---- the manuscript body must be numeric-only -------------------------------
body_md = md.split("## 2.6 Reference verification table")[0]
author_year_left = re.findall(
    r"\((?:[A-Z][^()]{0,80}?(?:19|20)\d{2}[^()]{0,40}?)\)", body_md)
author_year_left = [x for x in author_year_left
                    if not any(a in x for a in ("SHA-256", "2026-11-29", "Grant No.", "2025KY0905"))]

# the delivered docx body must be numeric-only as well
_p = [q.text for q in doc.paragraphs]
_cut = _p.index("References") if "References" in _p else len(_p)
docx_body = "\n".join(_p[:_cut])
docx_ay = re.findall(r"\([A-Z][A-Za-z\-]+(?: et al\.| and [A-Z][A-Za-z\-]+)?, (?:19|20)\d{2}\)", docx_body)
docx_tokens = re.findall(r"\[(\d+(?:\s*[,\u2013-]\s*\d+)*)\]", docx_body)

# entry 28 must be GH-ESD, entry 4 must be Setlur (spot-check of the renumbering)
entry28 = re.search(r"^\| 28 \|.*$", body_md + md, re.M).group(0)
entry4 = re.search(r"^\| 4 \|.*$", md, re.M).group(0)

checks = {
    # ---- content invariants carried over from v1.6 ----
    "abstract_words_le_250": len(abstract.split()) <= 250,
    "abstract_words": len(abstract.split()),
    "new_title_unique": md.count("Quantifying a Repair Ceiling") == 1 and text.count("Quantifying a Repair Ceiling") == 1,
    "old_title_zero": md.count("Quantifying the Repair Ceiling") == 0 and text.count("Quantifying the Repair Ceiling") == 0,
    "measured_implication_zero": md.count("measured implication") == 0 and text.count("measured implication") == 0,
    "CI_in_abstract": "95% CI 58–84%" in abstract and "95% CI 28–37%" in abstract,
    "abstract_auroc_0_73": "(AUROC 0.73)" in abstract,
    "auroc_0_785_not_in_abstract": "0.785" not in abstract,
    "CI_placement_count": md.count("58.3–84.1") >= 4 and text.count("58.3–84.1") >= 4,
    "nonoverlap_stated": "do not overlap" in md or "non-overlapping" in md,
    "delong_downgrade": "comparable to, only slightly higher than" in md,
    "openset_table": "Table S6.1" in supp,
    "s6_orientation_defined": "reads a lower objectness value as evidence of misalignment" in supp,
    "gh_esd_arxiv_form": "arXiv preprint* arXiv:2512.24592, 2025" in md
                         and "accepted at ECCV 2026" in md
                         and "*ECCV 2026*; arXiv:2512.24592" not in md,
    "self_citation_zero": ("Xu, C." not in md and "PRLETTERS" not in md
                           and "Pattern Recognition Letters" not in md and "Xu, C." not in text),
    "setlur_entry_year": "arXiv:2102.11503, 2021" in md,

    # ---- v1.7 journal-format checks ----
    "numeric_only_body": not author_year_left,
    "numeric_only_docx": not docx_ay,
    "docx_author_year": docx_ay,
    "docx_bracket_tokens_35": len(docx_tokens) == 35,
    "author_year_left": author_year_left,
    "double_spaced_style": normal_ls == 2.0,
    "double_spaced_paragraphs": not single_spaced,
    "single_spaced_titles": single_spaced,
    "refs_35": len(re.findall(r"^\| \d+ \|", md, re.M)) == 35,
    "entries_contiguous": cov_json.get("entries_contiguous"),
    "no_dangling": not cov_json.get("dangling_citations"),
    "no_orphans": not cov_json.get("orphan_entries"),
    "order_by_first_appearance": not cov_json.get("order_violations"),
    "coverage_pass": bool(cov_json.get("PASS_coverage")),
    "entry4_is_setlur": "Setlur" in entry4,
    "entry28_is_gh_esd": "GH-ESD" in entry28,
    "tables_no_vertical_rules": all(tbl_checks),
    "nonblack_runs_zero": nonblack == 0,
    "forced_page_breaks_zero": doc.element.xml.count('w:type="page"') == 0,
    "fig_citations_2_each": all(len(re.findall(r"Fig\. " + str(n) + r"\b", text)) == 2 for n in range(1, 5)),
    "margins_at_least_2_54cm": min(margins_cm.values()) >= 2.54,
    "margins_cm": margins_cm,
    "page_number_field": "PAGE" in doc.sections[0].footer.paragraphs[0]._p.xml,

    # ---- page ceiling (PR: no more than 35 pages) ----
    "pages": pages.get("pages"),
    "words": pages.get("words"),
    "pages_within_20_35": (20 <= pages["pages"] <= 35) if pages.get("pages") else False,
}

print(json.dumps(checks, indent=2, ensure_ascii=False))
bad = [k for k, v in checks.items() if isinstance(v, bool) and not v]
assert not bad, f"AUDIT FAILED: {bad}"
print("AUDIT PASS")
