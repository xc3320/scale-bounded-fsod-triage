# Paper 3 — measurement artifacts (current release: tag `paper3-v1.4`)

> **Version map (2026-12-01).** Manuscript package `v1.10` (final pre-submission revision; no data change) ↔ code/results tag `paper3-v1.4` ↔ frozen pre-registration `paper3-v1.3`. Text-level changes in `v1.10`, enumerated: one arithmetic correction `59.5%` → `62.2%` (= 23/37, a residue of the earlier 22/37 denominator); one statistic named and defined in §4.1 that had already been computed here and plotted in Fig. 2(a) since v1.3 (`all-foreground logit margin` = `fgb.max(1) - bg`, AUROC 0.6696 — see `scripts/v12_auroc_ci.py`), its caption count corrected from six to seven; the two affiliations merged into one institution line; section headings given their correct outline level; ASCII quotes replaced by typographic quotes; supplement tables renumbered S1–S6 to match the citations in the manuscript and rebuilt without vertical rules.
> 压缩包 v1.10（最终投稿版，无数据改动）↔ tag paper3-v1.4 ↔ 预注册 paper3-v1.3。v1.10 的文字层改动逐条列明：一处算术更正 59.5%→62.2%（= 23/37，22/37 旧分母的残渣）；§4.1 补上一条自 v1.3 起就已计算并画进 Fig. 2(a) 的统计量的名称与定义（`all-foreground logit margin` = `fgb.max(1) - bg`，AUROC 0.6696，见 `scripts/v12_auroc_ci.py`），题注计数由六改七；两条单位合并为一条机构行；节标题补齐大纲级别；直引号改弯引号；补充材料表号改为 S1–S6 以对齐正文引用，并去掉竖线。 The pre-registration is frozen and is *not* updated when the
> manuscript advances; its SHA-256 is quoted in §4.0 of the paper.

Everything here is derived from one end-to-end execution of the pipeline on VOC07+12 with a
torchvision TFA ResNet50-FPN detector (5-shot, split 1, 4,952 test images, top-300 proposals).
Every number quoted in Sections 3–5 of the paper can be recomputed from these files.

## results/

| File | Content | Paper |
|---|---|---|
| `per_proposal.npz` | the arrays behind §4: 37×21 logits for the misaligned instances, 189,577×21 for the full FP pool, the background-argmax mask, image ids, and (semantic margin, rmag) for both sets | §4 |
| `per_proposal_meta.json` | counts and alignment: 37 misaligned, 189,577 FP pool, 183,641 background-argmax subset, 939 images with novel GT, IoU thresholds | §4.0 |
| `base_rates.json` | matched / background / background-with-good-localization by size, novel and base sides | §3.2, Table 1 |
| `v12_corr.json` | corr(nsim−bsim, IoU) by size and class side | §3.2, Table 1 |
| `resample_fates.csv` | per instance (51), at 1×/2×/4×: status, IoU, argmax — the raw table behind the four-fate split | §4.3, Fig. 3 |
| `resample_summary.json` | the funnel (51 → 44 → 37) and the fate counts at 2× and 4× | §4.3, Fig. 3 |
| `calibrator_result.json` | learned calibrator: S6 and S21, logistic and GBDT, in-domain 5-fold CV, novel-domain transfer, ΔAUROC with paired bootstrap | §4.1(5), Fig. 2b |
| `calibrator_result_budget2405.json` | same at the budget matched to the pool's F2 rate (2,405) | §4.1(5) |
| `calibrator_curve.csv` | rescue vs. FP budget | Fig. 2b |
| `v12_numbers.json` | every count, margin, AUROC and rate quoted in §3–4, in one recomputation pass | §3–4 |
| `v12_frontier.json` | rule frontiers: novel margin, all-foreground margin, global logit adjustment, semantic grid, three-signal conjunctions — all costed on the full FP pool | §4.1, Fig. 2b |
| `v12_prop2_corr.json` | Proposition 2 premise: corr(S, rmag) over the full bank (−0.0996, n=1,485,600) and the small subpopulation (+0.0994, n=205,999) | §5, Proposition 2 |
| `v16_ci_openset.json` | DeLong 95% intervals for the novel-margin AUROC (conditional 0.7276 [0.6378, 0.8173]; full pool 0.7111 [0.6222, 0.8000]) and the three naive open-set scores (MSP, energy, max-logit), both pools | §4.1(2), Fig. 2, Table S6.1 |

## scripts/

`stage3_export.py` exports the per-proposal logits (the 37 × 21 and 189,577 × 21 arrays)
from the forward cache; `stage3b_base_rates.py` produces the base-side rates from the same
cache; `stage2b_resample.py` runs the genuine 2×/4× resampling; `stage4_calibrator.py` fits
and transfers the calibrator under an image-disjoint split; `v12_numbers.py`,
`v12_frontier.py`, `v12_corr.py`, `v12_prop2_corr.py` (needs the forward cache, like all cache-based probes), `v12_auroc_delong.py`, `v16_ci_openset.py` (DeLong intervals and the open-set score baselines) and `v12_resample_fates.py`
recompute every reported statistic from the exported arrays and were used as the single
source for the text; `v12_fig1_export.py` selects and exports the nine Fig. 1 panels.

## Reproducing

`results/per_proposal.npz` (16.7 MB) is included, so every number in Sections 3–5 can be
recomputed from the exported arrays without rerunning a detector (the Prop 2
correlation additionally needs the regenerable forward cache; its result is
frozen in `v12_prop2_corr.json`): `v12_numbers.py` and `v12_frontier.py` read it
directly. What is *not* stored is the 737 MB forward cache, which a single pass of the
detector over the 4,952 test images regenerates; `stage2_train_forward.py`,
`stage3_export.py` and `stage3b_base_rates.py` then rebuild the arrays from it.
`per_proposal_meta.json` records the difference between this run and the development run
(37 vs 36 misaligned, 189,577 vs 193,426 FPs), so the numbers here can be checked against
the ones quoted for the earlier run.

## Two things to know before recomputing

1. **Cost basis.** False-positive cost is counted on the **full** unmatched pool (189,577),
   not on its background-argmax subset (183,641): lowering a background threshold admits
   false positives from every proposal. The subset is used only for the selection-corrected
   AUROC. Counting cost on the subset instead roughly doubles apparent rescue (4/37 → 7/37
   at the same nominal budget). The pre-registered verdict (`CEILING_HOLDS`, rescue < 10)
   is unchanged under either basis.
2. **`novel_idx` convention.** `novel_idx = [15,16,17,18,19]` indexes *classes* (0-based
   over the 20 foreground classes); the corresponding columns of the 21-way logit vector are
   `novel_idx + 1`, because column 0 is background. Indexing the 21-vector directly shifts
   every margin by one class (mean −11.21 becomes −11.29).

## Alignment with the development run

The pipeline was executed twice. The development run gave 36 misaligned instances and
193,426 FPs; this replication gives 37 and 189,577 (−2.0%). Counts in §3–4 are from the
replication, except the forced-pooling measurement (§4.3) and the end-to-end mAP
configurations (§4.4), which are from the development run and marked as such in the text.
