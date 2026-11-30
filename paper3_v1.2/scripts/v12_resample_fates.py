# -*- coding: utf-8 -*-
"""Flatten probe_scale_resample_rerun.json into one row per candidate instance.

Input : results/probe_scale_resample_rerun.json  (written by stage2b_resample.py)
Output: results/resample_fates.csv

Columns
    img, gtcls, x1, y1, x2, y2      the candidate ground-truth box
    st_1x / iou_1x / arg_1x         status, IoU and argmax at 1x
    ... likewise at 2x and 4x
status is "matched" or "unmatched"; arg is the argmax over the 21-way logits at
the best-matching proposal (0 = background, -1 = no proposal matched).
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, os.pardir, "results")

SCALES = ["1.0", "2.0", "4.0"]
TAG = {"1.0": "1x", "2.0": "2x", "4.0": "4x"}


def main():
    with open(os.path.join(RES, "probe_scale_resample_rerun.json"), encoding="utf-8") as f:
        d = json.load(f)

    head = ["img", "gtcls", "x1", "y1", "x2", "y2"]
    for s in SCALES:
        head += [f"st_{TAG[s]}", f"iou_{TAG[s]}", f"arg_{TAG[s]}"]

    rows = []
    for key, rec in d["per_instance"].items():
        first = rec[SCALES[0]]
        row = [first["img"], first["gtcls"]] + [round(v, 1) for v in first["gt"]]
        for s in SCALES:
            r = rec.get(s)
            if r is None:
                row += ["", "", ""]
            else:
                row += [r["status"], round(r["iou"], 4), r["pred"]]
        rows.append(row)

    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

    out = os.path.join(RES, "resample_fates.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
