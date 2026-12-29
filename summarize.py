#!/usr/bin/env python3
"""In bảng so sánh các report.json trong một thư mục kết quả."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for rep in sorted(root.glob("*/report.json")):
    r = json.loads(rep.read_text())
    for part in ("inter", "intra"):
        m = r[part]
        rows.append((rep.parent.name, part, m["queries_with_loop"], m["R@1"], m["R@5"], m["AP_pairs"],
                     m["magic_rule"]["precision"], m["magic_rule"]["recall"], m["magic_rule"]["FP"], r["sec_per_view"]))
print(f"{'setting':42s} {'part':5s} {'nq':>4s} {'R@1':>6s} {'R@5':>6s} {'AP':>6s} {'P_thr':>6s} {'R_thr':>6s} {'FP':>4s} {'s/view':>7s}")
for row in rows:
    s, part, nq, r1, r5, ap, p, r, fp, t = row
    print(f"{s:42s} {part:5s} {nq:4d} {r1:6.3f} {r5:6.3f} {ap:6.3f} {p:6.3f} {r:6.3f} {fp:4d} {t:7.3f}")
