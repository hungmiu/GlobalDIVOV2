#!/usr/bin/env python3
"""Compare ways to cut false loop candidates, from bench.py outputs (no images, no torch).

Reads results/<scene>/gt_*.json and results/<scene>/<preset>/descriptors.npz, applies
each filter to the top-1 candidate of every query and prints precision, recall and
false positives (FP) for inter- and intra-agent loops. FP are split by their true
overlap: 'near' (0.1 <= overlap < gt-overlap, a neighbour that ICP may still align)
and 'wrong' (overlap < 0.1).

  python fp_filters.py results/Apart-0 [--presets B0,B1,B3,B123] [--intra-gap 2]

All filters run online in a real system: they only use the query, its candidates
and the agents' own submap order. 'center' subtracts the mean descriptor of the
scene, which a running system would keep as a running mean of its map.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(scene_dir, preset_dir, gt_overlap):
    gtf = sorted(scene_dir.glob("gt_*.json"))
    assert gtf, f"no gt_*.json in {scene_dir}"
    raw = json.loads(gtf[0].read_text())
    ov = {tuple(map(tuple, json.loads(k))): v for k, v in raw.items()}
    z = np.load(preset_dir / "descriptors.npz")
    desc = {}
    for name in z.files:
        a, s = name.split("_")
        desc[(int(a[1:]), int(s[1:]))] = z[name].astype(np.float32)
    queries = defaultdict(list)
    for (q, d) in ov:
        queries[q].append(d)
    return desc, ov, queries


def sim_matrix(desc, center=False):
    keys = sorted(desc)
    vecs = {k: desc[k] for k in keys}
    if center:
        mu = np.concatenate([vecs[k] for k in keys]).mean(0)
        vecs = {k: (v - mu) / (np.linalg.norm(v - mu, axis=1, keepdims=True) + 1e-9) for k, v in vecs.items()}
    S = {}
    for i, a in enumerate(keys):
        for b in keys[i:]:
            s = float((vecs[a] @ vecs[b].T).max())
            S[(a, b)] = S[(b, a)] = s
    return S


def seq_score(S, q, d, desc):
    out = []
    for sign in (1, -1):
        vals = [S[((q[0], q[1] + i), (d[0], d[1] + sign * i))]
                for i in (-1, 0, 1)
                if (q[0], q[1] + i) in desc and (d[0], d[1] + sign * i) in desc and (q[0], q[1] + i) != (d[0], d[1] + sign * i)]
        if len(vals) >= 2:
            out.append(float(np.mean(vals)))
    return max(out) if out else S[(q, d)]


def run(desc, ov, queries, part, flt, gt_overlap, intra_gap):
    S = flt["S"]
    tp = fp = near = wrong = n_q = 0
    for q, db in queries.items():
        db = [d for d in db if (d[0] != q[0]) == (part == "inter")]
        if not db:
            continue
        has = any(ov[(q, d)] >= gt_overlap for d in db)
        n_q += int(has)
        score = {d: (seq_score(S, q, d, desc) if flt.get("seq") else S[(q, d)]) for d in db}
        order = sorted(db, key=lambda d: -score[d])
        b, s1 = order[0], score[order[0]]
        ok = s1 > flt.get("thr", -9)
        if ok and "z" in flt:
            v = np.array([score[d] for d in db])
            ok = (s1 - v.mean()) / (v.std() + 1e-9) >= flt["z"]
        if ok and "margin" in flt:
            rest = [score[d] for d in order[1:] if not (d[0] == b[0] and abs(d[1] - b[1]) <= 1)]
            ok = (not rest) or (s1 - max(rest) >= flt["margin"])
        if ok and flt.get("self"):
            prev = (q[0], q[1] - 1)
            nxt = (q[0], q[1] + 1)
            ref = [S[(q, x)] for x in (prev, nxt) if x in desc]
            ok = (not ref) or S[(q, b)] >= min(ref)
        if ok and flt.get("mutual"):
            if part == "inter":
                back = [x for x in desc if x[0] == q[0]]
            else:
                back = [x for x in desc if x[0] == q[0] and abs(x[1] - b[1]) >= intra_gap]
            back = [x for x in back if x != b]
            a2 = max(back, key=lambda x: S[(b, x)])
            ok = a2[0] == q[0] and abs(a2[1] - q[1]) <= 1
        if not ok:
            continue
        o = ov[(q, b)]
        if o >= gt_overlap:
            tp += 1
        else:
            fp += 1
            near += int(o >= 0.1)
            wrong += int(o < 0.1)
    return {"TP": tp, "FP": fp, "near": near, "wrong": wrong, "nq": n_q,
            "P": tp / (tp + fp) if tp + fp else float("nan"), "R": tp / n_q if n_q else float("nan")}


def filters(desc):
    S, Sc = sim_matrix(desc), sim_matrix(desc, center=True)
    F = [("base cos>0.825 (MAGiC)", {"S": S, "thr": 0.825})]
    for t in (0.85, 0.875, 0.90):
        F.append((f"cos>{t}", {"S": S, "thr": t}))
    F += [
        ("mutual NN", {"S": S, "thr": 0.825, "mutual": True}),
        ("margin 0.02", {"S": S, "thr": 0.825, "margin": 0.02}),
        ("margin 0.05", {"S": S, "thr": 0.825, "margin": 0.05}),
        ("self-sim (LoopSplat-like)", {"S": S, "thr": 0.825, "self": True}),
        ("sequence 3 submaps", {"S": S, "thr": 0.825, "seq": True}),
        ("z>=2.0", {"S": S, "z": 2.0}),
        ("z>=2.5", {"S": S, "z": 2.5}),
        ("z>=3.0", {"S": S, "z": 3.0}),
        ("center + z>=2.5", {"S": Sc, "z": 2.5}),
        ("seq + mutual", {"S": S, "thr": 0.825, "seq": True, "mutual": True}),
        ("seq + mutual + z>=2.0", {"S": S, "thr": 0.825, "seq": True, "mutual": True, "z": 2.0}),
        ("center + seq + mutual + z>=2.0", {"S": Sc, "seq": True, "mutual": True, "z": 2.0}),
    ]
    return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir")
    ap.add_argument("--presets", default="B0,B1,B3,B123")
    ap.add_argument("--gt-overlap", type=float, default=0.3)
    ap.add_argument("--intra-gap", type=int, default=2)
    a = ap.parse_args()
    scene = Path(a.scene_dir)
    rows = []
    for p in a.presets.split(","):
        dirs = sorted(scene.glob(f"{p}_*"))
        dirs = [d for d in dirs if (d / "descriptors.npz").exists()]
        if not dirs:
            print(f"skip {p}: no descriptors.npz")
            continue
        desc, ov, queries = load(scene, dirs[0], a.gt_overlap)
        for name, f in filters(desc):
            ri = run(desc, ov, queries, "inter", f, a.gt_overlap, a.intra_gap)
            rr = run(desc, ov, queries, "intra", f, a.gt_overlap, a.intra_gap)
            rows.append({"scene": scene.name, "preset": p, "filter": name, "inter": ri, "intra": rr})
    print(f"{'preset':6s} {'filter':32s} | inter  P     R    TP  FP near wrong | intra  P     R    FP")
    for r in rows:
        i, j = r["inter"], r["intra"]
        print(f"{r['preset']:6s} {r['filter']:32s} | {i['P']:.3f} {i['R']:.3f} {i['TP']:4d} {i['FP']:3d} {i['near']:4d} {i['wrong']:5d}"
              f" | {j['P']:.3f} {j['R']:.3f} {j['FP']:3d}")
    (scene / "fp_filters.json").write_text(json.dumps(rows, indent=1))
    print(f"saved {scene / 'fp_filters.json'}")


if __name__ == "__main__":
    main()
