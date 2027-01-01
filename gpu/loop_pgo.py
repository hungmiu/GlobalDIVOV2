#!/usr/bin/env python3
"""Swap the loop detector inside MAGiC-SLAM's loop closure and measure what reaches the pose graph.

Input: submaps.pt from magic_tracked.py (MAGiC's own tracked submaps) and, per preset, the descriptors
bench.py saved (results/<scene>/<preset dir>/descriptors.npz, keys a<agent>_s<submap>). For every preset
and every candidate rule it runs MAGiC's own back end unchanged: point-to-plane ICP on the first-frame
clouds (register_submaps), the fitness > 0.5 / RMSE < 0.1 filter (as in LoopDetector.filter_loops), PGO
with the first submap of each agent fixed (PoseGraphAdapter) and the per-submap correction
(apply_pose_correction). It reports

  candidates / accepted after ICP, and how many accepted loops are wrong: an accepted loop is 'bad' when
  its ICP transform is more than --bad-t metres or --bad-r degrees away from the GT relative pose of the
  two submaps (so it pulls PGO the wrong way), and 'no-overlap' when the GT overlap of the pair is < 0.3;
  ATE RMSE (cm) of every agent's keyframes before and after PGO, in the common frame and Horn-aligned.

Candidate rules (inter: each submap of agent i against all submaps of agents < i, as MAGiC; intra:
against earlier submaps of the same agent):
  magic    top-1, cosine > 0.825 (MAGiC's L2^2 < 0.35 on unit vectors); intra allows the previous submap
  seqmut   top-1 by sequence score (mean similarity of the 3-submap neighbourhood), cosine > 0.825, and
           mutual NN (the candidate's best match in the query's agent is the query or its neighbour);
           intra needs a gap of >= 2 submaps

  MAGIC_DIR=/tmp/magic python loop_pgo.py --submaps tracked/Apart-0/submaps.pt --scene-dir results/Apart-0 \
      --presets B0,B123,R123,R1WQ --submap-every 50 --out tracked/Apart-0/loop_pgo.json
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MAGIC = os.environ.get("MAGIC_DIR", "/tmp/magic")
sys.path.insert(0, MAGIC)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def o3d_compat():
    import open3d as o3d
    if not hasattr(o3d, "open3d"):
        o3d.open3d = o3d


def load_desc(path):
    z = np.load(path)
    out = {}
    for name in z.files:
        a, s = name.split("_")
        out[(int(a[1:]), int(s[1:]))] = z[name].astype(np.float32)
    return out


def load_overlap(scene_dir):
    f = sorted(Path(scene_dir).glob("gt_*.json"))
    if not f:
        return {}
    raw = json.loads(f[0].read_text())
    return {tuple(map(tuple, json.loads(k))): v for k, v in raw.items()}


def sim(desc):
    keys = sorted(desc)
    S = {}
    for i, a in enumerate(keys):
        for b in keys[i:]:
            S[(a, b)] = S[(b, a)] = float((desc[a] @ desc[b].T).max())
    return S


def seq_score(S, q, d, desc):
    best = None
    for sign in (1, -1):
        v = [S[((q[0], q[1] + i), (d[0], d[1] + sign * i))] for i in (-1, 0, 1)
             if (q[0], q[1] + i) in desc and (d[0], d[1] + sign * i) in desc
             and (q[0], q[1] + i) != (d[0], d[1] + sign * i)]
        if len(v) >= 2:
            best = max(best or -9, float(np.mean(v)))
    return S[(q, d)] if best is None else best


def candidates(desc, rule, thr=0.825, intra_gap=2):
    """Returns [(query, match)] with keys (agent, submap), MAGiC's search order."""
    S = sim(desc)
    agents = sorted({a for a, _ in desc})
    subs = {a: sorted(k for b, k in desc if b == a) for a in agents}
    out = []
    for a in agents:
        for k in subs[a]:
            q = (a, k)
            gap = 1 if rule == "magic" else intra_gap
            dbs = [[(a, m) for m in subs[a] if m <= k - gap],
                   [(b, m) for b in agents if b < a for m in subs[b]]]
            for db in dbs:
                if not db:
                    continue
                score = {d: (seq_score(S, q, d, desc) if rule == "seqmut" else S[(q, d)]) for d in db}
                best = max(db, key=lambda d: score[d])
                if score[best] <= thr:
                    continue
                if rule == "seqmut":
                    if best[0] != a:
                        back = [x for x in desc if x[0] == a]
                    else:
                        back = [x for x in desc if x[0] == a and abs(x[1] - best[1]) >= intra_gap]
                    back = [x for x in back if x != best]
                    if not back:
                        continue
                    a2 = max(back, key=lambda x: S[(best, x)])
                    if not (a2[0] == a and abs(a2[1] - k) <= 1):
                        continue
                out.append((q, best))
    return out


def rot_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def kf_poses(subs, key):
    return np.concatenate([np.asarray(s[key])[np.asarray(s["keyframe_ids"]) - s["submap_start_frame_id"]]
                           for s in subs])


def _align(e, g):
    """Horn/Kabsch rigid alignment of positions e onto g (no scale), as MAGiC's tracking_eval.align."""
    me, mg = e.mean(0), g.mean(0)
    U, _, Vt = np.linalg.svd((g - mg).T @ (e - me))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return (R @ (e - me).T).T + mg


def _rmse(e, g):
    return float(np.sqrt(np.mean(np.sum((e - g) ** 2, axis=1))))

def ate(est, gt):
    e, g = np.asarray(est)[:, :3, 3], np.asarray(gt)[:, :3, 3]
    return {"rmse_cm": 100 * _rmse(e, g), "rmse_aligned_cm": 100 * _rmse(_align(e, g), g)}


def close_loops(agents_submaps, pairs, ov, a):
    from src.utils.magic_slam_utils import (Registration, apply_pose_correction, register_agents_submaps,
                                            register_submaps)
    from src.entities.pose_graph_adapter import PoseGraphAdapter
    ids = sorted(agents_submaps)
    regs = []
    for (qa, qk), (ta, tk) in pairs:
        if qk >= len(agents_submaps[ids[qa]]) or tk >= len(agents_submaps[ids[ta]]):
            continue
        s, t = agents_submaps[ids[qa]][qk], agents_submaps[ids[ta]][tk]
        r = Registration(ids[qa], s["submap_start_frame_id"], ids[ta], t["submap_start_frame_id"])
        r.init_transformation = np.linalg.inv(np.asarray(t["submap_c2ws"][0])) @ np.asarray(s["submap_c2ws"][0])
        r.pair = ((qa, qk), (ta, tk))
        regs.append(r)
    if regs:
        regs = register_agents_submaps(agents_submaps, regs, register_submaps, max_threads=a.threads)
    acc = [r for r in regs if r.fitness > a.fitness and r.inlier_rmse < a.rmse]
    bad = no_ov = 0
    for r in acc:
        (qa, qk), (ta, tk) = r.pair
        s, t = agents_submaps[ids[qa]][qk], agents_submaps[ids[ta]][tk]
        gt_rel = np.linalg.inv(np.asarray(t["submap_gt_c2ws"][0])) @ np.asarray(s["submap_gt_c2ws"][0])
        T = np.asarray(r.transformation)
        r.err_t = float(np.linalg.norm(T[:3, 3] - gt_rel[:3, 3]))
        r.err_r = rot_deg(T[:3, :3].T @ gt_rel[:3, :3])
        bad += int(r.err_t > a.bad_t or r.err_r > a.bad_r)
        o = ov.get(r.pair, ov.get((r.pair[1], r.pair[0])))
        no_ov += int(o is not None and o < a.gt_overlap)
    res = {"candidates": len(regs), "accepted": len(acc), "bad": bad, "no_overlap": no_ov,
           "inter_accepted": sum(1 for r in acc if r.source_agent_id != r.target_agent_id), "agents": {}}
    if acc:
        g = PoseGraphAdapter(agents_submaps, acc)
        g.optimize()
        opt = apply_pose_correction(g.get_poses(), agents_submaps)
    else:
        opt = {i: kf_poses(agents_submaps[i], "submap_c2ws") for i in ids}
    for i in ids:
        gt = kf_poses(agents_submaps[i], "submap_gt_c2ws")
        res["agents"][int(i)] = {"before": ate(kf_poses(agents_submaps[i], "submap_c2ws"), gt),
                                 "after": ate(np.asarray(opt[i]), gt)}
    for k in ("before", "after"):
        res[f"ate_{k}_cm"] = float(np.mean([v[k]["rmse_cm"] for v in res["agents"].values()]))
        res[f"ate_{k}_aligned_cm"] = float(np.mean([v[k]["rmse_aligned_cm"] for v in res["agents"].values()]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submaps", required=True)
    ap.add_argument("--scene-dir", required=True, help="bench.py results/<scene> (gt_*.json, <preset>_*/)")
    ap.add_argument("--presets", default="B0,B123,R123,R1WQ")
    ap.add_argument("--rules", default="magic,seqmut")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fitness", type=float, default=0.5)
    ap.add_argument("--rmse", type=float, default=0.1)
    ap.add_argument("--bad-t", type=float, default=0.10)
    ap.add_argument("--bad-r", type=float, default=5.0)
    ap.add_argument("--gt-overlap", type=float, default=0.3)
    a = ap.parse_args()

    o3d_compat()
    import torch
    agents_submaps = torch.load(a.submaps, map_location="cpu", weights_only=False)
    ov = load_overlap(a.scene_dir)
    rows = []
    for p in a.presets.split(","):
        dirs = [d for d in sorted(Path(a.scene_dir).glob(f"{p}_*")) if (d / "descriptors.npz").exists()]
        if not dirs:
            print(f"skip {p}: no descriptors.npz")
            continue
        desc = load_desc(dirs[0] / "descriptors.npz")
        for rule in a.rules.split(","):
            r = close_loops(agents_submaps, candidates(desc, rule), ov, a)
            r.update({"preset": p, "rule": rule, "dir": dirs[0].name})
            rows.append(r)
            print(f"{p:6s} {rule:7s} cand {r['candidates']:3d} acc {r['accepted']:3d} (inter {r['inter_accepted']:3d})"
                  f" bad {r['bad']:2d} no-ov {r['no_overlap']:2d} | ATE {r['ate_before_cm']:6.2f} -> "
                  f"{r['ate_after_cm']:6.2f} cm (aligned {r['ate_before_aligned_cm']:.2f} -> "
                  f"{r['ate_after_aligned_cm']:.2f})", flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
