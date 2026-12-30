#!/usr/bin/env python3
"""Offline loop-retrieval benchmark for DINOv2 descriptors on ReplicaMultiagent (CPU).

Mirrors MAGiC-SLAM's loop detection (one DINOv2 descriptor per submap, a new
submap every 50 frames) and lets you change one factor at a time:
  --crop  center | none        (MAGiC uses the HF processor: resize 256 + center crop 224)
  --pool  mean_all | mean_patch | gem | cls   (MAGiC: mean over CLS + patch tokens)
  --views first | kf           (MAGiC: first frame of each submap only)
  --mask  none | depth | file  (weights for patch pooling; 'file' reads quality masks)
Ground-truth loops come from GT poses + depth: two submaps are a loop when their
frames overlap by at least --gt-overlap (reprojection with a depth check).

Images can come from the dataset (captured RGB) or from a render folder
(--render-root) so the same benchmark compares captured vs rendered views later.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image

PRESETS = {
    # name: (crop, pool, views, mask)
    "B0": ("center", "mean_all", "first", "none"),    # MAGiC-SLAM as released
    "B1": ("none", "mean_all", "first", "none"),      # no center crop
    "B2": ("center", "gem", "first", "none"),         # GeM over patch tokens
    "B3": ("center", "mean_all", "kf", "none"),       # several keyframes per submap, max similarity
    "B123": ("none", "gem", "kf", "none"),            # the three quick wins together
    "M4": ("none", "gem", "kf", "depth"),             # + geometry mask (valid depth, no depth edges)
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ----------------------------------------------------------------------------- data
class Agent:
    """One agent folder of ReplicaMultiagent: results/frame*.jpg, results/depth*.png, traj.txt."""

    def __init__(self, path: Path, depth_scale: float, max_frames: int = -1):
        self.path = Path(path)
        self.name = self.path.name
        self.color = sorted((self.path / "results").glob("frame*.jpg"))
        self.depth = sorted((self.path / "results").glob("depth*.png"))
        poses = np.loadtxt(self.path / "traj.txt").reshape(-1, 4, 4).astype(np.float64)
        n = min(len(self.color), len(self.depth), len(poses))
        if max_frames > 0:
            n = min(n, max_frames)
        self.color, self.depth, self.poses = self.color[:n], self.depth[:n], poses[:n]
        self.depth_scale = depth_scale
        self._depth_cache = {}

    def __len__(self):
        return len(self.poses)

    def rgb(self, i):
        return np.array(Image.open(self.color[i]).convert("RGB"))

    def depth_m(self, i):
        return np.array(Image.open(self.depth[i])).astype(np.float32) / self.depth_scale

    def depth_small(self, i, stride):
        key = (i, stride)
        if key not in self._depth_cache:
            self._depth_cache[key] = self.depth_m(i)[::stride, ::stride]
        return self._depth_cache[key]


def list_agents(scene: Path, depth_scale: float, max_frames: int):
    dirs = sorted(p for p in Path(scene).iterdir() if p.is_dir() and (p / "traj.txt").exists())
    if not dirs:
        raise SystemExit(f"No agent folders with traj.txt under {scene}")
    return [Agent(d, depth_scale, max_frames) for d in dirs]


def submap_starts(n, every):
    return list(range(0, n, every))


# ----------------------------------------------------------------------------- ground truth
def frame_overlap(da, Ta, db, Tb, K, stride, tol_abs=0.05, tol_rel=0.05):
    """Fraction of valid depth points of frame a that land inside frame b with consistent depth."""
    h, w = da.shape
    v, u = np.mgrid[0:h, 0:w]
    u = u * stride + stride / 2.0
    v = v * stride + stride / 2.0
    z = da.reshape(-1)
    ok = z > 0.05
    if ok.sum() == 0:
        return 0.0
    x = (u.reshape(-1)[ok] - K[0, 2]) * z[ok] / K[0, 0]
    y = (v.reshape(-1)[ok] - K[1, 2]) * z[ok] / K[1, 1]
    pts = np.stack([x, y, z[ok], np.ones_like(x)], 0)
    pb = np.linalg.inv(Tb) @ Ta @ pts
    zb = pb[2]
    front = zb > 0.05
    ub = K[0, 0] * pb[0] / np.where(front, zb, 1) + K[0, 2]
    vb = K[1, 1] * pb[1] / np.where(front, zb, 1) + K[1, 2]
    W, H = w * stride, h * stride
    inside = front & (ub >= 0) & (ub < W) & (vb >= 0) & (vb < H)
    if inside.sum() == 0:
        return 0.0
    iu = np.clip((ub[inside] / stride).astype(int), 0, w - 1)
    iv = np.clip((vb[inside] / stride).astype(int), 0, h - 1)
    dz = db[iv, iu]
    consistent = (dz > 0.05) & (np.abs(dz - zb[inside]) < tol_abs + tol_rel * dz)
    return float(consistent.sum()) / float(ok.sum())


def submap_overlap(A, sa, B, sb, every, gt_stride_frames, K, px_stride):
    fa = range(sa, min(sa + every, len(A)), gt_stride_frames)
    fb = range(sb, min(sb + every, len(B)), gt_stride_frames)
    best = 0.0
    for i in fa:
        for j in fb:
            o1 = frame_overlap(A.depth_small(i, px_stride), A.poses[i], B.depth_small(j, px_stride), B.poses[j], K, px_stride)
            if o1 <= best:
                continue
            o2 = frame_overlap(B.depth_small(j, px_stride), B.poses[j], A.depth_small(i, px_stride), A.poses[i], K, px_stride)
            best = max(best, min(o1, o2))
    return best


# ----------------------------------------------------------------------------- descriptors
class Extractor:
    def __init__(self, model_name, crop, pool, short=224, gem_p=3.0, random_init=False, threads=0):
        import torch
        from transformers import AutoConfig, AutoImageProcessor, AutoModel
        if threads > 0:
            torch.set_num_threads(threads)
        self.torch = torch
        self.crop, self.pool, self.short, self.gem_p = crop, pool, short, gem_p
        if random_init:  # for tests without network access
            cfg = AutoConfig.for_model("dinov2", hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                                       intermediate_size=128, patch_size=14, image_size=224)
            self.model = AutoModel.from_config(cfg)
            self.processor = None
        else:
            self.model = AutoModel.from_pretrained(model_name)
            self.processor = AutoImageProcessor.from_pretrained(model_name) if crop == "center" else None
        self.model.eval()
        self.n_reg = int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.patch = int(self.model.config.patch_size)

    # geometry shared by image and mask so that patches and mask stay aligned
    def _geometry(self, H, W):
        if self.crop == "center":
            s = 256.0 / min(H, W)
            rh, rw = int(round(H * s)), int(round(W * s))
            top, left = (rh - 224) // 2, (rw - 224) // 2
            return rh, rw, (top, left, 224, 224)
        s = self.short / min(H, W)
        rh = max(self.patch, int(round(H * s / self.patch)) * self.patch)
        rw = max(self.patch, int(round(W * s / self.patch)) * self.patch)
        return rh, rw, (0, 0, rh, rw)

    def _prep_image(self, rgb):
        H, W = rgb.shape[:2]
        if self.crop == "center" and self.processor is not None:
            # exactly what MAGiC-SLAM does
            return self.processor(images=Image.fromarray(rgb), return_tensors="pt")["pixel_values"]
        rh, rw, (t, l, ch, cw) = self._geometry(H, W)
        img = Image.fromarray(rgb).resize((rw, rh), Image.BICUBIC)
        x = np.asarray(img, dtype=np.float32)[t:t + ch, l:l + cw] / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return self.torch.from_numpy(x.transpose(2, 0, 1).copy())[None]

    def _prep_mask(self, mask, H, W, gh, gw):
        rh, rw, (t, l, ch, cw) = self._geometry(H, W)
        m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8)).resize((rw, rh), Image.BILINEAR)
        m = np.asarray(m, dtype=np.float32)[t:t + ch, l:l + cw] / 255.0
        m = self.torch.from_numpy(m)[None, None]
        m = self.torch.nn.functional.adaptive_avg_pool2d(m, (gh, gw))  # fraction of kept pixels per patch
        return m.flatten(1)

    def __call__(self, rgb, mask=None):
        torch = self.torch
        x = self._prep_image(rgb)
        with torch.no_grad():
            tok = self.model(pixel_values=x).last_hidden_state[0]  # (1 + reg + N, D)
        gh, gw = x.shape[2] // self.patch, x.shape[3] // self.patch
        patches = tok[1 + self.n_reg:]
        if self.pool == "mean_all":
            f = tok.mean(0)
        elif self.pool == "cls":
            f = tok[0]
        else:
            w = torch.ones(patches.shape[0], 1)
            if mask is not None:
                w = self._prep_mask(mask, rgb.shape[0], rgb.shape[1], gh, gw).reshape(-1, 1)
            if self.pool == "mean_patch":
                f = (w * patches).sum(0) / (w.sum() + 1e-6)
            else:  # GeM over clamped features (standard GeM; DINOv2 features can be negative)
                p = self.gem_p
                f = ((w * patches.clamp(min=1e-6) ** p).sum(0) / (w.sum() + 1e-6)) ** (1.0 / p)
        f = torch.nn.functional.normalize(f, dim=0)
        valid = 1.0 if mask is None else float(np.clip(mask, 0, 1).mean())
        return f.numpy().astype(np.float32), valid


def depth_mask(depth, edge_rel=0.1):
    """Keep valid depth and drop depth discontinuities (relative gradient > edge_rel)."""
    valid = depth > 0.05
    gy, gx = np.gradient(np.where(valid, depth, 0))
    rel = np.sqrt(gx ** 2 + gy ** 2) / np.maximum(depth, 1e-3)
    return (valid & (rel < edge_rel)).astype(np.float32)


# ----------------------------------------------------------------------------- views
def view_frames(start, n, every, views, kf_every):
    end = min(start + every, n)
    return [start] if views == "first" else list(range(start, end, kf_every))


def render_views(render_root, agent_name, k):
    """Rendered views: <root>/<agent>/submap_<k>/view_*.png, optional quality_*.npy in [0,1]."""
    d = Path(render_root) / agent_name / f"submap_{k:04d}"
    out = []
    for img in sorted(d.glob("view_*.png")):
        q = d / img.name.replace("view_", "quality_").replace(".png", ".npy")
        out.append((img, q if q.exists() else None))
    return out


# ----------------------------------------------------------------------------- metrics
def average_precision(scores, labels):
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores)
    l = labels[order]
    tp = np.cumsum(l)
    prec = tp / np.arange(1, len(l) + 1)
    return float((prec * l).sum() / l.sum())


def evaluate(desc, gt, pairs_by_query, thr_cos):
    """desc: {(a,k): (V,D)}; gt: {((a,k),(b,m)): overlap>=thr}; pairs_by_query: {q: [db keys]}."""
    r_at = {1: 0, 5: 0, 10: 0}
    n_q = 0
    all_s, all_l = [], []
    tp = fp = fn = 0
    for q, db in pairs_by_query.items():
        if not db:
            continue
        s = np.array([float((desc[q] @ desc[d].T).max()) for d in db])
        l = np.array([gt[(q, d)] for d in db], dtype=bool)
        all_s.append(s)
        all_l.append(l)
        order = np.argsort(-s)
        if l.any():
            n_q += 1
            for k in r_at:
                r_at[k] += int(l[order[:k]].any())
        # MAGiC rule: take the top-1 and accept it if cosine > threshold
        top = order[0]
        if s[top] > thr_cos:
            tp += int(l[top])
            fp += int(not l[top])
            if not l[top] and l.any():
                fn += 1
        elif l.any():
            fn += 1
    s = np.concatenate(all_s) if all_s else np.zeros(0)
    l = np.concatenate(all_l) if all_l else np.zeros(0, bool)
    return {
        "queries_with_loop": n_q,
        **{f"R@{k}": (r_at[k] / n_q if n_q else float("nan")) for k in r_at},
        "AP_pairs": average_precision(s, l),
        "pairs": int(len(l)), "positive_pairs": int(l.sum()),
        "magic_rule": {"thr_cos": thr_cos, "TP": tp, "FP": fp, "missed": fn,
                       "precision": tp / (tp + fp) if tp + fp else float("nan"),
                       "recall": tp / n_q if n_q else float("nan")},
    }, s, l


def pr_curve(s, l, n=50):
    if len(s) == 0:
        return []
    out = []
    for t in np.linspace(s.min(), s.max(), n):
        sel = s >= t
        p = float(l[sel].mean()) if sel.any() else float("nan")
        r = float(l[sel].sum() / max(l.sum(), 1))
        out.append((float(t), p, r))
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="e.g. ReplicaMultiagent/Apart-0 (folder with one subfolder per agent)")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--preset", default="B0", choices=sorted(PRESETS) + ["custom"])
    ap.add_argument("--crop", choices=["center", "none"])
    ap.add_argument("--pool", choices=["mean_all", "mean_patch", "gem", "cls"])
    ap.add_argument("--views", choices=["first", "kf"])
    ap.add_argument("--mask", choices=["none", "depth", "file"])
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--short", type=int, default=224, help="short side when --crop none")
    ap.add_argument("--submap-every", type=int, default=50, help="MAGiC ReplicaMultiagent: 50")
    ap.add_argument("--kf-every", type=int, default=10, help="frames between views when --views kf")
    ap.add_argument("--render-root", default=None, help="use rendered views instead of captured RGB")
    ap.add_argument("--name", default="", help="result folder prefix in place of the preset name (e.g. R1W)")
    ap.add_argument("--min-valid", type=float, default=0.0, help="drop views whose mask keeps less than this fraction")
    ap.add_argument("--gt-overlap", type=float, default=0.3)
    ap.add_argument("--gt-frame-stride", type=int, default=10)
    ap.add_argument("--gt-pixel-stride", type=int, default=8)
    ap.add_argument("--intra-gap", type=int, default=2, help="skip same-agent submaps closer than this")
    ap.add_argument("--thr-cos", type=float, default=1 - 0.35 / 2, help="MAGiC: L2^2 < 0.35  <=>  cos > 0.825")
    ap.add_argument("--max-frames", type=int, default=-1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--fx", type=float, default=600.0)
    ap.add_argument("--fy", type=float, default=600.0)
    ap.add_argument("--cx", type=float, default=599.5)
    ap.add_argument("--cy", type=float, default=339.5)
    ap.add_argument("--depth-scale", type=float, default=6553.5)
    ap.add_argument("--random-init", action="store_true", help="tiny random DINOv2 (tests only)")
    a = ap.parse_args()

    crop, pool, views, mask = PRESETS.get(a.preset, ("center", "mean_all", "first", "none"))
    crop, pool, views, mask = a.crop or crop, a.pool or pool, a.views or views, a.mask or mask
    if mask != "none" and pool in ("mean_all", "cls"):
        raise SystemExit("A mask only applies to --pool mean_patch or gem")
    tag = f"{a.name or a.preset}_{crop}_{pool}_{views}_{mask}" + ("_render" if a.render_root else "")
    out = Path(a.out) / Path(a.scene).name / tag
    out.mkdir(parents=True, exist_ok=True)
    K = np.array([[a.fx, 0, a.cx], [0, a.fy, a.cy], [0, 0, 1]])

    agents = list_agents(Path(a.scene), a.depth_scale, a.max_frames)
    subs = {(ai, k): s for ai, A in enumerate(agents) for k, s in enumerate(submap_starts(len(A), a.submap_every))}
    print(f"{len(agents)} agents, {len(subs)} submaps, setting {tag}")

    # ground truth (cached per scene and GT settings, shared by all presets)
    gt_file = Path(a.out) / Path(a.scene).name / (
        f"gt_every{a.submap_every}_ov{a.gt_overlap}_fs{a.gt_frame_stride}_ps{a.gt_pixel_stride}"
        f"_n{a.max_frames}.json")
    queries = {}
    for (ai, k) in subs:
        db = [(bj, m) for (bj, m) in subs if bj != ai]                        # inter
        db += [(ai, m) for m in range(0, k - a.intra_gap + 1)]                 # intra: earlier, not adjacent
        queries[(ai, k)] = db
    if gt_file.exists():
        raw = json.loads(gt_file.read_text())
        overlap = {tuple(map(tuple, json.loads(key))): v for key, v in raw.items()}
    else:
        t0 = time.time()
        overlap = {}
        for q, db in queries.items():
            for d in db:
                if (d, q) in overlap:
                    overlap[(q, d)] = overlap[(d, q)]
                    continue
                overlap[(q, d)] = submap_overlap(agents[q[0]], subs[q], agents[d[0]], subs[d], a.submap_every,
                                                 a.gt_frame_stride, K, a.gt_pixel_stride)
        gt_file.write_text(json.dumps({json.dumps([list(k[0]), list(k[1])]): v for k, v in overlap.items()}))
        print(f"ground truth: {len(overlap)} pairs in {time.time() - t0:.1f} s")
    gt = {k: v >= a.gt_overlap for k, v in overlap.items()}

    # descriptors
    ex = Extractor(a.model, crop, pool, a.short, random_init=a.random_init, threads=a.threads)
    desc, times, kept = {}, [], []
    for (ai, k), s in subs.items():
        A = agents[ai]
        if a.render_root:
            items = [(np.array(Image.open(p).convert("RGB")), (np.load(q) if (q is not None and mask == "file") else None))
                     for p, q in render_views(a.render_root, A.name, k)]
        else:
            items = []
            for f in view_frames(s, len(A), a.submap_every, views, a.kf_every):
                m = depth_mask(A.depth_m(f)) if mask == "depth" else None
                items.append((A.rgb(f), m))
        vecs = []
        for rgb, m in items:
            t0 = time.time()
            v, valid = ex(rgb, m)
            times.append(time.time() - t0)
            kept.append(valid)
            if valid >= a.min_valid:
                vecs.append(v)
        if not vecs:  # keep the submap searchable even if every view was dropped
            vecs = [v]
        desc[(ai, k)] = np.stack(vecs)

    res, s, l = evaluate(desc, gt, {q: [d for d in db] for q, db in queries.items()}, a.thr_cos)
    inter = {q: [d for d in db if d[0] != q[0]] for q, db in queries.items()}
    intra = {q: [d for d in db if d[0] == q[0]] for q, db in queries.items()}
    res_inter, _, _ = evaluate(desc, gt, inter, a.thr_cos)
    res_intra, _, _ = evaluate(desc, gt, intra, a.thr_cos)
    report = {
        "setting": {"preset": a.preset, "crop": crop, "pool": pool, "views": views, "mask": mask,
                    "model": a.model, "render_root": a.render_root, "kf_every": a.kf_every},
        "submaps": len(subs), "views_total": len(times),
        "sec_per_view": float(np.mean(times)) if times else float("nan"),
        "mask_kept_mean": float(np.mean(kept)) if kept else float("nan"),
        "all": res, "inter": res_inter, "intra": res_intra,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    with open(out / "pr_curve.csv", "w") as fh:
        fh.write("threshold,precision,recall\n")
        for t, p, r in pr_curve(s, l):
            fh.write(f"{t:.4f},{p:.4f},{r:.4f}\n")
    np.savez(out / "descriptors.npz", **{f"a{ai}_s{k}": v for (ai, k), v in desc.items()})
    print(json.dumps({k: report[k] for k in ("sec_per_view", "mask_kept_mean")}, indent=None))
    for part in ("inter", "intra"):
        r = report[part]
        print(f"{part:5s} queries={r['queries_with_loop']:3d}  R@1={r['R@1']:.3f} R@5={r['R@5']:.3f} "
              f"R@10={r['R@10']:.3f}  AP={r['AP_pairs']:.3f}  MAGiC-rule P={r['magic_rule']['precision']:.3f} "
              f"R={r['magic_rule']['recall']:.3f} FP={r['magic_rule']['FP']}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
