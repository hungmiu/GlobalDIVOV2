#!/usr/bin/env python3
"""Build MAGiC-SLAM Gaussian submaps for one agent with GT poses, then render per-submap views (GPU).

This isolates loop detection from tracking: the mapper, its schedule and its losses are MAGiC-SLAM's own
(src/entities/mapper.py), but the camera poses are the dataset's GT poses, so every submap is the map
MAGiC would build if tracking were perfect. For each finished submap we save, in bench.py's render layout:

  <out>/first/<agent>/submap_XXXX/view_000.png  quality_000.npy   render at the submap's first pose (W x H)
  <out>/wide/<agent>/submap_XXXX/view_000.png   quality_000.npy   same pose, canvas 2W x 2H, same focal
                                                                    (4 x the area), stored at W x H
  <out>/kf/<agent>/submap_XXXX/view_###.png     quality_###.npy   renders at every --kf-every-th frame
  <out>/kfwide/<agent>/submap_XXXX/...                              (--wide-kf) wide renders at those frames

quality = rendered alpha (accumulated opacity) in [0, 1]: it is ~1 where the submap has Gaussians and
falls to 0 where nothing was mapped (outside the observed frustums, holes, far background). It needs no
ground truth, so it is available at query time. stats.json keeps size, time and PSNR per submap.

  python gs_submaps.py --magic /tmp/magic --agent-dir /tmp/data/Apart-0/apart_0_part1 --out renders \
      --submap-every 50 --fx 600 --fy 600 --cx 599.5 --cy 339.5 --H 680 --W 1200
"""
import argparse
import builtins
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--magic", required=True, help="MAGiC-SLAM checkout")
    ap.add_argument("--agent-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--submap-every", type=int, default=50)
    ap.add_argument("--map-every", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--new-submap-iterations", type=int, default=1000)
    ap.add_argument("--iter-scale", type=float, default=1.0, help="scale both iteration counts (speed)")
    ap.add_argument("--new-submap-points-num", type=int, default=60000)
    ap.add_argument("--kf-every", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=-1)
    ap.add_argument("--H", type=int, default=680)
    ap.add_argument("--W", type=int, default=1200)
    ap.add_argument("--fx", type=float, default=600.0)
    ap.add_argument("--fy", type=float, default=600.0)
    ap.add_argument("--cx", type=float, default=599.5)
    ap.add_argument("--cy", type=float, default=339.5)
    ap.add_argument("--depth-scale", type=float, default=6553.5)
    ap.add_argument("--wide-kf", action="store_true", help="also save wide renders at keyframe poses (kfwide/)")
    ap.add_argument("--quality-stride", type=int, default=4, help="store quality maps at 1/stride")
    a = ap.parse_args()

    sys.path.insert(0, a.magic)
    import torch
    import torchvision
    from PIL import Image
    import src.entities.mapper as mapper_mod
    from src.entities.arguments import OptimizationParams
    from src.entities.datasets import get_dataset
    from src.entities.gaussian_model import GaussianModel
    from src.utils.utils import get_render_settings, render_gaussian_model, setup_seed

    mapper_mod.print = lambda *x, **k: None  # the mapper prints three lines per keyframe

    class QuietLogger:
        def log_mapping_iteration(self, **kw):
            pass

        def vis_mapping_iteration(self, *x, **kw):
            pass

    setup_seed(0)
    agent_dir = Path(a.agent_dir)
    cfg = {"input_path": str(agent_dir), "frame_limit": a.max_frames, "H": a.H, "W": a.W,
           "fx": a.fx, "fy": a.fy, "cx": a.cx, "cy": a.cy, "depth_scale": a.depth_scale}
    _print = builtins.print
    builtins.print = lambda *x, **k: None
    dataset = get_dataset("replica")(cfg)
    builtins.print = _print
    mcfg = {"iterations": max(1, round(a.iterations * a.iter_scale)),
            "new_submap_iterations": max(1, round(a.new_submap_iterations * a.iter_scale)),
            "new_submap_points_num": a.new_submap_points_num, "new_submap_gradient_points_num": 5000,
            "alpha_thre": 0.6, "pruning_thre": 0.1, "visualize": False}
    mapper = mapper_mod.Mapper(mcfg, dataset, QuietLogger())
    opt = OptimizationParams(argparse.ArgumentParser())
    n = len(dataset)
    out = Path(a.out)
    name = agent_dir.name
    K = dataset.intrinsics.copy()
    Kw = K.copy()
    Kw[0, 2] += a.W / 2
    Kw[1, 2] += a.H / 2
    to_tensor = torchvision.transforms.ToTensor()

    def save_view(root, k, idx, render, rgb_gt=None):
        d = out / root / name / f"submap_{k:04d}"
        d.mkdir(parents=True, exist_ok=True)
        img = (render["color"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        alpha = render["alpha"][0].clamp(0, 1).cpu().numpy()
        im = Image.fromarray(img)
        if im.size != (a.W, a.H):
            im = im.resize((a.W, a.H), Image.LANCZOS)
        im.save(d / f"view_{idx:03d}.png")
        qa = Image.fromarray((alpha * 255).astype(np.uint8)).resize(
            (a.W // a.quality_stride, a.H // a.quality_stride), Image.BILINEAR)
        np.save(d / f"quality_{idx:03d}.npy", (np.asarray(qa, dtype=np.float32) / 255).astype(np.float16))
        if rgb_gt is None:
            return None, float(alpha.mean())
        mse = float(((img.astype(np.float32) - rgb_gt.astype(np.float32)) ** 2).mean())
        return 10 * np.log10(255.0 ** 2 / max(mse, 1e-6)), float(alpha.mean())

    @torch.no_grad()
    def render_submap(k, start, end, gm):
        st = {"submap": k, "start": start, "end": end - 1, "gaussians": int(gm.get_size())}
        c2w = dataset.poses[start]
        w2c = np.linalg.inv(c2w)
        r = render_gaussian_model(gm, get_render_settings(a.W, a.H, K, w2c))
        st["psnr_first"], st["alpha_first"] = save_view("first", k, 0, r, dataset[start][1])
        r = render_gaussian_model(gm, get_render_settings(2 * a.W, 2 * a.H, Kw, w2c))
        _, st["alpha_wide"] = save_view("wide", k, 0, r)
        ps, aw = [], []
        for i, f in enumerate(range(start, end, a.kf_every)):
            w2c_f = np.linalg.inv(dataset.poses[f])
            r = render_gaussian_model(gm, get_render_settings(a.W, a.H, K, w2c_f))
            p, _ = save_view("kf", k, i, r, dataset[f][1])
            ps.append(p)
            if a.wide_kf:   # wide (2W x 2H, same focal) render at every keyframe pose
                r = render_gaussian_model(gm, get_render_settings(2 * a.W, 2 * a.H, Kw, w2c_f))
                _, al = save_view("kfwide", k, i, r)
                aw.append(al)
        if aw:
            st["alpha_kfwide_mean"] = float(np.mean(aw))
        st["psnr_kf_mean"] = float(np.mean(ps))
        return st

    stats, t_start = [], time.time()
    starts = list(range(0, n, a.submap_every))
    for k, start in enumerate(starts):
        end = min(start + a.submap_every, n)
        t0 = time.time()
        gm = GaussianModel(0)
        gm.training_setup(opt)
        mapper.keyframes = []
        for f in range(start, end):
            if f == start:
                mapper.map(f, dataset.poses[f], gm, True, mapper.new_submap_iterations)
            elif f % a.map_every == 0:
                gm.training_setup(opt)
                mapper.map(f, dataset.poses[f], gm, False, mapper.iterations)
        st = render_submap(k, start, end, gm)
        st["sec"] = time.time() - t0
        stats.append(st)
        print(f"[{name}] submap {k + 1}/{len(starts)} frames {start}-{end - 1}: {st['gaussians']} gaussians, "
              f"PSNR first {st['psnr_first']:.1f} dB, kf {st['psnr_kf_mean']:.1f} dB, alpha wide "
              f"{st['alpha_wide']:.2f}, {st['sec']:.0f} s (total {time.time() - t_start:.0f} s)", flush=True)
        del gm
        mapper.keyframes = []
        torch.cuda.empty_cache()
        (out / f"stats_{name}.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
