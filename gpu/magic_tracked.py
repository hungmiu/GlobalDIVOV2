#!/usr/bin/env python3
"""Run MAGiC-SLAM as released (tracking + mapping) on one scene and stop right after its loop closure.

Unlike gs_submaps.py (GT poses), every pose here comes from MAGiC's own tracker, so this is the setting a
real multi-agent system runs in. The run skips only the map merge and the 3000-step refinement, which do
not change the poses. It writes, under --out:

  submaps.pt        every agent's submaps as MAGiC sends them to the server: Gaussians, estimated and GT
                    poses of all frames, keyframe ids, first-frame point cloud, MAGiC's DINOv2 feature
  magic_pgo.json    MAGiC's own loops (as released) and ATE of the keyframes before and after its PGO
  renders/{first,wide,kf}/<agent folder>/submap_XXXX/view_###.png + quality_###.npy
                    renders of each submap's Gaussians at the ESTIMATED poses, in bench.py's layout
                    (first pose; same pose on a 2W x 2H canvas; every --kf-every-th frame)
  time.json         wall time of tracking + mapping, of MAGiC's loop closure and of the renders

  MAGIC_DIR=/tmp/magic python magic_tracked.py --config configs/ReplicaMultiagent/apart_0.yaml \
      --input /tmp/data/Apart-0 --out /kaggle/working/tracked/Apart-0 [--frame-limit 200]

Agents run in separate processes, as in MAGiC; agent i uses GPU i % (number of GPUs).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = os.environ.get("MAGIC_DIR", "/tmp/magic")
sys.path.insert(0, MAGIC)
os.chdir(MAGIC)

import open3d as o3d  # noqa: E402
if not hasattr(o3d, "open3d"):   # MAGiC calls o3d.open3d.camera..., an alias newer open3d (>0.18) dropped
    o3d.open3d = o3d
import torch  # noqa: E402
from src.entities.magic_slam import MAGiCSLAM  # noqa: E402


def kf_poses(agent_submaps, key):
    out = []
    for sub in agent_submaps:
        ids = np.asarray(sub["keyframe_ids"]) - sub["submap_start_frame_id"]
        out.append(np.asarray(sub[key])[ids])
    return np.concatenate(out)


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

def ate_cm(est, gt):
    """ATE RMSE (cm) of keyframe positions: in the common frame (first pose is GT) and after Horn alignment."""
    e, g = np.asarray(est)[:, :3, 3], np.asarray(gt)[:, :3, 3]
    return {"rmse_cm": 100 * _rmse(e, g), "rmse_aligned_cm": 100 * _rmse(_align(e, g), g), "n": int(len(e))}


class TrackedSLAM(MAGiCSLAM):
    def start_agent(self, agent_id, pipe):
        n = max(1, torch.cuda.device_count())
        torch.cuda.set_device(int(agent_id) % n)
        self.agents[agent_id].set_pipe(pipe)
        self.agents[agent_id].run()

    def run(self):
        import torch.multiprocessing as mp
        t0 = time.time()
        pipes = {a: mp.Pipe() for a in self.agent_ids}
        self.pipes = {a: p[0] for a, p in pipes.items()}
        procs = [mp.Process(target=self.start_agent, args=(a, pipes[a][1])) for a in self.agent_ids]
        for p in procs:
            p.start()
        for a, p in zip(self.agent_ids, procs):
            while not self.pipes[a].poll(30):      # an agent that crashed never sends: do not wait forever
                if not p.is_alive():
                    for q in procs:
                        q.kill()
                    raise SystemExit(f"agent {a} exited with code {p.exitcode} before sending its submaps")
            msg, subs = self.pipes[a].recv()
            self.agents_submaps[a] = subs
        t_slam = time.time() - t0
        torch.save({int(a): s for a, s in self.agents_submaps.items()}, self.output_path / "submaps.pt")

        t1 = time.time()
        opt = self.optimize_poses(self.agents_submaps)
        t_loop = time.time() - t1
        for a in self.agent_ids:
            self.pipes[a].send(opt[a])
        for p in procs:
            p.join()

        import pickle
        loops = pickle.load(open(self.output_path / "filtered_loops.pkl", "rb")) \
            if (self.output_path / "filtered_loops.pkl").exists() else []
        cand = pickle.load(open(self.output_path / "loops.pkl", "rb")) \
            if (self.output_path / "loops.pkl").exists() else []
        res = {"candidates": len(cand), "accepted_after_icp": len(loops), "agents": {}}
        for a in self.agent_ids:
            gt = kf_poses(self.agents_submaps[a], "submap_gt_c2ws")
            res["agents"][int(a)] = {"before_pgo": ate_cm(kf_poses(self.agents_submaps[a], "submap_c2ws"), gt),
                                     "after_pgo": ate_cm(np.asarray(opt[a]), gt)}
        for k in ("before_pgo", "after_pgo"):
            res[f"mean_{k}_cm"] = float(np.mean([v[k]["rmse_cm"] for v in res["agents"].values()]))
        (self.output_path / "magic_pgo.json").write_text(json.dumps(res, indent=1))
        self.times = {"slam_sec": t_slam, "magic_loop_closure_sec": t_loop}
        print(f"tracking+mapping {t_slam:.0f} s, MAGiC loop closure {t_loop:.0f} s: "
              f"{res['candidates']} candidates, {res['accepted_after_icp']} after ICP, ATE "
              f"{res['mean_before_pgo_cm']:.2f} -> {res['mean_after_pgo_cm']:.2f} cm", flush=True)


@torch.no_grad()
def render_all(slam, out, kf_every, quality_stride=4):
    from PIL import Image
    from src.entities.arguments import OptimizationParams
    from src.entities.gaussian_model import GaussianModel
    from src.utils.utils import get_render_settings, render_gaussian_model
    torch.cuda.set_device(0)
    opt = OptimizationParams(argparse.ArgumentParser())
    for a, subs in slam.agents_submaps.items():
        ds = slam.agents[a].dataset
        W, H, K = ds.width, ds.height, ds.intrinsics.copy()
        Kw = K.copy()
        Kw[0, 2] += W / 2
        Kw[1, 2] += H / 2
        name = Path(ds.dataset_path if hasattr(ds, "dataset_path") else slam.agents[a].config["data"]["input_path"]).name

        def save(root, k, idx, r):
            d = out / root / name / f"submap_{k:04d}"
            d.mkdir(parents=True, exist_ok=True)
            img = (r["color"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            im = Image.fromarray(img)
            if im.size != (W, H):
                im = im.resize((W, H), Image.LANCZOS)
            im.save(d / f"view_{idx:03d}.png")
            al = r["alpha"][0].clamp(0, 1).cpu().numpy()
            q = Image.fromarray((al * 255).astype(np.uint8)).resize((W // quality_stride, H // quality_stride),
                                                                    Image.BILINEAR)
            np.save(d / f"quality_{idx:03d}.npy", (np.asarray(q, dtype=np.float32) / 255).astype(np.float16))

        for k, sub in enumerate(subs):
            gm = GaussianModel(0)
            gm.restore_from_params({kk: (v.cuda() if torch.is_tensor(v) else v)
                                    for kk, v in sub["gaussian_model_params"].items()}, opt)
            c2ws = np.asarray(sub["submap_c2ws"])
            w2c = np.linalg.inv(c2ws[0])
            save("first", k, 0, render_gaussian_model(gm, get_render_settings(W, H, K, w2c)))
            save("wide", k, 0, render_gaussian_model(gm, get_render_settings(2 * W, 2 * H, Kw, w2c)))
            for i, f in enumerate(range(0, len(c2ws), kf_every)):
                save("kf", k, i, render_gaussian_model(gm, get_render_settings(W, H, K, np.linalg.inv(c2ws[f]))))
            del gm
        torch.cuda.empty_cache()
        print(f"rendered {len(subs)} submaps of {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="MAGiC config, relative to the MAGiC checkout")
    ap.add_argument("--input", required=True, help="scene folder with one sub-folder per agent")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame-limit", type=int, default=0, help="override data.frame_limit (timing runs)")
    ap.add_argument("--kf-every", type=int, default=0, help="frames between kf renders (default submap/5)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from src.utils.io_utils import load_config
    from src.utils.utils import setup_seed
    cfg = load_config(a.config)
    cfg["data"]["input_path"] = a.input
    cfg["data"]["output_path"] = a.out
    cfg["multi_gpu"] = False      # GPU placement is done in TrackedSLAM.start_agent
    cfg["use_wandb"] = False
    cfg["seed"] = a.seed
    if a.frame_limit > 0:
        cfg["data"]["frame_limit"] = a.frame_limit
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_seed(cfg["seed"])
    slam = TrackedSLAM(cfg)
    slam.run()
    t = time.time()
    kf_every = a.kf_every or max(1, cfg["mapping"]["new_submap_every"] // 5)
    render_all(slam, out / "renders", kf_every)
    slam.times["render_sec"] = time.time() - t
    (out / "time.json").write_text(json.dumps(slam.times, indent=1))


if __name__ == "__main__":
    main()
