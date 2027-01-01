#!/usr/bin/env python3
"""Kaggle GPU driver: loop detectors inside MAGiC-SLAM with TRACKED poses (mục 6h).

Per scene:
1. runs MAGiC-SLAM as released (tracking + mapping, agents on separate GPUs) and its own loop closure,
   keeps the tracked submaps and renders them at the estimated poses (magic_tracked.py)
2. bench.py: AP / R@1 / MAGiC-rule on captured frames (B0, B123) and on the tracked renders (R1, R123, R1WQ)
3. loop_pgo.py: each detector x {magic rule, seq + mutual} through MAGiC's ICP, fitness filter and PGO;
   ATE before / after PGO and the number of wrong loops that reach the graph
4. fp_filters.py on the same descriptors; zips results after every scene

  python gpu/kaggle_tracked.py --scenes replica:Apart-0,aria:room0 [--frame-limit 200]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import kaggle_gs  # noqa: E402  (install, download, DS)

CONFIG = {"Apart-0": "configs/ReplicaMultiagent/apart_0.yaml", "Apart-1": "configs/ReplicaMultiagent/apart_1.yaml",
          "Apart-2": "configs/ReplicaMultiagent/apart_2.yaml", "Office-0": "configs/ReplicaMultiagent/office_0.yaml",
          "room0": "configs/AriaMultiagent/room0.yaml", "room1": "configs/AriaMultiagent/room1.yaml"}
RUNS = [("B0", [], None), ("B123", [], None),
        ("R1", ["--preset", "B1"], "first"),
        ("R123", ["--preset", "B123"], "kf"),
        ("R1WQ", ["--preset", "custom", "--crop", "none", "--pool", "gem", "--mask", "file"], "wide")]


def run(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), **kw)


def run_scene(a, dataset, scene, magic, work, frames=0):
    ds = kaggle_gs.DS[dataset]
    t0 = time.time()
    sdir, agents = kaggle_gs.download(ds, scene, a.data)
    print(f"download {scene}: {time.time() - t0:.0f} s", flush=True)
    clean = Path("/tmp/scenes") / scene           # only the agent folders, in MAGiC's sorted order
    shutil.rmtree(clean, ignore_errors=True)
    clean.mkdir(parents=True)
    for ag in agents:
        (clean / ag.name).symlink_to(ag)
    tout = Path("/tmp/tracked") / scene
    shutil.rmtree(tout, ignore_errors=True)
    cmd = [sys.executable, "-u", HERE / "magic_tracked.py", "--config", CONFIG[scene], "--input", clean,
           "--out", tout]
    frames = frames or a.frame_limit
    if frames:
        cmd += ["--frame-limit", frames]
    t0 = time.time()
    try:   # a hung run must not eat the GPU quota
        r = run(cmd, env=dict(os.environ, MAGIC_DIR=str(magic)), timeout=a.timeout_h * 3600)
    except subprocess.TimeoutExpired:
        print(f"MAGiC tracked {scene}: TIMEOUT after {a.timeout_h} h", flush=True)
        return False
    print(f"MAGiC tracked {scene}: {time.time() - t0:.0f} s, exit {r.returncode}", flush=True)
    res = work / "results" / sdir.name
    res.mkdir(parents=True, exist_ok=True)
    for f in ("magic_pgo.json", "time.json"):
        if (tout / f).exists():
            shutil.copy(tout / f, res / f)
    if r.returncode:
        return False

    mx = frames or ds["max"]
    bench = ["--fx", ds["cam"]["fx"], "--fy", ds["cam"]["fy"], "--cx", ds["cam"]["cx"], "--cy", ds["cam"]["cy"],
             "--submap-every", ds["every"], "--kf-every", ds["kf"], "--max-frames", mx, "--threads", os.cpu_count()]
    if dataset == "aria":
        bench += ["--gt-frame-stride", 5]
    for name, extra, rset in RUNS:
        cmd = [sys.executable, "-I", "bench.py", "--scene", sdir, "--out", "results"] + bench
        cmd += (["--preset", name] if not extra else extra)
        if rset:
            cmd += ["--render-root", tout / "renders" / rset, "--name", name]
        t1 = time.time()
        r = run(cmd, cwd=work, capture_output=True, text=True)
        print(r.stdout[-600:], r.stderr[-1500:], f"--- {scene} {name}: {time.time() - t1:.0f} s", flush=True)
    presets = ",".join(n for n, _, _ in RUNS)
    r = run([sys.executable, "-u", HERE / "loop_pgo.py", "--submaps", tout / "submaps.pt", "--scene-dir", res,
             "--presets", presets, "--out", res / "loop_pgo.json", "--threads", os.cpu_count()],
            env=dict(os.environ, MAGIC_DIR=str(magic)), capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:], flush=True)
    r = run([sys.executable, "-I", "summarize.py", f"results/{sdir.name}"], cwd=work, capture_output=True, text=True)
    (res / "summary.txt").write_text(r.stdout)
    print(r.stdout, flush=True)
    r = run([sys.executable, "-I", "fp_filters.py", f"results/{sdir.name}", "--presets", presets], cwd=work,
            capture_output=True, text=True)
    print(r.stdout[-20000:], r.stderr[-1500:], flush=True)
    sample = work / "render_sample" / sdir.name
    for rset in ("first", "wide", "kf"):
        for ag in agents:
            for d in sorted((tout / "renders" / rset / ag.name).glob("submap_*"))[:4]:
                shutil.copytree(d, sample / rset / ag.name / d.name, dirs_exist_ok=True)
    shutil.rmtree(tout, ignore_errors=True)       # submaps.pt and agent checkpoints are several GB
    shutil.rmtree(sdir, ignore_errors=True)
    return (res / "loop_pgo.json").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default="replica:Apart-0",
                    help="comma list of dataset:scene[:frames], run in order (frames: per-agent frame limit)")
    ap.add_argument("--timeout-h", type=float, default=9.0, help="kill one scene's SLAM run after this many hours")
    ap.add_argument("--frame-limit", type=int, default=0, help="frames per agent (timing runs)")
    ap.add_argument("--magic", default="/tmp/magic")
    ap.add_argument("--data", default="/tmp/data")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--skip-install", action="store_true")
    a = ap.parse_args()
    magic, out = Path(a.magic), Path(a.out)
    work = out / "tracked"
    work.mkdir(parents=True, exist_ok=True)
    for f in ("bench.py", "summarize.py", "fp_filters.py"):
        shutil.copy(ROOT / f, work / f)
    if not a.skip_install:
        kaggle_gs.install(magic)
        # MAGiC's own requirements.txt entries that the render-only runs did not need
        run([sys.executable, "-m", "pip", "install", "-q", "graphslam", "roma", "wandb", "trimesh", "imageio"],
            check=True)
    for item in a.scenes.split(","):
        dataset, scene, *fr = item.split(":")
        t0 = time.time()
        ok = run_scene(a, dataset, scene, magic, work, int(fr[0]) if fr else 0)
        shutil.make_archive(str(out / "results_tracked"), "zip", work, "results")
        if (work / "render_sample").exists():
            shutil.make_archive(str(out / "render_sample_tracked"), "zip", work / "render_sample")
        print(f"===== scene {scene} {'done' if ok else 'FAILED'} in {time.time() - t0:.0f} s", flush=True)
        if not ok:   # do not spend GPU hours on the next scenes with a broken pipeline
            print("stopping: fix the failure above first", flush=True)
            break


if __name__ == "__main__":
    main()
