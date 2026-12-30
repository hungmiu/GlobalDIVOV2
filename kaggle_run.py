#!/usr/bin/env python3
"""One-call driver for Kaggle: download one scene from Hugging Face, run the presets,
the comparison table and fp_filters, and zip the results (without descriptors).

  python kaggle_run.py --dataset aria --scenes room0,room1 --out /kaggle/working
  python kaggle_run.py --dataset replica --scenes Apart-0 --out /kaggle/working
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = {
    # MAGiC-SLAM configs: configs/ReplicaMultiagent/replica_multiagent.yaml, configs/AriaMultiagent/aria_multiagent.yaml
    "replica": {"repo": "voviktyl/ReplicaMultiagent", "args": []},
    "aria": {"repo": "voviktyl/AriaMultiagent",
             "args": ["--submap-every", "20", "--kf-every", "4", "--max-frames", "500",
                      "--fx", "280", "--fy", "280", "--cx", "255.5", "--cy", "255.5", "--gt-frame-stride", "5"]},
}


def sh(cmd, cwd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    print(r.stdout[-15000:], r.stderr[-1500:], flush=True)
    return r


def find_scene(root, scene):
    trajs = sorted(t for t in glob.glob(f"{root}/**/traj.txt", recursive=True)
                   if f"/{scene}/" in t and "/test/" not in t)
    assert trajs, f"no traj.txt for {scene} under {root}"
    d = Path(trajs[0]).parent.parent
    print("scene dir:", d, sorted(p.name for p in d.iterdir()), flush=True)
    for t in trajs:
        n = len(glob.glob(str(Path(t).parent / "results" / "frame*.jpg")))
        print(" ", Path(t).parent.name, "frames:", n, flush=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--presets", default="B0,B1,B2,B3,B123,M4")
    ap.add_argument("--filters-presets", default="B0,B1,B3,B123")
    ap.add_argument("--data", default="/tmp/data")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ds = DATASETS[a.dataset]
    work = Path(a.out) / f"bench_{a.dataset}"
    work.mkdir(parents=True, exist_ok=True)
    for f in ("bench.py", "summarize.py", "fp_filters.py"):
        shutil.copy(HERE / f, work / f)
    for scene in a.scenes.split(","):
        t0 = time.time()
        if not a.dry_run:
            from huggingface_hub import HfApi, snapshot_download
            files = HfApi().list_repo_files(ds["repo"], repo_type="dataset")
            mine = [f for f in files if f"/{scene}/" in "/" + f and "/test/" not in "/" + f]
            print(f"{len(files)} files in {ds['repo']}; {len(mine)} under {scene}/; e.g. {mine[:3]}", flush=True)
            assert mine, f"{scene} not found; top folders: {sorted({f.split('/')[0] for f in files})}"
            prefixes = sorted({("/" + f).split(f"/{scene}/")[0].lstrip("/") for f in mine})
            patterns = [(p + "/" if p else "") + f"{scene}/**" for p in prefixes]
            print("download patterns:", patterns, flush=True)
            snapshot_download(ds["repo"], repo_type="dataset", allow_patterns=patterns, local_dir=a.data)
            print(f"download {scene}: {time.time()-t0:.0f} s", flush=True)
            sdir = find_scene(a.data, scene)
        else:
            sdir = Path(a.data) / scene
        for p in a.presets.split(","):
            cmd = [sys.executable, "-I", "bench.py", "--scene", str(sdir), "--out", "results", "--preset", p,
                   "--threads", str(os.cpu_count())] + ds["args"]
            if a.dry_run:
                print("$", " ".join(cmd)); continue
            t1 = time.time()
            sh(cmd, work)
            print(f"--- {scene} {p}: {time.time()-t1:.0f} s", flush=True)
        if a.dry_run:
            continue
        r = sh([sys.executable, "-I", "summarize.py", f"results/{sdir.name}"], work)
        (work / "results" / sdir.name / "summary.txt").write_text(r.stdout)
        sh([sys.executable, "-I", "fp_filters.py", f"results/{sdir.name}", "--presets", a.filters_presets], work)
        shutil.rmtree(sdir, ignore_errors=True)        # free disk before the next scene
    if not a.dry_run:
        for f in glob.glob(str(work / "results" / "**" / "descriptors.npz"), recursive=True):
            os.remove(f)
        shutil.make_archive(str(Path(a.out) / f"results_{a.dataset}"), "zip", work, "results")
        print("saved", Path(a.out) / f"results_{a.dataset}.zip", flush=True)


if __name__ == "__main__":
    main()
