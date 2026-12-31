#!/usr/bin/env python3
"""Kaggle GPU driver: rendered-submap loop detection vs captured frames.

1. installs MAGiC-SLAM's CUDA extensions (simple-knn, gaussian_rasterizer) and Python deps
2. downloads one scene of ReplicaMultiagent or AriaMultiagent from Hugging Face
3. builds every agent's submaps with GT poses on its own GPU (gs_submaps.py, agents in parallel)
4. runs bench.py on captured frames (B0, B1, B123) and on the renders (R*), then fp_filters.py
5. zips results (renders included at reduced size) to /kaggle/working

  python gpu/kaggle_gs.py --dataset replica --scene Apart-0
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
ROOT = HERE.parent
DS = {
    "replica": {"repo": "voviktyl/ReplicaMultiagent", "every": 50, "kf": 10, "max": -1,
                "cam": dict(H=680, W=1200, fx=600.0, fy=600.0, cx=599.5, cy=339.5)},
    "aria": {"repo": "voviktyl/AriaMultiagent", "every": 20, "kf": 4, "max": 500,
             "cam": dict(H=512, W=512, fx=280.0, fy=280.0, cx=255.5, cy=255.5)},
}
# name: (bench preset, extra args, render set or None)
RUNS = [
    ("B0", [], None), ("B1", [], None), ("B123", [], None),
    ("R1", ["--preset", "B1"], "first"),                                                 # render, first pose
    ("R1W", ["--preset", "B1"], "wide"),                                                 # render, 4x area
    ("R1WG", ["--preset", "custom", "--crop", "none", "--pool", "gem", "--mask", "none"], "wide"),    # GeM, no mask
    ("R1WQ", ["--preset", "custom", "--crop", "none", "--pool", "gem", "--mask", "file"], "wide"),
    ("R123", ["--preset", "B123"], "kf"),                                                # render, keyframes
    ("R123Q", ["--preset", "custom", "--crop", "none", "--pool", "gem", "--mask", "file"], "kf"),
    ("R123W", ["--preset", "B123"], "kfwide"),                                           # wide at 5 kf, no mask
    ("R123WQ", ["--preset", "custom", "--crop", "none", "--pool", "gem", "--mask", "file"], "kfwide"),
]


def run(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), **kw)


def install(magic):
    t0 = time.time()
    if not (magic / "src").exists():
        run(["git", "clone", "-q", "https://github.com/VladimirYugay/MAGiC-SLAM", magic], check=True)
    env = dict(os.environ)
    try:
        import torch
        cap = torch.cuda.get_device_capability(0)
        env["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
        print("torch", torch.__version__, "cuda", torch.version.cuda, "GPUs", torch.cuda.device_count(),
              torch.cuda.get_device_name(0), flush=True)
    except Exception as e:
        print("torch check failed:", e, flush=True)
    run(["nvcc", "--version"])
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    run(pip + ["open3d", "plyfile", "pytorch_msssim", "torchmetrics", "faiss-cpu"], check=True)
    env.setdefault("MAX_JOBS", str(os.cpu_count() or 2))
    srcs = [("simple-knn", "https://github.com/VladimirYugay/simple-knn.git", "c7e51a06a4cd84c25e769fee29ab391fe5d5ff8d"),
            ("gaussian_rasterizer", "https://github.com/VladimirYugay/gaussian_rasterizer.git",
             "9c40173fcc8d9b16778a1a8040295bc2f9ebf129")]
    for name, url, rev in srcs:
        d = Path("/tmp/ext") / name
        if not d.exists():
            run(["git", "clone", "-q", "--recursive", url, d], check=True)
            run(["git", "-C", d, "checkout", "-q", rev], check=True)
            run(["git", "-C", d, "submodule", "update", "--init", "--recursive", "-q"])
        shutil.rmtree(d / "build", ignore_errors=True)       # the rasterizer repo ships a stale build/ folder
        # newer GCC no longer pulls <cstdint> in transitively: uint32_t etc. are then undefined
        for h in list(d.rglob("*.h")) + list(d.rglob("*.cu")) + list(d.rglob("*.cuh")):
            if "third_party" in h.parts:
                continue
            s = h.read_text(errors="ignore")
            if ("uint32_t" in s or "uint64_t" in s) and "<cstdint>" not in s:
                h.write_text("#include <cstdint>\n" + s)
        r = run([sys.executable, "-m", "pip", "install", "-v", "--no-build-isolation", d], env=env,
                capture_output=True, text=True)
        log = (r.stdout + r.stderr).splitlines()
        errs = [l for l in log if "error" in l.lower() and "-Werror" not in l][:40]
        print(f"--- build {name}: exit {r.returncode}", *errs, *log[-40:], sep="\n", flush=True)
        r.check_returncode()
    print(f"install: {time.time() - t0:.0f} s", flush=True)


def download(ds, scene, data):
    from huggingface_hub import HfApi, snapshot_download
    files = HfApi().list_repo_files(ds["repo"], repo_type="dataset")
    mine = [f for f in files if f"/{scene}/" in "/" + f and "/test/" not in "/" + f]
    assert mine, f"{scene} not in {ds['repo']}: {sorted({f.split('/')[0] for f in files})}"
    prefixes = sorted({("/" + f).split(f"/{scene}/")[0].lstrip("/") for f in mine})
    snapshot_download(ds["repo"], repo_type="dataset", local_dir=data,
                      allow_patterns=[(p + "/" if p else "") + f"{scene}/**" for p in prefixes])
    trajs = sorted(t for t in glob.glob(f"{data}/**/{scene}/**/traj.txt", recursive=True) if "/test/" not in t)
    sdir = Path(trajs[0]).parent.parent
    agents = sorted(p for p in sdir.iterdir() if (p / "traj.txt").exists())
    print("scene", sdir, [p.name for p in agents], flush=True)
    return sdir, agents


def run_scene(a, ds, mx, magic, out, work, scene):
    t0 = time.time()
    sdir, agents = download(ds, scene, a.data)
    print(f"download {scene}: {time.time() - t0:.0f} s", flush=True)

    import torch
    ngpu = max(1, torch.cuda.device_count())
    renders = work / "renders" / sdir.name
    cam = [x for k, v in ds["cam"].items() for x in (f"--{k}", v)]
    procs, logs = [], []
    t0 = time.time()
    for i, ag in enumerate(agents):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % ngpu))
        log = open(work / f"gs_{ag.name}.log", "w")
        cmd = [sys.executable, "-u", HERE / "gs_submaps.py", "--magic", magic, "--agent-dir", ag, "--out", renders,
               "--submap-every", ds["every"], "--kf-every", ds["kf"], "--max-frames", mx,
               "--iter-scale", a.iter_scale, "--wide-kf"] + cam
        print("$", " ".join(map(str, cmd)), f"(GPU {i % ngpu})", flush=True)
        procs.append(subprocess.Popen(list(map(str, cmd)), env=env, stdout=log, stderr=subprocess.STDOUT))
        logs.append(work / f"gs_{ag.name}.log")
        if i % ngpu == ngpu - 1:   # one agent per GPU at a time
            for p in procs[-ngpu:]:
                p.wait()
    for p in procs:
        p.wait()
    for lg in logs:
        print(f"===== {lg.name}\n" + "".join(open(lg).readlines()[-6:]), flush=True)
    bad = [p.returncode for p in procs if p.returncode]
    print(f"submaps + renders {scene}: {time.time() - t0:.0f} s, failed: {bad}", flush=True)
    if bad:
        print("".join(open(logs[0]).readlines()[-60:]), flush=True)
        return False

    bench_cam = ["--fx", ds["cam"]["fx"], "--fy", ds["cam"]["fy"], "--cx", ds["cam"]["cx"], "--cy", ds["cam"]["cy"],
                 "--submap-every", ds["every"], "--kf-every", ds["kf"], "--max-frames", mx, "--threads", os.cpu_count()]
    if a.dataset == "aria":
        bench_cam += ["--gt-frame-stride", 5]
    runs = [r for r in RUNS if not a.runs or r[0] in a.runs.split(",")]
    for name, extra, rset in runs:
        cmd = [sys.executable, "-I", "bench.py", "--scene", sdir, "--out", "results"] + bench_cam
        cmd += (["--preset", name] if not extra else extra)
        if rset:
            cmd += ["--render-root", renders / rset, "--name", name]
        t1 = time.time()
        r = run(cmd, cwd=work, capture_output=True, text=True)
        print(r.stdout[-1200:], r.stderr[-1500:], f"--- {scene} {name}: {time.time() - t1:.0f} s", flush=True)
    r = run([sys.executable, "-I", "summarize.py", f"results/{sdir.name}"], cwd=work, capture_output=True, text=True)
    print(r.stdout, r.stderr[-1500:], flush=True)
    (work / "results" / sdir.name / "summary.txt").write_text(r.stdout)
    presets = ",".join(name for name, _, _ in runs)
    r = run([sys.executable, "-I", "fp_filters.py", f"results/{sdir.name}", "--presets", presets], cwd=work,
            capture_output=True, text=True)
    print(r.stdout[-40000:], r.stderr[-1500:], flush=True)
    for f in glob.glob(str(work / "results" / "**" / "descriptors.npz"), recursive=True):
        os.remove(f)
    # a small sample of renders for figures: first 6 submaps of each agent, every render set
    sample = work / "render_sample" / sdir.name
    for rset in ("first", "wide", "kf", "kfwide"):
        for ag in agents:
            for d in sorted((renders / rset / ag.name).glob("submap_*"))[:6]:
                shutil.copytree(d, sample / rset / ag.name / d.name, dirs_exist_ok=True)
    for st in renders.glob("stats_*.json"):
        shutil.copy(st, sample / st.name)
    shutil.rmtree(renders, ignore_errors=True)     # free disk before the next scene
    shutil.rmtree(sdir, ignore_errors=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DS), default="replica")
    ap.add_argument("--scene", default="Apart-0", help="one scene or a comma-separated list, run in order")
    ap.add_argument("--runs", default="", help="comma-separated subset of RUNS names (default: all)")
    ap.add_argument("--iter-scale", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--magic", default="/tmp/magic")
    ap.add_argument("--data", default="/tmp/data")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--skip-install", action="store_true")
    a = ap.parse_args()
    ds = DS[a.dataset]
    mx = ds["max"] if a.max_frames is None else a.max_frames
    magic, out = Path(a.magic), Path(a.out)
    work = out / f"gs_{a.dataset}"
    work.mkdir(parents=True, exist_ok=True)
    for f in ("bench.py", "summarize.py", "fp_filters.py"):
        shutil.copy(ROOT / f, work / f)
    if not a.skip_install:
        install(magic)
    for scene in a.scene.split(","):
        ok = run_scene(a, ds, mx, magic, out, work, scene)
        # zip after every scene so a later failure or timeout keeps what is done
        shutil.make_archive(str(out / f"results_gs_{a.dataset}"), "zip", work, "results")
        if (work / "render_sample").exists():
            shutil.make_archive(str(out / f"render_sample_gs_{a.dataset}"), "zip", work / "render_sample")
        print(f"===== scene {scene} {'done' if ok else 'FAILED'}", flush=True)
    print("done", sorted(p.name for p in out.glob("*.zip")), flush=True)


if __name__ == "__main__":
    main()
