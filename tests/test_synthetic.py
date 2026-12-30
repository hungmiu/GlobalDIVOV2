"""Synthetic end-to-end test that needs only numpy + Pillow.

Two agents walk in opposite directions along a textured wall, so the
ground-truth loops are known. A tiny colour-layout descriptor stands in for
DINOv2 (no torch or network needed). Run:  python3 -I tests/test_synthetic.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402

W, H, F = 120, 68, 60.0          # hFOV 90 deg like Replica
WALL_Z, SCALE = 3.0, 6553.5


def wall_texture(xw):
    """Colour of the wall at world x (smooth, non-repeating)."""
    r = 0.5 + 0.5 * np.sin(1.3 * xw)
    g = 0.5 + 0.5 * np.sin(0.7 * xw + 1.0)
    b = 0.5 + 0.5 * np.sin(2.1 * xw + 2.0)
    return np.stack([r, g, b], -1)


def make_agent(root, name, xs):
    d = Path(root) / name
    (d / "results").mkdir(parents=True)
    poses = []
    u = np.arange(W) + 0.5
    for i, x in enumerate(xs):
        xw = x + (u - W / 2) * WALL_Z / F
        row = wall_texture(xw)
        img = np.repeat(row[None], H, 0)
        Image.fromarray((img * 255).astype(np.uint8)).save(d / "results" / f"frame{i:06d}.jpg")
        depth = np.full((H, W), WALL_Z * SCALE, dtype=np.uint16)
        Image.fromarray(depth).save(d / "results" / f"depth{i:06d}.png")
        T = np.eye(4)
        T[0, 3] = x
        poses.append(T.reshape(-1))
    np.savetxt(d / "traj.txt", np.array(poses))


class FakeExtractor:
    """Mean colour of an 2x8 grid of cells: similar wall segment -> similar vector."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, rgb, mask=None):
        h, w = rgb.shape[:2]
        cells = rgb[: h // 2 * 2, : w // 8 * 8].reshape(2, h // 2, 8, w // 8, 3).mean((1, 3)).reshape(-1)
        v = cells - cells.mean()
        v = v / (np.linalg.norm(v) + 1e-9)
        return v.astype(np.float32), 1.0 if mask is None else float(mask.mean())


def test_overlap():
    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    d = np.full((H // 4, W // 4), WALL_Z, np.float32)
    T0, T1, T2 = np.eye(4), np.eye(4), np.eye(4)
    T1[0, 3] = 3.0                                  # half the 6 m wall width seen at 3 m
    T2[:3, :3] = np.diag([-1, 1, -1])               # turned around
    same = bench.frame_overlap(d, T0, d, T0, K, 4)
    half = bench.frame_overlap(d, T0, d, T1, K, 4)
    back = bench.frame_overlap(d, T0, d, T2, K, 4)
    assert same > 0.95, same
    assert 0.4 < half < 0.6, half
    assert back == 0.0, back
    print(f"overlap ok: same={same:.2f} half={half:.2f} back={back:.2f}")


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        scene = Path(tmp) / "Synth-0"
        xs = np.linspace(0, 12, 150)
        make_agent(scene, "agent_0", xs)
        make_agent(scene, "agent_1", xs[::-1] + 0.05)
        bench.Extractor = FakeExtractor
        out = Path(tmp) / "out"
        for preset in ("B0", "B3", "M4"):
            sys.argv = ["bench.py", "--scene", str(scene), "--out", str(out), "--preset", preset,
                        "--submap-every", "25", "--kf-every", "5", "--gt-pixel-stride", "4", "--intra-gap", "5",
                        "--fx", str(F), "--fy", str(F), "--cx", str(W / 2), "--cy", str(H / 2)]
            bench.main()
        # render layout used by gpu/gs_submaps.py: <root>/<agent>/submap_XXXX/view_###.png + quality_###.npy
        rroot = Path(tmp) / "renders" / "first"
        for ag in ("agent_0", "agent_1"):
            for k, s in enumerate(range(0, 150, 25)):
                d = rroot / ag / f"submap_{k:04d}"
                d.mkdir(parents=True)
                Image.open(scene / ag / "results" / f"frame{s:06d}.jpg").save(d / "view_000.png")
                np.save(d / "quality_000.npy", np.ones((H // 4, W // 4), np.float16))
        sys.argv = ["bench.py", "--scene", str(scene), "--out", str(out), "--preset", "custom", "--crop", "none",
                    "--pool", "gem", "--mask", "file", "--render-root", str(rroot), "--name", "R1Q",
                    "--submap-every", "25", "--gt-pixel-stride", "4", "--intra-gap", "5",
                    "--fx", str(F), "--fy", str(F), "--cx", str(W / 2), "--cy", str(H / 2)]
        bench.main()
        rr = json.loads(next((out / "Synth-0").glob("R1Q_none_gem_first_file_render/report.json")).read_text())
        b0 = json.loads(next((out / "Synth-0").glob("B0_*/report.json")).read_text())
        assert abs(rr["inter"]["R@1"] - b0["inter"]["R@1"]) < 1e-6, (rr["inter"], b0["inter"])
        rep = json.loads(next((out / "Synth-0").glob("B0_*/report.json")).read_text())
        assert rep["inter"]["queries_with_loop"] == 12, rep["inter"]
        assert rep["inter"]["R@1"] > 0.9, rep["inter"]
        assert rep["intra"]["queries_with_loop"] == 0, rep["intra"]   # straight walk: no revisits once submaps are 5 apart
        assert (out / "Synth-0").glob("M4_*/pr_curve.csv")
        print("end-to-end ok:", {k: rep["inter"][k] for k in ("R@1", "R@5", "AP_pairs")})


if __name__ == "__main__":
    test_overlap()
    test_end_to_end()
    print("all tests passed")
