#!/usr/bin/env python3
"""Figure: what DINOv2 sees under each preset, on real ReplicaMultiagent frames.

Downloads a handful of frames (not the whole scene) and draws:
  row 1-2: a frame with the B0/B2/B3 center crop (224x224, 16x16 patches) and
           the same frame with the B1/B123/M4 full-frame patch grid (392x224, 28x16)
  row 3  : the 5 keyframes B3/B123 use for one submap (B0 uses only the first)

  python make_views_figure.py --scene Apart-0 --out /kaggle/working
  python make_views_figure.py --local /path/to/Apart-0 --out .      # frames already on disk
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W0, H0 = 1200, 680
REPO = "voviktyl/ReplicaMultiagent"


def font(size, bold=False):
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    cands = [Path("/usr/share/fonts/truetype/dejavu")]
    try:
        import matplotlib
        cands.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf")
    except Exception:
        pass
    for d in cands:
        for n in names:
            if (d / n).exists():
                return ImageFont.truetype(str(d / n), size)
    return ImageFont.load_default()


def get_frame(args, agent, idx):
    name = f"frame{idx:06d}.jpg"
    if args.local:
        p = Path(args.local) / agent / "results" / name
    else:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(REPO, f"{args.scene}/{agent}/results/{name}", repo_type="dataset")
    return Image.open(p).convert("RGB")


def crop_box():
    s = 256 / H0                                  # HF processor: short side -> 256
    rw, rh = round(W0 * s), round(H0 * s)         # 452 x 256
    l, t = (rw - 224) // 2, (rh - 224) // 2       # center crop 224
    return l / s, t / s, (l + 224) / s, (t + 224) / s


def panel_crop(img, sc, F):
    im = img.copy()
    x0, y0, x1, y1 = crop_box()
    dim = Image.new("RGB", im.size, (0, 0, 0))
    mask = Image.new("L", im.size, 150)
    ImageDraw.Draw(mask).rectangle([x0, y0, x1, y1], fill=0)
    im = Image.composite(dim, im, mask)
    d = ImageDraw.Draw(im)
    d.rectangle([x0, y0, x1, y1], outline=(255, 214, 0), width=5)
    step = (x1 - x0) / 16
    for i in range(1, 16):
        d.line([(x0 + i * step, y0), (x0 + i * step, y1)], fill=(255, 214, 0, 120), width=1)
        d.line([(x0, y0 + i * step), (x1, y0 + i * step)], fill=(255, 214, 0, 120), width=1)
    area = (x1 - x0) * (y1 - y0) / (W0 * H0)
    return im.resize((int(W0 * sc), int(H0 * sc)), Image.LANCZOS), area


def panel_grid(img, sc):
    im = img.copy()
    d = ImageDraw.Draw(im)
    for i in range(1, 28):
        x = i * W0 / 28
        d.line([(x, 0), (x, H0)], fill=(0, 200, 255), width=2)
    for j in range(1, 16):
        y = j * H0 / 16
        d.line([(0, y), (W0, y)], fill=(0, 200, 255), width=2)
    d.rectangle([2, 2, W0 - 3, H0 - 3], outline=(0, 200, 255), width=5)
    return im.resize((int(W0 * sc), int(H0 * sc)), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="Apart-0")
    ap.add_argument("--local", default=None)
    ap.add_argument("--out", default=".")
    ap.add_argument("--agents", default="apart_0_part1,apart_0_part2")
    ap.add_argument("--frames", default="500,1200", help="one frame per row, agent i for row i")
    ap.add_argument("--submap", type=int, default=10, help="submap whose keyframes go in the last row")
    a = ap.parse_args()
    agents = a.agents.split(",")
    rows = [(agents[i % len(agents)], int(f)) for i, f in enumerate(a.frames.split(","))]

    S = 2                                        # draw at 2x for print
    sc = 0.5 * S
    pw, ph = int(W0 * sc), int(H0 * sc)          # 1200 x 680 at S=2
    pad, head, cap = 30 * S, 70 * S, 66 * S
    kf_w = (2 * pw + pad - 4 * 12 * S) // 5
    kf_h = int(kf_w * H0 / W0)
    Wc = 2 * pw + 3 * pad
    Hc = head + len(rows) * (ph + cap + pad) + (kf_h + cap + 60 * S) + pad
    C = Image.new("RGB", (Wc, Hc), "white")
    d = ImageDraw.Draw(C)
    F1, F2, F3 = font(26 * S, True), font(17 * S), font(15 * S)
    d.text((pad, 18 * S), f"What DINOv2 sees: ReplicaMultiagent {a.scene}, captured frames 1200x680", font=F1, fill=(25, 25, 25))
    y = head
    for agent, idx in rows:
        img = get_frame(a, agent, idx)
        assert img.size == (W0, H0), img.size
        pc, area = panel_crop(img, sc, F3)
        pg = panel_grid(img, sc)
        C.paste(pc, (pad, y)); C.paste(pg, (2 * pad + pw, y))
        L1, L2 = y + ph + 8 * S, y + ph + 28 * S
        d.text((pad, L1), "B0 / B2 / B3: center crop 224x224 = 16x16 patches", font=F3, fill=(40, 40, 40))
        d.text((pad, L2), f"resize to 452x256 first; the crop keeps {area:.0%} of the frame", font=F3, fill=(90, 90, 90))
        d.text((2 * pad + pw, L1), "B1 / B123 / M4: no crop, 392x224 = 28x16 patches", font=F3, fill=(40, 40, 40))
        d.text((2 * pad + pw, L2), "the whole frame goes into the descriptor", font=F3, fill=(90, 90, 90))
        tag = f"{agent}, frame {idx}"
        tb = d.textbbox((0, 0), tag, font=F3)
        d.rectangle([pad + 8 * S, y + 8 * S, pad + 16 * S + tb[2], y + 14 * S + tb[3]], fill=(255, 255, 255))
        d.text((pad + 12 * S, y + 10 * S), tag, font=F3, fill=(40, 40, 40))
        y += ph + cap + pad
    d.text((pad, y), f"B3 / B123 / M4: 5 keyframes of submap {a.submap} ({agents[0]}, frames {a.submap*50} to {a.submap*50+40}, every 10). "
                     "B0 / B1 / B2 use only the first one.", font=F2, fill=(25, 25, 25))
    y += 34 * S
    x = pad
    for k in range(5):
        f = a.submap * 50 + 10 * k
        im = get_frame(a, agents[0], f).resize((kf_w, kf_h), Image.LANCZOS)
        if k == 0:
            ImageDraw.Draw(im).rectangle([0, 0, kf_w - 1, kf_h - 1], outline=(255, 214, 0), width=4 * S)
        C.paste(im, (x, y))
        d.text((x, y + kf_h + 6 * S), f"frame {f}" + ("  (first frame)" if k == 0 else ""), font=F3, fill=(90, 90, 90))
        x += kf_w + 12 * S
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    C.save(out / f"views_{a.scene}.png", dpi=(200, 200))
    C.convert("RGB").save(out / f"views_{a.scene}.pdf", resolution=200)
    small = C.resize((Wc // 2, Hc // 2), Image.LANCZOS); small.save(out / f"views_{a.scene}_small.jpg", quality=90)
    print("saved", out / f"views_{a.scene}.png", C.size)


if __name__ == "__main__":
    main()
