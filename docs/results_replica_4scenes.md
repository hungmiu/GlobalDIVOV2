# DINOv2-small loop retrieval on ReplicaMultiagent (CPU, Kaggle, 2026-12-30)

One descriptor per submap (50 frames), 2 agents per scene. GT = depth reprojection overlap.
Kaggle notebook nguyenhuuhung/dinoloop: Version 1 Apart-0, 2 Apart-1, 3 Apart-2, 4 Office-0.

## Inter-agent AP (pair-level)
| preset | Apart-0 | Apart-1 | Apart-2 | Office-0 | mean |
|---|---|---|---|---|---|
| B0 MAGiC (crop, mean, first frame) | 0.467 | 0.701 | 0.745 | 0.948 | 0.715 |
| B1 no crop | 0.637 | 0.774 | 0.845 | 0.965 | 0.805 |
| B2 GeM | 0.525 | 0.744 | 0.756 | 0.942 | 0.742 |
| B3 keyframes | 0.569 | 0.744 | 0.794 | 0.964 | 0.768 |
| B123 all three | 0.793 | 0.842 | 0.883 | 0.973 | 0.873 |
| M4 B123 + depth mask | 0.792 | 0.841 | 0.883 | 0.973 | 0.872 |

## Inter-agent R@1
| preset | Apart-0 | Apart-1 | Apart-2 | Office-0 | mean |
|---|---|---|---|---|---|
| B0 | 0.871 | 0.800 | 0.760 | 1.000 | 0.858 |
| B1 | 0.919 | 0.830 | 0.781 | 1.000 | 0.883 |
| B2 | 0.887 | 0.860 | 0.792 | 0.917 | 0.864 |
| B3 | 0.919 | 0.830 | 0.802 | 1.000 | 0.888 |
| B123 | 0.952 | 0.860 | 0.771 | 1.000 | 0.896 |

## Intra-agent AP
| preset | Apart-0 | Apart-1 | Apart-2 | Office-0 | mean |
|---|---|---|---|---|---|
| B0 | 0.675 | 0.816 | 0.855 | 0.971 | 0.829 |
| B123 | 0.816 | 0.921 | 0.930 | 0.973 | 0.910 |

## MAGiC rule (top-1, cos > 0.825), inter
| preset | precision (A0/A1/A2/O0) | recall (A0/A1/A2/O0) | FP (A0/A1/A2/O0) |
|---|---|---|---|
| B0 | 0.63 / 0.85 / 0.89 / 1.00 | 0.76 / 0.72 / 0.59 / 0.67 | 28 / 13 / 7 / 0 |
| B1 | 0.64 / 0.83 / 0.88 / 1.00 | 0.90 / 0.82 / 0.77 / 0.83 | 32 / 17 / 10 / 0 |
| B2 | 0.55 / 0.86 / 0.76 / 0.92 | 0.89 / 0.86 / 0.79 / 0.92 | 45 / 14 / 24 / 5 |
| B3 | 0.60 / 0.86 / 0.89 / 1.00 | 0.89 / 0.80 / 0.72 / 0.77 | 36 / 13 / 9 / 0 |
| B123 | 0.59 / 0.86 / 0.74 / 1.00 | 0.95 / 0.86 / 0.77 / 1.00 | 41 / 14 / 26 / 0 |
| M4 | 0.59 / 0.86 / 0.74 / 1.00 | 0.95 / 0.86 / 0.77 / 1.00 | 41 / 14 / 26 / 0 |

Takeaways: removing the center crop is the most reliable single change; B123 is best on ranking (AP) in every scene;
the fixed 0.825 threshold does not transfer (GeM shifts the cosine distribution), so B123 needs its own or an adaptive threshold
plus geometric verification; the depth mask does nothing on synthetic Replica depth (keeps >99% of pixels).
CPU cost: ~0.13-0.16 s/view (B0) vs ~0.23-0.29 s/view (B123), 4 cores.
