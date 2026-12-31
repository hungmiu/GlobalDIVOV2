# AriaMultiagent (room0, room1), Kaggle CPU run "dinoloop-aria" v1, 2026-12-30

Setup: MAGiC config for Aria: 512x512, fx=fy=280, 3 agents, 500 frames, submap every 20 frames
(75 submaps per room), keyframes every 4 frames for B3/B123/M4, GT overlap >= 0.3 (frame stride 5).

## Inter-agent (MAGiC rule = top-1, cos > 0.825)
| Preset | room0 AP | room0 R@1 | room0 P / R / FP | room1 AP | room1 P / R / FP |
|---|---|---|---|---|---|
| B0 (MAGiC) | 0.757 | 0.812 | 0.797 / 0.797 / 13 | 0.989 | 1.000 / 0.987 / 0 |
| B1 no crop | 0.749 | 0.828 | 0.776 / 0.812 / 15 | 0.988 | 1.000 / 0.987 / 0 |
| B2 GeM | 0.707 | 0.844 | 0.720 / 0.844 / 21 | 0.989 | 0.987 / 0.987 / 1 |
| B3 keyframes | 0.786 | 0.844 | 0.806 / 0.844 / 13 | 0.994 | 0.987 / 0.987 / 1 |
| B123 | 0.741 | 0.875 | 0.747 / 0.875 / 19 | 0.993 | 1.000 / 1.000 / 0 |
| M4 | 0.742 | 0.875 | 0.747 / 0.875 / 19 | 0.993 | 1.000 / 1.000 / 0 |

Intra-agent room0: B0 AP 0.815, B3 0.848, B123 0.828.

## False-pair filters, room0 inter (64 queries)
| Preset + filter | P | R | FP (near/wrong) |
|---|---|---|---|
| B0 base 0.825 | 0.797 | 0.797 | 13 (10/3) |
| B0 cos>0.9 | 0.944 | 0.531 | 2 (2/0) |
| B1 cos>0.9 | 0.900 | 0.562 | 4 (4/0) |
| B3 cos>0.85 | 0.839 | 0.812 | 10 (8/2) |
| B3 cos>0.9 | 0.889 | 0.625 | 5 (5/0) |
| B0 sequence 3 | 0.870 | 0.734 | 7 (7/0) |
| B123 mutual NN | 0.850 | 0.531 | 6 (6/0) |
room1: every preset has 0-1 FP at the MAGiC rule; cos>0.9 keeps P=1.0 at R 0.87-0.88.

## Reading
- Aria frames are square, so MAGiC's center crop keeps ~77% of the frame (vs 43% on Replica):
  removing it (B1) no longer helps. The Replica gain of B1 came from the crop.
- Several keyframes per submap (B3) is the one change that helps on both datasets.
- GeM (B2, B123) raises cosines and hurts precision at a fixed threshold.
- cos>0.9 cuts false pairs on both datasets (room0: 13 -> 2 for B0), at a recall cost.
