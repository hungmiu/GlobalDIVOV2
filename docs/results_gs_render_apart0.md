# Rendered submap views vs captured frames, Replica Apart-0 (Kaggle GPU T4 x2, "dinoloop-gs" v2, 2026-12-31)

Submaps: MAGiC-SLAM's own mapper (1000 iters on the first frame, 50 iters every 5th frame, 50-frame submaps),
GT poses, one agent per GPU. 2 x 50 submaps, ~100k Gaussians each, 165 s per submap, 2 h 20 min in total.
Render quality: PSNR ~43 dB vs the captured frame at mapped poses. Wide render (2W x 2H canvas, same focal):
only ~30% of the canvas has alpha > 0 (the rest was never observed).

| Run | Views | Inter AP | R@1 | MAGiC rule P / R / FP | cos>0.9 P / R / FP | mutual NN P / R / FP | seq+mutual P / R / FP |
|---|---|---|---|---|---|---|---|
| B0 | captured, crop, first frame | 0.467 | 0.871 | 0.627 / 0.758 / 28 | 1.000 / 0.548 / 0 | 0.730 / 0.435 / 10 | 0.778 / 0.452 / 8 |
| B1 | captured, no crop | 0.637 | 0.919 | 0.636 / 0.903 / 32 | 0.917 / 0.710 / 4 | 0.833 / 0.484 / 6 | 0.935 / 0.468 / 2 |
| B123 | captured, no crop, GeM, 5 kf | 0.793 | 0.952 | 0.590 / 0.952 / 41 | same as base | 1.000 / 0.419 / 0 | 1.000 / 0.468 / 0 |
| R1 | render at first pose, no crop | 0.631 | 0.919 | 0.651 / 0.903 / 30 | 0.935 / 0.694 / 3 | 0.857 / 0.484 / 5 | 1.000 / 0.468 / 0 |
| R1W | wide render 4x area, no mask | 0.355 | 0.694 | 0.430 / 0.694 / 57 | 0.433 / 0.677 / 55 | 0.667 / 0.387 / 12 | 0.750 / 0.290 / 6 |
| R1WQ | wide render + alpha mask, GeM | 0.644 | 0.952 | 0.590 / 0.952 / 41 | same as base | 0.914 / 0.516 / 3 | 1.000 / 0.516 / 0 |
| R123 | render at 5 kf poses, GeM | 0.790 | 0.935 | 0.580 / 0.935 / 42 | same as base | 0.900 / 0.435 / 3 | 1.000 / 0.468 / 0 |
| R123Q | R123 + alpha mask | 0.790 | 0.935 | identical to R123 (alpha ~1 at observed poses) | | | |

Reading
- A render at a pose the submap saw is as good as the captured frame for DINOv2 (R1 vs B1, R123 vs B123).
  So a submap can be described from its Gaussians alone, without storing keyframe images.
- The 4x wide render hurts badly without a mask (black, unobserved border dominates the descriptor).
- With the alpha mask (GeM weighted by alpha), the wide render recovers and gives the best R@1 at one view per
  submap (0.952, = B123 which needs 5 views) and the most loops at zero false pairs (seq+mutual: 32 TP vs 29).
- AP of R1WQ (0.644) stays below B123/R123 (0.79): one wide view does not replace several keyframe views.
- The alpha mask adds nothing for renders at observed poses; it matters only for views that leave the frustum.
