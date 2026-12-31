# dino-loop-bench: benchmark truy hồi loop bằng DINOv2, chạy CPU

Đo xem DINOv2 tìm loop giữa các submap tốt đến đâu, theo đúng cách MAGiC-SLAM chia submap
(mỗi 50 frame một submap), và đổi từng yếu tố một: crop, cách gộp feature, số view mỗi submap, mask.
Không cần GPU, không cần chạy SLAM: dùng ảnh chụp thật và GT pose của ReplicaMultiagent.

## Cài đặt

```bash
python3 -m pip install torch transformers pillow numpy   # bản CPU của torch là đủ
git clone https://huggingface.co/datasets/voviktyl/ReplicaMultiagent   # như README của MAGiC-SLAM
```

Lần chạy đầu sẽ tải `facebook/dinov2-small` từ Hugging Face.

## Chạy

```bash
# một preset
python3 bench.py --scene ReplicaMultiagent/Apart-0 --preset B0 --threads 8
# tất cả preset + bảng so sánh
bash run_all.sh ReplicaMultiagent/Apart-0 results
```

Thử nhanh trên ít frame: thêm `--max-frames 500`.

## Các preset

| Preset | Crop | Gộp feature | View mỗi submap | Mask | Ý nghĩa |
| --- | --- | --- | --- | --- | --- |
| B0 | center 224 (HF processor) | mean cả CLS + patch | frame đầu | không | MAGiC-SLAM như bản phát hành |
| B1 | không crop | mean cả CLS + patch | frame đầu | không | đo thiệt hại do crop |
| B2 | center | GeM trên patch | frame đầu | không | đo tác động của cách gộp |
| B3 | center | mean cả CLS + patch | mỗi 10 frame, lấy max | không | đo tác động góc nhìn |
| B123 | không crop | GeM | mỗi 10 frame | không | gộp 3 cải tiến nhanh |
| M4 | không crop | GeM | mỗi 10 frame | depth hợp lệ, bỏ cạnh depth | mask hình học rẻ |

Tự chọn tổ hợp khác bằng `--preset custom --crop ... --pool ... --views ... --mask ...`.
Đổi backbone bằng `--model facebook/dinov2-base` hoặc bản with-registers (code tự bỏ qua register token).

## Ground truth

Hai submap là loop khi có một cặp frame (lấy mỗi `--gt-frame-stride` frame) mà hơn `--gt-overlap` (mặc định 0.3)
số điểm depth của frame này chiếu vào frame kia và khớp depth (sai số 5 cm + 5%), tính theo cả hai chiều, lấy min.
GT pose của ReplicaMultiagent chung một hệ tọa độ cho mọi agent. GT được lưu cache và dùng chung cho mọi preset.

- Inter: mỗi submap so với mọi submap của agent khác.
- Intra: so với submap cùng agent cách ít nhất `--intra-gap` submap (mặc định 2). Khi camera đi chậm, hai submap
  cách 2 vẫn có thể chồng lấn thật; tăng `--intra-gap` nếu chỉ muốn đếm những lần quay lại thật sự.

## Kết quả

Mỗi preset ghi vào `results/<scene>/<setting>/`:

- `report.json`: R@1/5/10 trên các truy vấn có loop, AP trên tất cả cặp, và luật của MAGiC
  (lấy top-1, chấp nhận nếu cosine > 0.825, tương đương L2² < 0.35): precision, recall, số loop sai (FP).
  Tách riêng inter và intra. Kèm thời gian mỗi view trên CPU.
- `pr_curve.csv`: precision và recall theo ngưỡng cosine.
- `descriptors.npz`: descriptor của từng submap, để thử lại cách so khớp mà không trích feature lại.

`python3 summarize.py results/Apart-0` in bảng so sánh.

## Dùng ảnh render (bước sau)

`--render-root DIR` thay ảnh chụp bằng ảnh render, với cấu trúc
`DIR/<tên thư mục agent>/submap_0000/view_0.png ...` và, nếu có, `quality_0.npy` (mảng HxW trong [0, 1]).
Thêm `--mask file` để pool theo bản đồ chất lượng đó và `--min-valid 0.3` để bỏ view có ít pixel tốt.
Cách render các view này từ submap Gaussian cần GPU; script này chỉ phần DINOv2 và đánh giá.

## Kiểm thử

`python3 -I tests/test_synthetic.py` chạy với một scene giả (hai agent đi ngược chiều dọc một bức tường có texture)
và một descriptor màu đơn giản thay cho DINOv2. Test này kiểm tra phần GT, chia submap, truy hồi và chỉ số;
nó không chạy DINOv2 thật.

## Lưu ý

- Ở preset B0, ảnh đi qua đúng `AutoImageProcessor` như MAGiC-SLAM, nên B0 phải tái hiện hành vi gốc.
- GeM dùng dạng chuẩn trên feature đã clamp về dương; feature DINOv2 có giá trị âm, nên đây là một lựa chọn
  cần so với mean_patch (`--pool mean_patch`).
- Luật ngưỡng 0.825 được tinh chỉnh cho B0; với descriptor khác hãy so bằng AP và `pr_curve.csv`.

## Chạy bằng GitHub Actions (CPU, không cần máy riêng)

`.github/workflows/bench.yml` cài torch bản CPU, chạy test giả lập, tải một scene ReplicaMultiagent
(mặc định Apart-0) từ Hugging Face, chạy cả 6 preset rồi commit `results/` (gồm `summary.txt`) về nhánh main.
Workflow tự chạy khi push lên main, hoặc chạy tay ở tab Actions với tham số `scene` và `max_frames`.
Repo private dùng phút Actions miễn phí của tài khoản.

## Chạy trên Kaggle (CPU, miễn phí)

Mở Kaggle > Create > New Notebook > File > Import Notebook, chọn `kaggle/dino_loop_bench_kaggle.ipynb`.
Bật Internet trong Settings, để Accelerator là None, rồi Run All. Notebook tự ghi code, chạy test giả lập,
tải scene từ Hugging Face, chạy 6 preset và tạo `dino_loop_results.zip` (bảng `summary.txt` và biểu đồ `summary.png`).

## Giảm cặp loop sai (`fp_filters.py`)

Sau khi `bench.py` chạy xong (cần giữ `descriptors.npz`), so sánh các bộ lọc cặp sai: ngưỡng cao hơn,
mutual NN, margin top-1/top-2, self-similarity kiểu LoopSplat, nhất quán chuỗi 3 submap, z-score,
trừ descriptor trung bình, và các tổ hợp:

    python -I fp_filters.py results/Apart-0 --presets B0,B1,B3,B123

FP được tách thành `near` (overlap 0.1 đến 0.3, ICP có thể vẫn ghép được) và `wrong` (overlap < 0.1).

## Notebook Kaggle đã chạy

| Notebook (`kaggle/`) | Kaggle | Phần cứng | Việc |
| --- | --- | --- | --- |
| `dino_loop_bench_kaggle.ipynb` | `dinoloop` | CPU | 6 preset trên 4 scene ReplicaMultiagent + `fp_filters.py` |
| `dinoloop_aria.ipynb` | `dinoloop-aria` | CPU | `kaggle_run.py` trên AriaMultiagent room0, room1 |
| `dinoloop_gs.ipynb` | `dinoloop-gs` | GPU T4 x2 | `gpu/kaggle_gs.py`: dựng submap MAGiC bằng pose GT, render ảnh đầu, ảnh rộng 4× và keyframe kèm mask alpha |
| `dinoloop_views.ipynb` | `dinoloop-views` | CPU | `make_views_figure.py`: hình ghép những gì mỗi preset nhìn thấy |

Các notebook đều bật Internet và clone repo này khi chạy, nên code trên Kaggle luôn là code mới nhất trên nhánh `main`.

## Tài liệu và kết quả (`docs/`)

- `docs/dinov2_survey_and_magic_code_vi.md`: survey DINOv2 cho place recognition và loop closure, và phân tích code loop detection của MAGiC-SLAM kèm file và dòng.
- `docs/results_replica_4scenes.md`: 6 preset trên 4 scene ReplicaMultiagent.
- `docs/results_aria.md`: AriaMultiagent room0 và room1.
- `docs/results_gs_render_apart0.md`: ảnh render từ submap Gaussian so với ảnh chụp, Replica Apart-0.
- `docs/results_gs_r1wq_more_scenes.md`: R1WQ (ảnh rộng + GeM + mask alpha), R1WG, R123WQ trên Aria room0, room1 và 4 scene Replica, kèm bảng gộp (pose GT).
