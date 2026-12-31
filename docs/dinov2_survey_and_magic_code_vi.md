# DINOv2 cho loop closure: survey và phân tích code MAGiC-SLAM

Ghi chú nghiên cứu (tiếng Việt), cập nhật 31/12/2026. Kết quả thực nghiệm của repo này nằm trong [results_replica_4scenes.md](results_replica_4scenes.md), [results_aria.md](results_aria.md) và [results_gs_render_apart0.md](results_gs_render_apart0.md).

## A. Survey DINOv2 cho place recognition và loop closure

DINOv2 cho feature tổng quát rất tốt mà không cần huấn luyện lại, nhưng cách MAGiC lấy descriptor (trung bình mọi token của một ảnh crop 224) là cách yếu nhất trong các cách đã được công bố. Mọi phương pháp place recognition mạnh dùng DINOv2 đều gộp **patch token** (GeM, VLAD, optimal transport hoặc query học được) ở độ phân giải cao hơn 224, và thường thêm bước re-rank bằng đặc trưng cục bộ.

### A1. DINOv2 là gì

- **Huấn luyện tự giám sát** ([DINOv2, Oquab và cộng sự, 2023](https://arxiv.org/abs/2304.07193)): kết hợp loss DINO ở mức ảnh (CLS token của student khớp với teacher EMA trên các crop khác nhau), loss iBOT ở mức patch (che patch ở student, khớp với teacher), regularizer KoLeo để trải đều feature, và centering Sinkhorn-Knopp. Head của DINO và iBOT tách riêng.
- **Dữ liệu LVD-142M:** 142 triệu ảnh lọc tự động từ khoảng 1,2 tỉ ảnh web bằng dedup và truy hồi theo embedding, không dùng nhãn hay text. Vì vậy feature tổng quát hơn nhiều so với NetVLAD học trên Pitts30k, đúng lý do MAGiC đưa ra.
- **Patch 14, độ phân giải:** huấn luyện ở 224 (global crop) và 98 (local crop), cuối cùng có một pha ngắn ở 518×518. Positional embedding được nội suy nên model nhận mọi kích thước chia hết cho 14. Ảnh 224 cho lưới 16×16 patch; ảnh 518 cho lưới 37×37.
- **KoLeo giúp retrieval:** ablation trong paper cho Oxford-M tăng từ 55,6 lên 63,9 mAP khi thêm KoLeo. ViT-L/14 đạt 75,1/54,0 mAP trên Oxford medium/hard với feature đóng băng.

| Model | Tham số | Kích thước feature | Ghi chú |
| --- | --- | --- | --- |
| ViT-S/14 (dinov2-small) | 21M | 384 | MAGiC dùng bản này, chưng cất từ ViT-g |
| ViT-B/14 | 86M | 768 | Backbone của SALAD, BoQ, MegaLoc |
| ViT-L/14 | 300M | 1024 | Backbone của SelaVPR |
| ViT-g/14 | 1,1B | 1536 | Teacher; AnyLoc dùng lớp 31 |

Độ chính xác k-NN ImageNet theo [README chính thức](https://github.com/facebookresearch/dinov2): ViT-S 79,0%, ViT-B 82,1%, ViT-L 83,5%, ViT-g 83,5%. Mỗi bản có thêm phiên bản có register.

### A2. Register token và vì sao không nên lấy trung bình mọi token

[Darcet và cộng sự (ICLR 2024)](https://arxiv.org/abs/2309.16588) cho thấy ViT lớn sinh ra khoảng 2% token “artifact” có norm gấp khoảng 10 lần, nằm ở các patch nền đồng màu (tường, sàn trong Replica). Các token này mang thông tin toàn cục và mất thông tin cục bộ. Thêm 4 register token (bỏ đi ở đầu ra) sẽ hút hết artifact. Với DINOv2, LOST corloc trên VOC07 tăng từ 35,3 lên 55,4 và ADE20k từ 46,6 lên 47,9 mIoU.

Hệ quả cho MAGiC: artifact chủ yếu xuất hiện từ ViT-L trở lên, nên ViT-S ít bị ảnh hưởng. Nhưng nếu thay bằng bản lớn hơn hay bản có register mà vẫn giữ `last_hidden_state.mean(dim=1)`, trung bình sẽ bị các token norm lớn chi phối. Khi đổi model, nên chỉ gộp patch token (bỏ CLS và register) hoặc dùng bản có register.

### A3. CLS hay patch token

- **CLS:** tóm tắt ngữ nghĩa toàn ảnh (“phòng khách”), học bằng loss DINO. Phân biệt tốt loại cảnh nhưng kém phân biệt hai chỗ khác nhau trong cùng một căn nhà.
- **Patch token:** học bằng loss iBOT, mang thông tin cục bộ và tương ứng điểm giữa các ảnh. [AnyLoc](https://arxiv.org/abs/2308.00688) đo được: gộp patch của DINOv2 bằng VLAD hơn CLS 23% recall trên dữ liệu có cấu trúc và 18% trên dữ liệu không cấu trúc; GeM hơn CLS 9% và 2%.
- **Lớp và facet:** AnyLoc thấy feature tốt nhất ở lớp giữa đến lớp cuối, cụ thể là facet value của lớp 31 trong ViT-g; lớp sớm mang nhiều positional bias.
- **MAGiC:** trung bình 257 token của lớp cuối (đã qua LayerNorm), trong đó CLS chỉ chiếm 1/257. Về thực chất đây là average pooling patch, cách yếu nhất trong bảng so sánh của AnyLoc.

### A4. Các phương pháp place recognition dùng DINOv2

| Phương pháp | Backbone | Gộp patch | Độ phân giải | Descriptor | Kết quả nổi bật |
| --- | --- | --- | --- | --- | --- |
| [AnyLoc](https://arxiv.org/abs/2308.00688) (RA-L 2023) | ViT-g/14 đóng băng, lớp 31 value | VLAD hard-assign, vocabulary theo domain (32 cụm) | ảnh gốc | lớn (VLAD) | Indoor R@1 cao hơn MixVPR 5%, không cần huấn luyện |
| [SALAD](https://arxiv.org/abs/2311.15937) (CVPR 2024) | ViT-B/14, fine-tune 4 block cuối | Optimal transport Sinkhorn + cụm dustbin, cộng thêm CLS qua MLP | train 224, test 322 | 8192+256 | MSLS-val 92,2; NordLand 76,0 (MixVPR 58,4) |
| [BoQ](https://arxiv.org/abs/2405.07364) (CVPR 2024) | ViT-B/14, fine-tune 2 block cuối | Query học được, cross-attention | train 280, test 322 |  | MSLS-val 93,8; NordLand 90,6 |
| [SelaVPR](https://arxiv.org/abs/2402.14505) (ICLR 2024) | ViT-L/14 đóng băng + adapter | GeM toàn cục + local feature 61×61 | 224 | 1024 | Re-rank top-100 bằng mutual NN, không RANSAC; Tokyo24/7 94,0 |
| [MegaLoc](https://arxiv.org/abs/2502.17237) (2025) | ViT-B/14, fine-tune 4 block cuối | SALAD | train 224, test 322 | 8448 | Indoor Baidu R@1 87,7 (AnyLoc 75,6); huấn luyện có cả ScanNet |

Ba điểm chung đáng áp vào MAGiC:

1. **Độ phân giải test 322 trở lên, không crop.** Mọi phương pháp đều giữ cả khung hình. Đây là lý do B1 thắng B0 trên Replica.
2. **Gộp patch có trọng số** (GeM, VLAD, OT có dustbin để bỏ patch vô nghĩa) thay vì trung bình đều. Dustbin của SALAD về ý tưởng chính là mask chất lượng của mục 6d.
3. **Re-rank bằng patch cục bộ** (SelaVPR) rẻ hơn RANSAC nhiều: 0,112 s mỗi query so với 3 s của TransVPR. Đây là bước có thể thay ICP sơ bộ để loại cặp sai.

MegaLoc là ứng viên thay thế trực tiếp tốt nhất cho dinov2-small trong MAGiC: cùng họ DINOv2, đã học cả cảnh trong nhà (ScanNet), descriptor 8448 chiều vẫn tìm kiếm phẳng được với vài trăm submap. Đổi lại, model nặng hơn khoảng 10 lần (228M tham số).

### A5. DINOv3

[DINOv3 (Siméoni và cộng sự, 2025)](https://arxiv.org/abs/2508.10104) mở rộng lên teacher 7B và 1,7 tỉ ảnh, chuyển sang patch 16, dùng RoPE và 4 register. Điểm mới chính là **Gram anchoring**: giữ ma trận Gram của patch feature gần với một teacher cũ để feature dày không bị suy giảm khi huấn luyện lâu. Paper chưa công bố số liệu VPR trực tiếp so với DINOv2; với loop closure, lợi ích kỳ vọng nằm ở patch feature sạch hơn cho bước re-rank cục bộ.

### A6. GS-SLAM dùng gì cho loop detection

| Hệ thống | Descriptor | Đơn vị so khớp | Ngưỡng | Xác minh |
| --- | --- | --- | --- | --- |
| MAGiC-SLAM | DINOv2-S, trung bình token | frame đầu mỗi submap | cos > 0,825 cố định, top-1 | ICP point-to-plane (xem mục B) |
| [LoopSplat](https://arxiv.org/abs/2408.10154) | NetVLAD (VGG16 Pitts30k) | mọi keyframe trong submap | động: cross > min(self) theo phân vị 50 | Overlap > 0,2, đăng ký 3DGS bằng render, top-2 view |
| [GLC-SLAM](https://arxiv.org/abs/2409.10982) | NetVLAD | keyframe | toàn cục động; cục bộ 0,8 | IoU tập Gaussian quan sát được |

LoopSplat là hệ có cách so khớp gần với B3 nhất: nhiều keyframe mỗi submap và ngưỡng tự chỉnh theo độ giống nội bộ của submap. Kết hợp ngưỡng động của LoopSplat với descriptor DINOv2 không crop là hướng chưa ai công bố.

## B. MAGiC-SLAM dùng DINOv2 thế nào: phân tích lại code

Trong code MAGiC-SLAM, DINOv2 chỉ là bước lọc thô: mỗi submap có đúng một vector 384 chiều lấy từ frame đầu, so top-1 với ngưỡng cố định, rồi mọi việc còn lại dựa vào ICP và pose ban đầu đã biết. Phân tích dựa trên repo [VladimirYugay/MAGiC-SLAM](https://github.com/VladimirYugay/MAGiC-SLAM) ở commit `3ea4e0d`; số dòng tính theo file trong commit đó.

### B1. Luồng dữ liệu từ ảnh đến pose graph

| Bước | File và dòng | Code làm gì |
| --- | --- | --- |
| 1. Tạo extractor | `agent.py:61`, `feature_extractors.py:28-33` | Mỗi agent nạp `AutoImageProcessor` và `AutoModel` của `facebook/dinov2-small` trên CPU (`device: cpu`, config dòng 41) |
| 2. Chọn ảnh | `agent.py:169` (submap 0), `agent.py:196` (submap mới) | Chỉ frame bắt đầu submap, tức mỗi 50 frame trên Replica và 20 frame trên Aria; ảnh RGB gốc dạng PIL |
| 3. Tiền xử lý | `feature_extractors.py:44`, preprocessor\_config của HF | Resize cạnh ngắn về 256 (bicubic), crop giữa 224×224, chuẩn hoá ImageNet |
| 4. Trích feature | `feature_extractors.py:45-47` | `last_hidden_state.mean(dim=1)` trên 257 token (1 CLS + 256 patch, đã qua LayerNorm), rồi chuẩn hoá L2 |
| 5. Lưu theo submap | `agent.py:144` | `submap_features` có shape (1, 384), gửi lên server cùng point cloud của frame đầu (`agent.py:145`) |
| 6. Gửi server | `agent.py:216`, `magic_slam.py:130-142` | Agent chỉ gửi khi chạy hết sequence; server nhận đủ mọi agent rồi gọi `optimize_poses` đúng một lần |
| 7. Cơ sở dữ liệu | `loop_detector.py:43-45` | FAISS `IndexFlatL2` (CPU) hoặc `GpuIndexFlatL2` fp16, tìm kiếm chính xác |
| 8. Tìm và lọc | `loop_detector.py:81-86` | Top-k với `k = max_loops_per_frame = 1`; nhận nếu L2² < 0,35 |
| 9. Intra-agent | `loop_detector.py:110-117` | Mỗi submap hỏi các submap trước của chính agent đó; xoá DB sau mỗi agent |
| 10. Inter-agent | `loop_detector.py:132-139` | Agent sau hỏi DB gồm mọi submap của các agent trước; agent đầu không hỏi gì |
| 11. Pose khởi tạo | `loop_detector.py:161` | `init = inv(T_target_0) · T_source_0` từ pose tracking của hai submap |
| 12. Xác minh | `magic_slam_utils.py:148-178`, `loop_detector.py:175` | ICP point-to-plane trên point cloud của frame đầu, ngưỡng tương ứng 0,005 m; giữ nếu fitness > 0,5 và RMSE < 0,1 |
| 13. Pose graph | `pose_graph_adapter.py:70-124` | Đỉnh là pose đầu mỗi submap; cạnh loop dùng nghịch đảo phép biến đổi ICP; mọi cạnh có information bằng 1; cố định đỉnh đầu của mỗi agent |

### B2. Ba kết quả benchmark sinh ra từ đâu trong code

- **Crop chỉ giữ 43% ảnh:** dòng 44 gọi processor mặc định của HF với `shortest_edge: 256` và `crop_size: 224`. Ảnh Replica 1200×680 thành 452×256, cắt 224×224, tức giữ 49,6% chiều ngang × 87,5% chiều dọc ≈ 43%. Ảnh Aria 512×512 thành 256×256, cắt 224, giữ ≈ 77%. Vì vậy bỏ crop (B1) có lợi trên Replica nhưng gần như không đổi trên Aria.
- **Một frame mỗi submap:** feature chỉ được tính ở `agent.py:169` và `:196`, và DB chỉ lưu `keyframe_ids[:1]`. Các keyframe giữa submap (mỗi 5 frame) có ảnh trong `mapper.keyframes` nhưng không bao giờ được đưa vào DINOv2. B3 lấy thêm 5 view chính là sửa chỗ này.
- **Ngưỡng cos > 0,825:** FAISS `IndexFlatL2` trả về khoảng cách L2 bình phương. Với vector đơn vị, ‖a−b‖² = 2 − 2cos, nên `feature_dist_threshold: .35` (config dòng 40) tương đương cos > 0,825. Ngưỡng này cố định cho mọi scene; cấu hình NetVLAD bị comment ở dòng 33-36 dùng 0,8.

### B3. Những điểm trong code dễ bỏ sót

1. **Loop detection chạy offline, một lần.** Vòng `while True` ở `magic_slam.py:130-142` nhận submap của mọi agent rồi `break`. Paper mô tả server xử lý submap khi agent gửi lên, nhưng bản phát hành chỉ tối ưu pose graph sau khi mọi agent chạy xong.
2. **Không có đăng ký toàn cục.** Paper viết FPFH + RANSAC rồi ICP; code chỉ có ICP (`magic_slam_utils.py:167-172`) khởi tạo từ pose tracking. ICP với ngưỡng 5 mm chỉ hội tụ khi pose ban đầu đã gần đúng.
3. **Pose đầu của mọi agent là ground truth.** `agent.py` khởi tạo bản đồ bằng `gt_c2ws[0]`, và `pose_graph_adapter.py:121-123` cố định đỉnh đầu của mỗi agent (comment ở dòng 13-14 nói rõ “since they are ground-truth”). Mọi agent dùng chung hệ toạ độ thế giới ngay từ đầu, nên loop inter-agent chỉ cần sửa trôi chứ không phải giải bài toán căn chỉnh hai bản đồ lạ. Đây là lý do pose khởi tạo ở bước 11 dùng được.
4. **Ngưỡng RMSE 0,1 không bao giờ loại cặp nào.** Inlier RMSE chỉ tính trên các cặp điểm cách nhau dưới 0,005 m, nên luôn nhỏ hơn 0,005. Trong thực tế chỉ ngưỡng fitness > 0,5 có tác dụng.
5. **Intra-agent cho phép khớp submap liền kề.** Với `time_threshold: 0`, điều kiện ở dòng 86 nhận mọi submap trước đó, kể cả submap ngay trước. Paper nói cạnh loop nối các submap không liền kề; code không chặn điều này, nên một cạnh loop có thể trùng với cạnh odometry. Benchmark của mình dùng `--intra-gap 2` nên khác code ở điểm này.
6. **Inter-agent một chiều, top-1 trên toàn DB.** Với 2 agent, chỉ submap của agent 1 hỏi DB của agent 0. Top-1 trên toàn DB nghĩa là mỗi submap có tối đa 1 ứng viên inter-agent, dù thực tế có thể trùng với vài submap.
7. **Information matrix bằng 1 cho mọi cạnh** (`pose_graph_adapter.py:36-53`). Cạnh loop sai được tin ngang cạnh odometry; không có kernel robust hay PCM. Một cặp sai lọt qua ICP sẽ kéo cả đồ thị.
8. **Point cloud dùng để đăng ký là của một frame.** `agent.py:145` lưu point cloud của frame đầu submap theo hệ toạ độ camera. Hai submap chỉ đăng ký được khi hai frame đầu nhìn chung một vùng, nên mô tả bằng frame đầu ở bước tìm kiếm và đăng ký ở bước xác minh nhất quán với nhau.

### B4. Gợi ý sửa theo thứ tự chi phí

| Sửa | Chỗ trong code | Bằng chứng |
| --- | --- | --- |
| Bỏ center crop, resize cạnh ngắn 224 (hoặc 322) giữ tỉ lệ | `feature_extractors.py:44` | B1: AP Replica 0,72 → 0,81; Aria không đổi |
| Nâng ngưỡng lên cos > 0,9, hoặc ngưỡng động kiểu LoopSplat | config dòng 40 | Cặp sai trên Replica 48 → 6; Aria room0 13 → 2 |
| Thêm keyframe mỗi submap, lấy độ giống lớn nhất | `agent.py:196`, `loop_detector.py:110, 132, 139` | B3 tốt nhất trên Aria room0 (AP 0,786) |
| Lấy top-3 rồi để ICP chọn | config dòng 43 | Tăng recall, ICP lọc cặp sai |
| Chặn submap liền kề trong intra-agent | config dòng 42 (`time_threshold: 1`) | Theo đúng mô tả của paper |
| Kernel robust hoặc PCM trong pose graph | `pose_graph_adapter.py` | Chống cặp sai còn lọt |
| Thay dinov2-small bằng MegaLoc hoặc SALAD | `feature_extractors.py` | Mục A4; cần đo lại trên Replica và Aria |

