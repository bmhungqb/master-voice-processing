# Hướng dẫn chạy ablation CTC-WS

Ablation cho CTC-based Word Spotter (Interspeech 2024) trên LibriSpeech. Toàn bộ việc giải mã do **script chính thức của NeMo**
(`scripts/asr_context_biasing/eval_greedy_decoding_with_context_biasing.py`, tag `v3.0.0`) thực hiện. `ablation.py` chỉ dựng manifest và
danh sách từ bias, gọi script đó, rồi chấm điểm. Không train lại, chỉ inference.

## 1. Yêu cầu

| Mục | Giá trị |
|---|---|
| GPU | Nên có CUDA (đã chạy trên molab, RTX PRO 6000). Máy chỉ có CPU vẫn chạy được với `--device cpu` nhưng rất chậm (chưa chạy thử đầy đủ) |
| Python | 3.11 (`setup_env.sh` tự tạo venv bằng `uv`) |
| Đĩa | khoảng 3 GB cho `work/` (NeMo, venv, LibriSpeech test-clean 346 MB, test-other 328 MB) và 1–2 GB cho `runs/` |
| Mạng | cần để tải NeMo, model từ Hugging Face, LibriSpeech (openslr.org) và danh sách từ is21 (GitHub) |

## 2. Cài môi trường

Chạy trong thư mục `final_project/code/ctc_ws/`:

```bash
bash setup_env.sh work                         # GPU CUDA 12.8 (mặc định, dùng được cho T4 và Blackwell)
CUDA_INDEX=cpu-default bash setup_env.sh work  # máy chỉ có CPU (macOS / không GPU)
```

Script sẽ: clone `NVIDIA/NeMo` tag `v3.0.0` vào `work/NeMo`, tạo `work/venv` (Python 3.11), cài torch và `nemo_toolkit[asr]==3.0.0`
cùng `kaldialign`, `scikit-learn`, `librosa`. Cuối cùng in ra phiên bản và ghi commit vào `work/NeMo.commit`.

Kiểm tra: dòng cuối phải là `OK: NeMo v3.0.0 at fd6a877...`.

## 3. Chạy ablation

```bash
work/venv/bin/python ablation.py --work work --out results_ablation --device cuda --exp size
```

Tham số:

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--work` | thư mục chứa `venv/`, `NeMo/` và dữ liệu tải về | `work` |
| `--out` | thư mục kết quả | `results_ablation` |
| `--exp` | một hoặc nhiều thí nghiệm, hoặc `all` | `size` |
| `--limit` | chỉ dùng N câu đầu của tập test (0 = toàn bộ) | `0` |
| `--seed` | seed chọn từ gây nhiễu (distractor) | `0` |
| `--device` | `cuda` hoặc `cpu` | `cuda` |

Lần chạy đầu tự tải dữ liệu. Nên chạy thử nhanh trước: `--exp size --limit 300` (khoảng 3 phút trên GPU).

Chạy tất cả theo thứ tự nên dùng (các thí nghiệm nhanh trước, các thí nghiệm theo speaker lâu nhất để cuối):

```bash
work/venv/bin/python ablation.py --work work --out results_ablation --device cuda \
  --exp size grid grid_size minlen targets model other scope scope_grid
```

Chạy nền và ghi log (khuyến nghị cho phiên dài):

```bash
nohup work/venv/bin/python ablation.py --work work --out results_ablation --device cuda \
  --exp size grid grid_size minlen targets model other scope scope_grid > ablation.log 2>&1 &
tail -f ablation.log
```

## 4. Các thí nghiệm

Tất cả dùng model `stt_en_fastconformer_ctc_large` và tham số mặc định `beam_threshold=5.0`, `context_score=3.0`,
`ctc_ali_token_weight=0.6`, trừ khi ghi khác. Tập: LibriSpeech test-clean (2620 câu) trừ E7.

Danh sách bias = các từ hiếm xuất hiện trong tập đánh giá (target) + N từ gây nhiễu lấy ngẫu nhiên từ `all_rare_words.txt` của is21.
Danh sách gây nhiễu là lồng nhau (list N=100 là tập con của N=500, ...).

| Mã | `--exp` | Biến thay đổi | Giá trị |
|---|---|---|---|
| E1 | `size` | số từ gây nhiễu, **một danh sách chung** cho cả tập | no biasing, 0, 100, 500, 1000, 2000, 5000, 10000 |
| E2 | `grid` | `context_score` × `ctc_ali_token_weight` (N=1000); riêng `beam_threshold` | cs 1–6, ali 0/0.3/0.6/1.0; beam 2/3/4/5/7/9 |
| E3 | `grid_size` | cs × ali ở các cỡ danh sách khác nhau | N = 0, 1000, 5000 |
| E4 | `minlen` | độ dài tối thiểu của từ trong danh sách (N=1000) | 1, 3, 5, 7 ký tự |
| E5 | `targets` | thành phần danh sách: chỉ từ nhiễu hay có cả target | 2 cấu hình |
| E6 | `model` | model âm học: CTC large và Hybrid streaming (nhánh CTC) | N = 0, 1000; có và không biasing |
| E7 | `other` | tập test-other (ồn hơn) | no biasing, N = 0, 100, 1000, 5000 |
| E8 | `scope` | **một danh sách cho mỗi speaker** (40 speaker), gần với cách đánh giá của bài báo hơn | no biasing, N = 0, 100, 1000, 5000 |
| E9 | `scope_grid` | `context_score` với danh sách theo speaker (N=1000) | cs = 1, 2, 4, 5 |

Ghi chú về E1 và E8: script chính thức chỉ nhận một context file mỗi lần chạy. E1 dùng một danh sách chung cho cả tập (nhiều báo động giả).
E8 chạy script riêng cho từng speaker rồi gộp kết quả, nên mất nhiều thời gian hơn (khoảng 10 phút mỗi cấu hình trên GPU mạnh).

## 5. Kết quả

```
results_ablation/
├── size.csv  grid.csv  grid_size.csv  minlen.csv  targets.csv  model.csv  other.csv  scope.csv  scope_grid.csv
└── runs/<exp>/<tên cấu hình>/
    ├── context.txt                 # danh sách bias đã dùng
    ├── run.log                     # log của script NeMo
    ├── preds_out_manifest_*.json   # dự đoán (reference + pred_text)
    └── preds_out_manifest_*.hyp.tsv
```

Các cột chính trong CSV:

| Cột | Ý nghĩa |
|---|---|
| `WER`, `CER` | từ script NeMo (theo %); với E8/E9 `WER` lấy từ `score.py` của is21 |
| `WER_is21`, `B_WER_is21`, `U_WER_is21` | WER toàn bộ, WER trên từ hiếm (B-WER), WER trên các từ còn lại (U-WER), từ `score.py` của is21 |
| `precision`, `recall`, `f1` | F-score của các từ trong danh sách, từ script NeMo (không có ở E8/E9) |
| `rare_hit_rate` | tỉ lệ lần xuất hiện từ hiếm trong reference mà hypothesis cũng có (so khớp multiset theo câu) |
| `false_alarms`, `FA_per_1k_words` | số từ trong danh sách bias xuất hiện trong hypothesis nhưng không có trong reference của câu đó |
| `list_size`, `distractors`, `min_len` | cỡ danh sách, số từ nhiễu, độ dài từ tối thiểu |
| `sec_script` | thời gian chạy của script cho cấu hình đó (giây, gồm cả nạp model) |

## 6. Tạo bảng và biểu đồ

```bash
work/venv/bin/python -m pip install matplotlib tabulate pandas   # hoặc: uv pip install --python work/venv/bin/python matplotlib tabulate pandas
work/venv/bin/python make_report.py results_ablation
```

Tạo ra `results_ablation/tables.md` (một bảng cho mỗi thí nghiệm) và `results_ablation/figures/*.png`
(`e1_size_global.png`, `e8_size_speaker.png`, `e8_scope_compare.png`, `e2_heatmap_WER_is21.png`, `e2_heatmap_false_alarms.png`).
`make_report.py` bỏ qua thí nghiệm nào chưa có CSV.

## 7. Chạy trên molab / Colab (lưu ý)

- Sandbox molab **có thể bị tắt** sau vài giờ (HTTP 410 "sandbox terminated") và mất toàn bộ file. Tải kết quả về máy ngay sau mỗi thí nghiệm, đừng chờ chạy hết.
- Khi tải file qua `execute-code.sh`, chỉ lấy file nhỏ (các `*.csv`, `tables.md`, `figures/*.png`). Gói cả thư mục `runs/` (hàng trăm MB log) rồi in base64 sẽ treo kết nối.
- Chạy ablation bằng `nohup` hoặc `subprocess.Popen(..., start_new_session=True)` để tiến trình không chết khi cell kết thúc.
- Thứ tự `--exp` ở trên đặt các thí nghiệm nhanh trước để có kết quả sớm; E8 và E9 mất nhiều giờ nhất.

## 8. Thời gian ước tính (GPU mạnh, 20 CPU)

| Việc | Thời gian |
|---|---|
| Cài môi trường | 5–10 phút |
| Tải LibriSpeech test-clean (và test-other cho E7) | vài phút |
| E1 `size` | khoảng 2 phút |
| E8 `scope` (5 cấu hình) | khoảng 50 phút |
| E9 `scope_grid` (4 cấu hình) | khoảng 40 phút |
| Cả bộ | khoảng 1,5–2 giờ |

Số liệu thời gian lấy từ lần chạy trước trên molab; các thí nghiệm E2–E7 chưa có số đo riêng.

## 9. Lưu ý khi đọc kết quả

- Số liệu của nhóm tự chạy là `\ours{}`; số trong bài báo là `\authorrep{}`. Không trộn hai loại.
- Phép đo B-WER/U-WER dùng định nghĩa của `score.py` (is21): từ hiếm = từ hiếm trong reference của từng câu.
- Với E1, danh sách chung lớn gây nhiều báo động giả nên WER toàn bộ tăng dù B-WER giảm. Đây là hệ quả của thiết kế một danh sách chung, không nhất thiết là lỗi của phương pháp; E8 (danh sách theo speaker) dùng để so sánh.
- Tập con (`--limit`) cho số liệu chỉ để thử nhanh; không dùng làm kết quả cuối trong báo cáo.
- Kết quả đầy đủ (E1–E9) đã chạy lại trên molab ngày 27/11/2026 và tải về `results_ablation/` (CSV, `tables.md`, `figures/`). `PARTIAL_from_logs.md` chỉ còn để đối chiếu; các số trong đó khớp với lần chạy mới.
