# CTC-WS+ : cải tiến CTC-based Word Spotter bằng bộ lọc "stem / insertion guard"

Phần cải tiến (20% điểm) cho CTC-WS (Andrusenko et al., Interspeech 2024, [arXiv 2406.07096](https://arxiv.org/abs/2406.07096)).
Không train lại: giữ nguyên model âm học `stt_en_fastconformer_ctc_large`, giữ nguyên `run_word_spotter` và `merge_alignment_with_ws_hyps` chính thức của NeMo v3.0.0
(commit `fd6a877`). Code thêm vào nằm trong `ctcws_plus.py` (hàm `verify`). Số liệu là `\ours{}`; không có số nào trong file này lấy từ bài báo.

## 1. Vấn đề rút ra từ ablation

Ablation E1–E9 (`ablation_ws_ctc.md`) cho thấy CTC-WS giảm B-WER nhưng làm **WER tổng tăng** khi danh sách lớn (4.1–4.5% so với 2.07% không biasing trên test-clean),
vì có hơn 1400 báo động giả. Recall không phải là điểm nghẽn (rare-word hit rate đã 0.97); điểm nghẽn là precision.

Để biết báo động giả là gì, tôi phân loại toàn bộ báo động giả của CTC-WS mặc định (`cs=3, ali=0.6`) trên test-clean (32 speaker đánh giá, N=1000), file `results_plus/fa_taxonomy.txt`:

| Loại | Số lần | Ví dụ (từ greedy → từ được chèn) |
|---|---|---|
| Biến thể hình thái / tiền tố | 508 (44%) | coast→coasts, wandering→wander, blessing→blessings |
| Chèn từ vào chỗ greedy không có từ nào | 324 (28%) | ∅→mo, ∅→ex, ∅→w, ∅→pro |
| Thay thế khác | 309 (27%) | sleep→sleeve, celebrated→celebration |
| Chỉ khác dấu nháy | 14 (1%) | hearts→heart's |

Nguyên nhân cơ học: bộ spotter coi một từ là "bắt được" ngay khi đường đi chạm trạng thái kết thúc của từ đó trong đồ thị ngữ cảnh, và điều kiện chấp nhận (điểm từ ≥ điểm từ greedy chồng lên) có thêm thưởng `context_score` theo từng token.
Vì vậy một từ hiếm là tiền tố hoặc biến thể của từ đúng ("wander" của "wandering") dễ thắng, và các từ-mảnh ngắn trong danh sách ("mo", "ex") chèn vào được.
Hai cơ chế này không bị bộ lọc căn chỉnh CTC của bài báo chặn.

## 2. Phương pháp CTC-WS+

Hậu lọc các từ spotter tìm được, trước bước merge (`verify` trong `ctcws_plus.py`). Với mỗi từ spotter `h`, lấy các từ greedy chồng lên nó theo thời gian (căn chỉnh CTC của NeMo), rồi:

1. **insertion guard (`no_ins`)**: nếu không có từ greedy nào chồng lên `h` thì bỏ `h`.
2. **stem guard (`stem_guard`)**: nếu `h` và chuỗi từ greedy bị thay là biến thể tiền tố của nhau (bỏ dấu nháy; một chuỗi là tiền tố của chuỗi kia, và không bằng nhau) thì giữ từ greedy.

Tham số chọn trên nhóm tune (8 speaker, mục 3): `context_score=2.0`, `ctc_ali_token_weight=1.0`, `beam_threshold=5.0`. Không có tham số mới phải huấn luyện.

Thử nghiệm phụ: **candidate retrieval (HGF)**: mỗi câu chỉ giữ từ danh sách có độ giống (Indel ratio, `rapidfuzz`) ≥ 80 (từ dài) / 100 (từ ≤ 5 ký tự) với một cụm 1–3 từ liên tiếp của giả thuyết greedy, rồi chạy spotter trên danh sách nhỏ đó (trung bình 11–22 từ/câu thay vì 5000–14000).
Kết quả: xem mục 4, HGF **không** cải thiện thêm.

## 3. Quy trình đánh giá (để không chỉnh tham số trên tập báo cáo)

- Repo is21 chỉ có danh sách cho test-clean/test-other. Test-clean được chia theo speaker: **nhóm tune = mỗi speaker thứ 5 (8 speaker, 509 câu)**, **nhóm đánh giá = 32 speaker còn lại (2111 câu)**. Test-other (2939 câu) **chưa từng dùng để chỉnh**.
- Tham số của mọi hệ thống chọn trên nhóm tune theo quy tắc "WER thấp nhất, hòa thì B-WER thấp hơn" (`results_plus/tune*.csv`).
- Danh sách = mọi từ hiếm trong tập (như E1) + N từ gây nhiễu (N = 0, 1000, 5000, 10000), một danh sách chung, giống baseline. Danh sách chứa từ đích lấy từ transcript, nên B-WER tuyệt đối lạc quan, nhưng cả baseline lẫn CTC-WS+ dùng cùng danh sách.
- Chấm bằng `score.py` của is21 (WER / B-WER / U-WER); báo động giả = từ trong danh sách xuất hiện ở hypothesis mà không có ở reference của câu đó.

## 4. Kết quả (`results_plus/tables.md`, N=1000)

| Hệ thống | test-clean WER | B-WER | báo động giả | test-other WER | B-WER | báo động giả |
|---|---|---|---|---|---|---|
| greedy CTC (không biasing) | 2.23 | 9.96 | 31 | 4.24 | 19.59 | 65 |
| CTC-WS mặc định (`cs=3, ali=0.6`) | 4.38 | 3.41 | 1214 | 6.46 | 7.48 | 2039 |
| CTC-WS chỉnh tốt nhất trên nhóm tune (`cs=1, ali=1.0`) | 2.33 | 9.62 | 53 | 4.25 | 18.56 | 103 |
| + chỉ candidate retrieval | 2.08 | 5.83 | 129 | 3.94 | 13.93 | 194 |
| **CTC-WS+ (stem + insertion guard)** | **1.92** | 5.77 | 68 | **3.62** | 11.61 | 185 |
| + cả hai (retrieval + guard) | 1.97 | 6.08 | 71 | 3.80 | 13.78 | 124 |

Độ nhạy theo kích thước danh sách (WER, N = 0 / 1000 / 5000 / 10000): test-clean CTC-WS mặc định 4.24 / 4.38 / 4.50 / 4.68, CTC-WS+ 1.92 / 1.92 / 1.94 / 1.96. test-other: 6.36 → 6.92 so với 3.59 → 3.66.

Kiểm định bootstrap theo cặp (1000 lần, theo câu, `results_plus/bootstrap_wer.txt`), chênh WER (hệ thống khác trừ CTC-WS+, điểm phần trăm), khoảng tin cậy 95%:

| So với | test-clean | test-other |
|---|---|---|
| CTC-WS mặc định | 2.46 [2.29, 2.63] | 2.83 [2.66, 3.00] |
| CTC-WS chỉnh tốt nhất | 0.41 [0.32, 0.50] | 0.62 [0.53, 0.72] |
| greedy | 0.31 [0.21, 0.41] | 0.61 [0.51, 0.72] |

Mọi khoảng đều không chứa 0. Báo động giả của CTC-WS mặc định giảm từ 1155 xuống 66 (test-clean, N=1000), còn lại chủ yếu là thay thế khác (`fa_taxonomy.txt`).

Đường biên WER theo B-WER (`results_plus/figures/frontier_wer_vs_bwer.png`, quét `cs` ∈ {1…5}, `ali` ∈ {0.6, 1.0}): CTC-WS+ nằm dưới CTC-WS chính thức ở mọi điểm vận hành có B-WER ≳ 4.3 (test-clean) và ≳ 8.6 (test-other); ở phía B-WER thấp hơn các ngưỡng đó chỉ bản chính thức có điểm vận hành, với WER cao hơn nhiều.
Ví dụ cùng WER ≈ 2.5 trên test-clean, CTC-WS+ đạt B-WER ≈ 4.3 so với ≈ 5.2 của bản chính thức.

## 5. Nhận xét và hạn chế (nói thẳng)

- **CTC-WS+ tốt hơn CTC-WS về WER tổng, có ý nghĩa thống kê, ở mọi kích thước danh sách và trên cả tập nhiễu**, và là cấu hình duy nhất ở đây vừa có WER thấp hơn greedy vừa có B-WER thấp hơn nhiều so với greedy.
- **Không tốt hơn ở mọi chỉ số.** B-WER của CTC-WS+ (5.8 trên test-clean) cao hơn bản mặc định (3.4), vì bản mặc định đổi lấy B-WER thấp bằng WER tổng cao gấp đôi. Phía B-WER rất thấp (≲ 4.3) bản chính thức vẫn đạt được còn CTC-WS+ thì không, vì `stem_guard` loại luôn một số biến thể hình thái đúng.
- **Candidate retrieval không giúp ích.** Nó làm danh sách nhỏ đi hàng trăm lần nhưng WER không tốt hơn guard đơn thuần (test-clean 1.97 so với 1.92; test-other 3.80 so với 3.62) và mất recall từ hiếm (96% ở test-clean), vì giả thuyết greedy trong tiếng ồn không đủ tin cậy để làm bộ lọc. Đây là kết quả âm, giữ lại như một thí nghiệm đã thử.
- Ngưỡng điểm mềm thay cho loại cứng ở stem guard (`d_ext`, `d_trunc`, `results_plus/tune4.csv`) không cải thiện rõ trên nhóm tune; giữ quy tắc cứng cho đơn giản.
- `stem_guard` dựa trên quan hệ tiền tố của chuỗi chữ cái nên đặc thù cho tiếng Anh. Chỉ thử với một model, trên LibriSpeech; nhóm tune chỉ có 8 speaker (khoảng 200 từ hiếm) nên chênh lệch B-WER nhỏ ở bước chọn tham số là nhiễu.
- Chưa so sánh với phương pháp có huấn luyện (BR-ASR, PARCO, …); đây là cải tiến không cần huấn luyện, nên không so được trực tiếp.

## 6. Chạy lại

```bash
bash setup_env.sh work && work/venv/bin/pip install rapidfuzz        # GPU cần cho bước lấy logprob
work/venv/bin/python ctcws_plus.py --work work --out results_plus --configs configs_eval.json
work/venv/bin/python ctcws_plus.py --work work --out results_plus --configs configs_frontier.json
python make_report_plus.py results_plus        # cần pandas, matplotlib, tabulate
```

Cấu hình: `configs_tune.json`, `configs_tune2.json`, `configs_tune3.json`, `configs_tune4.json` (chọn tham số), `configs_eval.json`, `configs_eval_other.json` (đánh giá), `configs_frontier.json` (đường biên).
Mỗi lần chạy (một cấu hình) mất vài giây sau khi cache logprob đã có (lần đầu cho mỗi tập mất khoảng 1 phút trên GPU). `analyze_fa.py` và `bootstrap_wer.py` đọc `runs/eval/*/preds.json` trên máy đã chạy; các file preds không được commit (nặng).

Lưu ý khi chạy trên molab: sandbox có thể bị tắt, nên tải CSV về ngay sau mỗi bước.
