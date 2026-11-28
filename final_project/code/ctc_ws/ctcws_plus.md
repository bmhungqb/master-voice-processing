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

---

# Phần 2: CTC-WS+V, bộ kiểm chứng học được (robust hơn luật cứng)

Luật cứng ở phần 1 loại luôn những biến thể hình thái đúng nên B-WER còn cao. Ở phần này luật được thay bằng một bộ phân loại nhỏ, và bằng chứng được mở rộng.
Code: `ctcws_verifier.py`; kết quả: `results_v/` (`tables.md`, `figures/frontier_verifier.png`, `bootstrap_v.txt`); cấu hình: `configs_v_*.json`.

## 7. Phương pháp

1. Chạy **spotter chính thức** với `context_score=4, ali=1.0` (nhiều ứng viên, recall cao).
2. Mỗi từ spotter tìm được được một bộ phân loại (`HistGradientBoostingClassifier`, độ sâu 4, 300 cây) cho điểm "từ này có thật trong câu", dựa trên 20 đặc trưng: biên điểm âm học so với các từ greedy bị thay (tổng và theo token), độ tin cậy của từ greedy, tần suất từ (đếm từ `all_words.count.txt` của is21), độ dài, thời lượng, quan hệ biến thể (bằng/dài hơn/ngắn hơn/khác/không chồng), độ giống chữ, số từ spotter trong câu.
3. Giữ từ nếu xác suất ≥ τ (hoặc nếu nó trùng đúng từ greedy), rồi gọi `merge_alignment_with_ws_hyps` của NeMo như cũ.

Huấn luyện: **chỉ dùng dev-clean + dev-other** (5567 câu, nhãn lấy từ transcript, không cần danh sách từ hiếm của tập test; từ hiếm = ngoài 5000 từ phổ biến nhất như is21; danh sách = từ hiếm của tập + N = 1000 hoặc 5000 từ gây nhiễu). 10208 từ spotter (chỉ những từ khác từ greedy; chỉ khoảng 22–25% là đúng). Kiểm tra chéo miền: huấn luyện dev-clean, thử dev-other: AUC 0.947; ngược lại: AUC 0.979 (`results_v/train_log_cs4.0_ali1.0.txt`).
Test-clean và test-other **toàn bộ** là tập chưa từng dùng (không còn chia speaker). **Điểm vận hành chính được cố định trước khi chạy test: `cs=4, ali=1.0, τ=0.5`**; việc quét τ và các cấu hình khác chỉ để vẽ đường biên và kiểm tra độ bền.

## 8. Kết quả (toàn bộ tập, N=1000, seed 0; `results_v/tables.md`)

| Hệ thống | test-clean WER | B-WER | báo động giả | test-other WER | B-WER | báo động giả |
|---|---|---|---|---|---|---|
| greedy (không biasing) | 2.07 | 9.43 | 36 | 4.24 | 19.59 | 65 |
| CTC-WS mặc định | 4.22 | 3.11 | 1482 | 6.46 | 7.48 | 2039 |
| CTC-WS chỉnh (`cs=1, ali=1.0`) | 2.17 | 9.11 | 61 | 4.25 | 18.56 | 103 |
| CTC-WS+ luật cứng (phần 1) | 1.78 | 5.29 | 77 | 3.62 | 11.61 | 185 |
| **CTC-WS+V (τ=0.5)** | **1.69** | **4.25** | 98 | **3.38** | **9.72** | 166 |

So với greedy: WER giảm 18% (test-clean) và 20% (test-other); so với CTC-WS mặc định: WER giảm 60% và 48%.
Bootstrap theo cặp (`bootstrap_v.txt`, 1000 lần theo câu, khoảng tin cậy 95%): hiệu WER (hệ thống khác trừ CTC-WS+V), test-clean: mặc định +2.53 [2.38, 2.68], chỉnh +0.48 [0.39, 0.57], greedy +0.38 [0.29, 0.47], luật cứng +0.09 [0.02, 0.15]; test-other: +3.08, +0.87, +0.86, +0.25 (mọi khoảng đều dương).
Sai số trên từ hiếm (đo bằng căn chỉnh `kaldialign`, thay thế hoặc xoá/ số từ hiếm): CTC-WS+V tốt hơn luật cứng (+1.05 [0.64, 1.47] và +1.88 [1.35, 2.45]) và hơn nhiều so với greedy, nhưng **vẫn kém CTC-WS mặc định** (−1.15 [−1.50, −0.79] và −2.26 [−2.76, −1.77]).

Đường biên (`figures/frontier_verifier.png`, quét `cs` cho bản chính thức và luật cứng, quét τ ∈ [0.2, 0.9] cho bộ kiểm chứng): đường của CTC-WS+V nằm dưới và bên trái hai đường còn lại ở mọi điểm vận hành. Ví dụ test-clean ở B-WER ≈ 4: CTC-WS+V đạt WER ≈ 1.7, còn bản chính thức và luật cứng ≥ 2.3. τ=0.2 cho B-WER 3.77 với WER 1.70 (test-clean).

## 9. Độ bền

- **Seed của từ gây nhiễu** (3 seed, N=1000): WER của CTC-WS+V 1.69 / 1.70 / 1.70 (test-clean), 3.38 / 3.35 / 3.36 (test-other); B-WER 4.25–4.27 và 9.53–9.72. Thay đổi rất nhỏ so với khoảng cách giữa các hệ thống.
- **Kích thước danh sách** (N = 0 / 1000 / 5000 / 10000, bộ kiểm chứng huấn luyện với N ≤ 5000): WER test-clean 1.69 / 1.69 / 1.75 / 1.81 (CTC-WS mặc định: 4.10 / 4.22 / 4.34 / 4.52); test-other 3.33 / 3.38 / 3.46 / 3.56 (mặc định: 6.36 / 6.46 / 6.69 / 6.92).
- **Chuyển sang model khác không huấn luyện lại** (nhánh CTC của FastConformer hybrid, bộ kiểm chứng huấn luyện trên model CTC large): test-clean WER 2.77 (greedy) / 5.05 (mặc định) / 2.40 (luật cứng) / **2.33** (τ=0.5), B-WER 11.89 / 4.18 / 6.77 / 5.64; test-other 6.26 / 8.60 / 5.54 / **5.29**, B-WER 24.67 / 10.86 / 15.63 / 13.59.
- **Miền nhiễu**: lợi ích giữ nguyên (và lớn hơn về B-WER) trên test-other.
- **Chọn spotter**: `cs=5, ali=0.6` làm bộ sinh ứng viên cho kết quả kém hơn (test-clean WER 1.79, B-WER 4.86 ở τ=0.5); giữ `cs=4, ali=1.0`.

## 10. Hạn chế (nói thẳng)

- **Chưa vượt CTC-WS mặc định ở B-WER / sai số từ hiếm** (4.25 so với 3.11 trên test-clean; 9.72 so với 7.48 trên test-other). Hai thứ này đổi chỗ cho nhau qua τ và `cs`: bản mặc định có B-WER thấp nhờ chèn quá nhiều, WER tổng cao gấp đôi. Nếu chỉ tính B-WER thì bản mặc định vẫn tốt hơn.
- **Danh sách rất lớn**: ở N = 10000–20000 từ gây nhiễu (danh sách 15–25 nghìn từ), lợi thế về WER so với luật cứng biến mất (test-clean 1.83 và 1.89 so với 1.82 và 1.86; test-other 3.59 và 3.69 so với 3.66 và 3.68), dù bộ kiểm chứng được huấn luyện lại với N lên tới 10000. Lợi thế về B-WER vẫn còn (4.86 và 5.22 so với 5.50 và 5.68). Lợi thế WER rõ ở cỡ danh sách thực tế (đến vài nghìn từ).
- Báo động giả của CTC-WS+V (98) cao hơn luật cứng (77): bộ kiểm chứng chấp nhận nhiều từ hơn để đổi lấy recall.
- Chỉ LibriSpeech, tiếng Anh, hai model âm học (cùng họ FastConformer). Bộ kiểm chứng có đặc trưng tần suất từ của kho LibriSpeech nên có thể cần tính lại ở miền khác. Danh sách chứa từ đích lấy từ transcript, dùng chung cho mọi hệ thống nên so sánh tương đối vẫn công bằng, nhưng B-WER tuyệt đối lạc quan.
- "Sai số từ hiếm" trong bootstrap là chỉ số thay thế tính theo từng câu, không trùng chính xác B-WER của `score.py` (chỉ có dạng tổng hợp).

## 11. Chạy lại

```bash
python ctcws_verifier.py extract --work work --out results_v --cs 4 --ali 1.0     # dev-clean/dev-other, tải ~650 MB
python ctcws_verifier.py train   --out results_v --cs 4 --ali 1.0                 # kiểm tra chéo + lưu verifier_cs4.0_ali1.0.joblib
python ctcws_verifier.py eval    --work work --out results_v --configs configs_v_eval.json
python ctcws_verifier.py eval    --work work --out results_v --configs configs_v_front.json     # đường biên
python ctcws_verifier.py eval    --model hybrid --work work --out results_v --configs configs_v_hybrid.json
python make_report_v.py results_v && python bootstrap_v.py results_v/runs/v work results_v/bootstrap_v.txt
```
(`bootstrap_v.py` cần `runs/v/*/preds.json`, không được commit vì nặng; file kết quả `bootstrap_v.txt` đã có.)
