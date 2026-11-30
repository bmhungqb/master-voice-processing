# CTC-WS+ : cải tiến CTC-based Word Spotter bằng bộ lọc "stem / insertion guard"

> **Kết quả cuối cùng ở Phần 3 (CTC-WS+VR, mục 12–19).** Với τ chọn trên dev, hệ thống tốt hơn CTC-WS mặc định ở cả WER lẫn B-WER trên test-clean (1.94 / 2.79 so với 4.22 / 3.11) và test-other (3.67 / 6.77 so với 6.46 / 7.48), có ý nghĩa thống kê và bền qua seed, kích thước danh sách và model âm học. Phần 1–2 là các bước trung gian.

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
work/venv/bin/python ctcws_plus.py --work work --out results_plus --configs configs/configs_eval.json
work/venv/bin/python ctcws_plus.py --work work --out results_plus --configs configs/configs_frontier.json
python make_report_plus.py results_plus        # cần pandas, matplotlib, tabulate
```

Cấu hình: `configs/configs_tune.json`, `configs/configs_tune2.json`, `configs/configs_tune3.json`, `configs/configs_tune4.json` (chọn tham số), `configs/configs_eval.json`, `configs/configs_eval_other.json` (đánh giá), `configs/configs_frontier.json` (đường biên).
Mỗi lần chạy (một cấu hình) mất vài giây sau khi cache logprob đã có (lần đầu cho mỗi tập mất khoảng 1 phút trên GPU). Phân loại lỗi và bootstrap: `python analyze_fa.py --work work --runs results_plus/runs/eval test-clean_N1000_base_default ...` và `python bootstrap_wer.py results_plus/runs/eval`; chúng đọc `results_plus/runs/eval/*/preds.json` trên máy đã chạy (các file preds không được commit vì nặng).

Lưu ý khi chạy trên molab: sandbox có thể bị tắt, nên tải CSV về ngay sau mỗi bước.

---

# Phần 2: CTC-WS+V, bộ kiểm chứng học được (robust hơn luật cứng)

Luật cứng ở phần 1 loại luôn những biến thể hình thái đúng nên B-WER còn cao. Ở phần này luật được thay bằng một bộ phân loại nhỏ, và bằng chứng được mở rộng.
Code: `ctcws_verifier.py`; kết quả: `results_v/` (`tables.md`, `figures/frontier_verifier.png`, `bootstrap_v.txt`); cấu hình: `configs/configs_v_*.json`.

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
python ctcws_verifier.py eval    --work work --out results_v --configs configs/configs_v_eval.json
python ctcws_verifier.py eval    --work work --out results_v --configs configs/configs_v_front.json     # đường biên
python ctcws_verifier.py eval    --model hybrid --work work --out results_v --configs configs/configs_v_hybrid.json
python make_report_v.py results_v && python bootstrap_v.py results_v/runs/v work results_v/bootstrap_v.txt
```
(`bootstrap_v.py` cần `runs/v/*/preds.json`, không được commit vì nặng; file kết quả `bootstrap_v.txt` đã có.)

---

# Phần 3: CTC-WS+VR, kiểm chứng trước rồi mới chọn (verify-then-resolve)

Mục tiêu của phần này: một hệ thống tốt hơn CTC-WS mặc định ở **cả** WER lẫn B-WER, trên cả test-clean và test-other, với điểm vận hành chọn trên dev, có kiểm định thống kê và kiểm tra độ bền. Kết quả: `results_vr/tables.md`, `results_vr/figures/frontier_vr.png`.

## 12. Phân tích: vì sao CTC-WS+V chưa thắng được B-WER

1. **Đo trần bằng oracle.** Thay bộ kiểm chứng bằng nhãn thật (giữ một từ spotter tìm được khi và chỉ khi nó có trong câu tham chiếu). Kết quả cho thấy chỗ nghẽn là bộ kiểm chứng chứ không phải spotter: oracle đạt WER 1.51 / B-WER 3.04 (test-clean) và 3.09 / 7.36 (test-other), tức là thắng CTC-WS mặc định (4.22 / 3.11 và 6.46 / 7.48) ở cả hai chỉ số.
2. **Thêm bằng chứng âm học (v2).** Thêm log-likelihood CTC tính tổng trên mọi alignment (full-sum, dùng `ctc_loss`) của từ trong danh sách và của các từ greedy trên cùng một cửa sổ khung. AUC chỉ tăng từ 0.947 lên 0.948 và từ 0.979 lên 0.982. Các điểm số của spotter đã chứa gần hết thông tin âm học.
3. **Thêm ngữ cảnh ngôn ngữ (v3).** Báo động giả chủ yếu là biến thể hình thái (wander/wandering), mà âm học khó phân biệt. Đặc trưng `lm_gap` = log P(câu có từ trong danh sách) − log P(câu greedy). So sánh các LM (`results_v4/lm_comparison.txt`): `lm_gap` đứng một mình đạt AUC 0.87 (GPT-2) đến 0.91 (Qwen2.5-7B), mạnh nhất khi từ trong danh sách là dạng ngắn hơn từ greedy (AUC 0.90). Hệ thống cuối dùng **LM 4-gram chính thức của LibriSpeech** (openslr 11, KenLM): kho huấn luyện của nó không chứa sách của dev/test, còn LLM web có thể đã thấy các sách Gutenberg. Trên test, 4-gram và Qwen-7B cho kết quả gần như nhau.
4. **Thêm dữ liệu huấn luyện.** Dùng thêm đặc trưng của train-clean-100 (28.5k câu, chia 11 khối khoảng 2600 câu; mỗi khối có danh sách riêng gồm từ hiếm của khối cộng 1000 từ gây nhiễu, giống một tập test). AUC tăng từ 0.955 lên 0.967 (dev-other) và từ 0.979 lên 0.985 (dev-clean). **Lưu ý quan trọng:** nếu chỉ huấn luyện trên train-clean-100 thì kết quả kém hẳn (AUC 0.938 / 0.931; test-clean 1.83 / 3.85 ở τ=0.05). Model âm học đã được huấn luyện trên LibriSpeech 960h nên log-prob trên train-clean-100 tự tin quá mức, và phân phối đặc trưng lệch. Dữ liệu huấn luyện bộ kiểm chứng phải là dữ liệu mà model âm học chưa thấy (dev); train-clean-100 chỉ có ích khi được thêm vào bên cạnh.
5. Bốn bước trên (gọi là v4) đưa test-clean từ 1.69 / 4.25 lên 1.59 / 3.54, nhưng B-WER vẫn cao hơn bản mặc định.
6. **Phát hiện cấu trúc.** Quét `cs` với oracle (`results_v4/oracle_sweep.csv`): tăng `cs` làm *oracle* kém đi (test-clean B-WER 3.04 ở cs=3, 2.90 ở cs=4, 4.72 ở cs=8). Đọc code NeMo thấy `run_word_spotter` gọi `find_best_hyps`, hàm này giữ ứng viên có **điểm spotter** cao nhất trong mỗi vùng chồng lấp, rồi `filter_wb_hyps` lọc tiếp, *trước khi* bộ kiểm chứng xem xét. Một từ sai có điểm cao thắng từ đúng; bộ kiểm chứng loại từ sai, và từ đúng cũng mất. Bộ kiểm chứng chỉ có thể loại, không thể chọn lại.

## 13. Phương pháp CTC-WS+VR

1. Chạy spotter chính thức của NeMo (`cs=3, ali=0.6`, tức đúng cấu hình mặc định), nhưng lấy **mọi** ứng viên: bỏ qua `find_best_hyps` và `filter_wb_hyps`. Mỗi từ chỉ giữ một lần xuất hiện trong mỗi vùng (NMS theo từ). Trung bình khoảng 5 ứng viên mỗi câu.
2. Tính đặc trưng cho từng ứng viên: 20 đặc trưng cũ (điểm spotter, độ chênh với từ greedy, tần suất, độ dài, quan hệ hình thái…), full-sum CTC (8 đặc trưng) và LM 4-gram (4 đặc trưng).
3. Bộ phân loại HistGradientBoosting (depth 6, 600 vòng) cho xác suất p mỗi ứng viên là đúng. Huấn luyện trên dev-clean, dev-other và train-clean-100 (160k ứng viên). Nhãn = từ có trong câu tham chiếu.
4. **Giải quyết chồng lấp theo p** thay vì theo điểm spotter: duyệt ứng viên theo p giảm dần, nhận nếu p ≥ τ và không chồng ≥10% với ứng viên đã nhận. Từ trong danh sách trùng với từ greedy được bảo vệ (p = 1).
5. Ghép vào câu bằng `merge_alignment_with_ws_hyps` của NeMo, không đổi gì. Không huấn luyện lại model âm học.

Oracle trên các ứng viên VR có trần thấp hơn hẳn: test-clean 1.49 / **2.27** (so với 1.51 / 3.04 khi giải quyết chồng lấp theo kiểu chuẩn), test-other 2.91 / **5.31** (so với 3.09 / 7.36).

## 14. Chọn τ trên dev (không nhìn test)

Dùng **cross-fitting**: τ được chọn trên dev-clean bằng một bộ kiểm chứng huấn luyện *không có* dev-clean (dev-other + train-clean-100), và ngược lại. Quy tắc cố định trước: lấy τ có WER thấp nhất trong số các τ có B-WER không cao hơn CTC-WS mặc định trên **cả hai** tập dev.

| τ | dev-clean WER / B-WER | dev-other WER / B-WER |
|---|---|---|
| CTC-WS mặc định | 3.46 / 2.00 | 5.84 / 5.51 |
| 0.02 | 1.98 / 1.61 | 4.41 / 5.02 |
| **0.03** | **1.70 / 1.66** | **4.14 / 5.27** |
| 0.05 | 1.61 / 1.75 | 3.91 / 5.57 (vượt 5.51) |
| 0.2 | 1.52 / 2.22 | 3.72 / 6.65 |

Từ đó chọn **τ = 0.03** (điểm "cân bằng"). Có thêm một điểm phụ chọn theo WER dev thấp nhất: **τ = 0.2**. Bộ kiểm chứng cuối dùng cho test được huấn luyện trên toàn bộ dev + train-clean-100.

## 15. Kết quả trên test (N=1000, seed 0)

| | test-clean WER / B-WER | test-other WER / B-WER |
|---|---|---|
| greedy (không biasing) | 2.07 / 9.43 | 4.24 / 19.59 |
| CTC-WS mặc định (NeMo) | 4.22 / 3.11 | 6.46 / 7.48 |
| CTC-WS+ (luật) | 1.78 / 5.29 | 3.62 / 11.61 |
| CTC-WS+V v1 | 1.69 / 4.25 | 3.38 / 9.72 |
| **CTC-WS+VR τ=0.03** | **1.94 / 2.79** | **3.67 / 6.77** |
| **CTC-WS+VR τ=0.2** | **1.64** / 3.47 | **3.30** / 8.43 |
| oracle VR (trần) | 1.49 / 2.27 | 2.91 / 5.31 |

- **τ=0.03 tốt hơn CTC-WS mặc định ở cả hai chỉ số, trên cả hai tập.** WER giảm 54% (test-clean) và 43% (test-other); B-WER giảm 10% và 9%. WER cũng thấp hơn greedy. Số báo động giả giảm từ 1482 xuống 316 và từ 2039 xuống 624.
- **τ=0.2** tốt hơn CTC-WS+V v1 ở cả hai chỉ số. WER của nó gần mức thấp nhất đo được (bản v4 với cách giải quyết chồng lấp chuẩn, τ=0.3: 1.59 / 3.54 trên test-clean): ở τ cao, hai cách giải quyết chồng lấp gần như ngang nhau, và VR chỉ khác biệt rõ ở vùng B-WER thấp.
- **Bootstrap ghép cặp** (1000 lần lấy mẫu lại theo câu, khoảng tin cậy 95%; `results_vr/bootstrap_vr_*.txt`). CTC-WS mặc định trừ VR τ=0.03: WER +2.29 [+2.14, +2.43] và lỗi từ hiếm +0.34 [+0.10, +0.58] trên test-clean; +2.78 [+2.61, +2.96] và +0.72 [+0.31, +1.14] trên test-other. Cả bốn khoảng đều nằm trên 0. So với greedy: WER +0.14 [+0.03, +0.25] và +0.56 [+0.41, +0.71]. VR τ=0.2 so với v1: WER +0.05 [+0.00, +0.10] và +0.08 [+0.02, +0.14]; lỗi từ hiếm +0.78 và +1.30 (đều có ý nghĩa).

## 16. Độ bền (không chỉnh lại τ hay mô hình)

- **Seed của từ gây nhiễu và kích thước danh sách** (N = 0, 1000 với 3 seed, 5000, 10000): trong cả 12 điều kiện, VR τ=0.03 tốt hơn CTC-WS mặc định ở cả WER lẫn B-WER. Ví dụ N=10000: test-clean 2.20 / 3.37 so với 4.52 / 3.58; test-other 4.16 / 7.63 so với 6.92 / 8.17.
- **Chuyển sang model khác, không huấn luyện lại** (nhánh CTC của FastConformer hybrid; bộ kiểm chứng huấn luyện trên đặc trưng của CTC-large): VR τ=0.03 đạt test-clean 2.45 / 3.59 so với mặc định 5.05 / 4.18 và greedy 2.77 / 11.89; test-other 5.61 / 9.64 so với 8.60 / 10.86 và 6.26 / 24.67. Vẫn thắng ở cả hai chỉ số.

## 17. Ablation từng thành phần (cùng ứng viên VR, `results_vr/tables.md`)

Ở τ=0.03 / 0.05, test-clean (WER / B-WER):

| | τ=0.03 | τ=0.05 |
|---|---|---|
| chỉ đặc trưng v1 | 2.03 / 2.83 | 1.84 / 3.11 |
| + full-sum CTC (v2) | 1.94 / 2.90 | 1.76 / 3.00 |
| + LM 4-gram (v3), chỉ dữ liệu dev | 2.11 / 2.85 | 1.84 / 2.93 |
| + train-clean-100 (VR đầy đủ) | **1.94 / 2.79** | **1.75 / 2.90** |

Nhận xét:
- Phần lớn lợi ích về B-WER đến từ **cấu trúc verify-then-resolve**: với đúng các đặc trưng v1 cũ, B-WER đã giảm từ 4.25 xuống khoảng 2.8–3.1.
- Các đặc trưng và dữ liệu mới chủ yếu kéo WER xuống ở cùng mức B-WER: test-other ở τ=0.03 giảm từ 3.93 xuống 3.67.
- Đóng góp riêng của từng phần nhỏ và không đều. Khi chỉ có dữ liệu dev, LM giúp trên test-other (τ=0.03: 3.73 so với 3.88) nhưng không giúp trên test-clean (2.11 so với 1.94). Có thêm train-clean-100 thì cấu hình đầy đủ tốt nhất hoặc ngang tốt nhất ở mọi ô.

## 18. Hạn chế (nói thẳng)

- Ở τ=0.03 số báo động giả (316) cao hơn CTC-WS+V v1 (98) và WER cao hơn τ=0.2. Không có một τ thắng mọi hệ thống ở mọi chỉ số: τ=0.03 ưu tiên recall từ hiếm, τ=0.2 ưu tiên WER.
- Trên dev-other, điểm τ=0.03 vẫn chưa đạt WER của τ lớn hơn. Quy tắc chọn đổi một phần WER lấy B-WER.
- Vẫn cách oracle VR khá xa (test-clean 1.94 / 2.79 so với 1.49 / 2.27), tức là bộ kiểm chứng còn chỗ để cải thiện.
- Chi phí thêm: LM 4-gram (file 3.1 GB, nạp vào RAM) và full-sum CTC cho từng ứng viên. Vẫn chạy offline; không đo độ trễ streaming.
- Nhãn huấn luyện ("từ có trong câu tham chiếu") không xét vị trí, nên có nhiễu nhãn. Chỉ LibriSpeech, tiếng Anh, họ FastConformer. Danh sách lấy từ transcript (giao thức is21), nên B-WER tuyệt đối lạc quan; so sánh tương đối vẫn công bằng vì mọi hệ thống dùng chung danh sách.

## 19. Chạy lại

```bash
bash scripts/run_vr.sh          # trích đặc trưng ứng viên VR (dev + train-clean-100), LM 4-gram, huấn luyện, đánh giá -> runs/vr
python make_dev_tsv.py work && bash scripts/run_vr3.sh     # cross-fitting để chọn τ trên dev + test với mọi τ
bash scripts/run_vr_final.sh    # độ bền (seed, N), ablation, model hybrid, bootstrap
python make_report_vr.py                           # results_vr/tables.md + figures/frontier_vr.png
```

Cần LibriSpeech dev-clean, dev-other, test-clean, test-other và train-clean-100. Nếu openslr chậm, train-clean-100 tải từ bản parquet trên HuggingFace (script `hfdl.py`). LM 4-gram lấy từ `patrickvonplaten/wav2vec2-large-960h-lv60-self-4-gram` (`language_model/4-gram.bin`, bản KenLM của openslr 11). Cần thêm `kenlm` (`pip install https://github.com/kpu/kenlm/archive/master.zip`, cần `make`). Các bước trung gian: `scripts/run_v3.sh` (v2/v3 với GPT-2), `scripts/run_v4_extract.sh` và `scripts/run_v4_rest.sh` (4-gram / Qwen, có và không có train-clean-100); kết quả trong `results_v3/` và `results_v4/`.
