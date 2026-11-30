# Transcript thuyết trình (tiếng Việt, khoảng 10 phút)

Khoảng 1.850 tiếng (âm tiết) phần lời nói; với tốc độ nói ~180 tiếng/phút là khoảng 10 phút, hơi sát giờ. Thời gian ghi ở mỗi slide là gợi ý; các slide chia mục (Overview, Approaches, …) chỉ lướt qua, không cần nói. Nếu bị lố giờ, bỏ phần Demo (slide 17) hoặc bỏ các dòng "Nhóm tìm hiểu…" ở slide A–D.

| Phần | Slide | Thời gian |
|---|---|---|
| Mở đầu + tổng quan | Tiêu đề, Outline, Problem, Four approaches | 1:25 |
| Hướng tiếp cận | A, B, C, D | 2:00 |
| Ablation | Questions, Results 1–2, 3, 4–5 | 2:40 |
| Cải tiến | Why, Verify-then-resolve, Results | 2:35 |
| Kết luận + Demo | Conclusion, Demo, Thank you | 1:05 |

---

## 1. Tiêu đề (0:15)

Xin chào thầy và các bạn. Nhóm em xin trình bày đề tài **Context-aware ASR**, tức là nhận dạng giọng nói có dùng ngữ cảnh. Nội dung gồm khảo sát các hướng tiếp cận, chạy demo, làm ablation study và đề xuất một cải tiến.

## 2. Outline (0:10)

Bài trình bày có sáu phần: tổng quan bài toán, bốn hướng tiếp cận, ablation study, cải tiến của nhóm, kết luận, và cuối cùng là demo.

## 3. Context-aware ASR: the problem (0:35)

Các hệ thống nhận dạng giọng nói thông thường nhận tốt từ phổ biến, nhưng hay sai với từ hiếm, từ ngoài từ điển và tên riêng, vì những từ này ít xuất hiện khi huấn luyện.

Context-aware ASR giải quyết bằng cách cho hệ thống thêm **ngữ cảnh**: ví dụ danh bạ, thuật ngữ chuyên ngành, lịch sử hội thoại hay nội dung slide.

- **Đầu vào** là audio cộng với ngữ cảnh.
- **Đầu ra** là transcript trong đó các từ thuộc ngữ cảnh được nhận đúng.
- **Mục tiêu** là giảm lỗi trên các từ đó, đo bằng B-WER, nhưng **không** làm tệ các từ còn lại, đo bằng U-WER và WER tổng, và **không** chèn nhầm từ trong danh sách khi người nói không nói. Lỗi chèn nhầm này gọi là false alarm.

## 4. Four approaches (0:25)

Theo vị trí mà danh sách ngữ cảnh đi vào quá trình nhận dạng, nhóm chia các phương pháp thành bốn hướng:

- **A**, cộng điểm cho các từ trong danh sách *trong lúc* giải mã.
- **B**, đưa danh sách vào *bên trong* mô hình.
- **C**, sửa transcript *sau khi* nhận dạng.
- **D**, *trước* khi nhận dạng, lọc một danh sách rất lớn xuống vài từ có khả năng xuất hiện.

## 5. A. Decoding-time biasing (0:30)

Ý tưởng của hướng A rất đơn giản: khi bộ nhận dạng đang tìm câu tốt nhất, ứng viên nào đang "đánh vần" đúng một từ trong danh sách thì được **cộng thêm điểm**. Nhờ vậy những từ hiếm như "Siobhan" không bị loại sớm khỏi quá trình tìm kiếm. Bản thân mô hình không cần thay đổi.

Ưu điểm là không cần huấn luyện lại, đổi danh sách lúc chạy, và dùng được cho streaming. Nhược điểm là phải chỉnh trọng số thưởng, danh sách dài dễ bị "thiên vị quá mức", và nó so khớp theo chữ viết chứ không theo âm. Nhóm tìm hiểu ba phương pháp: shallow fusion, trie-based deep biasing và TurboBias.

## 6. B. In-model biasing (0:30)

Hướng B cho mô hình đọc danh sách như một đầu vào thêm, qua một module attention hoặc qua prompt của Speech-LLM, và mô hình học khi nào thì dùng danh sách. Ví dụ CopyNE chép nguyên một thực thể trong một bước.

Ưu điểm là mô hình tự học cách dùng danh sách, nên cải thiện mạnh trên thực thể, và tên được chép không bị lỗi đồng âm. Nhược điểm là phải huấn luyện cùng module, và có thể chép thực thể vào câu không hề có thực thể. Nhóm tìm hiểu CLAS, CopyNE và MaLa-ASR.

## 7. C. Post-recognition correction (0:30)

Hướng C nhận dạng bình thường trước, sau đó tìm từ trong danh sách và thay vào chỗ sai.

Ưu điểm là chạy được trên bất kỳ mô hình nào, CTC-WS không cần huấn luyện, và mỗi lần sửa là cục bộ, dễ giải thích. Nhược điểm là một từ phát âm gần giống có thể thay mất một từ đúng. Nhóm tìm hiểu CTC-WS, Generative annotation và DARAG.

## 8. D. Bias retrieval (0:30)

Hướng D dùng khi danh sách rất lớn, hàng nghìn đến hàng trăm nghìn từ. Hệ thống truy xuất trước vài từ có khả năng xuất hiện trong câu, rồi mới đưa cho một phương pháp A, B hoặc C.

Ưu điểm là mở rộng được tới danh sách rất lớn và bảo vệ bộ nhận dạng khỏi từ nhiễu. Nhược điểm là từ nào bị bộ truy xuất bỏ sót thì không cứu lại được, và cần thêm một bộ truy xuất phải huấn luyện. Nhóm tìm hiểu BR-ASR và RECAST.

Trong các phương pháp này, nhóm chạy thực tế hai hệ thống có code công bố: **CopyNE** của hướng B và **CTC-WS** của hướng C. Vì CTC-WS không cần huấn luyện, nhóm chọn nó để làm ablation và cải tiến.

## 9. Ablation: questions we asked (0:40)

Nhóm chạy CTC-WS mặc định trên LibriSpeech test-clean, với một context list 5.250 từ: gồm các từ hiếm thật sự có trong tập test, cộng thêm 1.000 từ nhiễu, tức là những từ không được nói. Kết quả như bảng trên slide: lỗi trên từ hiếm giảm mạnh, từ 9,43% xuống 3,11%, nhưng lỗi trên tất cả các từ lại **tăng gấp đôi**, từ 2,07% lên 4,22%, vì hệ thống chèn nhầm từ trong danh sách vào chỗ người nói không nói.

Để tìm nguyên nhân, nhóm đặt năm câu hỏi, mỗi câu ứng với một nhóm thí nghiệm, và mỗi lần chỉ thay đổi một yếu tố, dùng code chính thức của NeMo.

## 10. Ablation results (1, 2): list size and scope (0:40)

- **E1, kích thước danh sách:** giữ nguyên các từ đích, thêm từ 0 đến 10.000 từ nhiễu. WER chỉ tăng từ 4,10 lên 4,52, tức từ nhiễu ngẫu nhiên gây hại rất chậm.
- **E8, phạm vi danh sách:** thay vì một danh sách chung cho cả tập, mỗi người nói có một danh sách riêng, khoảng 1.100 từ. False alarm giảm 7,5 lần, từ khoảng 1.500 xuống 198; WER còn 1,77, **thấp hơn cả greedy**, và B-WER 2,48.

Hai thí nghiệm này cho thấy: phần lớn false alarm không đến từ từ nhiễu ngẫu nhiên, mà từ **từ hiếm của những câu khác**, vì chúng nghe rất giống thật.

## 11. Ablation results (3): search parameters (0:35)

- **E2, E3, E9, tham số tìm kiếm:** thay đổi điểm thưởng (bonus), trọng số căn chỉnh và beam, với danh sách chung và danh sách theo người nói.

Bonus càng lớn thì tìm được càng nhiều từ hiếm, nhưng false alarm tăng rất nhanh. Với danh sách chung, **không có thiết lập nào** vừa có WER thấp hơn greedy vừa có B-WER thấp hơn mặc định. Và khi bonus quá lớn, B-WER còn *tệ đi*: một từ sai có điểm spotter cao đã thắng từ đúng.

## 12. Ablation results (4, 5): list content, other model, noisy speech (0:45)

- **E4, độ dài từ:** bỏ các từ ngắn hơn 3 ký tự khỏi danh sách, WER giảm từ 4,22 xuống 3,48 mà B-WER gần như giữ nguyên.
- **E5, nội dung danh sách:** nếu danh sách chỉ có từ nhiễu, kết quả gần như không đổi so với không dùng danh sách; cả lợi lẫn hại đều đến từ các từ đích.
- **E6, mô hình khác:** với FastConformer hybrid, B-WER giảm từ 11,89 xuống 4,18, nhưng WER tăng từ 2,77 lên 5,05.
- **E7, tiếng nói khó hơn:** trên test-other, B-WER giảm từ 19,59 xuống 7,48, nhưng WER tăng từ 4,24 lên 6,46.

**Insight chung của ablation:** CTC-WS tìm từ hiếm rất tốt, nhưng **không biết khi nào không nên thay**. Hiện tượng này xuất hiện ở mọi mô hình và mọi tập dữ liệu, và không chỉnh tham số nào sửa được. Cách duy nhất giảm mạnh false alarm là dùng danh sách nhỏ, đúng ngữ cảnh. Nhưng ngoài thực tế ta không phải lúc nào cũng có danh sách như vậy, nên cần sửa chính **bước ra quyết định** của CTC-WS. Đó là phần cải tiến tiếp theo.

## 13. Why CTC-WS inserts wrong words (0:40)

Nhóm phân loại các lần sửa sai của CTC-WS. Phần lớn là **biến thể của từ đúng**, ví dụ "coast" thành "coasts", khoảng 40%; và **từ ngắn chèn vào khoảng trống**, khoảng 30%.

Nguyên nhân gốc nằm ở thứ tự xử lý: các ứng viên chồng lấn được chọn theo điểm spotter **trước** khi có bất kỳ bước kiểm tra nào. Vì vậy một bộ lọc đặt phía sau chỉ có thể *loại bỏ*, chứ không thể *chọn lại* từ đúng.

## 14. CTC-WS+VR: verify, then resolve (0:40)

Từ đó nhóm đề xuất **CTC-WS+VR**, nghĩa là "kiểm chứng trước, rồi mới chọn".

Hàng trên là CTC-WS gốc: chọn theo điểm spotter rồi mới lọc. Hàng dưới là cách của nhóm: lấy **tất cả** ứng viên, cho một **verifier** chấm xác suất đúng *p* cho từng ứng viên, rồi mới chọn theo *p*, chỉ giữ ứng viên có *p* lớn hơn ngưỡng tau.

Verifier là một mô hình gradient boosting nhỏ, dùng điểm spotter và greedy, xác suất CTC của cả từ, và mô hình ngôn ngữ 4-gram để xem câu có hợp lý hơn khi có từ đó không. Nó **không cần huấn luyện lại mô hình nhận dạng**; ngưỡng tau bằng 0,03 được chọn trên tập dev.

## 15. CTC-WS+VR: better on both WER and B-WER (1:15)

Biểu đồ này so sánh các hệ thống trên hai tập test; cột xanh là WER, cột cam là B-WER. Em đi lần lượt từ trái sang phải:

- **Greedy**: nhận dạng bình thường, không dùng danh sách. WER thấp nhưng B-WER rất cao, 9,43.
- **CTC-WS default**: code gốc. B-WER giảm còn 3,11 nhưng WER tăng gấp đôi, 4,22.
- **Rule guard**: thử nghiệm đầu tiên của nhóm, gồm hai luật cố định: bỏ các từ bị chèn vào khoảng trống, và giữ nguyên từ greedy nếu từ trong danh sách chỉ là biến thể đuôi, như *coast* với *coasts*. WER giảm còn 1,78, nhưng B-WER tăng lên 5,29 vì luật cứng loại luôn cả biến thể đúng.
- **Verifier v1**: thay luật bằng một mô hình học, chấm từng từ mà spotter **đã chọn** rồi quyết định giữ hay bỏ. WER còn 1,69, nhưng B-WER vẫn 4,25, tệ hơn mặc định, vì nó chỉ *loại* được, không *chọn lại* được từ đúng.
- **VR với tau 0,03 và 0,2**: cách của nhóm, chấm **tất cả** ứng viên rồi mới chọn. Tau 0,03 là điểm chọn trên dev, ưu tiên từ hiếm: WER 1,94, B-WER 2,79. Tau 0,2 ưu tiên WER: WER 1,64, B-WER 3,47.
- **Oracle VR**: vẫn cấu trúc verify-then-resolve, nhưng thay verifier bằng "người chấm biết đáp án", tức là giữ ứng viên khi và chỉ khi từ đó có trong câu đúng. Đây là giới hạn trên: 1,49 và 2,27. Nhóm cũng thử oracle với pipeline gốc thì B-WER gần như không giảm, chỉ còn 3,04, chứng minh vấn đề nằm ở thứ tự xử lý.

Tóm lại, so với CTC-WS mặc định, CTC-WS+VR giảm **WER 54%** trên test-clean và **43%** trên test-other, đồng thời giảm **B-WER khoảng 10%**: là hệ thống duy nhất, ngoài oracle, tốt hơn ở **cả hai** chỉ số. Kết quả có ý nghĩa thống kê và đúng trong cả 12 điều kiện về seed và kích thước danh sách.

## 16. Conclusion (0:25)

Tóm lại, nhóm đã khảo sát bốn hướng tiếp cận context-aware ASR, chạy demo CopyNE và CTC-WS bằng code công bố, làm ablation cho CTC-WS, và đề xuất **CTC-WS+VR**, tốt hơn CTC-WS ở cả WER lẫn B-WER trên cả hai tập test mà không cần huấn luyện lại mô hình.

## 17. Demo (0:35)

Cuối cùng là demo, nhóm có quay video chạy cả ba hệ thống. Với **CopyNE** trên tiếng Trung: tên hiếm được chép đúng từ danh sách, nhưng ở câu không có thực thể, CopyNE vẫn chép nhầm "Ngân hàng Kiến thiết" vào. Với tiếng Anh, cùng audio và cùng danh sách: câu "proof" thì CTC-WS đổi sai thành "proofs", còn CTC-WS+VR loại bỏ lần sửa sai này; câu cuối, CTC-WS vừa sửa đúng "timaeus" vừa đổi sai "republic" thành "republican", còn CTC-WS+VR chỉ giữ phần sửa đúng.

*(Nếu còn thời gian: phát video `code/demo/demo.mp4`.)*

## 18. Thank you (0:05)

Phần trình bày của nhóm em đến đây là hết. Cảm ơn thầy và các bạn đã lắng nghe.

---

# Phụ lục: ghi chú để trả lời câu hỏi (không đọc khi trình bày)

## Chỉ số
- **WER** (Word Error Rate) = (thay thế + bỏ sót + chèn thừa) / số từ trong câu đúng, tính trên **tất cả** các từ. Càng thấp càng tốt.
- **B-WER** (Biased WER): WER chỉ tính trên **các từ thuộc context list** (từ hiếm, tên riêng) có trong câu đúng. Đây là thứ context-aware ASR muốn giảm.
- **U-WER** (Unbiased WER): WER trên **các từ còn lại**. Tăng lên nghĩa là hệ thống làm hỏng từ bình thường.
- **False alarm**: từ trong context list xuất hiện trong kết quả nhưng người nói không nói (ví dụ *proof → proofs*).
- Ví dụ: câu đúng *… john **bergson** died*; greedy *… john **burkson** died* → B-WER 100%, U-WER 0%; CTC-WS *… **bergson** …* → cả hai 0%.
- R-WER trên slide là tên khác của lỗi trên từ hiếm; nhóm không dùng trong kết quả.

## Các con số chính (tất cả do nhóm tự chạy, ký hiệu OUR)
- Điều kiện: FastConformer CTC large (NeMo, huấn luyện sẵn), LibriSpeech **test-clean** 2.620 câu, context list 5.250 từ, chấm bằng `score.py` của is21.
- **Greedy** (không dùng danh sách): B-WER **9,43**, WER **2,07**.
- **CTC-WS mặc định** (code chính thức NeMo, bonus 3, alignment weight 0,6, beam 5): B-WER **3,11**, WER **4,22** (~1.500 false alarm).
- **CTC-WS+VR** (τ = 0,03): B-WER **2,79**, WER **1,94**.
- test-other: greedy 4,24 / 19,59; CTC-WS 6,46 / 7,48; CTC-WS+VR 3,67 / 6,77 (WER / B-WER).
- Số của **paper** CTC-WS (AR) đo trên tập GTC, 100 từ: WER 14,02 → 10,48; khác dữ liệu nên không so trực tiếp. Nhóm không lấy số LibriSpeech từ paper; hiện tượng "WER tăng gấp đôi" là phát hiện từ lần chạy của nhóm.

## Context list, từ đích, từ nhiễu
- **Context list** (bias list) = **từ đích** + **từ nhiễu**; hệ thống chỉ thấy một danh sách, không biết từ nào là đích.
- **Từ đích (targets)**: từ hiếm thật sự có trong tập test (4.250 với test-clean, 3.838 với test-other), lấy từ file tham chiếu của bộ is21.
- **Từ nhiễu (distractors)**: từ hiếm **không** có trong tập test, chọn ngẫu nhiên (seed 0) từ kho từ hiếm của is21; mặc định 1.000. Mô phỏng thực tế: danh bạ 1.000 tên nhưng chỉ gọi 1 người.
- **"targets + distractors"** (E5) = danh sách mặc định 5.250 từ. "distractors only" = chỉ 1.000 từ nhiễu → B-WER không giảm (10,33), WER chỉ tăng nhẹ (2,33): cả lợi lẫn hại đều đến từ từ đích.
- Phần lớn false alarm là **từ đích của câu khác** (danh sách dùng chung cho cả tập), không phải từ nhiễu ngẫu nhiên.

## CTC-WS và spotter
- **NeMo**: bộ công cụ mã nguồn mở của NVIDIA cho giọng nói và ngôn ngữ. Cung cấp mô hình FastConformer và **code chính thức của CTC-WS** (paper của chính NVIDIA). Nhóm dùng NeMo v3.0.0, chạy script nguyên bản, nên baseline là kết quả của code tác giả.
- **Spotter**: biến context list thành cây tiền tố, quét xác suất CTC theo từng khung (~40 ms); mỗi bước khớp được cộng **bonus**; đi hết một từ thì tạo một **ứng viên** (từ, khoảng thời gian, điểm spotter).
- CTC-WS gốc: khi các ứng viên **chồng lấn**, chọn theo **điểm spotter** cao nhất; ứng viên được chọn chỉ thay vào nếu điểm cao hơn các từ greedy cùng chỗ.
- **Root cause**: bước chọn diễn ra **trước** mọi kiểm tra, nên bộ lọc phía sau chỉ loại được, không chọn lại được từ đúng (ví dụ "proofs" thắng "proof" vì dài hơn, được cộng thưởng nhiều hơn).

## Ablation (E1–E9)
- E1: thêm 0–10.000 từ nhiễu (danh sách chung). E8: danh sách riêng cho mỗi người nói (~1.100 từ). E2, E3, E9: bonus, alignment weight, beam. E4: bỏ từ ngắn. E5: chỉ từ nhiễu. E6: mô hình FastConformer hybrid. E7: test-other.
- **E7 làm thế nào**: cùng quy trình như test-clean, thay bằng LibriSpeech test-other (2.939 câu, giọng khó hơn). Context list = 3.838 từ đích + N từ nhiễu (0, 100, 1.000, 5.000; lồng nhau), cộng một lần chạy không biasing. Gọi script NeMo nguyên bản, tham số mặc định, rồi chấm bằng `score.py` của is21 và đếm false alarm. Kết quả ở `code/ctc_ws/results_ablation/other.csv`; chạy trên GPU cloud (molab).
- Mỗi cấu hình chạy một lần vì greedy decoding cho cùng kết quả mỗi lần chạy; seed từ nhiễu cố định 0.

## Các phiên bản cải tiến
1. **Rule guard** (CTC-WS+): hai luật cố định, không huấn luyện: *insertion guard* (bỏ từ chèn vào khoảng trống, không thay từ greedy nào) và *stem guard* (giữ từ greedy nếu từ trong danh sách là biến thể tiền tố, ví dụ *coast/coasts*). test-clean 1,78 / 5,29 (WER / B-WER): WER giảm mạnh nhưng B-WER tệ hơn CTC-WS mặc định; chỉ hợp tiếng Anh.
2. **Verifier v1** (CTC-WS+V): mô hình gradient boosting chấm từng từ **đã được chọn** theo điểm spotter, quyết định giữ/loại; ~20 đặc trưng (điểm spotter/greedy, độ dài, tần suất, độ giống chính tả, quan hệ tiền tố); huấn luyện trên dev. test-clean 1,69 / 4,25: WER rất tốt nhưng B-WER vẫn tệ hơn mặc định, vì chỉ loại được, không chọn lại được.
3. **CTC-WS+VR** (verify-then-resolve): verifier chấm **tất cả** ứng viên trước, rồi mới chọn giữa ứng viên chồng lấn theo xác suất *p*; thêm đặc trưng xác suất CTC của cả từ và ngữ cảnh mô hình ngôn ngữ 4-gram; huấn luyện trên dev + train-clean-100; τ = 0,03 chọn trên dev. Là bản duy nhất tốt hơn CTC-WS mặc định ở **cả** WER và B-WER.

## Oracle VR
- Thay verifier bằng "người chấm biết đáp án": giữ ứng viên khi và chỉ khi từ đó có trong câu đúng. Không làm được ngoài thực tế; dùng để đo **giới hạn trên**.
- Oracle với pipeline gốc: test-clean 1,51 / 3,04 → B-WER gần như không giảm (3,11 → 3,04), vì từ đúng đã bị loại trước bước kiểm tra. Đây là bằng chứng cho root cause.
- **Oracle VR**: 1,49 / **2,27** → cấu trúc mới mở ra khoảng cải thiện thật.
- CTC-WS+VR 1,94 / 2,79: còn khoảng cách tới oracle, tức verifier vẫn có thể tốt hơn.
