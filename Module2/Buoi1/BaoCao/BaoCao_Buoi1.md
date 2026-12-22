# Báo cáo Module 2 · Buổi 1: Chọn temperature và top-P cho bài toán sinh văn bản

**Học viên:** Trương Nguyễn Minh Đăng  
**Ngày thực hiện:** 22/12/2026  
**Notebook:** `BTTH_M2_B1.ipynb`: Thí nghiệm temperature và top-P với DistilGPT-2  
**Yêu cầu:** Tự chạy lại notebook, nhận định bộ top-P / temperature tốt nhất cho bài toán sinh văn bản trong bài thực hành và giải thích lý do.

> **Kết luận:** em chọn **temperature = 0.7, top-P = 0.95**. Trong 9 cấu hình được kiểm chứng trên 16 seed mới và 2 prompt, bộ này có tỷ lệ đầu ra "đạt" cao nhất (**78%**): không lặp vòng, đúng chủ đề email cảm ơn, câu trôi chảy. Nó đứng đầu ở cả hai prompt.

---

## 1. Bài toán và môi trường chạy

Bài toán là **viết tiếp một bản nháp email cảm ơn**:

```
Email draft:
Dear Maya, thank you for helping me with the difficult project. Your support made a real
difference, and I especially appreciated
```

Mô hình là `distilbert/distilgpt2` (82M tham số). Mỗi lượt sinh tối đa 48 token mới bằng lấy mẫu (`do_sample=True`).

Em chạy trên máy cá nhân (Linux, CPU Intel Core i5-10210U, không có GPU), dùng môi trường `.venv` của các buổi trước và cài thêm PyTorch 2.16 (bản CPU) cùng Transformers 5.27:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Module2/Buoi1/BTTH_M2_B1.ipynb
```

Toàn bộ notebook chạy hết **không có ô nào lỗi**, mất khoảng 30 phút (phần thí nghiệm mở rộng chiếm phần lớn thời gian). Bản gốc trước khi chạy được lưu trong `Module2/Buoi1/.backup_truoc_khi_chay/`.

| Phần | Nội dung | Ghi chú |
|---|---|---|
| A–C | Tải mô hình, 2 sweep trên lớp (đổi temperature; đổi top-P), metric Jaccard/Distinct-2 | Giữ nguyên code, chỉ chạy lại |
| ✍️ | Trả lời 4 câu hỏi của phần "Kết luận dựa trên metric" | Em thêm |
| D | Lưới 5 temperature × 6 top-P, thêm 3 metric: lặp vòng, perplexity, bám chủ đề | Em thêm |
| E | Kiểm chứng các ứng viên tốt nhất trên 16 seed mới × 2 prompt | Em thêm |
| F | Nhận định cuối cùng và giải thích | Em thêm |

---

## 2. Kết quả chạy lại phần thực hành trên lớp

Notebook cố định seed (2026+ và 3026+), nên khi chạy lại em nhận được **đúng từng câu output** như trên lớp.

**Sweep temperature (top-P = 1.0):**

| temperature | Jaccard TB | Distinct-2 | Token TB | Chạm trần |
|---|---|---|---|---|
| 0.2 | **0.513** | 0.182 | 48 | 100% |
| 0.7 | 0.160 | 0.719 | 48 | 100% |
| 1.2 | 0.140 | **0.935** | 48 | 100% |

**Sweep top-P (temperature = 0.7):**

| top-P | Jaccard TB | Distinct-2 | Token TB | Chạm trần |
|---|---|---|---|---|
| 0.55 | **0.256** | 0.343 | 48 | 100% |
| 0.80 | 0.205 | 0.658 | 48 | 100% |
| 1.00 | 0.203 | **0.753** | 48 | 100% |

**Đọc output thực tế:**

- **temperature 0.2:** 5/8 lượt lặp đi lặp lại một câu:
  > *your support. I am very grateful to you for your support. I am very grateful to you for your support. I am very grateful to you for your support. …*
- **top-P 0.55:** cũng lặp tương tự:
  > *Thank you for your support. Thank you for your support. Thank you for your support. …*
- **temperature 1.2:** không lặp nhưng lạc đề:
  > *I'm now a teacher at Kielma College, my wife's primary care professional. You gave me more time in kindergarten than you thought was necessary…*
- **0.7 / 1.0:** phần lớn đọc được, nhưng vẫn có lượt lạc sang *"National Science Foundation (NSF)"* hay *"When I met you at a concert in Tokyo"*.

**Trả lời 4 câu hỏi của notebook:**

1. **Jaccard:** temperature 0.2 có các đầu ra giống nhau nhất (0.513), còn ở sweep top-P là 0.55 (0.256). Jaccard cao ở đây *không* phải là ổn định tốt, mà là dấu hiệu các lượt rơi vào **cùng một vòng lặp**.
2. **Distinct-2:** tăng theo cả hai tham số (temperature: 0.18 → 0.94; top-P: 0.34 → 0.75). Distinct-2 cao nhất (temperature 1.2) lại đi kèm lạc đề, nên đa dạng cao chưa chắc đã tốt.
3. **Độ dài:** cả 6 cấu hình đều chạm trần 48 token (100%), vì DistilGPT-2 gần như không sinh token kết thúc cho đoạn email này. Metric độ dài vì vậy không phân biệt được các mức. Em giữ nguyên 48 token để so sánh cùng điều kiện với trên lớp.
4. **Hai thí nghiệm:** trong khoảng đã thử, temperature tác động mạnh hơn top-P (khoảng thay đổi Distinct-2 là 0.76 so với 0.41). Nhưng mỗi sweep chỉ đổi *một* tham số, nên chưa trả lời được câu hỏi *bộ* nào tốt nhất. Đó là lý do em làm thêm phần D và E.

---

## 3. Thí nghiệm mở rộng: lưới temperature × top-P (phần D)

### 3.1. Vì sao cần thêm metric

Jaccard và Distinct-2 chỉ mô tả độ giống nhau và độ đa dạng **giữa các lượt**. Chúng không bắt được hai lỗi em thấy rõ nhất khi đọc output là lặp vòng và lạc đề. Với bài toán email cảm ơn, em thêm 3 metric:

| Metric | Cách tính | Muốn |
|---|---|---|
| **Tỷ lệ lặp vòng** | `rep-3` = tỷ lệ cụm 3 từ bị lặp *trong cùng một* đầu ra; một lượt bị tính là lặp vòng nếu `rep-3 > 0.2` | thấp |
| **Perplexity (PPL)** | độ "bất ngờ" của đoạn sinh ra (có điều kiện theo prompt) khi chấm bằng **GPT-2 medium (355M)**, một mô hình khác và lớn hơn mô hình sinh; dùng làm proxy độ trôi chảy | thấp, *nhưng* PPL quá thấp thường là do lặp |
| **Bám chủ đề** | tỷ lệ đầu ra chứa ít nhất một từ khóa của email cảm ơn (thank, grateful, appreciate, support, help, project, team, tên người nhận) | cao |

Lưới gồm temperature ∈ {0.3, 0.5, 0.7, 0.9, 1.1} × top-P ∈ {0.5, 0.7, 0.8, 0.9, 0.95, 1.0}, tức 30 cấu hình. Mỗi cấu hình chạy 8 lượt, **cùng seed 4026–4033 cho mọi ô** để so sánh công bằng.

### 3.2. Kết quả

![Heatmap lưới temperature × top-P](anh/heatmap_luoi.png)

**Nhận xét:**

- **Góc trên-trái (temperature ≤ 0.5 hoặc top-P = 0.5): lặp vòng 50–100%.** PPL rất thấp (2.4–6) vì câu lặp lại là câu mô hình "dễ đoán" nhất. PPL thấp ở vùng này là *triệu chứng* của lặp chứ không phải dấu hiệu câu hay.
- **Góc dưới-phải (temperature 1.1, top-P ≥ 0.95): không lặp nhưng PPL tăng vọt (23–27) và bám chủ đề giảm (62–75%).** Đây là vùng lạc đề và rời rạc.
- **Vùng tốt là một "đường chéo"**: 0.7/0.95, 0.9/0.7–0.8 và 1.1/0.7–0.8 đều không lặp lượt nào, với PPL khoảng 11–13. Temperature và top-P **bù trừ nhau**: temperature càng cao thì cần top-P càng thấp để cắt bớt đuôi.
- Trên lưới, **0.7/0.95 đứng đầu**: 0/8 lượt lặp và PPL thấp nhất trong nhóm không lặp (11.2).

---

## 4. Kiểm chứng trên seed mới và prompt thứ hai (phần E)

Với 8 lượt mỗi ô thì chênh lệch nhỏ có thể là do may mắn. Vì vậy em chạy lại 5 ứng viên tốt nhất cùng 4 cấu hình dùng trên lớp với:

- **16 seed mới** (9026–9041), không trùng với seed nào đã dùng;
- **2 prompt** cùng dạng: prompt gốc (gửi Maya) và một email cảm ơn khác:
  ```
  Email draft:
  Hi Daniel, thank you for covering my shift last weekend while I was sick. I really appreciated
  ```

Một lượt được tính là **"đạt"** khi thỏa *đồng thời* 3 điều kiện: không lặp vòng (`rep-3 ≤ 0.2`), bám chủ đề, và PPL ≤ 20. Ngưỡng 20 nằm giữa vùng PPL của các output đọc được (≈ 8–15) và các output vô nghĩa ở temperature 1.2 (≈ 27–50).

| Cấu hình | Lặp vòng | Bám chủ đề | PPL trung vị | Distinct-2 | Đạt (Maya) | Đạt (Daniel) | **Đạt (gộp 32)** |
|---|---|---|---|---|---|---|---|
| **0.7 / 0.95** | 6% | **84%** | 9.8 | 0.64 | **88%** | **69%** | **78%** |
| 0.9 / 0.8 | 6% | 81% | 12.0 | 0.66 | 88% | 62% | 75% |
| 0.9 / 0.7 | 6% | 72% | 9.8 | 0.64 | 81% | 50% | 66% |
| 0.7 / 0.9 | 9% | 78% | 9.8 | 0.60 | 75% | 56% | 66% |
| 0.7 / 1.0 *(trên lớp)* | 12% | 72% | 11.6 | 0.64 | 81% | 38% | 59% |
| 1.1 / 0.8 | **0%** | 75% | 15.3 | 0.77 | 69% | 44% | 56% |
| 0.7 / 0.55 *(trên lớp)* | 69% | 75% | 5.1 | 0.35 | 12% | 25% | 19% |
| 1.2 / 1.0 *(trên lớp)* | **0%** | 59% | 37.9 | **0.86** | 12% | 0% | 6% |
| 0.2 / 1.0 *(trên lớp)* | 94% | 84% | 3.9 | 0.19 | 0% | 0% | 0% |

**Ví dụ output với prompt Daniel:**

- **0.7 / 0.95:**
  > *your help. I am really thankful for your help and patience. … Thank you very much for all of your time.*  (rep-3 = 0.00, PPL = 8.6)
- **0.2 / 1.0:**
  > *your support. I'm sorry for the inconvenience. I'm sorry for the inconvenience. I'm sorry for the inconvenience. …*  (rep-3 = 0.78, PPL = 2.1)
- **1.2 / 1.0:**
  > *My body is at last far less sensitive, so let me take this as an easy reminder since I was going to do something about the whole ordeal while my heart…*  (rep-3 = 0.00, PPL = 50.3)

**Ghi chú về quy tắc chọn:** trước khi kiểm chứng, em đặt quy tắc xếp hạng "lặp vòng thấp nhất trước, rồi đến PPL". Quy tắc này đưa 1.1/0.8 lên hạng 1 nhưng lại đưa **1.2/1.0 lên hạng 2**, dù output của nó rõ ràng vô nghĩa. Lý do là xếp hạng lần lượt từng tiêu chí đã bỏ qua lỗi lạc đề. Vì vậy em dùng tiêu chí "đạt" ở trên, xét cả 3 điều kiện cùng lúc. Tiêu chí này được thêm **sau khi** xem kết quả, nên em ghi rõ ở đây.

---

## 5. Nhận định: temperature = 0.7, top-P = 0.95

### 5.1. Bài toán cần gì

Viết tiếp email cảm ơn cần **đúng giọng, đúng chủ đề và không lặp**, không cần sáng tạo cao. Bộ tham số tốt phải tránh được cả hai kiểu hỏng em đã thấy:

- **Quá an toàn** (temperature hoặc top-P thấp): mô hình luôn chọn token có xác suất cao nhất. Mỗi lần lặp lại một câu thì câu đó càng có xác suất cao hơn ở lần sau, tạo thành vòng lặp tự củng cố. Kết quả: 0.2/1.0 lặp 94% số lượt, 0.7/0.55 lặp 69%.
- **Quá liều** (temperature cao, không cắt đuôi): temperature > 1 làm phẳng phân phối, nên các token hiếm ở đuôi được chọn thường xuyên hơn. Câu không lặp nhưng lạc đề và rời rạc: 1.2/1.0 có PPL ≈ 38 và chỉ 59% còn nói về chuyện cảm ơn.

### 5.2. Vai trò của từng tham số trong bộ đã chọn

- **temperature = 0.7** (logits chia cho 0.7, phân phối nhọn hơn một chút): mô hình vẫn ưu tiên các từ hợp lý, nhưng còn đủ ngẫu nhiên để thoát khỏi vòng lặp. Trên lưới, chỉ từ khoảng 0.7 trở lên tỷ lệ lặp mới giảm rõ (ở 0.3–0.5 là 50–100%).
- **top-P = 0.95** (chỉ giữ tập token nhỏ nhất có tổng xác suất ≥ 95%): cắt đi 5% xác suất ở phần đuôi. Phần này gồm nhiều token "rác", là nguồn gây ra các câu lạc đề, nhưng tập ứng viên vẫn đủ rộng để không bị kéo về vòng lặp như top-P 0.5–0.55. Nói cách khác, **temperature quyết định mức độ mạnh dạn, còn top-P là lưới an toàn cắt bỏ các lựa chọn vô lý.**

Bằng chứng rõ nhất cho vai trò của top-P 0.95 là so sánh với cấu hình 0.7/1.0 trên lớp: giữ nguyên temperature, **chỉ cắt 5% đuôi đã nâng tỷ lệ đạt từ 59% lên 78%**. Bám chủ đề tăng từ 72% lên 84%, và lặp vòng giảm từ 12% xuống 6%.

### 5.3. Bằng chứng nhất quán

- **Lưới (phần D):** đứng đầu, 0/8 lượt lặp, PPL thấp nhất trong nhóm không lặp.
- **Kiểm chứng (phần E):** tỷ lệ đạt cao nhất trên **cả hai prompt** (Maya 88%, Daniel 69%) với 16 seed chưa từng dùng. Như vậy kết quả không phụ thuộc vào vài seed may mắn hay vào riêng một prompt.

### 5.4. Vì sao không chọn các ứng viên khác

- **1.1 / 0.8:** là cấu hình duy nhất không lặp lượt nào, nhưng câu kém trôi chảy hơn (PPL 15.3 so với 9.8) và lạc đề nhiều hơn (75% so với 84%). Cùng mức chống lặp, cặp "temperature vừa, top-P cao" giữ chủ đề tốt hơn cặp "temperature cao, top-P thấp".
- **0.9 / 0.8:** gần như ngang bằng (75%) và đa dạng hơn một chút. Đây là **phương án thay thế** hợp lý nếu muốn nhiều biến thể email khác nhau hơn.
- **1.2 / 1.0** (Distinct-2 cao nhất) và **0.2 / 1.0** (Jaccard cao nhất) lại là hai cấu hình **tệ nhất**. Điều này cho thấy không nên tối ưu riêng độ đa dạng hay riêng độ ổn định, mà phải xét cả hai cùng lúc.

---

## 6. Giới hạn

- Mỗi cấu hình kiểm chứng chỉ có 32 lượt và 2 prompt cùng dạng email cảm ơn. Chênh lệch vài phần trăm giữa 0.7/0.95, 0.9/0.8 và 0.7/0.9 có thể là do ngẫu nhiên. Điều chắc chắn hơn là **vùng tốt** nằm ở temperature 0.7–0.9 với top-P 0.8–0.95.
- Tất cả metric đều là proxy tự động. Ngưỡng `rep-3 ≤ 0.2`, PPL ≤ 20 và danh sách từ khóa do em tự đặt. Em chưa chấm chất lượng email bằng rubric hay người đọc.
- Ngay cả bộ tốt nhất vẫn có lượt lạc sang chuyện "game", "book". Đây là giới hạn năng lực của DistilGPT-2: tham số giải mã chỉ quyết định cách lấy mẫu từ phân phối của mô hình, không làm mô hình hiểu bài tốt hơn.
- Kết luận chỉ áp dụng cho **mô hình và dạng bài này**. Với bài cần sáng tạo (viết truyện, brainstorm) thì nên dùng temperature cao hơn. Với bài cần chính xác (trích xuất thông tin, sinh code) thì nên thấp hơn, thậm chí dùng greedy.
