# Báo cáo Module 2 · Buổi 2: Prompt cơ bản và prompt có cấu trúc

**Học viên:** Trương Nguyễn Minh Đăng  
**Ngày thực hiện:** 24/12/2026  
**Notebook:** `BTTH_B2_M2.ipynb`: So sánh prompt cơ bản và prompt có cấu trúc trên ba tác vụ với Qwen2.5-1.5B-Instruct  
**Yêu cầu:** Chạy notebook, so sánh hai kiểu prompt theo chất lượng, số token và thời gian suy luận, trả lời các câu hỏi phần F1 và câu hỏi kết bài.

> **Kết luận:** prompt có cấu trúc **không phải lúc nào cũng tốt hơn**. Nó cải thiện rõ tác vụ **trích xuất** (EM 65% → 85%, F1 79% → 95%) và cải thiện nhẹ tác vụ **tóm tắt** (ROUGE-L 16.8% → 19.1%). Ngược lại, ở tác vụ **phân loại**, độ chính xác **giảm** từ 95% xuống 80%, trong khi input token tăng 66%. Mọi tác vụ đều tốn thêm 45–49 input token mỗi mẫu cho phần vai trò, quy tắc và định dạng.

---

## 1. Môi trường chạy

Máy cá nhân của em không có GPU NVIDIA (chỉ có Intel UHD, RAM 7.5 GB), nên em chạy notebook trên **GPU Tesla T4 của Google Colab** thông qua **Google Colab CLI**. Đây là công cụ dòng lệnh chính thức của Google: sửa notebook trên máy, còn code chạy trên máy ảo Colab, không cần mở giao diện web.

```bash
uv tool install google-colab-cli
colab new -s btth --gpu T4                          # tạo máy ảo Colab có GPU T4
colab exec -s btth -f BTTH_B2_M2.ipynb --timeout 900  # chạy notebook, ghi output về máy
colab stop -s btth                                  # tắt máy ảo
```

Môi trường: PyTorch 2.14.1 (CUDA 13.0), Transformers bản mới nhất (notebook tự cài bằng `%pip`), mô hình chạy ở `float16`. Tài khoản Colab miễn phí (0 compute unit) vẫn được cấp T4.

**Sửa lỗi thứ tự ô trong notebook.** Lần chạy đầu tiên dừng ở phần D với lỗi `NameError: name 'class_records' is not defined`. Nguyên nhân là ô "👀 So sánh đầu ra SST-2" nằm **trước** ô tạo `class_records`. Phần E cũng gặp đúng lỗi này: ô xem trước DialogSum nằm trước ô tạo `summary_records`. Em đổi chỗ hai cặp ô này và giữ nguyên toàn bộ code. Sau khi sửa, notebook chạy hết **18/18 ô code, không có ô nào lỗi**.

Thiết lập thí nghiệm giữ nguyên như notebook: cùng mô hình, cùng 20 mẫu validation mỗi bộ (`seed = 42`), sinh tham lam (`do_sample=False`). Hai kiểu prompt chỉ khác nhau ở cách diễn đạt yêu cầu. Em dùng nguyên các prompt khởi đầu của notebook, không sửa câu chữ.

---

## 2. Kết quả tổng hợp

| Tác vụ | Prompt | Chất lượng | Input token / mẫu | Output token / mẫu | Giây / mẫu |
|---|---|---|---|---|---|
| Trích xuất (SQuAD) | Cơ bản | EM 65.0% · F1 79.0% | 224.2 | 7.8 | 0.31 |
| | Có cấu trúc | **EM 85.0% · F1 95.0%** | 270.4 | 17.6 | 0.67 |
| Phân loại (SST-2) | Cơ bản | **Accuracy 95.0%** | 73.7 | 2.0 | 0.08 |
| | Có cấu trúc | Accuracy 80.0% | 122.5 | 7.0 | 0.27 |
| Tóm tắt (DialogSum) | Cơ bản | ROUGE-L 16.8% | 290.6 | 33.8 | 1.29 |
| | Có cấu trúc | **ROUGE-L 19.1%** | 335.6 | 29.2 | 1.12 |

**Chênh lệch (có cấu trúc trừ cơ bản):**

| Tác vụ | Δ chất lượng (điểm %) | Δ input token / mẫu | Δ input token (%) | Δ output token / mẫu | Δ giây / mẫu |
|---|---|---|---|---|---|
| Trích xuất | **+16.0** (F1) | +46.2 | +20.6% | +9.8 | +0.36 |
| Phân loại | **−15.0** | +48.8 | **+66.2%** | +5.0 | +0.19 |
| Tóm tắt | +2.3 | +45.0 | +15.5% | −4.6 | −0.17 |

---

## 3. Phân tích từng tác vụ

### 3.1. Trích xuất (SQuAD): prompt có cấu trúc thắng rõ

Prompt có cấu trúc yêu cầu *"Copy the shortest exact answer span"* và trả về JSON `{"answer": ...}`. Phần lớn lỗi của prompt cơ bản **không phải là trả lời sai**, mà là trả lời đúng nhưng **thừa chữ**, nên trượt Exact Match:

| Câu hỏi | Đáp án chuẩn | Prompt cơ bản | Prompt có cấu trúc |
|---|---|---|---|
| Whose First Law of Motion…? | Newton | *Newton's First Law of Motion* ✗ | *Newton* ✓ |
| Where did Korea border Kublai's territory? | northeast | *Korea bordered Kublai's territory along its northeastern border.* ✗ | *northeast* ✓ |
| What impact did the high school education movement have…? | an increase | *An increase in skilled workers* ✗ | *an increase* ✓ |
| Why do polar water bodies support more life? | due to their higher oxygen content | *Because they have a higher density of life due to their higher oxygen content.* ✗ | *due to their higher oxygen content* ✓ |

Prompt cơ bản trượt EM ở 7/20 câu, prompt có cấu trúc chỉ trượt 3/20. Quy tắc "cắt đúng đoạn ngắn nhất" khớp với cách SQuAD gán nhãn, nên F1 tăng lên 95%.

Prompt có cấu trúc cũng có lỗi riêng. Ở câu *"Where are longitudinal waves found?"*, nó trả lời *"in plasmas"*, chỉ khớp một phần với đáp án *"waves in plasmas"*, trong khi prompt cơ bản trả lời đúng *"In force-free magnetic fields"*. Ở câu về Le Grande, prompt cơ bản trả lời *UNANSWERABLE* dù đoạn văn có đáp án (*"impossible"*).

### 3.2. Phân loại (SST-2): prompt có cấu trúc kém hơn

Prompt cơ bản chỉ sai 1/20 câu, prompt có cấu trúc sai 4/20. Cả 4 lỗi đều cùng một kiểu: **đánh giá tích cực về một bộ phim có chủ đề u tối bị gán nhãn `negative`**.

| Đánh giá (nhãn chuẩn: positive) | Cơ bản | Có cấu trúc |
|---|---|---|
| *the film tunes into a grief that could lead a man across centuries.* | Positive ✓ | negative ✗ |
| *you'll gasp appalled and laugh outraged and possibly … shed an errant tear.* | Positive ✓ | negative ✗ |
| *fresnadillo's dark and jolting images have a way of plying into your subconscious like the nightmare…* | Positive ✓ | negative ✗ |
| *true tale of courage — and complicity — at auschwitz is a harrowing drama…* | negative ✗ | negative ✗ |

Em cho rằng nguyên nhân là định nghĩa nhãn trong prompt có cấu trúc: *"positive = favorable opinion; negative = unfavorable opinion"*. Những câu chứa nhiều từ mang sắc thái tiêu cực (*grief, appalled, nightmare, harrowing*) nhưng là lời khen về hiệu quả nghệ thuật lại không được quy tắc nào hướng dẫn cách xử lý. Mô hình 1.5B bám vào từ vựng bề mặt và chọn `negative`. Prompt cơ bản ngắn hơn lại để mô hình dùng "trực giác" đã học về đánh giá phim, và trực giác đó tốt hơn trong trường hợp này. Thêm cấu trúc chỉ có ích khi cấu trúc đó **đúng trọng tâm của lỗi**. Muốn sửa, có thể thêm một quy tắc kiểu *"judge the reviewer's opinion of the film, not the mood of its subject"*.

Hai prompt đều trả lời đúng định dạng (cơ bản: *Positive/negative*; có cấu trúc: `{"label": ...}`), không có đầu ra `invalid`. Vì vậy chênh lệch 15 điểm hoàn toàn do nhãn sai, không phải do lỗi parse.

### 3.3. Tóm tắt (DialogSum): tăng nhẹ, nhưng vẫn bịa chi tiết

ROUGE-L chỉ tăng 2.3 điểm, và mức điểm tuyệt đối của cả hai đều thấp (dưới 20%). Lý do là bản tham chiếu của DialogSum dùng văn phong riêng (*"#Person1# asks #Person2#…"*), còn mô hình viết theo kiểu *"The conversation discusses…"*. Đọc trực tiếp đầu ra thì thấy điểm khác biệt quan trọng hơn ROUGE:

- Prompt có cấu trúc giữ được **kết quả cuối** tốt hơn, đúng với yêu cầu "main topic and outcome". Ví dụ câu mẫu 19: *"#Person2# will recommend #Person1# to go to IKEA"* (khớp bản tham chiếu), còn prompt cơ bản không nhắc đến IKEA. Câu mẫu 18: prompt có cấu trúc nêu đúng ngân sách $10 và chiếc cà vạt $5.
- Prompt có cấu trúc ngắn hơn (−4.6 output token / mẫu), nhờ quy tắc *"one sentence only"*. Cũng nhờ vậy nó là tác vụ duy nhất mà prompt có cấu trúc **nhanh hơn** (−0.17 giây / mẫu), dù input dài hơn.
- **Prompt có cấu trúc vẫn bịa chi tiết** dù đã có quy tắc *"Do not invent details"*. Nó biến một cuộc mua laptop thành *"borrowing #Person2's laptop"* (mẫu 0), nhầm người xin lỗi từ Alice sang *"Adam"* (mẫu 17), và ở mẫu 15 lại cho rằng chính Susan xin nghỉ vì *"her wife's delivery"*, trong khi người xin nghỉ là #Person1#, còn Susan chỉ chuyển lời. ROUGE-L không bắt được những lỗi này (xem câu 4 ở mục 5).

---

## 4. Trả lời câu hỏi phần F1: Đọc kết quả đúng cách

**1. Prompt có cấu trúc tăng hay giảm chất lượng?**
Trích xuất **tăng** (EM +20 điểm, F1 +16 điểm). Tóm tắt **tăng nhẹ** (ROUGE-L +2.3 điểm). Phân loại **giảm** (Accuracy −15 điểm, tức sai thêm 3 câu trên 20).

**2. Prompt nào dùng nhiều input token hơn? Tăng bao nhiêu?**
Prompt có cấu trúc dùng nhiều hơn ở cả ba tác vụ. Số token tăng thêm gần như cố định, khoảng **45–49 token / mẫu**, đúng bằng độ dài phần "Role / Task / Rules / Output format" và các thẻ `<passage>`, `<review>`. Tỷ lệ phần trăm khác nhau vì phụ thuộc độ dài đầu vào gốc: SST-2 có câu đánh giá ngắn (~74 token), nên tăng **66.2%**, còn SQuAD (+20.6%) và DialogSum (+15.5%) có đoạn văn dài nên phần tăng chỉ là tỷ lệ nhỏ.

**3. Output token và thời gian có thay đổi tương tự nhau không?**
**Có, thời gian đi theo output token chứ không đi theo input token.** Trích xuất: output +9.8 token (vì JSON có thêm khung ```` ```json { "answer": … } ``` ````) thì thời gian +0.36 giây. Tóm tắt: output −4.6 token thì thời gian −0.17 giây, dù input tăng 45 token. Lý do là mô hình đọc toàn bộ prompt song song trong một lượt (prefill), nhưng phải sinh từng token đầu ra tuần tự (decode). Vì vậy mỗi token đầu ra tốn thời gian hơn nhiều so với mỗi token đầu vào.

**4. Có tác vụ nào tốn thêm token mà không tăng chất lượng?**
Có, đó là **phân loại**. Prompt có cấu trúc tốn thêm 48.8 input token / mẫu (+66.2%) và 5 output token / mẫu, thời gian tăng hơn gấp ba (0.08 → 0.27 giây / mẫu), nhưng accuracy **giảm** từ 95% xuống 80%. Tóm tắt cũng là trường hợp đáng cân nhắc: +15.5% input token chỉ đổi được +2.3 điểm ROUGE-L. Với 20 mẫu, mức chênh này nằm trong khoảng nhiễu.

**5. GPU USD so với token và thời gian. Vì sao USD = 0 không có nghĩa là không dùng tài nguyên?**
Em đặt `GPU_USD_PER_HOUR = 0.00675`, nên chi phí ước tính tỷ lệ thuận với **thời gian**, không phải số token. Tổng chi phí cho cả 120 lượt suy luận chỉ khoảng **0.00014 USD**. Đây cũng là lý do Δ USD ở tóm tắt bị âm dù input token tăng. Nếu đặt giá bằng 0 (Colab miễn phí), cột USD bằng 0, nhưng GPU T4 vẫn thật sự chạy: vẫn tốn điện, bộ nhớ (~3 GB cho trọng số fp16) và thời gian. Google chỉ chịu chi phí đó thay người dùng, kèm giới hạn quota. Khi chuyển sang API trả theo token hoặc GPU thuê theo giờ, chính số token và số giây đo được ở đây sẽ thành tiền. Ước tính này còn bỏ qua thời gian tải mô hình và thời gian GPU chờ.

---

## 5. Câu hỏi kết bài

**1. Tác vụ nào cấu trúc prompt giúp rõ nhất?**
**Trích xuất thông tin.** EM tăng từ 65% lên 85% và F1 từ 79% lên 95%, đổi lại +20.6% input token. Cải thiện đến từ quy tắc "copy the shortest exact answer span" và định dạng JSON: chúng ép mô hình trả về đúng đoạn văn mà bộ chấm mong đợi, thay vì trả lời bằng cả câu (xem bảng mục 3.1).

**2. Vì sao prompt có cấu trúc tốn input token hơn? Liên quan gì đến tokenization và context window?**
Mỗi phần thêm vào (vai trò, quy tắc, nhãn, định dạng, thẻ ranh giới) đều phải được tokenizer tách thành token, và thường là nhiều token hơn số từ. Ví dụ tokenizer của Qwen tách 12 từ đầu của prompt thành 15 token, vì dấu câu và các ký hiệu như `<passage>`, `{"label": …}` đều thành token riêng. Context window (32.768 token với Qwen2.5-1.5B) là giới hạn tổng của prompt cộng với đầu ra. Mỗi token dành cho chỉ dẫn là một token không còn dành được cho dữ liệu. Với các mẫu ở đây (tối đa ~340 token) thì chưa thành vấn đề. Nhưng với tài liệu dài, prompt quá dài có thể khiến dữ liệu bị cắt, đồng thời tăng chi phí và độ trễ cho mỗi lần gọi.

**3. Theo next-token prediction, vì sao đổi prompt thì câu trả lời đổi dù trọng số giữ nguyên?**
Mô hình tính phân phối xác suất của token tiếp theo **có điều kiện trên toàn bộ chuỗi phía trước**, tức P(token | prompt, các token đã sinh). Trọng số cố định, nhưng đầu vào thay đổi thì phân phối thay đổi. Khi prompt kết thúc bằng *"Output format: one JSON object…"*, token `{` hoặc ```` ``` ```` trở thành lựa chọn có xác suất cao nhất cho bước đầu tiên. Từ đó mỗi token sinh ra lại thành ngữ cảnh cho token sau. Với `do_sample=False`, đầu ra là tất định, nên mọi khác biệt giữa hai cột kết quả đều do prompt gây ra.

**4. Một đầu ra có vẻ hợp lý nhưng không đúng với dữ liệu.**
Tóm tắt hội thoại mẫu 0 với prompt có cấu trúc: *"The conversation was about #Person1 borrowing #Person2's laptop for a moment."* Câu này đúng ngữ pháp, nghe hợp lý, và bám vào câu mở đầu *"May I see that laptop for a moment?"*. Nhưng thực tế đó là một **cuộc mua bán**: người bán giới thiệu cấu hình và giá khuyến mãi, không có ai mượn máy. Mẫu 17 cũng tương tự: *"Adam is apologizing for being late…"*, trong khi người đến muộn và xin lỗi là **Alice**. Đây là **hallucination dạng không trung thực với nguồn (unfaithful)**: mô hình sinh chuỗi có xác suất cao theo khuôn mẫu ngôn ngữ, chứ không kiểm tra lại dữ liệu. Điều đáng chú ý là prompt đã có quy tắc *"Use only information in the dialogue. Do not invent details"*, nhưng quy tắc trong prompt **không đảm bảo** mô hình làm theo. Vẫn cần người đọc đối chiếu với nguồn.

**5. Bộ dữ liệu supervised đóng vai trò gì? Vì sao đây không phải fine-tuning?**
Nhãn và đáp án chuẩn (SQuAD, SST-2, DialogSum) chỉ dùng làm **thước đo**, để tính EM/F1, Accuracy và ROUGE-L sau khi mô hình đã sinh xong. Trong notebook không có bước tính loss trên nhãn, không gọi `backward()`, không có optimizer, và mô hình ở chế độ `model.eval()` trong `torch.inference_mode()`. Trọng số không thay đổi. Thứ thay đổi là **đầu vào** (prompt), nên đây là đánh giá kỹ thuật prompt (in-context), không phải huấn luyện. Ngoài ra, dữ liệu lấy từ **validation split**, càng không phải để học.

**6. Nếu tăng từ 20 lên 100 mẫu?**
- **Thời gian** tăng gần tuyến tính, khoảng 5 lần. Hiện mỗi mẫu tốn khoảng 3.7 giây suy luận (cộng cả 3 tác vụ × 2 prompt), nên 20 mẫu ≈ 75 giây, còn 100 mẫu ≈ 6 phút trên T4, chưa tính thời gian tải mô hình. Số token và chi phí cũng tăng 5 lần.
- **Độ tin cậy** tăng. Với 20 mẫu, mỗi câu đúng/sai làm accuracy thay đổi 5 điểm, và sai số chuẩn của accuracy ở mức 90% là khoảng ±6.7 điểm. Với 100 mẫu, mỗi câu chỉ còn 1 điểm và sai số chuẩn khoảng ±3 điểm. Khi đó có thể biết chênh lệch +2.3 điểm ROUGE-L ở tóm tắt là thật hay chỉ là nhiễu. Chênh lệch lớn như +16 F1 ở trích xuất có khả năng vẫn giữ nguyên.

---

## 6. Giới hạn

- Mỗi tác vụ chỉ có 20 mẫu. Các khác biệt nhỏ (đặc biệt là tóm tắt) chưa đủ để khẳng định có ý nghĩa thống kê.
- Em dùng nguyên các prompt khởi đầu của notebook, chưa thử viết lại theo phần "✏️ Tự làm". Kết quả phân loại cho thấy chỉ một dòng định nghĩa nhãn cũng có thể làm đổi kết luận, nên kết quả này phản ánh **hai prompt cụ thể**, không phải mọi "prompt có cấu trúc".
- Kết luận chỉ đúng cho Qwen2.5-1.5B-Instruct. Mô hình lớn hơn thường làm theo quy tắc tốt hơn và ít bị đánh lừa bởi từ vựng bề mặt.
- Các chỉ số tự động có giới hạn: EM phạt các câu trả lời đúng nhưng khác cách viết (*"On 1 February 2007"* bị tính sai ở cả hai prompt), còn ROUGE-L không phát hiện được hallucination như ví dụ ở câu 4.
- Thời gian đo trên một T4 dùng chung của Colab, nên có thể dao động giữa các lần chạy. Các chỉ số chất lượng thì không đổi, vì sinh tham lam là tất định: lần chạy đầu (dừng ở phần D) cho đúng EM/F1 của phần trích xuất như lần chạy cuối.
