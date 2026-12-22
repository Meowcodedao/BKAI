# Báo cáo Buổi 3: Máy học hoạt động như thế nào?

**Học viên:** Trương Nguyễn Minh Đăng  
**Ngày thực hiện:** 07/12/2026  
**Nội dung:** Chạy 3 notebook của Buổi 3 và tổng hợp kết quả

| Bài | Notebook | Nội dung chính |
|---|---|---|
| 1 | `01_mo_hinh_dau_tien-Buiquangtrieu.ipynb` | Huấn luyện mạng nơ-ron đầu tiên; so sánh hàm kích hoạt `linear` và `relu` |
| 2 | `02_duong_cong_va_qua_khop.ipynb` | Đọc đường cong huấn luyện; nhận biết và xử lý quá khớp (Dừng sớm, Dropout) |
| 3 | `03_thi_nghiem_sieu_tham_so.ipynb` | Thí nghiệm với tốc độ học và các siêu tham số trên Fashion-MNIST |

---

## 1. Cài đặt môi trường

Các notebook được thiết kế cho Google Colab nhưng chỉ dùng các thư viện Python thông dụng, không dùng tính năng riêng của Colab (Google Drive, GPU...). Vì vậy em cài môi trường và chạy trực tiếp trên máy cá nhân.

**Cấu hình máy:** Linux, CPU Intel Core i5-10210U, không dùng GPU.

**Các bước cài đặt:**

```bash
# 1. Tạo môi trường ảo Python 3.12
uv venv .venv --python 3.12

# 2. Cài các thư viện cần thiết
uv pip install --python .venv/bin/python \
    tensorflow-cpu numpy pandas matplotlib scikit-learn jupyter nbconvert ipykernel

# 3. Chạy từng notebook từ đầu đến cuối, lưu lại toàn bộ kết quả
.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_mo_hinh_dau_tien-Buiquangtrieu.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace 02_duong_cong_va_qua_khop.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace 03_thi_nghiem_sieu_tham_so.ipynb
```

**Phiên bản thư viện:**

| Thư viện | Phiên bản |
|---|---|
| Python | 3.12.16 |
| TensorFlow | 2.22.0 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |
| scikit-learn | 1.9.1 |

**Thời gian chạy:** Bài 1 khoảng 1 phút 20 giây, Bài 2 khoảng 1 phút 40 giây, Bài 3 khoảng 2 phút 20 giây (trong đó có tải bộ dữ liệu Fashion-MNIST). Cả 3 notebook chạy hết, không ô nào báo lỗi.

Ô cài đặt của cả 3 bài đều báo thành công:

![Ô cài đặt Bài 1](anh/bai01_o01.png)

---

## 2. Bài 1: Huấn luyện mô hình AI đầu tiên

### Phần A: Bài toán "Tôi có qua môn được không?"

**A1. Dữ liệu.** 200 sinh viên, mỗi bạn có 2 đặc trưng: số buổi đi học (x1) và số giờ làm đồ án (x2). Nhãn 1 là Đậu, 0 là Trượt.

![A1 dữ liệu](anh/bai01_o05.png)

**A2. Chia dữ liệu.** 150 sinh viên để huấn luyện (train), 50 sinh viên để kiểm tra (validation), tỉ lệ 75/25.

![A2 chia dữ liệu](anh/bai01_o07.png)

**A3–A4. Tạo mô hình.** Mạng 2 đầu vào → 3 nơ-ron ẩn (ReLU) → 1 đầu ra (sigmoid), có 13 trọng số cần học. Khi chưa học, mô hình đoán bừa: đầu vào [4, 5] cho ra 0.07 (Trượt).

![A3 tạo mô hình](anh/bai01_o09.png)

**A5. Huấn luyện.** Dùng Adam (learning_rate = 0.01), 60 epoch, batch 16. Val loss giảm từ 0.86 xuống 0.21, độ chính xác trên tập validation đạt **90%**.

![A5 huấn luyện](anh/bai01_o11.png)

**A6. Quá trình học (khung hình cuối, epoch 60).** Đường phân chia tách được hai nhóm; hai đường loss của train và validation cùng giảm và nằm sát nhau, tức là mô hình học tốt, không học vẹt.

![A6 quá trình học](anh/bai01_o13.png)

**A7. Suy luận.** Sau khi học, cùng đầu vào [4, 5] mô hình cho ra 0.85 (Đậu); đầu vào [1, 2] cho ra 0.06 (Trượt).

![A7 suy luận](anh/bai01_o15.png)

### Phần B: Bài tập tự làm với dữ liệu hình trăng khuyết

**B1. Dữ liệu.** 300 điểm hình hai trăng khuyết lồng nhau (`make_moons`, noise = 0.2): không thể tách bằng một đường thẳng.

![B1 dữ liệu trăng khuyết](anh/bai01_o17.png)

**B2. Chia dữ liệu 70/30.** Ô tự chấm xác nhận: train 210 điểm, validation 90 điểm.

![B2 chia dữ liệu](anh/bai01_o20.png)

**B3. Mô hình 1, hàm kích hoạt `linear`.** 3 lớp ẩn, mỗi lớp 16 nơ-ron. Đúng cấu trúc, val accuracy = **0.90**.

![B3 mô hình linear](anh/bai01_o24.png)

**B4. Mô hình 2, hàm kích hoạt `relu`.** Chỉ đổi `linear` thành `relu`. Val accuracy = **1.00**.

![B4 mô hình relu](anh/bai01_o26.png)

**B5. So sánh.**

![B5 so sánh ranh giới](anh/bai01_o28.png)

**Nhận xét:** Dù có 3 lớp ẩn, mạng `linear` vẫn chỉ vẽ được **một đường thẳng**, vì ghép nhiều hàm tuyến tính lại vẫn là một hàm tuyến tính. Mạng `relu` uốn được đường phân chia theo hình trăng khuyết nên phân loại đúng toàn bộ tập validation. Đây chính là lý do mạng nơ-ron cần hàm kích hoạt phi tuyến.

![Thử dự đoán một điểm](anh/bai01_o30.png)

---

## 3. Bài 2: Đọc đường cong huấn luyện và học quá khớp

### Phần A: Mô hình "học vẹt"

**A1.** Chỉ 50 điểm dữ liệu nhiều nhiễu nhưng mô hình rất lớn (2 lớp × 128 nơ-ron), huấn luyện 200 epoch.

![A1 dữ liệu](anh/bai02_o03.png)

Kết quả: **train accuracy 98%** nhưng **validation accuracy chỉ 80%**, dấu hiệu rõ của quá khớp.

![A1 mô hình gốc](anh/bai02_o04.png)

**A2. Đường cong và đường phân chia (epoch cuối).** Đường phân chia uốn éo để ôm từng điểm nhiễu của tập train, trong khi val loss đi lên.

![A2 quá trình học](anh/bai02_o06.png)

**A3. Chẩn đoán 3 "bệnh nhân".** Em chẩn đoán đúng cả ba:
- **A:** quá khớp (train giảm, validation đi lên)
- **B:** học chưa đủ (cả hai đường đều cao, gần như không giảm)
- **C:** khớp tốt (hai đường cùng giảm, nằm sát nhau)

![A3 ba bệnh nhân](anh/bai02_o08.png)
![A3 chấm chẩn đoán](anh/bai02_o09.png)

### Phần B: Bài tập tự làm

**B1. Tự vẽ đường cong** từ `lich_su.history["loss"]` và `lich_su.history["val_loss"]`.

![B1 tự vẽ đường cong](anh/bai02_o11.png)

**B2. Tìm epoch nên dừng** bằng `np.argmin(val_loss) + 1`: val loss thấp nhất tại **epoch 9** (0.28), sau đó mô hình bắt đầu học vẹt.

![B2 epoch tốt nhất](anh/bai02_o13.png)

**B3. Cách chữa 1: Dừng sớm** (`EarlyStopping` theo dõi `val_loss`). Mô hình tự dừng sau **29 epoch** thay vì 200.

![B3 dừng sớm](anh/bai02_o15.png)

**B4. Cách chữa 2: Dropout** với 2 lớp Dropout, mỗi lớp tắt ngẫu nhiên 50% nơ-ron khi huấn luyện.

![B4 dropout](anh/bai02_o17.png)

**B5. So sánh ba mô hình.**

| Cách làm | Số epoch | Val loss | Val accuracy |
|---|---|---|---|
| Gốc | 200 | 1.58 | 0.80 |
| Dừng sớm | 29 | **0.28** | **0.88** |
| Dropout | 200 | 0.43 | 0.86 |

![B5 so sánh ba cách](anh/bai02_o19.png)

**Nhận xét:** Cả hai cách chữa đều giảm mạnh val loss (từ 1.58 xuống 0.28 và 0.43). Accuracy chỉ đếm đúng/sai nên chênh lệch nhỏ, còn loss phạt nặng những dự đoán sai mà lại "rất tự tin", vì vậy val loss phản ánh rõ hơn việc mô hình gốc đã học vẹt. Dừng sớm vừa cho kết quả tốt nhất vừa tiết kiệm thời gian huấn luyện.

---

## 4. Bài 3: Thí nghiệm với siêu tham số

### Phần A: Tốc độ học

**A1. Xuống núi với ba độ dài bước chân** (0.9, 1.0, 1.2).

![A1 xuống núi](anh/bai03_o03.png)

**A2. Huấn luyện với 3 tốc độ học.**

| learning_rate | Val loss cuối | Val accuracy cuối |
|---|---|---|
| 0.001 (rất nhỏ) | 0.49 | 0.87 |
| 0.5 (vừa) | **0.14** | **0.93** |
| 20 (quá lớn) | 2.44 | 0.58 |

![A2 so sánh tốc độ học](anh/bai03_o05.png)

**Nhận xét:** Bước quá nhỏ thì val loss gần như nằm ngang, 40 epoch vẫn chưa đủ. Bước vừa thì loss giảm đều và thấp nhất. Bước quá lớn thì loss dao động mạnh quanh 2–2.5, mô hình nhảy qua đáy và không hội tụ.

### Phần B: Tự làm thí nghiệm

Em đổi `learning_rate` với 3 giá trị 0.05, 0.5 và 5, giữ nguyên các tham số khác.

| learning_rate | Val loss cuối | Val accuracy cuối |
|---|---|---|
| 0.05 | 0.25 | 0.90 |
| 0.5 | **0.14** | **0.93** |
| 5 | 0.18 | 0.93 |

![B thí nghiệm của em](anh/bai03_o07.png)

**Nhận xét:** Với 0.05 val loss giảm đều nhưng chậm. Với 0.5 val loss giảm đều và thấp nhất. Với 5 đường val loss **giật mạnh** (có lúc vọt lên 0.85 ở epoch 2 và 0.34 ở epoch 33), giống người xuống núi bước quá dài nên bị nhảy qua đáy, dù cuối cùng accuracy vẫn tương đương.

### Phần C: Thử thách Fashion-MNIST

Dữ liệu gồm 2400 ảnh quần áo 28×28 để học và một tập ảnh riêng để thi thử.

![C dữ liệu Fashion-MNIST](anh/bai03_o09.png)

**C1. Năm lượt thử:**

| Lượt | learning_rate | Số nơ-ron | Epochs | Batch | Dropout | Train acc | Val acc |
|---|---|---|---|---|---|---|---|
| 1 | 0.001 | 128 | 15 | 32 | 0.0 | 0.926 | 0.820 |
| 2 | 0.1 | 50 | 15 | 32 | 0.0 | 0.493 | 0.408 |
| 3 | 0.001 | 128 | 30 | 32 | 0.0 | 0.961 | 0.828 |
| 4 🏆 | 0.001 | 128 | 30 | 32 | 0.3 | 0.928 | **0.845** |
| 5 | 0.001 | 128 | 50 | 32 | 0.0 | 0.975 | 0.842 |

![C1 nhật ký 5 lượt](anh/bai03_o11.png)

Quá trình thử:
- **Lượt 1:** dùng bộ tham số gợi ý, đạt 82.0%.
- **Lượt 2:** thử tốc độ học lớn (0.1) với ít nơ-ron: mô hình gần như không học được (val 40.8%), đúng như Phần A dự báo.
- **Lượt 3:** quay lại 0.001 và tăng lên 30 epoch: train tăng lên 96.1% nhưng val chỉ nhích lên 82.8%, khoảng cách train/val bắt đầu lớn.
- **Lượt 4:** giữ nguyên lượt 3 và thêm Dropout 0.3: train giảm còn 92.8% nhưng val tăng lên **84.5%**, đây là lượt tốt nhất.
- **Lượt 5:** bỏ Dropout và tăng lên 50 epoch: train lên tới 97.5% nhưng val không tăng (84.2%), mô hình bắt đầu học vẹt.

**C2. Dự đoán của mô hình tốt nhất.** Hàng trên là ảnh đoán đúng, hàng dưới là ảnh đoán sai.

![C2 dự đoán](anh/bai03_o13.png)

**Trả lời câu hỏi cuối bài:**
1. Val accuracy cao nhất là **84.5%** ở lượt 4, với bộ tham số (0.001, 128, 30, 32, 0.3).
2. Lượt học được nhiều nhất là **lượt 4**: chỉ thêm Dropout mà val tăng từ 82.8% lên 84.5%, trong khi train lại giảm. Điều đó cho thấy vấn đề ở lượt 3 là học vẹt chứ không phải học chưa đủ.
3. Chênh lệch train và val của lượt tốt nhất là 0.928 − 0.845 = **0.083**. Khoảng cách này nhỏ hơn hẳn lượt 3 (0.133) và lượt 5 (0.133), nên mô hình đang **khớp tương đối tốt**.

---

## 5. Kết luận

| Câu hỏi | Điều em rút ra |
|---|---|
| Máy học thế nào? | Dự đoán → đo sai số (loss) → cập nhật trọng số → lặp lại qua nhiều epoch |
| Vì sao cần hàm phi tuyến? | Không có hàm phi tuyến thì nhiều lớp vẫn chỉ vẽ được đường thẳng (val acc 0.90 so với 1.00) |
| Làm sao biết đang học vẹt? | Vẽ cả đường train và validation; train tiếp tục giảm còn val loss đi lên là học vẹt |
| Chữa học vẹt thế nào? | Dừng sớm (val loss từ 1.58 xuống 0.28) và Dropout (val loss xuống 0.43) |
| Tốc độ học ảnh hưởng thế nào? | Quá nhỏ thì học chậm, quá lớn thì loss dao động và không hội tụ |
| Chọn siêu tham số thế nào? | Mỗi lượt chỉ đổi một hoặc hai tham số, theo dõi khoảng cách train/val để quyết định bước tiếp theo |
