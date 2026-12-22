# Báo cáo Buổi 5: Phân loại ảnh và giới hạn của đầu ra "một ảnh, một nhãn"

**Học viên:** Trương Nguyễn Minh Đăng  
**Ngày thực hiện:** 14/12/2026  
**Nội dung:** Chạy 2 notebook của Buổi 5, hoàn thành các ô ✏️ Tự làm, 🤔 Dự đoán, 💬 Giải thích và tổng hợp kết quả

| Bài | Notebook | Nội dung chính |
|---|---|---|
| 1 | `BTTH1_B5_M1.ipynb` | Phân loại chữ số viết tay 8×8 (`load_digits`) bằng MLP nhỏ, checkpoint theo `val_loss`, trả lời câu hỏi kết bài |
| 2 | `BTTH2_B5_M1.ipynb` | Dùng lại đúng mô hình đó cho ảnh màu CIFAR‑10 32×32, phân tích lỗi, rút ra câu hỏi mở sang Object Detection |

---

## 1. Môi trường chạy và các chỉnh sửa

Em dùng lại môi trường ảo `.venv` của các buổi trước (Linux, CPU Intel Core i5-10210U, không dùng GPU): Python 3.12, TensorFlow 2.22.0, scikit-learn 1.9.1.

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace Buoi5/BTTH1_B5_M1.ipynb Buoi5/BTTH2_B5_M1.ipynb
```

Bản notebook nhận về đã chạy trên Colab nhưng **ô tạo mô hình của Bài 2 báo lỗi** `NameError: name 'tf' is not defined` (do các ô được chạy không theo thứ tự). Em chạy lại toàn bộ từ đầu, cả 2 notebook đều chạy hết **không còn ô nào lỗi** (khoảng 1 phút 35 giây, gồm cả tải CIFAR‑10 lần đầu). Các chỉnh sửa em đã làm:

| Notebook | Ô | Chỉnh sửa | Lý do |
|---|---|---|---|
| Bài 1 | B2 (chia dữ liệu) | `test_size=0.2` → **`0.25`** ở lần chia thứ hai | Đề yêu cầu lấy 25% phần còn lại làm validation để được tỷ lệ 60/20/20. Với 0.2 thì chỉ được 64/16/20 |
| Bài 1 | Câu hỏi kết bài | Thêm ô "✍️ Trả lời của em" | Trả lời 3 câu hỏi 💬 |
| Bài 2 | C1 | Thêm ô "✍️ Dự đoán của em" trước khi huấn luyện | Yêu cầu 🤔 dự đoán |
| Bài 2 | `model.fit` | `verbose=1` → `verbose=2` | Log mỗi epoch một dòng, tránh thanh tiến trình làm notebook phình to. Không ảnh hưởng kết quả |
| Bài 2 | C2, C3 | Thêm ô trả lời C2 và ô code ✏️ tính độ chính xác từng lớp, 5 cặp nhầm nhiều nhất | Trả lời câu hỏi C2 bằng số liệu cụ thể |
| Bài 2 | Cuối bài | Thêm **Phần D**: nhận xét, giải thích và câu hỏi mang sang Buổi 5 | Mục tiêu bài: "xác định câu hỏi cần mang sang Buổi 5" |

Bản gốc trước khi sửa được lưu trong `Buoi5/.backup_truoc_khi_chay/`.

---

## 2. Bài 1: Phân loại ảnh chữ số (`BTTH1_B5_M1.ipynb`)

### Ô cài đặt

Bộ dữ liệu có **1.797 ảnh** 8×8, nhãn 0–9.

![Ô cài đặt](anh/bai01_o01.png)

### Phần A: Khám phá dữ liệu

**A1. Ảnh được biểu diễn bằng số.** Mỗi ảnh là lưới 8×8, trải ra thành vector 64 pixel, kiểu `float64`, giá trị từ 0 đến 16.

![A1 ảnh mẫu](anh/bai01_o03.png)

**A2. Phân bố nhãn và pixel.** Các lớp gần như cân bằng (174–183 ảnh/lớp). Phần lớn pixel bằng 0 (nền), còn lại tập trung ở giá trị cao (nét chữ).

![A2 phân bố](anh/bai01_o05.png)

**A3. Kiểm tra chất lượng:** 0 pixel thiếu, khoảng pixel hợp lệ 0–16, 0 ảnh trùng hoàn toàn.

![A3 kiểm tra](anh/bai01_o07.png)

### Phần B: Tiền xử lý và chia dữ liệu

**B2. Chia train / validation / test** có phân tầng (đã sửa `test_size=0.25`):

| Tập | Số ảnh | Tỷ lệ |
|---|---|---|
| Train | 1.077 | 60% |
| Validation | 360 | 20% |
| Test | 360 | 20% |

![B2 chia dữ liệu](anh/bai01_o10.png)

**B3. Chuẩn hóa** chia cho 16, đưa pixel về [0, 1].

![B3 chuẩn hóa](anh/bai01_o12.png)

### Phần C: Huấn luyện mô hình

Mạng `Input(64) → Dense(64, ReLU) → Dense(10, softmax)`, **4.810 tham số**, Adam (lr = 0.001), 30 epoch, batch 32. Callback `ModelCheckpoint` lưu mô hình có `val_loss` thấp nhất.

![C1 mô hình](anh/bai01_o14.png)

![C1 huấn luyện](anh/bai01_o16.png)

**C2. Đường học.** Train và validation tăng cùng nhau, khoảng cách nhỏ (0,984 so với 0,956). Validation loss giảm đều cả 30 epoch nên checkpoint tốt nhất nằm ở **epoch 30** (val_loss = 0,137). Mô hình chưa quá khớp, có thể vẫn học thêm được nếu tăng epoch.

![C2 accuracy](anh/bai01_o18.png)

![C2 loss và checkpoint](anh/bai01_o19.png)

### Phần D: Đánh giá và suy luận

**D1. Đánh giá một lần trên test** bằng checkpoint tốt nhất: **Test accuracy = 96,4%**, test loss = 0,132.

![D1 test](anh/bai01_o21.png)

**Dự đoán một ảnh trong test:** mô hình đoán **5**, nhãn thật **5**, xác suất 0,96 (xác suất còn lại chủ yếu dồn vào chữ số 9 với 0,03, hai chữ số có nét cong phía trên giống nhau).

![D1 dự đoán](anh/bai01_o22.png)

### 💬 Trả lời câu hỏi kết bài

**1. `X` và `y` là gì?**
- `X` là đặc trưng đầu vào: mỗi ảnh chữ số 8×8 được trải thành vector **64 pixel** (0–16, sau chuẩn hóa là 0–1). Toàn bộ `X` có dạng `(1797, 64)`.
- `y` là nhãn: chữ số thật (0–9) của mỗi ảnh, dạng `(1797,)`. Mô hình học ánh xạ từ `X` sang `y`.

**2. Vì sao giữ test riêng đến bước cuối?**
Test đóng vai "dữ liệu mới chưa từng thấy", cho ước lượng trung thực khi dùng thật. Nếu dùng test để chọn epoch, số nơ-ron, learning rate… thì mô hình đã gián tiếp khớp vào test và con số cuối sẽ lạc quan hơn thực tế. Chọn mô hình phải dựa vào validation (ở đây checkpoint theo `val_loss`); test chỉ dùng **một lần**.

**3. Ảnh có nhiều vật thể, cần biết từng vật ở đâu: đầu ra còn thiếu gì?**
Mô hình chỉ trả về **một nhãn cho cả ảnh**. Còn thiếu:
- **Số lượng vật thể** trong ảnh;
- **Vị trí** từng vật, tức một **bounding box** (x, y, rộng, cao);
- **Nhãn và độ tin cậy riêng** cho từng vật.

Đó chính là đầu ra của **Object Detection** (Buổi 5): danh sách `(nhãn, bounding box, độ tin cậy)` cho mỗi vật thể.

---

## 3. Bài 2: Cùng mô hình, ảnh khó hơn (`BTTH2_B5_M1.ipynb`)

### Ô cài đặt và dữ liệu

CIFAR‑10 gốc: 50.000 ảnh train, 10.000 ảnh test, ảnh màu 32×32×3, 10 lớp.

![Ô cài đặt](anh/bai02_o01.png)

### Phần A: Khám phá dữ liệu

**A1.** Vật thể nằm ở nhiều vị trí, kích thước, góc nhìn, trên nền rất khác nhau, khác hẳn ảnh chữ số nền trắng.

![A1 ảnh mẫu](anh/bai02_o03.png)

**A2.** Ảnh `uint8`, pixel 0–255, không có pixel thiếu, mỗi lớp đúng 5.000 ảnh (cân bằng tuyệt đối). Histogram pixel trải đều khắp 0–255.

![A2 phân bố](anh/bai02_o05.png)

### Phần B: Tiền xử lý và chia dữ liệu

Lấy mẫu phân tầng 10.000 ảnh → **8.000 train + 2.000 validation**. Lấy riêng **2.000 ảnh test** từ bộ test chính thức. Chia cho 255 rồi trải thành vector **3.072** phần tử.

![B1 tiền xử lý](anh/bai02_o07.png)

### Phần C: Dùng lại mô hình Bài 1

**🤔 Dự đoán của em (trước khi chạy):** kết quả sẽ **thấp hơn nhiều** so với 96% của Bài 1, khoảng 30–45%, vì vật thể trong CIFAR‑10 nằm trên nền phức tạp, ở nhiều vị trí. MLP trải ảnh thành vector nên mất thông tin không gian, và 64 nơ-ron ẩn là quá ít cho 3.072 đầu vào.

**C1.** Cùng kiến trúc, chỉ đổi đầu vào thành 3.072 → **197.322 tham số** (gấp 41 lần Bài 1). Huấn luyện 100 epoch, batch 128.

![C1 mô hình](anh/bai02_o10.png)

![C1 huấn luyện](anh/bai02_o11.png)

**C2. Đường cong và kết quả**

![C2 đường cong](anh/bai02_o13.png)

Test accuracy chỉ **36,3%** (test loss 1,858), đúng với dự đoán.

![C2 test](anh/bai02_o15.png)

**Trả lời câu hỏi C2:**
- **Tốt hơn đoán ngẫu nhiên?** Có. Validation đạt khoảng 0,38 (cao nhất 0,401 ở epoch 19), gần gấp 4 lần mức 10%, nhưng rất xa mức 96% của Bài 1.
- **Khoảng cách train – validation:** train accuracy tăng mãi tới 0,515, còn validation đứng yên quanh 0,38 từ khoảng epoch 20. Validation loss chạm đáy **1,745 ở epoch 47** rồi tăng lại 1,81, trong khi train loss vẫn giảm (1,387). Đây là dấu hiệu **quá khớp**. Chạy đủ 100 epoch không có lợi, nên dừng sớm theo `val_loss`.

**C3. Mô hình nhầm gì**

![C3 ma trận nhầm lẫn](anh/bai02_o17.png)

Em bổ sung một ô code tính độ chính xác từng lớp và các cặp nhầm nhiều nhất:

![C3 bổ sung](anh/bai02_o18.png)

| Lớp | Độ chính xác | | Cặp nhầm (thật → đoán) | Số ảnh / 200 |
|---|---|---|---|---|
| tàu | **55,5%** | | chim → hươu | **64** |
| ếch | 52,5% | | máy bay → tàu | 51 |
| hươu | 46,0% | | mèo → ếch | 46 |
| ngựa | 44,0% | | ếch → hươu | 40 |
| máy bay | 42,5% | | xe tải → ô tô | 39 |
| ô tô | 38,0% | | | |
| xe tải | 37,0% | | | |
| mèo | 22,0% | | | |
| chó | 20,5% | | | |
| chim | **5,5%** | | | |

Các cặp nhầm hầu hết có **màu nền giống nhau**: máy bay trên trời xanh với tàu trên biển xanh; chim, ếch, hươu đều hay đứng trên nền cỏ/đất. Mô hình đang dựa vào **màu nền** nhiều hơn hình dạng vật thể. Lớp "chim" gần như không nhận ra được (5,5%), 1/3 số ảnh chim bị đoán thành hươu.

![C3 ví dụ sai](anh/bai02_o19.png)

### Phần D: Nhận xét và câu hỏi mang sang Buổi 5

| | Bài 1: chữ số 8×8 | Bài 2: CIFAR‑10 32×32×3 |
|---|---|---|
| Số đặc trưng đầu vào | 64 | 3.072 |
| Số tham số | 4.810 | 197.322 |
| Train accuracy cuối | 0,984 | 0,515 |
| Validation accuracy cuối | 0,956 | 0,378 |
| **Test accuracy** | **96,4%** | **36,3%** |

**Vì sao cùng mô hình mà kết quả giảm mạnh?**
1. **MLP trải ảnh thành vector**, mất cấu trúc không gian: mạng không biết pixel nào nằm cạnh pixel nào, một con mèo dịch sang trái vài pixel đã là một vector khác hẳn.
2. **Ảnh tự nhiên phức tạp**: vị trí, kích thước, góc nhìn, màu sắc thay đổi, nền lẫn với vật, nên mô hình bám vào màu nền.
3. **Ít dữ liệu so với số tham số**, và chỉ 64 nơ-ron ẩn, nên mạng vừa thiếu khả năng biểu diễn vừa dễ học thuộc.

→ Hướng cải thiện: **mạng tích chập (CNN)** giữ ảnh ở dạng 32×32×3 và học bộ lọc cục bộ dùng chung trên toàn ảnh, kết hợp data augmentation và early stopping theo `val_loss`.

**❓ Câu hỏi mang sang Buổi 5.** Ngay cả khi phân loại tốt, đầu ra "**một ảnh → một nhãn**" vẫn chưa đủ:
- Ảnh có **nhiều vật thể** (nhiều chai nước trên kệ, nhiều xe trên đường) thì một nhãn chung nói được gì?
- Làm sao biết **mỗi vật nằm ở đâu** và **có bao nhiêu vật**?
- Khi mô hình dựa vào nền để đoán (biển → "tàu"), làm sao buộc nó **nhìn đúng vùng chứa vật**?

→ **Object Detection** trả lời các câu hỏi này: dự đoán **nhãn + bounding box + độ tin cậy** cho từng vật thể, đánh giá bằng **IoU** và **mAP**.

---

## 4. Kết luận

| Câu hỏi | Điều em rút ra |
|---|---|
| Quy trình phân loại ảnh gồm gì? | Khám phá dữ liệu → kiểm tra chất lượng → chia train/val/test phân tầng → chuẩn hóa → huấn luyện có checkpoint theo val → đánh giá test **một lần** |
| MLP nhỏ có đủ cho chữ số 8×8? | Đủ: test accuracy **96,4%**, không quá khớp |
| Cùng MLP có đủ cho ảnh tự nhiên? | Không: CIFAR‑10 chỉ đạt **36,3%**, có quá khớp, nhầm nhiều giữa các lớp có nền giống nhau |
| Vì sao? | Trải ảnh thành vector làm mất cấu trúc không gian, mô hình bám vào màu nền. Cần CNN |
| Đầu ra phân loại còn thiếu gì? | Số lượng, vị trí (bounding box), nhãn và độ tin cậy cho **từng** vật thể, tức bài toán **Object Detection** của Buổi 5 |
