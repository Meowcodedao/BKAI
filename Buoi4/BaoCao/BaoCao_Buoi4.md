# Báo cáo Buổi 4: Siêu tham số, đánh giá và cải thiện mô hình

**Học viên:** Trương Nguyễn Minh Đăng  
**Ngày thực hiện:** 11/12/2026  
**Nội dung:** Chạy 2 notebook của Buổi 4, làm 2 bài tập và tổng hợp kết quả

| Bài | Notebook | Nội dung chính |
|---|---|---|
| 1 | `BTTH1_B4_M1.ipynb` | Thí nghiệm siêu tham số; **Bài tập 1: ảnh hưởng của Dropout** trên Fashion-MNIST |
| 2 | `BTTH2_B4_M1.ipynb` | Đánh giá, phân tích lỗi, cải thiện mô hình dự báo hủy tour; **Bài tập 2: chi phí cảnh báo sai** theo ngưỡng |

---

## 1. Môi trường chạy

Em dùng lại môi trường ảo `.venv` của Buổi 3 (Linux, CPU Intel Core i5-10210U, không dùng GPU), gồm Python 3.12.16, TensorFlow 2.22.0, NumPy 2.5.5, pandas 3.1.2, matplotlib 3.11.2 và scikit-learn 1.9.1.

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace BTTH1_B4_M1.ipynb BTTH2_B4_M1.ipynb
```

Cả 2 notebook chạy hết trong khoảng **1 phút 40 giây**, không ô nào báo lỗi. Ô cài đặt của cả hai bài đều báo thành công:

![Ô cài đặt Bài 1](anh/bai01_o01.png)
![Ô cài đặt Bài 2](anh/bai02_o01.png)

---

## 2. Bài 1: Thí nghiệm với siêu tham số (`BTTH1_B4_M1.ipynb`)

### Phần A: Tốc độ học

**A1. Xuống núi với ba độ dài bước chân** (0.9, 1.0, 1.2). Bước nhỏ thì hội tụ chậm, bước vừa thì tới đáy gọn, bước quá lớn thì nhảy qua đáy và phân kỳ.

![A1 xuống núi](anh/bai01_o03.png)

**A2. Mạng nơ-ron thật trên dữ liệu trăng khuyết (SGD).**

| learning_rate | Val loss cuối | Val accuracy cuối |
|---|---|---|
| 0.001 (rất nhỏ) | 0.49 | 0.87 |
| 0.5 (vừa) | **0.14** | **0.93** |
| 20 (quá lớn) | 2.44 | 0.58 |

![A2 so sánh tốc độ học](anh/bai01_o05.png)

### Phần B: Thí nghiệm tự chọn

Đổi `learning_rate` với 3 giá trị 0.05, 0.5 và 5, giữ nguyên các tham số khác.

| learning_rate | Val loss cuối | Val accuracy cuối |
|---|---|---|
| 0.05 | 0.25 | 0.90 |
| 0.5 | **0.14** | **0.93** |
| 5 | 0.18 | 0.93 |

![B thí nghiệm](anh/bai01_o07.png)

### Phần C: Fashion-MNIST

Dữ liệu gồm 2.400 ảnh quần áo 28×28 để học và 600 ảnh để thi thử (validation).

![C dữ liệu Fashion-MNIST](anh/bai01_o09.png)

### ✏️ Bài tập 1: Ảnh hưởng của Dropout (5 điểm)

**Cách làm.** Trong mục C1, em gọi `thu_mot_lan` hai lần. Hai lượt chỉ khác nhau ở `dropout` (0 và 0.3), các tham số còn lại giữ nguyên: `learning_rate = 0.01`, `so_noron = 100`, `epochs = 30`, `batch_size = 64`. Hàm đặt `set_random_seed(42)` trước mỗi lượt nên khác biệt giữa hai lượt chỉ đến từ Dropout.

**Lượt 1: dropout = 0**

![Lượt 1 dropout 0](anh/bai01_o11.png)

**Lượt 2: dropout = 0.3**

![Lượt 2 dropout 0.3](anh/bai01_o12.png)

**Bảng kết quả:**

| Lượt | dropout | Train accuracy | Val accuracy | Chênh lệch (Train − Val) |
|---|---|---|---|---|
| 1 | 0 | 0.933 | **0.817** | 0.116 |
| 2 | 0.3 | 0.863 | 0.813 | 0.050 |

![Bảng kết quả Bài 1](anh/bai01_o13.png)

**Nhận xét:** Trong thí nghiệm này Dropout **không cải thiện** Val accuracy: 0.813 so với 0.817, giảm nhẹ 0.4 điểm, coi như ngang nhau. Dropout chỉ làm giảm quá khớp: Train accuracy giảm từ 0.933 xuống 0.863, khoảng cách Train – Val thu hẹp từ 0.116 còn 0.050.

> Ghi chú thêm: ở Buổi 3, với cấu hình `learning_rate = 0.001`, 128 nơ-ron, batch 32, Dropout 0.3 đã nâng Val accuracy từ 0.828 lên 0.845. Như vậy tác dụng của Dropout lên Val accuracy phụ thuộc vào các siêu tham số còn lại, nên phải thử mới biết.

**C2. Dự đoán của mô hình tốt nhất (lượt 1).** Hàng trên là ảnh đoán đúng, hàng dưới là ảnh đoán sai; phần lớn lỗi là nhầm giữa các loại áo (áo sơ mi, áo len, áo khoác), những ảnh mà người nhìn ảnh 28×28 cũng dễ nhầm.

![C2 dự đoán](anh/bai01_o16.png)

---

## 3. Bài 2: Đánh giá, phân tích lỗi và cải thiện mô hình (`BTTH2_B4_M1.ipynb`)

Bối cảnh: ABC Travel có mô hình dự đoán đơn đặt tour nào sẽ bị hủy. Bộ kiểm thử có **1.000 đơn**, trong đó **116 đơn bị hủy (11,6%)**.

![Dữ liệu](anh/bai02_o02.png)

### Phần A: Đánh giá v1 trên bộ kiểm thử (ngưỡng 0.2)

**Ma trận nhầm lẫn của v1:** bắt được 70/116 đơn hủy, bỏ sót 46, báo nhầm 111.

![Ma trận nhầm lẫn v1](anh/bai02_o06.png)

| | Accuracy | Balanced Acc | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Mốc: luôn đoán "không hủy" | **0.884** | 0.500 | 0.000 | 0.000 | 0.000 |
| Mô hình v1 | 0.843 | **0.739** | **0.387** | **0.603** | **0.471** |

![So sánh với mốc](anh/bai02_o08.png)

Mốc có Accuracy cao hơn nhưng không bắt được đơn hủy nào. Với dữ liệu mất cân bằng, phải nhìn Recall, Precision, F1 và Balanced Accuracy.

### Phần B: Phân tích lỗi theo nhóm

Kênh **đại lý** bị bỏ sót nhiều nhất (Recall chỉ 0.494).

![Theo kênh v1](anh/bai02_o10.png)

| Nhóm lỗi | Số lỗi | Thiệt hại (triệu) |
|---|---|---|
| Bỏ sót: đặt qua đại lý | 39 | 117 |
| Báo nhầm: đặt trước trên 60 ngày | 111 | 111 |
| Bỏ sót: khác | 7 | 21 |

![Bảng nhóm lỗi](anh/bai02_o12.png)

### Phần C: Một vòng cải thiện (v2 = v1 + cột `dai_ly`)

| | v1 | v2 | Chênh lệch |
|---|---|---|---|
| F1 | 0.471 | 0.678 | +0.207 |
| Recall | 0.603 | 0.853 | +0.250 |
| Precision | 0.387 | 0.562 | +0.176 |
| Chi phí lỗi (triệu) | 249 | 128 | −121 |
| Recall nhóm đại lý | 0.494 | 0.935 | +0.442 |

![So sánh v1 v2](anh/bai02_o15.png)

### ✏️ Bài tập 2: Chi phí cảnh báo sai (5 điểm)

**Cách làm.** Dùng `xac_suat_v2` của mô hình v2. Với mỗi ngưỡng 0.20 và 0.30, đánh dấu cảnh báo khi xác suất ≥ ngưỡng rồi đối chiếu với `y_test`:
- **FP** (báo nhầm): cảnh báo nhưng đơn không hủy, mỗi đơn tốn **1 triệu đồng**.
- **FN** (bỏ sót): đơn hủy nhưng không được cảnh báo, mỗi đơn tốn **3 triệu đồng**.

![Code và kết quả Bài 2](anh/bai02_o17.png)

**Bảng kết quả:**

| Ngưỡng | FP (báo nhầm) | FN (bỏ sót) | Chi phí FP | Chi phí FN | Tổng thiệt hại |
|---|---|---|---|---|---|
| 0.20 | 77 | 17 | 77 triệu | 51 triệu | **128 triệu** |
| 0.30 | 46 | 31 | 46 triệu | 93 triệu | 139 triệu |

Kiểm tra chéo: tổng thiệt hại ở ngưỡng 0.20 (128 triệu) trùng với "Chi phí lỗi" của v2 mà notebook tính ở Phần C.

**Kết luận:** Ngưỡng **0.20** có chi phí thấp hơn: **128 triệu** so với 139 triệu, rẻ hơn **11 triệu**. Nâng ngưỡng lên 0.30 bớt được 31 đơn báo nhầm (tiết kiệm 31 triệu) nhưng bỏ sót thêm 14 đơn hủy (mất thêm 14 × 3 = 42 triệu). Vì mỗi lần bỏ sót đắt gấp 3 lần một lần báo nhầm, phần mất thêm lớn hơn phần tiết kiệm được.

### Sửa nhóm này có làm hỏng nhóm khác không?

Đại lý: Recall tăng mạnh (0.494 → 0.935). Website: Recall giảm (0.793 → 0.621) nhưng Precision tăng. Đây là đánh đổi cần ghi vào báo cáo.

![Theo kênh v2](anh/bai02_o20.png)

### Phần D: Đánh giá runtime

Độ trễ trung bình 112 ms trông đẹp, nhưng **p95 = 391 ms**, **không đạt** SLO (p95 ≤ 200 ms): 2 yêu cầu rất chậm bị 18 yêu cầu nhanh che mất trong số trung bình.

![Runtime](anh/bai02_o22.png)

**Lỗi còn lại của v2:** báo nhầm đơn đặt sớm vẫn nhiều nhất (67 lỗi).

![Lỗi v2](anh/bai02_o25.png)

---

## 4. Kết luận

| Câu hỏi | Điều em rút ra |
|---|---|
| Dropout có luôn làm tăng Val accuracy? | Không. Ở đây Val accuracy gần như không đổi (0.817 → 0.813), chỉ có khoảng cách Train – Val thu hẹp (0.116 → 0.050) |
| Accuracy cao có nghĩa là mô hình tốt? | Không, với lớp hiếm thì mốc "luôn đoán không hủy" vẫn đạt 0.884; phải xem Recall, F1 |
| Cải thiện mô hình thế nào? | Phân tích lỗi theo nhóm, sửa từng thứ một, đo lại trên cùng bộ kiểm thử (v2 giảm chi phí lỗi từ 249 xuống 128 triệu) |
| Chọn ngưỡng thế nào? | Theo chi phí thực tế: khi FN đắt gấp 3 lần FP, ngưỡng thấp 0.20 rẻ hơn ngưỡng 0.30 (128 so với 139 triệu) |
| Đủ để triển khai chưa? | Chưa, còn phải xét độ trễ p95 (391 ms, chưa đạt SLO) và chạy thử trên đơn thật |
