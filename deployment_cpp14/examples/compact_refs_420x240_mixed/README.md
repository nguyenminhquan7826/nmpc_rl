# Quỹ đạo hỗn hợp trên sân 4,20 × 2,40 m

Bốn tuyến có hình học khác nhau. X dọc cạnh 4,20 m, Y dọc cạnh 2,40 m, gốc ở góc sân. Góc hướng đo ngược chiều kim đồng hồ từ +X. Dùng tọa độ và hướng chính xác ở dòng dữ liệu đầu tiên trong mỗi CSV. [Xem sơ đồ](preview.png).

| CSV | Hình học | Dài (m) | Hở tâm nhỏ nhất (cm) | X0 (m) | Y0 (m) | Yaw0 (°) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [A](A_figure_eight.csv) | Số 8 có giao điểm, hai thùy bán kính khác nhau | 9,52 | 36,9 | 2,152 | 1,061 | 128,5 |
| [B](B_double_lane_change_arc.csv) | Lệch làn 33,4 cm rồi trở lại, sau đó cua 78° | 4,13 | 43,7 | 0,437 | 0,441 | 8,0 |
| [C](C_arc_double_lane_change.csv) | Cua 40°, lệch làn 25,1 cm rồi trở lại, thoát cua 24° ngược chiều | 3,87 | 36,3 | 3,832 | 0,363 | 124,5 |
| [D](D_outward_spiral.csv) | Xoắn mở 445°, bán kính cục bộ tăng liên tục giữa hai đoạn chuyển tiếp | 6,92 | 39,2 | 1,819 | 0,518 | 14,0 |

Khoảng hở tính từ tâm quỹ đạo tới biên và tính cả đuôi ảo 0,20 m. Khi bố trí xe thật cần tính thêm bao thân xe, sai số bám và khoảng trôi khi dừng. Bán kính đường tâm nhỏ nhất 0,67 m tương ứng góc lái hình học 20,46° với chiều dài cơ sở 0,25 m. Tốc độ tham chiếu là 0,10 m/s. Góc lái tham chiếu thay đổi tối đa khoảng 1,63° mỗi chu kỳ 80 ms. Chuyển làn được thu gọn theo sân và không dùng kích thước chuẩn ISO.

[Bảng kết quả](validation.csv) dùng RK4 C++ với bốn mode T02, N = 10, Ts = 80 ms, seed 301, không thêm nhiễu đo và giới hạn lệnh 0,0999 m/s. Runner mặt đất Open Racing vẫn kiểm tra hình học tuyến cũ. Các CSV này đã được kiểm tra offline, chưa được tích hợp vào runner mặt đất hoặc chạy trên xe thật.
