# Quỹ đạo thử cho sân 4,20 × 2,40 m

Đặt gốc tọa độ ở một góc sân, trục X dọc cạnh 4,20 m và trục Y dọc cạnh 2,40 m. Tọa độ trong CSV là mét. Góc `yaw0` đo ngược chiều kim đồng hồ từ trục +X. Xem [sơ đồ đặt xe](preview.png) để xác định chiều chạy. Điểm tròn xanh là điểm xuất phát và ô vuông đỏ là điểm đích.

| CSV | Chiều dài (m) | Khoảng cách nhỏ nhất từ đường tâm đến mép sân (m) | X0 (m) | Y0 (m) | Yaw0 (°) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A Figure Eight](A_figure_eight.csv) | 9,574 | 0,365 | 2,319 | 1,023 | 141,0 |
| [B Hairpin Slalom](B_hairpin_slalom.csv) | 6,814 | 0,369 | 3,418 | 0,469 | 56,0 |
| [C Open Racing](C_open_racing.csv) | 6,061 | 0,348 | 0,510 | 0,354 | 105,5 |
| [D Spiral Slalom](D_spiral_slalom.csv) | 6,006 | 0,351 | 2,658 | 1,784 | 2,5 |

Khoảng cách trong bảng tính cả đoạn đuôi ảo 0,20 m dùng cho chân trời dự đoán. Khoảng cách từ thân xe đến biên còn phụ thuộc kích thước thân xe, điểm quy chiếu của odometry, sai số bám và khoảng trôi sau lệnh STOP. Hướng và tọa độ xuất phát chính xác theo dòng dữ liệu đầu tiên của CSV.

## Thiết kế và kiểm tra

Bốn tuyến dựng lại các mô-típ trong [bộ 5 × 4 m](../compact_refs_5x4) bằng các đoạn thẳng, cung tròn và đoạn tăng giảm độ cong trơn dài 0,24 m. CSV dùng chuẩn CAD 10 cột, lấy mẫu cách nhau xấp xỉ 1 cm, tốc độ tham chiếu 0,10 m/s và bán kính đường tâm tối thiểu 0,72 m. Với chiều dài cơ sở 0,25 m, góc lái hình học lớn nhất là 19,15°. Ở chu kỳ 80 ms, thay đổi góc lái tham chiếu lớn nhất là 1,02° mỗi bước. Hai giá trị này mô tả đường tham chiếu. Lệnh lái thực tế còn phụ thuộc sai số bám và bộ điều khiển.

[Bảng kiểm tra](validation.csv) ghi 16 lượt mô phỏng RK4 qua trình đọc CAD C++ và bộ T02. Mỗi tuyến chạy `fixed`, `actor_adapt`, `critic_adapt`, `full_adapt` với seed 301, điều kiện danh định, không thêm nhiễu đo, Ts = 0,08 s, N = 10 và giới hạn lệnh tốc độ 0,0999 m/s. Cả 16 lượt đạt điểm đích và không có lần giải NMPC thất bại. Khoảng hở tâm xe mô phỏng trong bảng tính theo trạng thái thật trước và sau mỗi bước tích phân.

Ba bước còn lại trước khi thử trên Pi là kiểm tra kích thước bao thân xe, kiểm tra khả năng dừng trong sân thật và tích hợp các tuyến vào runner mặt đất. `tools/run_open_racing.sh` hiện dùng tuyến Open Racing cũ và runner xác thực chính xác hình học tuyến đó. Bốn CSV mới đã được đọc và chạy trong mô phỏng, chưa được chạy trên xe thật.
