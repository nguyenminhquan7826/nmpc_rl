# Bốn quỹ đạo theo hình mẫu cho sân 4,20 × 2,40 m

Bộ này dựng lại đường tâm theo ảnh mẫu. Các điểm được đọc xấp xỉ từ ảnh và làm trơn bằng spline có ràng buộc độ cong và khoảng hở. [Sơ đồ](preview.png) hiển thị hướng chạy, điểm START, điểm đích và đuôi dự đoán. CSV có 10 cột theo chuẩn CAD của repo.

| Tuyến | Chiều dài (m) | Hở đường tâm (cm) | X0 (m) | Y0 (m) | Yaw0 (°) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A Figure Eight](A_figure_eight.csv) | 9,63 | 41,6 | 2,350 | 1,050 | 139,70 |
| [B Hairpin Slalom](B_hairpin_slalom.csv) | 12,09 | 35,0 | 0,700 | 0,350 | 8,61 |
| [C Open Racing](C_open_racing.csv) | 12,54 | 34,3 | 0,480 | 2,030 | −22,94 |
| [D Spiral Slalom](D_spiral_slalom.csv) | 11,71 | 35,2 | 1,881 | 0,650 | 70,73 |

X dọc cạnh 4,20 m, Y dọc cạnh 2,40 m, góc hướng đo ngược chiều kim đồng hồ từ +X. Lấy tọa độ và hướng chính xác từ dòng dữ liệu đầu của CSV. Khoảng hở tính từ đường tâm, gồm đuôi dự đoán 20 cm. Kích thước bao thân xe, sai số bám và quãng trôi khi STOP cần được tính khi bố trí sân thật.

Tốc độ tham chiếu 0,10 m/s. Bán kính cục bộ nhỏ nhất xấp xỉ 0,675 m. Góc lái tham chiếu cực đại xấp xỉ 20,29° với chiều dài cơ sở 0,25 m. Độ thay đổi góc lái hình học giữa hai chu kỳ 80 ms tối đa khoảng 0,37°.

[Bảng kết quả](validation.csv) ghi kiểm tra RK4 C++ với bốn mode T02, chu kỳ 80 ms, chân trời 10 bước, seed 301, không thêm nhiễu đo, tối đa 1.800 bước (144 giây) và giới hạn lệnh tốc độ 0,0999 m/s. Runner mặt đất vẫn dùng profile tuyến cũ. Khi tích hợp, dùng giới hạn thời gian phù hợp với từng tuyến. Riêng tuyến C cần khoảng 125 giây theo tốc độ tham chiếu, cộng thời gian khởi động và dừng.
