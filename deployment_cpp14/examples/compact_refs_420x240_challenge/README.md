# Bốn tuyến nâng cao cho sân 4,20 × 2,40 m

X dọc cạnh 4,20 m, Y dọc cạnh 2,40 m. Tọa độ tính theo mét và góc hướng đo ngược chiều kim đồng hồ từ +X. [Sơ đồ](preview.png) đánh dấu điểm xuất phát, chiều chạy và điểm đích. Dùng dòng đầu tiên của từng CSV để lấy tọa độ và góc hướng chính xác.

| Tuyến | Thay đổi so với bộ gốc | Dài (m) | Hở tâm nhỏ nhất (cm) | X0 (m) | Y0 (m) | Yaw0 (°) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [A Hình số 8](A_figure_eight.csv) | Ba nhịp cong trái–phải–trái trên một nhánh chéo | 9,55 | 36,6 | 2,254 | 0,989 | 128,0 |
| [B Hairpin Slalom](B_hairpin_slalom.csv) | Cua đầu 193° và ba nhịp slalom nối sát giữa hai hairpin | 6,99 | 35,1 | 3,248 | 0,481 | 40,5 |
| [C Open Racing](C_open_racing.csv) | Hai nhịp đảo lái ngắn sau cua đầu 182°, trước cua thoát rộng | 6,30 | 37,0 | 0,762 | 0,384 | 125,5 |
| [D Spiral Slalom](D_spiral_slalom.csv) | Vòng đầu dài 268°, đoạn thoát đổi chiều lái ba lần | 6,18 | 36,0 | 2,251 | 1,325 | 57,0 |

Đường tâm cùng đuôi dự đoán 0,20 m đều nằm trong sân. Khoảng hở tính từ tâm quỹ đạo. Khi bố trí xe thật, tính thêm phần thân xe vươn khỏi tâm, sai số định vị và khoảng trôi sau STOP.

Tốc độ tham chiếu 0,10 m/s, bán kính nhỏ nhất 0,72 m và chiều dài cơ sở 0,25 m cho góc lái hình học tối đa 19,15°. Tổng biến thiên góc lái tham chiếu trên A/B/C/D tăng từ 76,6°/138,1°/109,9°/112,1° lên 174,3°/170,5°/171,4°/144,6°. Đây là tổng các trị tuyệt đối của thay đổi góc lái dọc tuyến, do đó phản ánh số lần chỉnh lái và biên độ chỉnh.

[Bảng kiểm tra](validation.csv) ghi kết quả RK4 C++ danh định, seed 301, Ts 80 ms, N = 10, giới hạn lệnh tốc độ 0,0999 m/s, dùng cả bốn mode T02. CSV theo định dạng CAD giống [bộ gốc](../compact_refs_420x240). Runner mặt đất Open Racing hiện xác thực đúng tuyến Open Racing cũ. Bốn tuyến nâng cao đã được kiểm tra trong mô phỏng và chưa được tích hợp vào runner mặt đất.
