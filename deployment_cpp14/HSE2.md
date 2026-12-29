Phiên bản hiện tại trên nhánh experimental-hse2-timing-v1152 dùng [hướng dẫn V11.5.2](HSE2_V1152.md). Phần dưới ghi lại mốc V11.5.1.

# V11.5.1 — Tách EKF và đồng nhất dữ liệu HSE

Nhánh experimental-hse2-single-v1151. Không thay firmware STM32 V11.4B2 HSE.

## Đường truyền dữ liệu

- Mô phỏng HSE2 nhận tick gốc, heading tương đối đã gỡ vòng, gyro và thời điểm cảm biến.
  Chỉ HSE2 cung cấp sáu thành phần vx, vy, yaw, r, x, y cho NMPC. Vận tốc là
  v_filter của HSE2. Cửa sổ 40/80 ms độc lập chỉ kiểm tra giới hạn tốc độ.
  Bộ kiểm tra hình học CG không chạy EKF và không cấp trạng thái cho NMPC.
  Cờ NMPC_HSE2=control chỉ hợp lệ trên PTY, không chấp nhận các cờ EKF cũ.
- Trên xe, tools/run_hse2.sh chỉ chạy EKF V11 hiện hữu với Stage36.
  Sau khi runner thoát, chương trình riêng phát lại telemetry của tracking_states.csv.
  physical_vx ở file này là t.speed từ gói TEL2. Pose ban đầu lấy từ raw_x, raw_y,
  raw_yaw. HSE2 không đọc physical_x, physical_y, physical_yaw hay physical_r.
  Cột hse2_offline.csv là kết quả phát lại sau lượt chạy, không có tác động đến xe.
  Giữ log AprilTag độc lập theo ID lượt, gồm timestamp từng khung hình.
- Không dùng lệnh shadow cũ. Mã kiểm tra V11.2 và V11.3 được giữ cho các bài kiểm tra lịch sử.
  Không bật các cờ shadow khi dùng quy trình này.

## Tham số và đơn vị

HseCalibration trong include/hse2.hpp là nguồn tham số chung.
Dùng build/hse2_replay --calibration để xem m/tick danh định, hệ số encoder,
hệ số heading và khoảng cách từ cầu sau tới điểm định vị (m).
Mô phỏng sinh tick từ quãng đường chia cho (m/tick × 0,973), chia góc tương đối
cho 1,014 và dùng điểm cách cầu sau 0,110 m. HSE2 thực hiện phép đổi ngược
một lần trên mỗi đầu vào. Không nhân thêm hệ số vào log trên Pi.
Không sửa tham số vật lý của mô hình NMPC V11. Dữ liệu AprilTag chỉ dùng để đánh giá.

## Kiểm tra từ deployment_cpp14

Chạy trong môi trường Python của V11.3, ngắt nguồn động cơ khi kiểm tra offline.

```bash
set -o pipefail
bash tools/check_hse2.sh --pty 2>&1 | tee check_single.log
```

Bỏ --pty nếu chỉ cần build, kiểm tra mô hình, test bộ lọc và dữ liệu hình học A–D.
Có --pty sẽ chạy hai tiến trình tuần tự, HSE2 độc lập (40 ms) rồi kiểm tra
riêng cấu hình V11 thu dữ liệu (bài kiểm tra lệch nhịp 41 ms có sẵn).
Bài thứ hai chỉ khởi động nếu bài đầu thành công. Chỉ khi cả hai đạt mới ghi
build/hse2_pty.sha256. Nếu sai thời gian, giữ log và thư mục offline_validation,
không bỏ qua kiểm tra hoặc nới giới hạn.

Dữ liệu hình học lý tưởng dùng cùng tham số sinh và giải mã, không mô phỏng
động lực học vòng kín. Sai số vị trí lớn nhất trên A, B, C, D tương ứng
12,245 / 12,771 / 12,453 / 12,394 mm. Kết quả mô phỏng này kiểm tra tính
nhất quán, không xác nhận hệ số encoder thật. Tại môi trường phát triển,
PTY đã khớp 191 bộ trạng thái điều khiển trong 405 gói nhưng trễ một lần
và dừng. Chưa kiểm chứng cả lượt trên Pi.

## Phát lại riêng một lượt cũ

```bash
python3 tools/single_hse2.py hardware_runs/TEN_LUOT
```

Đầu vào phải có tracking_states.csv của V11 với trường raw đầy đủ và timestamp
HSE. Tạo hse2_offline.csv riêng, không ghi đè. Không trộn các lượt HSI và HSE.
Để thu lượt mới, chỉ sau khi PTY PASS và đã kiểm tra nguồn HSE, hệ lái, khu vực
trống và ngắt khẩn độc lập, chạy bash tools/run_hse2.sh A fixed.
Nhập X Y yaw camera, m m độ, script trừ X 0,30 m một lần. Giữ file nén
hardware_runs/V11_capture_*.tar.gz cùng log Tag. Lượt dừng sớm chỉ dùng chẩn đoán.
