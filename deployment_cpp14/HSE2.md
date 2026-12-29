# V11.5 HSE2 — thu dữ liệu song song trên Pi

Nhánh dựa trên V11.3 5a1f3d4. Dùng với STM32F411RE đã nạp V11.4B2 HSE và TEL2.
Không thay firmware, trọng số V11, tốc độ, giới hạn lái hay hành lang bảo vệ.
Đây là EKF phẳng lấy ý tưởng từ PX4, không chạy EKF2 của PX4.

## Phạm vi

V11 EKF điều khiển xe. HSE2 chạy song song và xuất log. Khi bỏ NMPC_HSE2 thì chạy như cũ.
Phản hồi HSE2 chỉ dành cho mô phỏng PTY vì thử nghiệm điều khiển giả lập đã
chạm giới hạn khoảng cách 5 cm. PTY V11.3 sinh quãng đường theo tick danh định,
không mô phỏng đầy đủ hiệu chuẩn 0,973 hoặc chuyển động thật. PTY kiểm tra
giao tiếp và lịch điều khiển. Một lượt PTY hoàn thành không xác nhận độ chính xác định vị.

Trạng thái gồm x, y ở cầu sau, yaw, vận tốc dọc, tốc độ yaw và bias gyro.
Đổi sang điểm trước cầu sau 110 mm. Dự báo tới thời điểm IMU, cập nhật gyro,
heading tương đối nhân 1,014 mỗi 5 gói rồi dự báo tới thời điểm encoder.
Dùng chênh tick trong tối đa 3 khoảng (120 ms ở 25 Hz), 0,0835635165 mm/tick nhân 0,973.
Cập nhật Joseph, kiểm tra NIS, ước lượng bias khi đủ 10 khoảng tĩnh trước PWM đầu tiên.
Heading và gyro từ cùng IMU có thể tương quan. Không dùng Tag để cập nhật khi chạy.
Vận tốc đưa vào NMPC vẫn là Stage36 v80.

## Kiểm tra

Từ deployment_cpp14 trong môi trường Python của V11.3, khi chưa cấp nguồn động cơ

```bash
set -o pipefail
bash tools/check_hse2.sh --pty 2>&1 | tee check_hse2.log
```

Cần thấy HSE2 shadow fixed A PTY PASS trước khi chạy. Lệnh kiểm tra tạo dấu xác nhận
theo hash hai binary. Nếu trễ deadline hoặc timeout, giữ log và dừng thử nghiệm.
Không lấy độ lệch clock từ PTY vì dữ liệu giả lập có chu kỳ host 41 ms.
Xác nhận firmware và clock bằng audit_v114a1.py ở repo STM32 khi xe đứng yên,
PWM bằng 0, không có tiến trình khác giữ cổng. Tên file HSE không xác nhận nguồn clock.

## Chạy từng lượt

Đặt xe trên mặt phẳng thử trống, kiểm tra lái, truyền động, nguồn, ngắt khẩn độc lập.
Bật ghi AprilTag trước khi chạy. Dùng ánh sáng ổn định, tránh lóa và giữ log gốc.
Ghi cùng ID lượt, thời gian camera từng frame, X Y yaw và trạng thái phát hiện.
Giữ xe đứng yên vài giây đầu và cuối. Chỉ xác nhận YES và r khi đã sẵn sàng.

```bash
bash tools/run_hse2.sh A fixed
```

Nhập X Y yaw camera, đơn vị m m độ. Script gốc trừ X 0,30 m một lần.
Dùng A B C D (C là C-extended) và fixed actor_adapt critic_adapt full_adapt.
Đặt lại xe và đo lại pose mỗi lượt. Bắt đầu bằng fixed A rồi kiểm tra dữ liệu.
Có thể truyền ba giá trị ngay sau mode. Mỗi lệnh chỉ khởi động một lượt.

## Đọc dữ liệu

Giữ hardware_runs/HSE2_shadow_*.tar.gz cùng log Tag riêng. Script không tự lấy Tag.
hse2_manifest.txt lưu mốc UTC lúc mở launcher trước preflight, commit và hash.
Ghép bằng seq, enc_ms và imu_ms. host_s là thời gian tương đối cục bộ,
không phải đồng hồ chung với camera. Căn chỉnh thời gian bằng chuyển động và
so sánh dịch một gói mỗi chiều trước khi chấm. Không xóa mẫu Pi khi Tag bị lỗi.

- hse2.csv chứa đầu vào, pose mới và cũ theo m và rad, vận tốc, bias rad/s, NIS,
  reject dạng bit 0 đến 4 tương ứng gyro, yaw, v, zero rate, bias. NIS -1 là chưa cập nhật.
- tracking_states.csv và shadow113.csv giữ nguyên ý nghĩa cũ.
- hse2_audit.json kiểm tra phát lại, ước tính độ lệch clock và trạng thái kết thúc.
  replay_match chỉ xác nhận tái lập số học. Kiểm tra hse2_valid=1, hse2_control=0,
  reason=completed, route_goal_reached=1, stop_ack=1, stationary_confirmed=1,
  tracking_missed_slots=0 và active_invalid_tel=0.
- hse2_inside=0 ghi lần đầu HSE2 vượt hành lang giả định trong khi V11 còn hợp lệ.
  Xem hse2_first_exit_seq và hse2_first_exit_reason. Yaw có thể chưa tính khi đã
  vượt khoảng cách. Không dùng lượt này để kết luận HSE2 sẵn sàng điều khiển.
- Nếu dừng sớm, giữ toàn bộ dữ liệu và phân tích riêng. Lỗi mẫu HSE2 hoặc lỗi ghi
  được phát hiện trong vòng lặp cũng có thể yêu cầu STOP. Có thể chạy lại
  `python3 tools/audit_hse2.py hardware_runs/TEN_LUOT` sau khi build.

## Kết quả kiểm tra trước khi thử trên Pi

Bản C++ tái lập 9.888 dòng HSE2 Python trên 8 log HSE, sai khác tuyệt đối
lớn nhất dưới 3e-13 khi đối chiếu riêng x, y, yaw và bias.
Sai số dưới đây là RMSE vị trí phẳng so với Tag trên cùng các hàng ok=True
của mỗi lượt, chưa loại thêm vùng nghi lóa. Cột cũ dùng physical_x và physical_y.
Cột s là tiến độ tham chiếu tại lần đầu HSE2 vượt 50 mm, khi phát lại
hàm ground_reference_pose_ok với hướng CG V11.3 và quãng đường tick nhân 0,973.

| Lượt | Mẫu Tag | Cũ (mm) | HSE2 (mm) | s (m) |
|---|---:|---:|---:|---:|
| A fixed | 1154 | 77,28 | 57,96 | 1,881 |
| A actor | 1230 | 46,79 | 32,71 | 1,884 |
| A critic | 1222 | 71,81 | 50,80 | 1,833 |
| A full | 1223 | 71,82 | 49,47 | 1,794 |
| B 152025 | 1535 | 114,11 | 72,57 | 3,063 |
| B 155704 | 916 | 62,67 | 51,05 | 3,007 |
| B 160310 | 751 | 85,88 | 42,41 | 2,891 |
| B 160759 | 715 | 109,84 | 50,74 | 2,888 |

A có một lượt mỗi mode. B chỉ có các đoạn dừng sớm. Đây là dữ liệu đã dùng
khi chọn bộ lọc. Không dùng kết quả này để suy ra chất lượng bám vòng kín.
Các lần PTY ở môi trường phát triển gặp lỗi thời gian. Chưa kiểm chứng trên Pi.
Nếu kiểm tra PTY thất bại, lưu check_hse2.log cùng thư mục offline_validation/hse2_*
của lần kiểm tra và xem reason trước khi thử lại. Không nới deadline.
