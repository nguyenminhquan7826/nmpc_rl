# Nhập tay vị trí tâm tag, không cần UDP

Trên Pi, trong deployment_cpp14 đã cấu hình CasADi, chạy

```bash
source .venv/bin/activate
cmake --build build --target hardware_runner -j2
(cd build && ctest -R tag_start_pty --output-on-failure)
```

Nếu cần hiện đủ ba số ngay cả khi READY, trên máy camera mở PowerShell ở thư mục
chứa main.py của Apriltag-calibration, dùng môi trường Python của camera và chạy

```powershell
scp pi@192.168.1.139:/home/pi/Documents/nmpc_rl/deployment_cpp14/tools/manual_camera.py .
python manual_camera.py A
```

Script dùng YAML tạm, tắt UDP, theo dõi tag 0 ở tâm xe, dùng ngưỡng 3 cm và 3 độ,
đặt max_occlusion_s bằng 0 để đánh dấu mẫu mất tag là không hợp lệ. Giữ nguyên
hiệu chuẩn và thư mục CSV đang chọn. Dùng khi các mốc và tag xe cùng độ cao.
Đặt xe đứng yên, nhìn thấy rõ tag và chờ ba số ổn định trong ALIGN.

## Nhập tọa độ tuyệt đối trên Pi (EKF)

Dùng camera workingdattran/Apriltag-calibration bản 904daf7, thư mục
csv_480x240, offset_xy_cm bằng 0. Kiểm tra đầu A trên camera là
(2,64641 m, 1,06000 m). Cả bốn CSV dịch +0,30 m theo X so với Pi.
Cấu hình UDP cũ tag_start_480x240.settings dùng phép dịch khác.
Camera đã cộng yaw_offset_rad = 0,0384. Pi nhận yaw đã xử lý, không bù lần hai.

Khi xe đứng yên, chờ vài dòng CAMERA (m m deg) ổn định trong ALIGN.
Chép ba số sau dấu | theo thứ tự X, Y, yaw. Thay số ví dụ bằng số đo mới mỗi lượt.

```bash
bash tools/run_pose.sh A check 2.6544 1.0572 132.40
bash tools/run_pose.sh A fixed 2.6544 1.0572 132.40
```

check chỉ tính và in tư thế. Kiểm tra X0, Y0 và yaw0, giữ nguyên vị trí xe,
bắt đầu ghi camera rồi chạy một mode. Chọn A/B/C/D và fixed, actor_adapt,
critic_adapt hoặc full_adapt. Giới hạn 3 cm theo bán kính và 3 độ.
Nếu mất tag, đo lại khi có dòng CAMERA mới. Mỗi thư mục và file tar.gz
có initial_pose.csv để đối chiếu với summary.txt. Cấu hình camera_frame.yaml
dùng cú pháp JSON (tập con YAML), góc tính bằng độ.

## Nhập sai lệch ALIGN theo cách cũ

Nhập ba số đúng dấu theo thứ tự dX (cm), dY (cm), dYaw (độ), tức điểm đầu
trừ xe theo trục bản đồ và góc quay từ xe về hướng chuẩn. Dùng dấu chấm thập phân.
Phép trừ đã triệt tiêu độ tịnh tiến giữa csv và csv_480x240. Không cộng bù lần nữa.
Ví dụ kiểm tra trên Pi, không mở UART

```bash
python tools/start.py A check +1.62 -0.37 +1.07
```

Nếu biết chắc xe chỉ lệch ngang 2 cm về trái theo hướng chạy, cùng góc và
cùng vị trí dọc đường, dùng `python tools/start.py A check --ey 2`. Lệch phải
dùng số âm. Chỉ số Pos không cho biết hướng lệch nên không dùng thay ey.

Sau khi PTY cho bộ ước lượng và quỹ đạo đã đạt, kiểm tra tọa độ, giữ nguyên xe,
bắt đầu ghi camera, xác nhận sân trống và có ngắt khẩn cấp độc lập. Đổi check thành
fixed, actor_adapt, critic_adapt hoặc full_adapt để chạy một lượt có xác nhận YES và r.
Ví dụ với số đo ở trên

```bash
python tools/start.py A fixed +1.62 -0.37 +1.07
```

Chọn cùng A, B, C hoặc D trên cả hai máy. Mặc định dùng CG, đặt STATE_ESTIMATOR=ekf
nếu muốn dùng EKF. Giới hạn 3 cm tính theo khoảng cách XY tổng và 3 độ theo yaw.
Pi không tự phát hiện đặt sai xe sau khi nhập. Nếu xe xê dịch, hủy và đo lại.
Mỗi lượt nhập lại số mới. Xem initial_pose_source, initial_x_m, initial_y_m,
initial_yaw_rad, initial_ey_m và initial_yaw_error_deg trong summary.txt.
