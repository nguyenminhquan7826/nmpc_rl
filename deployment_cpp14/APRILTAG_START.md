# Khởi tạo Pi bằng tâm AprilTag một lần

Chế độ này dùng cho A–D và bốn bộ điều khiển trên nhánh `experimental_deployment`.
Các lệnh cũ vẫn khởi tạo theo điểm đầu tham chiếu. Dùng `run_tag.sh` để chọn
khởi tạo theo camera. Lệnh này mặc định dùng CG, cho phép chọn EKF qua
`STATE_ESTIMATOR=ekf`. Không dùng legacy với tọa độ trọng tâm.

## Chuẩn bị Pi

Trong thư mục `deployment_cpp14` đã build Stage39 với CasADi, chạy

```bash
source .venv/bin/activate
cmake -S . -B build -DBUILD_FIXED_NMPC=ON
cmake --build build --target hardware_runner tag_start_check -j2
(cd build && ctest -R '^tag_start_pty$' --output-on-failure)
```

Bài kiểm tra dùng cổng UART ảo và UDP nội bộ, tự kiểm tra khởi tạo, mất tag,
thay đổi tư thế và sai ID. Với bộ ước lượng mới, chạy cả bài PTY bốn mode cho
quỹ đạo dự định thử, ví dụ `bash tools/check_ground_estimator.sh cg A`.

## Máy camera

Trong thư mục gốc dự án Apriltag-calibration có main.py và môi trường Python đã
cài các phụ thuộc camera, sao chép script từ Pi bằng PowerShell. Thay IP nếu Pi
đã đổi địa chỉ. Chỉ cần chép lại khi script thay đổi.

```powershell
scp pi@192.168.1.139:/home/pi/Documents/nmpc_rl/deployment_cpp14/tools/tag_camera.py .
python tag_camera.py 192.168.1.139 A
```

Script đọc config/system_config.yaml, dùng bản tạm cho lượt này và chạy main.py
với màn hình birdseye. Có thể thêm `--check` để chỉ kiểm tra cấu hình.
Nó dùng tag 0, UDP binary đến cổng 5005 của Pi, ngưỡng hiển thị 3 cm và 3°.
Giá trị max_occlusion_s bằng 0 trong bản tạm để mẫu dự đoán khi mất tag
không được đánh dấu hợp lệ. Điều này cũng ảnh hưởng cờ tracking_valid trong
log camera. Giữ nguyên hiệu chuẩn, góc bù dán tag và file YAML gốc.

Điều kiện hình học là tâm tag trùng trọng tâm xe, offset hai trục bằng 0 và các
tag chuẩn cùng cao độ với tag xe. Kiểm tra cấu hình camera và kích thước thật
bằng các mốc đo tĩnh trước khi chạy. Dùng camera thật, cùng mạng LAN tin cậy,
không phát lại log trong lúc thử xe. UDP lọc IP và ID, không xác thực nguồn
bằng mật mã. Chỉ cho phép UDP 5005 từ máy camera nếu dùng tường lửa.

## Chọn hệ tọa độ

Chép dòng `export TAG_CAMERA_IP=... TAG_FRAME=...` được in trên máy camera
sang terminal Pi. IP nguồn là IP máy camera, khác với IP đích của Pi.
Chọn theo thư mục quỹ đạo đang hiển thị trên máy camera.

| TAG_FRAME | Điểm đầu A trên camera (m) | Phép đổi sang Pi |
|---|---|---|
| csv | (2,3464 và 1,0600) | X, Y giữ nguyên |
| csv_480x240 | (2,8214 và 1,0450) | X trừ 0,475 m, Y cộng 0,015 m |

Cả hai hệ có cùng chiều trục và cùng quy ước yaw (radian, dương ngược chiều
kim đồng hồ). Độ tịnh tiến ở bảng lấy từ chênh lệch giữa hai bộ CSV. Không suy
ra độ tịnh tiến từ kích thước vùng tag. Không áp dụng lại yaw_offset_rad trên Pi.

## Kiểm tra và chạy

Đặt xe đứng yên đúng hướng gần điểm đầu trên màn hình. Trên Pi chạy

```bash
bash tools/run_tag.sh A check
```

Lệnh này chỉ in kết quả kiểm tra, không mở UART và không lưu tư thế để dùng lại.
Nếu X, Y hoặc yaw không hợp lý, kiểm tra lại hệ tọa độ và việc hiệu chuẩn.
Sau khi kiểm tra PTY và camera đạt, xác nhận sân trống, nguồn servo, ngắt khẩn cấp
độc lập và người giám sát. Ví dụ cho một lượt thật

```bash
bash tools/run_tag.sh A fixed
```

Thay A bằng B, C hoặc D ở cả máy camera và Pi. Chọn một trong fixed, actor_adapt,
critic_adapt, full_adapt. Đặt lại xe trước mỗi lượt. Bắt đầu ghi camera bằng R
ở cửa sổ AprilTag. Trên Pi xác nhận preflight, chờ thông báo đã chốt tư thế và
sẵn sàng rồi nhấn r để ARM hoặc q để hủy. Ghi camera và lệnh ARM độc lập.
Kết thúc ghi camera bằng F. Không tắt camera trước ARM.

## Cách Pi xử lý dữ liệu

- Sau STOP ACK, Pi chờ tối đa 10 s để có ít nhất 15 mẫu ổn định trải dài tối
  thiểu 0,7 s trên cả hai đồng hồ. Gói phải đúng IP, đúng ID, đúng định dạng
  `<dIdddddB` 53 byte, tracking_valid bằng 1, thời gian tăng dần. Giới hạn
  chuyển động là 0,015 m/s và 0,06 rad/s. Đồng hồ hai máy không cần trùng gốc.
  Độ trễ tuyệt đối của ảnh không đo được chỉ từ giao thức này.
- Ngưỡng ban đầu mặc định là 3 cm tính theo khoảng cách XY và 3° so với hướng
  đầu đường, chặt hơn ngưỡng cảnh báo cũ trên camera. Các file
  `config/tag_start.settings` và `config/tag_start_480x240.settings` lưu cổng,
  ID, độ tịnh tiến và ngưỡng. Giữ các giá trị đồng bộ với script camera.
- Pi lấy trung bình XY và yaw đã xử lý qua biên ±π. Cùng mẫu TEL được dùng làm
  mốc encoder và IMU tương đối. Sau khi chốt, camera chỉ kiểm tra xe còn ở
  nguyên vị trí. Pi hủy nếu mất dữ liệu quá 150 ms, nhận mẫu tag xe không hợp lệ,
  hoặc lệch hơn 6 mm hay 0,75° so với tư thế đã chốt. Không tự đổi về điểm CAD.
- Pi đóng socket trước khi gửi ARM. Suốt lượt, chỉ dữ liệu trên xe đi vào bộ
  ước lượng. Giữ nguyên giới hạn tốc độ, hành lang, yaw và STOP. Camera vẫn
  ghi độc lập để đánh giá chuyển động, nhưng đã cung cấp mốc ban đầu.
- Mỗi lượt lưu `tag_start.settings`, sự kiện `tag_start_locked` và các trường
  `tag_start_applied`, `initial_x_m`, `initial_y_m`, `initial_yaw_rad`,
  `initial_ey_m`, `initial_pos_error_m`, `initial_yaw_error_deg` trong summary.txt
  khi chốt thành công. tracking_states.csv bắt đầu tại mốc đã chốt để replay.
  Nếu không chốt được, xem reason trong summary.txt và kiểm tra bằng lệnh check.
