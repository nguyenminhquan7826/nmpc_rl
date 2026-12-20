# Stage39 · Ước lượng trạng thái tại tâm AprilTag

Áp dụng cho A–D, cấu hình vx030, trên PTY và trong chế độ thử có giám sát.
Mặc định vẫn là `legacy`. Mỗi lệnh chọn riêng một bộ ước lượng và một bộ điều khiển.
Camera chỉ dùng để đánh giá độc lập.

## Kiểm tra trước khi dùng xe

Trong thư mục `deployment_cpp14` của Pi đã cấu hình CasADi, chạy các lệnh sau.

```bash
source .venv/bin/activate
cmake --build build --target hardware_runner replay_ground test_ground_estimator ground_closed_loop -j2
(cd build && ctest -R ground_estimator_contract --output-on-failure)
bash tools/check_ground_estimator.sh cg A
bash tools/check_ground_estimator.sh ekf A
```

Mỗi lệnh PTY dùng cổng giả, tự chạy bốn mode và ghi log vào thư mục mới trong
`offline_validation`. Có thể thay A bằng B, C hoặc D. PTY cấp chuyển động lý tưởng
theo đường tham chiếu, kể cả chênh lệch quãng đường tâm trục sau và tâm xe.
Bài này kiểm tra giao thức, thời gian, lệnh và điều kiện dừng. Nếu có lỗi thời gian,
kiểm tra `events.csv`, `rx_timing.csv` và `summary.txt` trên Pi trước khi thử xe.
Không tăng giới hạn để vượt qua bài kiểm tra.

Có thể chạy thêm mô phỏng vòng kín với cài đặt hiệu dụng của một lượt vx030 đã có.
Thay RUN bằng thư mục lượt đó. Chương trình đọc bốn model T02 tương ứng từng mode.

```bash
RUN=hardware_runs/figure_eight_full_adapt_20261220_171946
REF=examples/compact_refs_420x240_footprint_extended/references/A_figure_eight.csv
build/ground_closed_loop "$RUN/effective_settings.txt" "$REF" cg
build/ground_closed_loop "$RUN/effective_settings.txt" "$REF" ekf
```

Mô hình kiểm thử dùng bánh sau không trượt, servo và vận tốc đáp ứng ngay,
encoder lượng tử hóa. Giá trị peak_estimated_cte_m dùng vị trí ước lượng.
Mô phỏng này không tái tạo độ trễ, trượt lốp hay sai số IMU của xe thật.

## Các bộ ước lượng

| Lựa chọn | Cách tính |
|---|---|
| legacy | Tích phân encoder theo yaw, đặt vy bằng 0 như trước |
| cg | Đưa chuyển động trung điểm trục sau về tâm xe G, lấy vy = lr × r |
| ekf | EKF cho vx, vy, yaw liên tục và r. Tích phân XY riêng với quãng đường encoder, yaw lọc và vận tốc trượt ngang ước lượng tại trục sau |
| ekf-imu | Thêm ax, ay đã trừ độ lệch tĩnh và bù vị trí IMU. Chỉ chọn sau khi kiểm tra hệ trục, đơn vị và bù trọng lực |

Giả thiết encoder lấy từ động cơ qua vi sai sau, hai bánh có cùng bán kính lăn.
Hệ thân xe có X hướng trước, Y sang trái, r dương khi quay trái. Dùng lr từ
`model[5]` của cấu hình, hiện là 0,119047619 m. Đây là khoảng cách mô hình từ
trục sau tới G. Cần đối chiếu với tâm tag thực, không dùng khoảng cách từ IMU
đến tag thay cho lr. Điểm đầu đã là G. Mỗi lần cập nhật chỉ cộng **độ thay đổi**
của vectơ từ trục sau đến G.

```text
u(ψ) = [cos ψ, sin ψ]
ΔG = Δs_encoder u(ψ_mid) + lr [u(ψ_new) − u(ψ_old)]
```

Giữ nguyên XY, s và tốc độ dọc đường của file CAD. Với ba lựa chọn mới,
hướng thân xe thỏa dψ/ds = sin(θ − ψ)/lr, θ là tiếp tuyến đường tâm G.
Vận tốc tham chiếu trong hệ thân là v cos(θ − ψ), v sin(θ − ψ) và r = vy/lr.
`reference.csv` giữ nguyên CAD đầu vào. Xem `reference0..5` trong
`tracking_control.csv` để biết tham chiếu thực cấp cho NMPC.
Các ngưỡng hành lang 5 cm và sai số yaw 0,15 rad được so với XY và hướng thân.
EKF còn kiểm tra riêng đường CG tính bằng encoder và yaw chưa lọc.

EKF dùng mô hình lực ngang của fixed_nmpc, góc servo báo về, quãng đường
encoder, yaw tương đối và gyro Z. Điều kiện vy − lr × r gần 0 là giả thiết mềm.
vx trong bộ lọc phục vụ dự đoán động lực học. Đầu vào vx của NMPC vẫn là V80
đã qua kiểm tra riêng. Không có phép đo tuyệt đối XY. Sai hướng ban đầu, hệ số
encoder, trượt bánh và trôi IMU vẫn làm vị trí sai dần. Hiệp phương sai là giá trị
khởi đầu cho thử nghiệm. Yaw và gyro từ cùng IMU có thể tương quan.

IMU ở (−0,10, −0,10) m so với G. Chỉ dùng `ekf-imu` nếu TEL2 cung cấp
gia tốc tuyến tính đã loại trọng lực, đơn vị m/s², theo X trước và Y trái.
Giữ xe đứng yên trong 25 mẫu đầu để lấy độ lệch tĩnh. Khi chuyển động, với
α là đạo hàm gyro Z qua lọc, chương trình dùng

```text
ax_G = ax_IMU − bx + α y_IMU + r² x_IMU
ay_G = ay_IMU − by − α x_IMU + r² y_IMU
```

ax_G dùng trong dự đoán vx. ay_G dùng để cập nhật theo tổng lực ngang chia
khối lượng. Không cộng khoảng lệch 10 cm vào tọa độ XY hay yaw. Chưa có xác nhận
về hệ trục gia tốc của firmware thì chọn `cg` hoặc `ekf`.

## Phát lại log và so với camera

Từ cùng thư mục RUN, tạo ba file mới. Chỉ dùng các gói TEL khớp sequence,
enc_ms và imu_ms đã được chấp nhận. Công cụ không mở UART.

```bash
OUT=$(mktemp -d)
for e in legacy cg ekf; do
  build/replay_ground "$RUN" "$e" > "$OUT/$e.csv" || break
done
echo "$OUT"
```

Ví dụ riêng cho cặp Pi 171946 và AprilTag 172054 ngày 20/12/2026, dùng độ trễ
ước lượng bằng yaw. Khi thay lượt chạy, phải xác định lại độ trễ và hai khoảng
thời gian trên đồng hồ camera. Công cụ căn vị trí và hướng lúc đứng yên,
không căn bằng các điểm khi đang chạy.

```bash
python3 tools/compare_ground_tag.py run_A_figure_eight_20261220_172054.csv \
  "$OUT/legacy.csv" "$OUT/cg.csv" "$OUT/ekf.csv" \
  --lag 10.98765 --stationary-until 11 --window 12.7 60.8
```

Trên 1.299 mẫu camera, RMSE khoảng cách XY lần lượt là 15,921, 6,001 và
5,850 cm. Đây là độ khớp giữa hai phép định vị trên cùng một lượt cũ.
Không dùng các số này để xếp hạng bộ điều khiển hoặc thay cho CTE camera.
Căn đầu lượt cũng loại sai số đặt xe ban đầu khỏi chỉ tiêu này.

## Lệnh cho xe thật sau khi kiểm tra

Chỉ chạy khi PTY tương ứng đã đạt trên Pi, đã xác nhận vị trí và hướng tâm tag,
sân trống, có người giám sát và ngắt khẩn cấp độc lập. Đặt xe lại ở điểm đầu
trước từng lượt. Ví dụ từng lệnh riêng biệt cho A và D.

```bash
STATE_ESTIMATOR=cg bash tools/run_figure_eight.sh fixed
```

```bash
STATE_ESTIMATOR=ekf bash tools/run_compact_route.sh D fixed
```

Thay fixed bằng actor_adapt, critic_adapt hoặc full_adapt. Bỏ biến môi trường
hoặc đặt `STATE_ESTIMATOR=legacy` để đối chiếu. Xem `state_estimator`,
`accel_updates`, lý do dừng và xác nhận dừng trong `summary.txt`.
Trong `tracking_states.csv`, raw_x và raw_y là kết quả công thức cũ cùng điểm
đầu, cg_x và cg_y là kết quả động học khi chọn bộ mới. physical_vx là tốc độ
thô. `tracking_control.csv` ghi state0..5 đúng thứ tự vx, vy, ψ, r, X, Y.
