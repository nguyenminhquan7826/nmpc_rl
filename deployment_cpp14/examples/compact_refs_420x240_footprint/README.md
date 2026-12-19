# Compact footprint candidates — sân 4,20 × 2,40 m

Bộ quỹ đạo độc lập cho branch `baseline-stage39-vx030`, kế thừa mô-típ A/B/C/D trong
`examples/compact_refs_5x4` và các bộ compact cũ. Không thay thế file reference,
model, launcher hoặc bất kỳ safety guard nào. **Chỉ dùng offline tại thời điểm này.**

X dọc cạnh 4,20 m, Y dọc cạnh 2,40 m; gốc ở góc sân. `yaw0` là góc toán học từ +X,
dương ngược chiều kim đồng hồ. X/Y là điểm quy chiếu odometry, không phải mũi xe.

| Tuyến | Mô-típ | L (m) | Rmin (m) | Lái lớn nhất (°) | Hở còn lại (cm)* | X0 (m) | Y0 (m) | Yaw0 (°) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | Hai vòng số 8, đổi hướng cua | 9.66 | .73 | 18.90 | 12.56 | 2.3464 | 1.0600 | 133.7856 |
| B | Hai hairpin ngược chiều nối bằng slalom | 6.06 | .73 | 18.90 | 10.00 | 3.7251 | .5692 | 85.4567 |
| C | Cua dài 167°, nối cua thoát 85° | 5.32 | .75 | 18.43 | 6.97 | 3.8140 | 1.9890 | -86.3447 |
| D | Xoắn mở 247° với bán kính biến thiên, cua thoát 62° | 5.76 | .73 | 18.90 | 14.81 | 2.4416 | 1.9764 | -.6532 |

*Hở còn lại* là khoảng hở từ mép bao chuyển động giả định sau khi trừ ngân sách
sai số, tính dọc cả quỹ đạo và đuôi thẳng 0,20 m, **không phải** số đo an toàn vật lý.
Giả định bao thân: từ điểm odometry vươn 0,35 m về trước, 0,20 m về sau; rộng 0,25 m.
Thêm 0,05 m sai số vị trí, 0,15 rad sai số hướng (quy đổi bằng bán kính góc thân xe),
và 0,005 m dự phòng lấy mẫu. Cần đo lại kích thước xe và vị trí odometry thực, xác
nhận khoảng dừng thực và vùng trống. Đuôi 0,20 m là **dự phòng thiết kế**, không phải
cam kết khoảng dừng của STM32. Hình preview hiển thị bao thân danh định, không vẽ
toàn bộ ngân sách sai số.

## Hình học và giới hạn

- Mô hình bicycle, L=0,25 m; `delta_ref = atan(L*kappa)`.
- Giữ vref=.20 m/s, Ts=.08 s, ds<=.01 m. Tùy chọn sinh CSV .10 m/s chỉ để thiết kế/offline.
- Bán kính cho phép lý thuyết từ góc lái tối đa 22,8354° khoảng 0,594 m.
  Cả bốn tuyến có Rmin >= .73 m, max kappa <= 1.370 1/m (< 1.526 của profile cũ).
- Tốc độ thay đổi lái tham chiếu <= 1,98° mỗi 80 ms (< 6,875°/bước);
  yaw-rate tham chiếu <= .274 rad/s. Các đoạn đầu/cuối thẳng, chuyển độ cong bằng
  cosine với độ cong và đạo hàm liên tục. Những giá trị này không phải lệnh lái
  thực của NMPC, không thay thế guard tracking.
- Không thu nhỏ đồng dạng: các cua gốc 5x4 m không thể giữ nguyên đầy đủ số vòng
  khi sân nhỏ hơn mà vẫn giữ bán kính và khoảng hở. C là phiên bản rút gọn của
  Open Racing, D là xoắn mở chứ không phải vòng xoắn khép kín.

## Files

- `references/{A_figure_eight,B_hairpin_slalom,C_open_racing,D_spiral_slalom}.csv`:
  CAD 10 cột, tương thích trình đọc C++ ReferencePath.
- `references/geometry.csv`, `references/assumptions.json`: số liệu chi tiết.
- `generate_routes.py`: sinh từ tham số độ cong; NumPy, không truy cập hardware.
- `plot_routes.py`: vẽ sơ đồ từ các CSV; NumPy/Matplotlib.
- `preview.png`: sơ đồ đặt tuyến; xanh lá là start, đỏ là finish.
- `screen_routes.py`: validation offline, không truy cập UART.
- `offline_summary.csv`, `offline_manifest.json`: kết quả screening tổng hợp;
  không chứa ground log.

## Kết quả offline

32/32 lượt đạt: 4 tuyến × 4 mode × noise clean/high, seed 301; dùng model LR_TRAIN
SHA256 `acb93560ae99b83a86e94e9edce370c198be08ac9c1646eeebfc6dc70c7562ce`.
Model được tái tạo byte-identical từ Original V20 bằng LR đã ghi trong cuộc trao
đổi; không đưa model mới vào repo. Native C++ được biên dịch trên host x86_64,
CasADi 3.8.2 ABI1, từ source branch hiện hành. Profile offline speed020 vx030,
x2, cap .1999 m/s, N=10, Ts=.08 s, plant nominal RK4, noise tape giả định.
Tất cả lượt goal=1, 0 solve thất bại, CTE peak true/measured <=18.78 mm,
heading peak true/measured <=2.43°, bao thân giả định trong sân ở tất cả
trạng thái mô phỏng (hở tối thiểu 17.63 cm chưa trừ ngân sách dự phòng).
Đây là một seed, không phải chứng nhận robust; chưa chạy PTY hoặc ground.

## Lệnh kiểm tra trên Pi (không mở UART)

Từ `deployment_cpp14`, với venv và build đã cấu hình NMPC:

```bash
source .venv/bin/activate
cmake --build build -j4
D=examples/compact_refs_420x240_footprint
python "$D/screen_routes.py" \
  --binary build/route_controller_calibration_noise_parity \
  --model models/LR_TRAIN.model \
  --settings hardware_inputs_v20_timing/hardware_sign_corrected.settings \
  --references "$D/references" \
  --output "offline_validation/compact_footprint_$(date +%Y%m%d_%H%M%S)" \
  --seeds 301 302 303 304 305
```

Nếu dùng thư mục giải nén bên ngoài repo thì sửa D cho phù hợp.
Có thể sinh lại bộ reference (không ghi đè) với
`python "$D/generate_routes.py" --output /path/to/new_references`.
Để tạo CSV vref .10 chỉ cần thêm `--speed 0.1` nhưng offline screening ở trên
chỉ chấp nhận speed020.

## Trước khi chạy thật

`tracking_pty_test.inc` đang kiểm tra đúng 1444 điểm và hình học của C Open Racing
cũ. Không được bỏ điều kiện đó hoặc dùng thủ thuật giả tên file. Cần một protocol
mặt đất opt-in riêng, kiểm tra reference/manifest, start pose, footprint và
curvature, giữ giới hạn tốc độ/servo/watchdog/STOP. Chạy PTY cho từng tuyến trước;
đo thân xe, bán kính thực, khoảng dừng và xác nhận servo hồi tâm. Không tự động
chạy nối tiếp bốn mode.
