# Extended compact footprint candidates — sân 4,20 × 2,40 m

Bộ quỹ đạo độc lập cho branch `baseline-stage39-vx030`, kế thừa mô-típ A/B/C/D trong
`examples/compact_refs_5x4` và phiên bản compact footprint ở commit 7d65fba. A giữ nguyên byte-for-byte; kéo dài B/C/D mà không tăng độ cong tối đa. Không thay thế file reference,
model, launcher hoặc bất kỳ safety guard nào. **Chỉ dùng offline tại thời điểm này.**

X dọc cạnh 4,20 m, Y dọc cạnh 2,40 m; gốc ở góc sân. `yaw0` là góc toán học từ +X,
dương ngược chiều kim đồng hồ. X/Y là điểm quy chiếu odometry, không phải mũi xe.

| Tuyến | Mô-típ | L cũ → mới (m) | Rmin (m) | Lái lớn nhất (°) | Hở còn lại (cm)* |
|---|---|---:|---:|---:|---:|
| A | Giữ nguyên hai vòng số 8 | 9.66 → 9.66 | .730 | 18.90 | 12.56 |
| B | Hai hairpin ngược chiều ~214°, thêm 3 nhịp chuyển làn S | 6.06 → 12.03 | .731 | 18.87 | 7.01 |
| C | Hai cua cùng chiều ~198° và 205°, thêm 3 nhịp chuyển làn S | 5.32 → 12.72 | .777 | 17.83 | 6.51 |
| D | Hai cung biến bán kính ngược chiều ~304° và 234°, thêm 2 nhịp chuyển làn S | 5.76 → 11.83 | .750 | 18.44 | 6.58 |

Tổng biến thiên tuyệt đối của góc lái tham chiếu (sum abs(delta[i+1]-delta[i]))
đo mức đảo lái: B 133.35° → 224.74°, C 68.93° → 213.67°, D 72.52° → 179.43°.
Đây không phải góc lái tức thời. Mỗi tuyến là một lượt chạy liên tục, không nhân
bản vòng lặp. Có các giao cắt hình học chủ đích; chỉ một xe trên tuyến.
Riêng B/C/D, khoảng cách điểm đầu/cuối đến phần đường xa hơn 0,8 m theo s
được kiểm tra >= 0,20/0,15 m để tách các nhánh gần điểm đặt xe và đích.
Tại giao cắt vẫn cần tracking theo progress và kiểm tra PTY trước ground.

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
- Tốc độ thay đổi lái tham chiếu <= 1,72° mỗi 80 ms (< 6,875°/bước);
  yaw-rate tham chiếu <= .274 rad/s. Các đoạn đầu/cuối thẳng, chuyển độ cong bằng
  cosine với độ cong và đạo hàm liên tục. Những giá trị này không phải lệnh lái
  thực của NMPC, không thay thế guard tracking.
- Không thu nhỏ đồng dạng: các hình B/C/D dài hơn nhờ khai thác chiều dài sân,
  chuyển hướng và giao cắt; D là hai cung biến bán kính mở ngược chiều, không phải
  xoắn ốc nhiều vòng khép kín.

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

64/64 lượt đạt: 4 tuyến × 4 mode × noise clean/high × seed 301/302; dùng model LR_TRAIN
SHA256 `acb93560ae99b83a86e94e9edce370c198be08ac9c1646eeebfc6dc70c7562ce`.
Model được tái tạo đúng byte từ Original V20 bằng LR đã ghi trong cuộc trao đổi;
không đưa model mới vào repo. Native C++ được biên dịch trên host x86_64, CasADi
3.8.2 ABI1, từ source branch ban đầu (runner không thay đổi). Profile offline
speed020 vx030, x2, cap .1999 m/s, N=10, Ts=.08 s, plant nominal RK4, noise tape
giả định. Tất cả lượt goal=1, 0 solve thất bại, CTE peak true/measured
<=26.83 mm, heading peak true/measured <=3.22°, bao thân giả định trong
sân ở tất cả trạng thái mô phỏng (hở tối thiểu 16.96 cm chưa trừ ngân
sách dự phòng). Đây là hai seed, chưa chứng nhận robust, chưa chạy PTY hoặc ground.


## Lệnh kiểm tra trên Pi (không mở UART)

Từ `deployment_cpp14`, với venv và build đã cấu hình NMPC:

```bash
source .venv/bin/activate
cmake --build build -j4
D=examples/compact_refs_420x240_footprint_extended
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

## Tuyến A trên Pi

Build lại `hardware_runner` trước khi dùng profile A. Ví dụ từ `deployment_cpp14`:

```bash
cmake --build build --target hardware_runner -j2
HARDWARE_RUNNER="$PWD/build/hardware_runner" \
STAGE31_OUT="$PWD/offline_validation/figure_eight_pty_$(date +%Y%m%d_%H%M%S)" \
python3 tests/test_tracking_pty.py TrackingPTY.test_figure_eight_four_modes -v
```

Bài PTY dùng cổng nối tiếp ảo. Trước lượt xe thật, kiểm tra bao thân, quãng dừng,
khu vực thử kín và nút ngắt nguồn. Đặt điểm odometry của xe tại X = 2,3464 m,
Y = 1,0600 m, yaw = 133,79° theo sơ đồ. Mỗi lệnh dùng model T02 tương ứng và log
riêng. Chạy `fixed` trước, đưa xe về cùng tư thế sau mỗi lượt.

```bash
bash tools/run_figure_eight.sh fixed
bash tools/run_figure_eight.sh actor_adapt
bash tools/run_figure_eight.sh critic_adapt
bash tools/run_figure_eight.sh full_adapt
```

Profile giữ tham chiếu 0,20 m/s, `vx030`, cửa sổ phản hồi 80 ms và các ngưỡng
bảo vệ Open Racing. Cần nhập `YES` rồi nhấn `r` để ARM cho từng lượt.

## Tuyến B, C và D trên Pi

Sau khi pull và build lại `hardware_runner`, chạy bài PTY trên Pi từ `deployment_cpp14`
trong môi trường ảo. Chọn `COMPACT_ROUTE=B`, `C` hoặc `D` để chạy bốn mode của
một tuyến. Bỏ biến này để chạy cả ba tuyến tuần tự.

```bash
COMPACT_ROUTE=B HARDWARE_RUNNER="$PWD/build/hardware_runner" \
STAGE31_OUT="$PWD/offline_validation/compact_bcd_pty_$(date +%Y%m%d_%H%M%S)" \
python tests/test_tracking_pty.py TrackingPTY.test_compact_route_four_modes -v
```

Sau khi tuyến tương ứng đạt PTY và đã xác nhận bao thân, khoảng dừng và vùng
trống, chạy từng lượt bằng `bash tools/run_compact_route.sh B fixed`. Thay `B`
bằng `C` hoặc `D` và `fixed` bằng mode cần thử. Script dùng bộ model T02,
profile `vx030`, tốc độ tham chiếu 0,20 m/s, lưu log riêng cho từng lượt và
giữ xác nhận `YES` và thao tác ARM. `C` của script này là C trong bộ extended.
Tọa độ đặt xe nằm trong bảng hình học ở trên.
