# V11.5.3 Hardware — HSE2 thực nghiệm

Nhánh experimental-hse2-hardware-v1153, dựa trên da5fbb9. HSE2 trực tiếp cấp
x, y, yaw, vx, vy, r cho NMPC chỉ qua launcher mới. Giữ nguyên hệ số HSE2,
ma trận Q/R/P của EKF, V11 models, LR, NMPC, reference A-D, giới hạn
vận tốc, servo, hành lang, lịch 40/80 ms, STOP ACK và kiểm tra encoder dừng.
CG động học chỉ kiểm tra hành lang/đích độc lập, Stage36 chỉ kiểm tra tốc độ.
Không bật EKF V11 hoặc shadow. AprilTag chỉ đo pose đầu và ghi ground truth riêng.
Không sửa firmware. Cần xác nhận firmware V11.4B2 HSE đã nạp và reset.

## Trước khi thử nghiệm

Ngắt nguồn động cơ trong toàn bộ kiểm tra offline, tắt các tiến trình đọc UART.
Chạy từ deployment_cpp14 với venv đã dùng cho V11.5.2a.

```bash
set -o pipefail
bash tools/check_hse2.sh --pty 2>&1 | tee check_v1153.log
```

Chỉ chạy xe khi có dòng HSE2 isolated + V11 capture fixed A PTY PASS
và build/hse2_hardware_pty.sha256 được tạo. Dấu kiểm tra khóa theo hai binary.
PTY kiểm tra đường điều khiển và log covariance, innovation, NIS, replay.
Bài unit test kiểm tra chế độ UART thật bị chặn nếu thiếu xác nhận, thiếu pose
thủ công, hoặc sử dụng PTY, và clock tương đối HSE/HSI, wraparound và gap.
PTY không xác thực phần cứng thật.

## Lượt đầu tiên

Ghi AprilTag riêng từ trước ARM đến sau STOP. Đảm bảo khu vực trống, có người
sẵn sàng cắt nguồn độc lập, kiểm tra servo và cơ cấu truyền động. Đặt xe đúng
pose tham chiếu A và nhập X, Y (m), yaw (deg) thật từ camera.

```bash
bash tools/run_hse2_hardware.sh A fixed
```

Xác nhận HSE, xác nhận physical preflight YES. Giữ xe đứng yên cho đến
khi thông báo HSE2 live clock screen và ready. Nhấn r để ARM, q để dừng.
Chương trình kiểm tra tối thiểu 101 mẫu TEL2 trước ARM, encoder cách 40 ms,
hồi quy clock tương đối sai lệch tối đa 5000 ppm. Đây là phép sàng lọc HSI
(đã đo khoảng 17250–19000 ppm), không phải nhận diện nguồn clock phần cứng.
Nếu gate thất bại, STOP, kiểm tra log và nguồn clock. Không nới ngưỡng.
HSE2 còn yêu cầu đã quan sát trạng thái đứng yên hợp lệ, không reject tại ARM.
Hết thời gian hoặc lỗi tiếp tục sử dụng logic STOP độc lập đã kiểm chứng.

Khi lượt đầu tiên đạt, có thể gọi từng lượt A-D, mode fixed, actor_adapt,
critic_adapt, full_adapt với cùng launcher. Không chạy liên tiếp tự động.

## Dữ liệu

hardware_runs/V1153_HSE2_ROUTE_MODE_TIMESTAMP.tar.gz chứa log serial,
trạng thái/lệnh/transition NMPC, hse2.csv (kèm NIS), hse2_diagnostics.csv
(innovation, S, nửa trên covariance 6x6 theo Xr,Yr,yaw,v,r,bias), packet_times.csv,
hse2_audit.json nếu đủ dữ liệu, timing_audit.json, manifest và summary.
Audit đối chiếu từng trạng thái điều khiển với HSE2, replay, Cholesky P và NIS.
Mẫu kênh không được cập nhật có S=-1, NIS=-1. Nếu lỗi, vẫn lưu dữ liệu một phần.
Log quỹ đạo là odometry; đối chiếu AprilTag để tính CTE thực tế.
Khi hoàn thành hoặc lỗi, kiểm tra STOP ACK và stationary_confirmed trước khi
di chuyển xe. Nếu lỗi dừng, cắt nguồn độc lập.

Phiên bản này giữ nguyên EKF 120 ms. Hai lượt Fixed C mô phỏng trước đó chưa đạt
đích; chưa xác nhận HSE2 cải thiện bám thật. Đánh giá bằng dữ liệu thực nghiệm
mới trước khi đổi tham số. Launcher tools/run_hse2.sh cũ vẫn là V11 thu log/replay.
