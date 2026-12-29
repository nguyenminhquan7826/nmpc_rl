# V11.5.4 — HSE2 baseline campaign

Dựa trên V11.5.3 (0bf3ef47737a895c769d611d1a00315e16c04338).
V11.5.4 lưu bằng chứng của từng điều kiện xác nhận đích ngay khi tracking kết thúc,
trước STOP/coast. Không giảm ngưỡng hay tự chạy thêm. CTE đích 2 cm,
tiến độ trong 3 cm cuối, khoảng cách đích 5 cm; cả CG guard và HSE2
phải thỏa, cộng với trạng thái reached của controller. Fail vẫn STOP và exit 2.
Các trường goal_checked, goal_controller_reached, goal_guard_* và goal_hse_*
phân biệt lỗi CG guard với HSE2. Nếu chưa tới bước đánh giá, goal_checked=0,
các trường số mặc định không phải phép đo đích.
Không thay đổi firmware, EKF, LR, Q/R/Qf NMPC, mô hình, giới hạn an toàn,
chu kỳ điều khiển hay quỹ đạo. Không nâng trạng thái fail thành PASS.

## Kiểm thử trên Pi (motor ngắt nguồn)
```bash
source ~/Documents/nmpc_rl/deployment_cpp14/.venv/bin/activate
set -o pipefail
bash tools/check_hse2.sh --pty 2>&1 | tee check_v1154.log
```
Chỉ thử xe sau khi toàn bộ check và PTY PASS; không bỏ qua hash gate.
Không dùng thử nghiệm PTY làm bằng chứng về an toàn vật lý.

## 16 lượt thực nghiệm
```bash
python3 tools/campaign_v1154.py plan
bash tools/run_hse2_hardware.sh A fixed
```
Mỗi dòng launcher chạy đúng một lượt, người vận hành nhập X Y yaw đo thật từ
camera, xác nhận HSE, YES và r. Các vị trí plan chỉ để đặt xe; không sao chép
chúng làm pose đo. V11.4B2 HSE đã nạp và reset. Chạy trong vùng trống,
có người giám sát và cutoff độc lập. Kiểm tra STOP ACK và đứng yên trước lượt sau.
Không kéo dài hành trình hoặc thay đổi giới hạn để đạt PASS.
Nếu lỗi an toàn hoặc STOP không xác nhận, dừng thử nghiệm và kiểm tra nguyên nhân.
Nếu chỉ fail kiểm tra đích nhưng xe đã dừng an toàn, lưu cả dữ liệu fail.

Ghi camera riêng từng lượt, từ trước ARM đến sau STOP ít nhất 3s; lưu CSV gốc,
không cắt/lọc thủ công. Đặt tên CSV theo Run ID Pi hoặc lưu bảng ghép ID,
tên file tag và trạng thái ánh sáng. Giữ cấu hình camera/tag, mặt sàn, servo,
pin, reference speed không đổi; ghi chú nếu có thay đổi. Không dùng chung một
file camera cho nhiều lượt nếu không có mốc tách rõ ràng.
Cấu hình camera đo trên mặt phẳng tag, x_camera = x_route + 0.30 m.
Chạy mỗi mode ở mỗi tuyến một lần, sau đó lặp ít nhất 3 lượt mỗi case
để ước lượng độ biến thiên. Không loại các lượt fail khỏi dữ liệu.

```bash
python3 tools/campaign_v1154.py inventory --root hardware_runs
```
Inventory là thống kê Pi-only, không tự xác nhận độ chính xác AprilTag.
Mỗi folder V1154_HSE2_* chứa manifest, hse2.csv, covariance, raw telemetry,
log NMPC, timing và summary. Archive .tar.gz xuất tự động cuối lượt.
Khi chuyển dữ liệu giữ cả archive Pi và CSV tag tương ứng.
Sau khi có đủ dữ liệu, đối chiếu thời gian bằng yaw rate, xác nhận offset,
đo RMSE/MAE CTE và định vị trên các mẫu hợp lệ có cùng support. Báo cáo
cả số mẫu, phần bị loại, độ nhạy đồng bộ và tất cả lỗi/STOP.
V11.6A hiệu chỉnh encoder/gyro chỉ sau khi có dữ liệu độc lập đủ đa dạng.
