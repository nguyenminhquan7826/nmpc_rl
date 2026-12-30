# Cấu hình tập trung NMPC–RL (V11.5.4)

Sửa tham số tại **tools/controller_config.py**. Bốn mode V11 có cấu hình riêng.
COMMON là các giá trị chia sẻ (cả V11/LR50); nên override trong V11[mode]
nếu chỉ cần sửa một mode. V11_LR50 có override riêng, không bị thay đổi
khi sửa các override V11. Tất cả giá trị mặc định khớp model V11.5.4 trước thay đổi.
Mạng Actor W/b vẫn đọc checkpoint đã xác nhận SHA, không huấn luyện lại.

## Đọc cấu hình và chuẩn bị thử nghiệm (offline)
```bash
python3 tools/restore_v11.py --show V11
python3 tools/restore_v11.py --check
```

Thứ tự state: [vx, vy, yaw, yaw_rate, x, y]; Q/Qf/P có 6 phần tử, R có 2.
Actor đầu ra theo thứ tự Q rồi R. critic_lr nhân từng critic_lr_factors
tạo critic_rates 6 phần tử. Có thể override factors riêng theo mode.
Gamma tác động đến TD/return; Fixed không học dù file vẫn chứa LR/gamma.
Cần phân biệt giá trị nominal trong model với trọng số thực NMPC nhận:
- Fixed: fixed_q/fixed_r/fixed_qf.
- Actor: Q/R từ mạng Actor, P giữ nguyên theo critic_p.
- Critic: Q/R fixed_q/fixed_r, P khởi tạo từ checkpoint rồi cập nhật.
- Full: Q/R từ mạng Actor, P khởi tạo từ checkpoint rồi cập nhật.
Chỉnh fixed_q/fixed_r của Actor/Full không thay trực tiếp đầu ra mạng Actor.
Nếu muốn chỉnh P ban đầu thay cho checkpoint, override critic_p bằng vector 6
phần tử; nếu chỉnh Fixed Qf, đảm bảo giới hạn critic_lower/upper phù hợp.

Ví dụ khai báo per-mode (chỉ ví dụ, không áp dụng trong baseline):
```python
# V11["actor_adapt"]["actor_lr"] = ...
# V11["critic_adapt"]["critic_lr"] = ...
# V11["full_adapt"]["gamma"] = ...
# V11["fixed"]["fixed_q"] = [...]
```

Sau khi chỉnh, tạo bộ model ứng viên trong thư mục mới (không thay file chạy):
```bash
python3 tools/restore_v11.py --export-dir "model_candidates/$(date +%Y%m%d_%H%M%S)"
```
Khi đã quyết định dùng cấu hình mới, ngắt nguồn motor/tắt runner,
lưu commit hoặc bản config và kết quả mô phỏng/kiểm thử ứng viên. Để áp dụng:
```bash
python3 tools/restore_v11.py --apply
python3 tools/restore_v11.py --check
bash tools/check_hse2.sh --pty
```
Apply lưu bản model cũ tại model_backups/, xác thực toàn bộ cấu hình trước khi
ghi và xóa cả hai dấu PTY nếu có thay đổi. Không tự chạy xe. Kiểm thử PTY
mặc định chỉ fixed A và capture; thay đổi thích nghi cần kiểm thử mode/route
liên quan offline, không xem kết quả fixed là chứng nhận các mode khác.
Nếu chỉ chỉnh Python rồi chạy hardware, gate --check sẽ báo mismatch và chặn chạy.
Không bỏ qua gate. Lệnh chạy xe và giới hạn an toàn không đổi.
```bash
bash tools/run_hse2_hardware.sh A fixed
```

## V11.5.4a — chỉnh một lần và kiểm tra lại

Dừng runner và ngắt nguồn motor. Chỉnh khối `V11` trong `tools/controller_config.py`.
Mỗi mode có các trường riêng. Giữ đủ bốn mode. Ví dụ để thử Qf mới
chỉ trong Fixed, thay ba dòng tương ứng trong `V11["fixed"]` như sau.

```python
"fixed_qf": [120., 30., 500., 20., 100., 100.],
"critic_p": "fixed_qf",
"critic_lower": [60., 15., 150., 10., 50., 50.],
```

Giới hạn P áp dụng cho cả Qf và critic_p, có lấy hai đầu mút.
Q/R danh định của Fixed và Critic phải nằm hẳn bên trong lower/upper.
Giữ nguyên các giới hạn điều khiển và điều kiện STOP. Lưu cấu hình từng
đợt chạy để đối chiếu công bằng với baseline.

```bash
python3 tools/restore_v11.py --show V11
bash tools/apply_hse2.sh
```

Lệnh thứ hai áp dụng cấu hình, biên dịch lại và chạy kiểm tra offline.
Python sinh `include/v11_config.generated.hpp` cùng với model. Không sửa
header bằng tay. C++ đối chiếu các trường cấu hình của mode đang chạy.
Launcher kiểm tra toàn bộ model gồm tensor từ checkpoint và đối chiếu
dấu SHA256 của cấu hình, model V11 và binary với lần PTY thành công.
Các dấu cũ chỉ chứa hai binary sẽ bị từ chối. Nếu PTY dừng sớm, đọc
stderr của hardware_runner. Chỉ chạy xe sau khi kiểm tra thành công trên Pi.
