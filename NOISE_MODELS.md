# Các loại nhiễu cảm biến cho trạng thái xe (RL-NMPC)

Nhiễu được cộng vào **trạng thái đo** `x_meas = [vx, vy, psi, r, X, Y]`, là đầu vào của
NMPC, Actor và Critic. Xe mô phỏng (plant) luôn chạy bằng trạng thái thật `x_true`.
CTE, reward dùng để đánh giá và điều kiện về đích đều tính trên trạng thái thật.
Cách làm này giống nhiễu Gaussian đã có trong `gaussian_state_sensor.py`
(xem `SENSOR_NOISE_EVALUATION.md`).

Code: `nmpc_casadi/state_noise_models.py`, lớp `StateNoiseSensor`.

## Mức nhiễu chuẩn

Mọi loại nhiễu đều tính theo cùng một vector độ lệch chuẩn
`sigma = scale * BASE_STD` để so sánh được với nhau:

| | vx | vy | psi | r | X | Y |
|---|---|---|---|---|---|---|
| BASE_STD | 0.005 m/s | 0.005 m/s | 0.5° | 0.01 rad/s | 0.005 m | 0.005 m |

`--noise-scale` nhân toàn bộ mức nhiễu (ví dụ 2 = gấp đôi). Đây là các giá trị minh hoạ,
**không phải thông số hiệu chuẩn của cảm biến thật**.

## Công thức (k là bước điều khiển, Ts = 0.071 s, w_k ~ N(0, 1) độc lập)

| Loại | Công thức | Ý nghĩa thực tế |
|---|---|---|
| `gaussian` | x_meas = x + σ·w_k | nhiễu trắng nhiệt/điện tử |
| `uniform` | x_meas = x + U(−√3σ, √3σ) | nhiễu trắng phân bố đều (cùng phương sai) |
| `laplace` | x_meas = x + Laplace(0, σ/√2) | đuôi dày hơn Gaussian, cùng phương sai |
| `student_t` | x_meas = x + σ·√((ν−2)/ν)·t_ν, ν = 3 | thỉnh thoảng có sai số rất lớn |
| `impulse` | x_meas = x + σ·w_k + s_k, s_k = ±10σ với xác suất 2% | điểm ngoại lai, GPS multipath, gai nhiễu |
| `bias` | x_meas = x + b + σ·w_k, b = ±2σ cố định | offset/lệch không, hiệu chuẩn sai |
| `random_walk` | b_k = b_{k−1} + 0.05σ·w'_k; x_meas = x + b_k + σ·w_k | trôi bias (drift) của IMU/odometry |
| `gauss_markov` | n_k = φ·n_{k−1} + √(1−φ²)·σ·w_k, φ = e^(−Ts/τ), τ = 1 s | nhiễu màu (tương quan theo thời gian) |
| `sinusoidal` | x_meas = x + √2σ·sin(2πf·kTs + θ) + 0.3σ·w_k, f = 2 Hz | nhiễu tuần hoàn do rung động cơ/bánh xe |
| `quantization` | x_meas = Δ·round(x/Δ), Δ = √12·σ | độ phân giải hữu hạn (encoder, ADC) |
| `delay` | x_meas,k = x_{k−3} + σ·w_k | trễ đo/truyền khoảng 0.21 s |
| `dropout` | với xác suất 10%: x_meas,k = x_meas,k−1, ngược lại x + σ·w_k | mất gói tin, giữ giá trị cũ |
| `scale_factor` | x_meas = (1 + ε)·x + σ·w_k, ε ~ N(0, 0.03²) cố định, chỉ áp cho vx, vy, r | sai hệ số tỉ lệ của encoder/gyro |
| `combined` | trễ 2 bước + random walk + Gauss-Markov + trắng + gai 1% + lượng tử | kết hợp nhiều nguồn, gần thực tế hơn |

Hình `eval_noise_v20/noise_examples.png` minh hoạ dạng tín hiệu của từng loại nhiễu.

## Tính tái lập

Nhiễu ở bước k chỉ phụ thuộc vào (seed, loại nhiễu, k). Vì vậy cả 4 mode
(fixed / actor / critic / full) nhận **cùng một chuỗi nhiễu** theo thời gian.
Seed nhiễu = `--sensor-seed` (mặc định 10000) + seed đánh giá.

## Chạy

```
python evaluate_controller_modes.py ... --noise-type impulse --noise-scale 1.0
python run_noise_suite.py              # chạy hàng loạt: 14 loại × 4 quỹ đạo × 3 seed
python summarize_noise_suite.py        # gom bảng + vẽ heatmap
```
