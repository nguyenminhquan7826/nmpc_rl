# Evaluation v20 với 14 loại nhiễu cảm biến (4 quỹ đạo held-out)

- Checkpoint: `results_v20/eval_giun/checkpoint_best_frozen.npz` (episode 251), không train lại
- Quỹ đạo: `reference_cad/heldout/` (A figure-eight, B hairpin-slalom, C open racing, D spiral-slalom)
- 4 mode: fixed / actor_adapt / critic_adapt / full_adapt; seeds 0 1 2; `--actor-advantage-steps 20`
- Nhiễu cộng vào trạng thái đo [vx, vy, psi, r, X, Y]; plant chạy bằng state thật; CTE tính trên state thật
- Mức chuẩn σ: 0.005 m/s (vx, vy), 0.5° (psi), 0.01 rad/s (r), 5 mm (X, Y), `--noise-scale 1`
- Công thức từng loại nhiễu: [`NOISE_MODELS.md`](../../NOISE_MODELS.md); hình minh hoạ: `noise_examples.png`
- Dòng `clean` lấy từ `eval_heldout_v20/` (cùng checkpoint, cùng thiết lập, không nhiễu)

Lệnh chạy lại:

```
python run_noise_suite.py
python summarize_noise_suite.py
```

## Số lần về đích (4 quỹ đạo × 3 seed × 14 loại nhiễu = 168 lượt mỗi mode)

| Mode | Về đích | Dừng vì solver lỗi 3 bước liên tiếp |
|---|---|---|
| fixed | 165 | 3 |
| critic_adapt | 72 | 96 |
| full_adapt | 63 | 105 |
| actor_adapt | 8 | 160 |

Critic + Full adapt theo loại nhiễu (về đích / 24 lượt):
gauss_markov 24, sinusoidal 24, uniform 20, gaussian 14, laplace 13, student_t 11,
scale_factor 9, dropout 6, bias 5, random_walk 5, impulse 4, quantization 0, delay 0, combined 0.

## Mean |CTE| (cm), trung bình 3 seed [số seed về đích]

Lưu ý: CTE của lượt không về đích chỉ tính trên đoạn đã đi (thường 20–60% quãng đường),
nên CTE thấp kèm [0] **không** có nghĩa là tốt.

Bảng đầy đủ: `noise_mean_cte_cm.csv`, `noise_reached_end.csv`, `noise_summary_long.csv`;
heatmap: `heatmap_mean_cte_<mode>.png`.

### A. Figure-eight

| noise | fixed | actor | critic | full |
|---|---|---|---|---|
| clean | 9.00 [3] | 8.65 [0] | 1.85 [3] | 1.85 [3] |
| gaussian | 8.91 [3] | 9.01 [0] | 4.59 [1] | 3.83 [1] |
| uniform | 8.99 [3] | 9.68 [0] | 4.02 [2] | 4.07 [3] |
| laplace | 8.97 [3] | 9.21 [0] | 4.14 [1] | 4.65 [1] |
| student_t | 8.93 [3] | 9.53 [0] | 4.06 [2] | 3.71 [2] |
| impulse | 8.82 [3] | 8.90 [0] | 3.40 [1] | 3.57 [0] |
| bias | 8.13 [2] | 7.24 [0] | 4.03 [1] | 5.35 [0] |
| random_walk | 9.83 [2] | 9.97 [0] | 4.65 [0] | 5.13 [1] |
| gauss_markov | 8.94 [3] | 9.22 [1] | 2.78 [3] | 2.77 [3] |
| sinusoidal | 9.00 [3] | 8.85 [0] | 3.10 [3] | 3.16 [3] |
| quantization | 8.72 [3] | 9.34 [0] | 3.84 [0] | 3.87 [0] |
| delay | 8.98 [3] | 7.56 [0] | 4.67 [0] | 4.68 [0] |
| dropout | 9.00 [3] | 9.31 [0] | 4.21 [0] | 4.44 [0] |
| scale_factor | 9.04 [3] | 8.87 [0] | 4.54 [2] | 4.50 [1] |
| combined | 8.95 [3] | 8.02 [0] | 4.66 [0] | 4.56 [0] |

### B. Hairpin-slalom

| noise | fixed | actor | critic | full |
|---|---|---|---|---|
| clean | 6.51 [3] | 5.25 [0] | 1.27 [3] | 1.28 [3] |
| gaussian | 6.46 [3] | 4.16 [2] | 2.74 [3] | 2.70 [3] |
| uniform | 6.51 [3] | 4.33 [0] | 2.87 [3] | 2.79 [3] |
| laplace | 6.47 [3] | 4.79 [0] | 2.72 [3] | 2.72 [3] |
| student_t | 6.45 [3] | 4.75 [0] | 2.28 [1] | 2.47 [1] |
| impulse | 6.37 [3] | 4.77 [0] | 2.14 [1] | 2.03 [1] |
| bias | 7.95 [3] | 5.21 [0] | 2.61 [0] | 3.02 [1] |
| random_walk | 11.93 [3] | 7.49 [0] | 3.37 [1] | 3.70 [1] |
| gauss_markov | 6.55 [3] | 4.68 [1] | 1.80 [3] | 1.75 [3] |
| sinusoidal | 6.52 [3] | 4.57 [1] | 2.17 [3] | 2.14 [3] |
| quantization | 5.82 [3] | 2.73 [0] | 0.96 [0] | 1.12 [0] |
| delay | 6.48 [3] | 3.32 [0] | 1.90 [0] | 2.08 [0] |
| dropout | 6.42 [3] | 4.37 [0] | 2.78 [1] | 2.66 [1] |
| scale_factor | 6.58 [3] | 4.32 [1] | 2.48 [0] | 2.61 [0] |
| combined | 6.83 [3] | 4.14 [0] | 2.02 [0] | 1.86 [0] |

### C. Open racing

| noise | fixed | actor | critic | full |
|---|---|---|---|---|
| clean | 6.88 [3] | 5.49 [1] | 1.55 [3] | 1.56 [3] |
| gaussian | 6.87 [3] | 5.02 [0] | 3.48 [2] | 3.44 [3] |
| uniform | 6.79 [3] | 4.47 [0] | 3.38 [2] | 3.58 [3] |
| laplace | 6.82 [3] | 4.63 [0] | 3.31 [2] | 3.29 [1] |
| student_t | 6.83 [3] | 4.40 [0] | 3.05 [2] | 2.85 [0] |
| impulse | 6.68 [3] | 5.21 [0] | 2.35 [1] | 2.28 [0] |
| bias | 7.75 [3] | 6.10 [0] | 3.02 [0] | 3.01 [0] |
| random_walk | 10.17 [2] | 4.72 [0] | 3.68 [2] | 3.31 [0] |
| gauss_markov | 6.85 [3] | 5.12 [1] | 2.12 [3] | 2.09 [3] |
| sinusoidal | 6.89 [3] | 5.34 [1] | 2.31 [3] | 2.34 [3] |
| quantization | 6.59 [3] | 3.19 [0] | 1.07 [0] | 1.05 [0] |
| delay | 6.86 [3] | 3.43 [0] | 2.60 [0] | 2.44 [0] |
| dropout | 6.86 [3] | 4.27 [0] | 3.24 [2] | 3.15 [1] |
| scale_factor | 6.90 [3] | 5.31 [0] | 3.51 [2] | 3.69 [2] |
| combined | 6.90 [3] | 4.01 [0] | 1.89 [0] | 2.34 [0] |

### D. Spiral-slalom

| noise | fixed | actor | critic | full |
|---|---|---|---|---|
| clean | 10.56 [3] | 8.43 [0] | 2.74 [3] | 2.77 [3] |
| gaussian | 10.54 [3] | 7.24 [0] | 5.27 [1] | 5.07 [0] |
| uniform | 10.47 [3] | 7.96 [0] | 5.52 [3] | 5.46 [1] |
| laplace | 10.50 [3] | 8.56 [0] | 5.23 [1] | 5.17 [1] |
| student_t | 10.52 [3] | 6.90 [0] | 5.07 [2] | 4.67 [1] |
| impulse | 10.17 [3] | 6.84 [0] | 3.95 [0] | 4.05 [0] |
| bias | 10.00 [3] | 8.66 [0] | 4.57 [2] | 4.65 [1] |
| random_walk | 11.65 [3] | 8.46 [0] | 4.80 [0] | 4.75 [0] |
| gauss_markov | 10.62 [3] | 8.82 [0] | 3.77 [3] | 3.77 [3] |
| sinusoidal | 10.55 [3] | 8.52 [0] | 3.93 [3] | 3.87 [3] |
| quantization | 10.44 [3] | 5.49 [0] | 4.56 [0] | 4.70 [0] |
| delay | 10.51 [3] | 5.36 [0] | 4.55 [0] | 4.55 [0] |
| dropout | 10.52 [3] | 5.77 [0] | 5.28 [0] | 5.02 [1] |
| scale_factor | 10.64 [3] | 7.11 [0] | 5.52 [1] | 5.26 [1] |
| combined | 10.96 [3] | 5.14 [0] | 4.13 [0] | 4.04 [0] |

## Nhận xét

1. Fixed gần như không bị ảnh hưởng bởi nhiễu: CTE hầu như không đổi, về đích 165/168. Chỉ random_walk và bias làm CTE tăng rõ.
2. Critic/Full adapt có CTE thấp hơn Fixed khi về đích được (khoảng 2–5 cm so với 6.5–10.5 cm), nhưng kém bền với nhiễu đo: hơn một nửa số lượt dừng vì solver lỗi.
3. Nhiễu trơn theo thời gian (gauss_markov, sinusoidal): critic/full vẫn về đích 24/24, CTE chỉ tăng nhẹ.
4. Quantization, delay, combined: critic/full không về đích lần nào (dừng ở khoảng 20% quãng đường).
5. Actor adapt chạy riêng vẫn lỗi như khi không có nhiễu.
6. Giả thuyết (chưa kiểm chứng): critic đẩy Qf của X, Y lên khoảng 10⁴ (Fixed khoảng 300), làm NMPC phản ứng mạnh với sai số đo nên solver không tìm được nghiệm.

## File trên GitHub

- `<quỹ đạo>/<loại nhiễu>/comparison.csv`, `summary_by_mode.csv`, `evaluation_config.json`
- `<quỹ đạo>/<loại nhiễu>/seed_*/<mode>/checkpoint_after.npz`
- Hình: chỉ đưa lên `seed_0/*.png`. Không đưa `logs/` (log solver, ~125 MB) và hình của seed 1, 2. Chạy lại lệnh trên để tạo lại.
