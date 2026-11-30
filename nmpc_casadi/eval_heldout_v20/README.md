# Evaluation v20 trên 4 quỹ đạo held-out (không train lại)

- Checkpoint: `results_v20/eval_giun/checkpoint_best_frozen.npz` (episode 251, curriculum spiral → giun)
- Quỹ đạo: `reference_cad/heldout/` (copy từ `rl_nmpc_screenshot_matched_refs_v2/csv`)
- Script: `evaluate_controller_modes.py`, 4 mode: fixed / actor_adapt / critic_adapt / full_adapt
- Seeds 0 1 2, `--actor-advantage-steps 20 --actor-diagnostics --save-data`, ey = 0.05 m, heading = 0°
- Max steps: A 4300, B 5800, C 6500, D 4400

Lệnh (ví dụ quỹ đạo A):

```
python evaluate_controller_modes.py --checkpoint results_v20\eval_giun\checkpoint_best_frozen.npz --reference reference_cad\heldout\xref_A_figure_eight.csv --output eval_heldout_v20\A_figure_eight --max-steps 4300 --seeds 0 1 2 --actor-advantage-steps 20 --actor-diagnostics --save-data
```

## Kết quả: mean |CTE| (cm), trung bình 3 seed (số lần về đích / 3)

| Quỹ đạo | Fixed | Actor adapt | Critic adapt | Full adapt |
|---|---|---|---|---|
| A. Figure-eight | 9.00 (3/3) | 8.65 (0/3) | 1.85 (3/3) | 1.85 (3/3) |
| B. Hairpin-slalom | 6.51 (3/3) | 5.25 (0/3) | 1.27 (3/3) | 1.28 (3/3) |
| C. Open racing | 6.88 (3/3) | 5.49 (1/3) | 1.55 (3/3) | 1.56 (3/3) |
| D. Spiral-slalom | 10.56 (3/3) | 8.43 (0/3) | 2.74 (3/3) | 2.77 (3/3) |

## Nhận xét

1. Critic adapt và Full adapt giảm CTE khoảng 4–5 lần so với Fixed, về đích 12/12 lần, solver thành công 100%.
2. Full ≈ Critic: phần cải thiện chủ yếu đến từ Qf do critic học (Qf_X, Qf_Y tăng từ ~300 lên ~10⁴). Q/R của actor gần như không đổi.
3. Actor adapt chạy riêng bị lỗi: Q tụt về cận dưới (Q_X, Q_Y → 10, R_accel → 0), solver lỗi 3 bước liên tiếp nên dừng giữa chừng (`failure_terminal`).
4. Các mode adapt bám tốc độ kém hơn Fixed (RMSE vx ~0.015 so với 0.005 m/s), nên cần thêm khoảng 5–8% số bước.
5. Quỹ đạo số 8 (A) đi qua chỗ giao nhau không bị nhảy nhánh.
6. Các mode adapt học online ngay trên quỹ đạo test, nên đây là kết quả online adaptation, không phải frozen test. CTE "all" có tính cả độ lệch ban đầu 5 cm.

## File

- `<quỹ đạo>/summary_by_mode.csv`: mean/std theo mode
- `<quỹ đạo>/comparison.csv`: chi tiết từng seed × mode
- `<quỹ đạo>/seed_k/*.png`: trajectories, cte_mean_max, full_adapt_weights, actor_learning_diagnostics
- `<quỹ đạo>/seed_k/<mode>/checkpoint_after.npz`: checkpoint sau khi adapt
- Không đưa lên GitHub các file `seed_k/<mode>/trajectory.csv` (log từng bước, tổng ~330 MB). Chạy lại lệnh trên để tạo lại.
