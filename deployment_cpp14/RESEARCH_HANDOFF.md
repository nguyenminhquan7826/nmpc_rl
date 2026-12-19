# RL–NMPC — Hồ sơ bàn giao nghiên cứu và thực nghiệm
**Ngày cập nhật:** 19/12/2026 (giờ Việt Nam).  
**Đối tượng đọc:** người nghiên cứu hoặc một đoạn chat AI mới tiếp tục dự án.  
**Mục đích:** đọc file này trước khi sửa thuật toán hoặc yêu cầu chạy thêm test. Đây là snapshot của trạng thái dự án, không phải bằng chứng rằng mọi thông số mới đã được kiểm chứng.


## 0. ĐỌC TRƯỚC — trạng thái mới nhất / tiếp tục chat mới
**19/12/2026: người dùng chốt PA2-B làm cấu hình chính thức cho experimental deployment, không phải chứng nhận an toàn/hội tụ.** PA1 và PA2 Original giữ nguyên làm đối chứng. Dữ liệu `PA2_vs_PA2B_multiseed.tar.gz` đã được đọc: PA2 40/40, PA2-B 40/40, không failed solves trong 73.394 solve calls; PA2-B PTY 4/4, regression trên Pi 24/24. Chưa chạy ground PA2-B; không lặp lại toàn bộ offline/PTY nếu binary và đầu vào không đổi. Xem mục 18 (lịch sử) và 19 (chốt cấu hình).

| Mode | Model chính thức trong deployment_cpp14/models/ | Khởi tạo |
|---|---|---|
| fixed | T02.model | Q/R/Qf T02 |
| actor_adapt | PA2_T02_actor.model | Actor TRAIN episode676, Qf T02 |
| critic_adapt | PA2B_T02_critic.model | Q/R T02, P TRAIN episode700 |
| full_adapt | PA2B_T02_full.model | Actor TRAIN episode676, P TRAIN episode700 |

Nguồn Actor TRAIN-only checkpoint_best_frozen.npz ep676/index675, P từ dòng cuối training_history.csv ep700/index699; không gọi là cùng checkpoint. PA2 remap upper, không train lại hoặc re-center. PA2-B chỉ giảm critic_rates [7500,75000,15000,5625,2250000,2250000] tại hai mode có Critic; Actor LR .0001, gamma .98, actor horizon20, feature_length TRAIN 7.97848491 m. Không thay C++/firmware/guard.

**Bước tiếp theo trên Pi:** pull, kích hoạt .venv, kiểm tra `bash tools/run_open_racing.sh --check fixed` (không UART/ARM), xác nhận thực tế preflight trước khi chạy từng mode trên map hoàn chỉnh. Mặc định wrapper chọn PA2-B, vx030; chỉ chạy từng mode sau khi kiểm tra lần trước, không tự động 4 mode. Ground chưa được xác nhận an toàn. Guards .24 window/.25 raw/.26 firmware latch, command cap .1999 giữ nguyên. Không nới guard nếu thất bại. CLI verifier/screen mặc định PA2-B, explicit PA1/PA2 vẫn dùng được; API verify() mặc định PA1 giữ tương thích.

**Kết quả ground cũ (không trộn với PA2-B):** từ cặp 194949_vx030 trở đi: Peak corridor CTE mm Fixed baseline 12.9225; AC baseline 17.4359; AC-T01 12.0556; AC-T02 9.36361; Fixed-T02 17.3555. T02 paired peak giảm 46.05%, chỉ một cặp, odometry, không đủ kết luận; AC-T02 tar.gz còn thiếu để tính RMSE/MAE/P95. Thí nghiệm pretrained khác khởi tạo giữa mode, chưa cô lập online learning.

## 1. Đề tài và mục tiêu
Nghiên cứu điều khiển bám quỹ đạo xe tự hành tỉ lệ 1:10 bằng NMPC kết hợp Actor–Critic RL. NMPC dùng mô hình xe phi tuyến, CasADi SQP/QRQP. Actor điều chỉnh trọng số Q/R, Critic điều chỉnh terminal cost Qf (P). Mục tiêu là cải thiện bám quỹ đạo so với strong Fixed NMPC, giữ tính khả thi, độ ổn định và khả năng tính toán real-time trên Raspberry Pi. Không giả định RL phải thắng Fixed; báo cáo trung thực kết quả cả thành công và thất bại. Cần chuẩn bị thực nghiệm và đồ thị phục vụ paper.

## 2. Repository, môi trường và mốc phiên bản
- Mã điều khiển: https://github.com/nguyenminhquan7826/nmpc_rl — nhánh **experimental-deployment**.
- Firmware: https://github.com/nguyenminhquan7826/STM32_IMU — nhánh **experimental-speed020**, phiên bản firmware đã đối chiếu cfc27b6a51e22087a48f636e6fd436af7b3c1a12. Chưa xác minh độc lập binary đang flash có đúng commit này; kiểm tra nếu nghi ngờ.
- Thư mục Pi: ~/Documents/nmpc_rl/deployment_cpp14. Python 3.13.5 aarch64, CasADi 3.7.2, C++ ABI=1, build CMake Release; serial /dev/ttyACM0.
- Mốc hợp nhất controller: 3dfda0a8fa3d5db7731ba169f91b94c1228eb984; đã push thành công (commit cục bộ và remote giống nhau). Trước đó b124ebb chưa push được do file tar.gz >100 MB; lịch sử local đã được gom lại, nhánh backup_before_cleanup_20261215 giữ lịch sử cũ. Không force push hay push nhánh backup.
- Công cụ tuning tập trung: commit d047572173a402ea68bd096e39ecc5701a9f1a8f, file config/tuning.py. Chỉ thêm công cụ sinh model, không sửa C++.
- Backup trên Pi: ~/Documents/nmpc_stage_archive/before_consolidation_20261215_202251_425324 và obsolete_stage_runners_20261215_203918_520655.
- Tài liệu lý thuyết trước đó: MPC_RL.pdf, NMPC.docx, hai bài báo tham khảo, results_v11_best/checkpoint_best_frozen.npz. Khi cần đối chiếu lý thuyết phải mở đúng tài liệu; không suy diễn từ tên file.

## 3. Kiến trúc và vị trí code quan trọng
| File | Vai trò |
|---|---|
| src/hardware_runner.cpp | Entry point, CLI, đọc AC_MODEL_V1 và NMPC_HARDWARE_V1, override profile tốc độ 0.2 |
| src/tracking_pty_test.inc | Vòng tracking, PTY/ground, lifecycle, logging, kiểm tra an toàn |
| src/hardware_session.cpp | Khởi tạo solver, tạo proposal, chuyển control thành lệnh tốc độ/servo, feedback |
| src/fixed_nmpc.cpp | Xây dựng NMPC, RK4, objective, constraints và solver |
| src/online_controller.cpp | Chọn Fixed/Actor/Critic/Full, lấy Q/R/P, rollout, cập nhật |
| src/online_ac.cpp | Actor, Critic, ánh xạ trọng số, gradient, TD, return |
| include/velocity_shadow.hpp | Estimator encoder theo timestamp thật đã hợp nhất Stage36 |
| include/tracking_bench_guard.hpp | Safety envelope, speed/pose guards |
| include/tracking_slots.hpp | Scheduling theo chu kỳ 80 ms |
| tools/run_open_racing.sh | Một lệnh chạy ground 4 mode, có preflight (PA1 cần kiểm chứng trước) |
| tools/test_adaptive_model.py | Full-route PTY cho model mới, kiểm tra log và settings |
| config/tuning.py | Chỉnh các tham số tập trung, sinh model mới, không truy cập phần cứng |
| stage34_rl_parameters.py | Công cụ cũ chỉ đổi Actor LR/Critic LR/gamma; giữ để tái lập |
| tests/test_velocity_estimator.cpp | Unit test estimator; giữ cùng regression suite |

Source đã hợp nhất vào một executable **build/hardware_runner**. Đã dọn 4 source và 4 executable Stage35/36, header thử nghiệm, các target CMake tương ứng; lưu backup ngoài repo. Không tạo runner_stageXX mới chỉ để đổi Q/R/P hoặc LR. Các route_controller_calibration* vẫn còn để tái lập mô phỏng; không xóa bừa.

## 4. Cấu hình vận hành đã kiểm chứng
Profile Open Racing 0.2 m/s: Ts=0.08 s, N=10; trạng thái [vx, vy, psi, r, X, Y]; input [a, delta]. R phạt **delta u**, không phạt u trực tiếp. Objective: sum e_i^T Q e_i (i=1..N-1) + sum delta_u_i^T R delta_u_i (i=0..N-1) + e_N^T Qf e_N.
- Tham chiếu: offline_validation/compact_v20_v010_20261205_141838/references/C_open_racing_v020.csv, chiều dài 14.4265 m, 1444 điểm.
- Settings nguồn: hardware_inputs_v20_timing/hardware_sign_corrected.settings; giữ settings nguồn, runner override profile và ghi effective_settings.txt.
- x0=0.7396091873, y0=3.5855424777, yaw0=-1.024360835 deg. Seed 0. Duration tối đa 130 s, active route limit 120 s.
- NMPC acceleration [-4,4] m/s²; steering [-0.39855286365003556,+0.39855286365003556] rad (~22.8354 deg); delta a +/-0.4 m/s²; delta steering +/-0.12 rad mỗi bước. Đây là x2 so với +/-2, +/-0.2, +/-0.06 trước đây; góc lái tuyệt đối không tăng.
- State vx floor 0.025, ceiling 0.24 m/s; vref 0.2, command cap 0.1999. Startup target 0.08, request ban đầu Stage30C 0.03 m/s. Servo 45..105, center 75.
- Host window speed guard 0.24, raw transient 0.25; firmware max command 0.20 và latch measured speed độc lập 0.26 m/s; watchdog 300 ms. CTE guard 0.05 m, heading 0.15 rad; sustained yaw 0.45 rad/s, hard 0.60. Không nới safety guards vì tuning RL.
- Estimator Stage36: cho phép timestamp liên tiếp 30..50 ms, window hai khoảng 70..90 ms, chia theo dt thực, không cho phép mất packet, stale/sensor error. Hai khoảng cùng 30 hoặc 50 ms có thể cho window ngoài 70..90; fail closed vẫn được giữ. Scheduler độc lập nhận khoảng encoder/IMU 65..95 ms, trim pha tối đa 3 ms, không catch-up.
- Luôn kiểm tra steering/linkage/truyền động, nguồn servo, khu vực trống, cutoff độc lập và STOP/stationary; không chạy tự động hàng loạt trên xe. Không reset STM32 để lặp lại lỗi overspeed chưa rõ nguyên nhân. Firmware latch tồn tại đến reset, STOP có thể ACK dù đang latch.

## 5. Trọng số và RL — cách chỉnh đúng
Model gốc: hardware_inputs_stage34/Original_V20.model (byte-identical Stage31C/V20), SHA256 549a6c087c0954aa69805015b6e39265dcf2a52f52098f9ffe80e449d7ad0fbe.
Các giá trị mặc định (đã đọc trực tiếp file):
```python
Q = [12, 3, 120, 6, 153.75, 152.5]
R = [15, 100]
Qf = [24, 6, 240, 12, 307.5, 305]
ACTOR_LR = 0.0005
ACTOR_FACTORS = [1,1,0.5,0.5,2,2,0.5,0.5]
CRITIC_LR_BASE = 50000
CRITIC_FACTORS = [0.5,0.5,0.1,0.05,4,4]
GAMMA = 0.94
```
Critic rates = [25000,25000,5000,2500,200000,200000]. Initial sigma=0.1, sigma bounds [0.02,0.3], horizon RL 20, design 0, critic_mode 0 (semi-gradient). Actor update batch quan sát được khoảng 39 transition + terminal; Critic mỗi transition. Đây là horizon RL khác với N=10 của NMPC. Reward weights task_q=[20,20,100,20,600,600], task_r=[50,100] theo cấu hình đánh giá trước đó; kiểm tra settings nếu thay đổi. Không nhầm reward với Q/R của solver. Các trọng số Fixed trên là eval override, không phải trọng số train Q=[12,3,50,6,100.75,100.75], R=[5,10], P=10Q của thiết lập trước đây; Ts train 0.071 s khác Ts thực nghiệm 0.08 s. Khi cần khẳng định nguồn train, đối chiếu code training/checkpoint.

Fixed lấy fixed_q/fixed_r/fixed_qf. Adaptive lấy Q/R từ Actor và P từ Critic. Q/R danh định đồng nhất bằng b_mu=atanh(2*(w-l)/(h-l)-1), W_mu gốc toàn 0; không áp dụng phép recenter này tùy tiện cho policy đã train có W_mu khác 0. Critic p khởi tạo từ critic_p, cần đồng nhất fixed_qf. Q/R thực tế ngay lần proposal đầu có thể khác danh định vì exploration z=mu+sigma*epsilon, không được tuyên bố bằng Fixed từng bước. Giữ nguyên sigma khi khảo sát LR.
Bounds Q/R (strict interior): lower=[1,.2,1,.5,10,10,.05,.5], upper=[100,50,250,100,500,500,30,800]. Qf (inclusive): lower=[10,2,20,5,100,100], upper=[1000,300,2000,500,25000,25000].
Critic V(e)=-sum p_j e_j², TD=reward+gamma*V(next)-V(current), gradient semi-gradient khi critic_mode=0, update p_j -= rate_j*TD*e_j² rồi clip. Actor theta -= actor_lr*gradient, actor_factors có vai trò scale thành phần gradient. Gamma dùng cả TD và discounted returns/advantage.
Tuning generator kiểm tra SHA gốc, số phần tử, finite, positive, bounds, đồng bộ b_mu/critic_p và lưu manifest .model.json. Không ghi đè file cũ. Với default phải sinh byte-identical model; kiểm tra SHA trên Pi. Qf độc lập, không tự thay đổi khi sửa Q trừ khi người dùng đặt Qf mới. Không sửa base model đã kiểm chứng.

## 6. Kết quả thực nghiệm và đánh giá
Tất cả CTE ground dưới đây dựa trên encoder–IMU odometry, **không phải** external motion capture hay ground truth độc lập. Peak corridor từ summary khác nhẹ với max CTE theo tracking_control.csv. Không trộn hai chỉ số.
| Run | Mode | Progress m | Transitions | Peak corridor mm | Max compute ms | Kết quả |
|---|---|---:|---:|---:|---:|---|
| stage30c_C_open_racing_fixed_v020_20261210_202227 | Fixed x1 | 14.4214 | 912 | 22.8856 | 5.98724 | PASS |
| stage31c_C_open_racing_full_adapt_v020_20261210_210227 | Full x1 | 14.4212 | 910 | 20.5552 | 10.7406 | PASS |
| stage36d_C_open_racing_fixed_x2_20261215_200536 | Fixed x2 | 14.4200 | 911 | 12.9636 | 5.34322 | PASS |
| stage37b_C_open_racing_full_adapt_20261215_203636 | Full x2 | 14.4265 | 911 | 20.9667 | 10.8746 | PASS |
Tất cả 4 ground runs: goal=1, missed_slots=0, stop_ack=1, stationary_confirmed=1. Stage36D Fixed và 37B Full dùng cùng original model/reference/effective settings theo kiểm tra hợp nhất. 37B Actor updates=24, Critic=911; max v80 cả hai=.205775, peak window=.215176 (Fixed) và .213087 (Full). Full x2 peak cao hơn Fixed x2 ~61.7%; chưa có RMSE/MAE x2 từ log đầy đủ trong cuộc trao đổi. Không kết luận RL tốt hơn. Max compute Full ~13.6% Ts; không phải toàn bộ latency end-to-end.
Kết quả x1 đã phân tích từ tracking_control: Fixed/Full MAE CTE 6.089/6.092 mm, RMSE 8.093/7.696 mm (-4.90%), P95 19.414/17.662 mm; heading RMSE .572/.645 deg. Mean vx .197266/.197446 m/s. Mean solve 2.698/2.744 ms. Đây là một cặp run, không đủ ý nghĩa thống kê. Stage24B .1 m/s Fixed: 1836 transitions, 14.4073 m, RMSE 6.802 mm, max 13.899 mm.
Không quy toàn bộ mức cải thiện Fixed x2 cho constraints vì estimator thay đổi, điều kiện phần cứng giữa run khác nhau. Cần so sánh lặp và cùng profile.

## 7. Lịch sử lỗi, chẩn đoán và bài học
- Stage32 calibration: mô phỏng nhiễu/mismatch/observer không tái tạo đầy đủ motor PID, sai lệch thực nghiệm đáng kể. reset_mapped clean Fixed/V20/H09/H07 RMSE 11.031/9.646/10.376/10.559 mm; noise parity 28/32 hoàn thành, 19 guard pass; không chứng minh ứng viên robust trên xe.
- H09: actor .00025, critic base5000, gamma .932656..., sigma .025, Stage33D ground fail tại 1.50972 m (CTE guard, peak accepted 49.66 mm, 95 transitions). Sai lệch trước Actor update đầu, servo bão hòa; nghi cơ khí/steering, chưa chứng minh nguyên nhân. Không chọn H09 chỉ từ offline.
- Stage34 Fixed x1 với model/settings/reference giống Stage30C nhưng fail window speed 0.242334 >0.24 sau tốc độ giảm và PWM tăng; NMPC không yêu cầu overspeed. Có thể encoder/tải/PID; chưa xác nhận. ARM sau đó reject RANGE2, reset khi motor ngắt rồi bench pass. Latch firmware khả dĩ, không có direct variable evidence.
- Stage35 offline x2: clean RMSE 7.945 vs 11.031 mm x1; high-noise x2 hoàn thành còn x1 fail. PTY x2 pass nhưng ground x2 3 lần fail: hai lần heading envelope tại 3.50/3.20 m (steering saturation, yaw response khác nhau); một lần 7.216 m do estimator mất v80 khi timestamp 40->50 ms. CTE/heading guard không nới.
- Stage36A replay fault packet 9566: dt 50 ms, seq liên tục, v80 cũ NaN/reset, estimator mới .198695 m/s, packet tiếp theo dt30 v80=.197419. 964 mẫu finite cũ giữ nguyên, replay pass. Stage36B unit test pass. Stage36C Fixed PTY và Stage37A Full PTY inject jitter seq200/301, cả hai pass. Stage37A 901 transitions, Actor24 Critic901, max compute10.5491 ms.
- Stage36D ground Fixed và Stage37B ground Full sau sửa estimator đều pass. Consolidation cập nhật canonical runner, tracking include, estimator header và CMake, regression **24/24 PASS** (420.34 s) trước cleanup; build lại sau cleanup thành công.
- Chỉ xem PTY là kiểm tra integration, logic updates, timing, guard và giao thức. Synthetic_ground_pty phát state theo reference, không đo năng lực bám động học xe thật.
- STM32 source Bosch_update/Core/Src, PID firmware chưa thay đổi trong tuning; telemetry PWM/servo là biến lệnh, không phải đo actual steering angle/duty. Euler/gyro đồng nhất nội bộ không phải phép đo độc lập. Kiểm tra cơ khí và nguồn nếu heading fail. Không mặc định lỗi do RL.

## 8. Trạng thái khảo sát Critic LR
Bốn model đã tạo từ Original V20; chỉ critic_rates thay đổi, actor .0005, gamma .94, sigma .1 giữ nguyên. Kết quả PTY đã đọc từ summary trên GitHub tại commit 3dfda0a:
| Model | Base LR | Transitions | Actor/Critic updates | Max compute ms | PTY |
|---|---:|---:|---|---:|---|
| models/C25000.model | 25000 | 900 | 24/900 | 10.6279 | PASS |
| models/C10000.model | 10000 | 900 | 24/900 | 10.5817 | PASS |
| models/C5000.model | 5000 | 901 | 24/901 | 10.5356 | PASS |
| models/C2500.model | 2500 | 901 | 24/901 | 10.6181 | PASS |
Tất cả goal=1, missed=0, stop_ack=1, stationary=1, ground_test=0. Chưa có log ground cho bốn model này tại thời điểm cập nhật. Không cần chạy lại cùng PTY nếu executable/model/settings không đổi và checksum khớp. Nếu sinh model mới thì PTY trước.

## 9. Lệnh sử dụng nhanh (Pi)
```bash
cd ~/Documents/nmpc_rl
git pull --ff-only origin experimental-deployment
cd deployment_cpp14
# Chỉ build nếu thay đổi C++/CMake hoặc thiếu executable
cmake -S . -B build
cmake --build build -j2
# Regression khi thay đổi source
ctest --test-dir build --output-on-failure
# Tuning: chỉnh EDIT HERE trong config/tuning.py
python3 config/tuning.py --output models/T00_Original.model
sha256sum models/T00_Original.model hardware_inputs_stage34/Original_V20.model
# Model mới dùng tên riêng, không ghi đè
python3 tools/test_adaptive_model.py models/T00_Original.model
# Sau kiểm tra phần cứng/preflight; từng trial có người giám sát
./tools/run_open_racing.sh fixed models/T00_Original.model
./tools/run_open_racing.sh full_adapt models/C25000.model
```
Khi chạy ground: nhập YES sau physical preflight, sau đó nhấn r ở prompt ARM; q để abort trước ARM. Không bỏ bước xác nhận. Script hỗ trợ fixed/full_adapt, không tự mở actor-only/critic-only ground vì chưa có kiểm chứng tương ứng profile mới. Test tool hiện phụ thuộc thư mục ground Stage36D local để so effective_settings; fresh clone thiếu baseline local thì khôi phục từ archive, không bypass assertion. Model output phải chưa tồn tại.
Sau mỗi run giữ archive .tar.gz, summary.txt, tracking_control.csv, tracking_transitions.csv, tracking_states.csv, tracking_velocity.csv, rx.log, events.csv, initial.model/final.model, effective_settings.txt và reference.csv.

## 10. Kế hoạch ưu tiên tiếp theo
1. Xác nhận default tuning sinh model byte-identical trên Pi (không cần chạy ground chỉ vì thêm file Python). Nếu chỉ tuning critic dùng luôn bốn model đã pass PTY.
2. Tính metrics đầy đủ Stage36D/37B từ CSV trước khi đánh giá hiệu quả. Cùng công thức và mẫu log cho mọi controller; báo cáo success/failed runs riêng. CTE MAE/RMSE/P95/max, heading wrapped MAE/RMSE/max, velocity tracking RMSE, solve mean/P95/max, proposal/compute time, missed slots, count proposals/transitions và sum attempts (không đồng nhất transition với số solver calls), steering/accel increments, reward/TD, actor/critic step norms, Q/R/P time series và saturation/clipping. Kiểm tra cte trong control vs peak corridor trong summary.
3. Khảo sát Critic 25000,10000,5000,2500 trên xe thật, giữ actor/gamma/sigma/seed/Q/R/Qf/constraints giống baseline. Từng trial manual, cùng điểm xuất phát, quỹ đạo, pin/tải, mặt sàn và calibration. Nếu fail, phân tích log trước khi đổi tham số hoặc chạy lại; không nới guard.
4. Chọn mức Critic theo RMSE toàn route và độ ổn định (peak, heading, hoàn thành, thời gian); không dựa mỗi peak hoặc cherry-pick. Cần lặp Fixed và Full gốc lẫn ứng viên; tối thiểu 3 lần/cấu hình để có thống kê mô tả, nhiều hơn nếu khả thi. Xen kẽ/thứ tự cân bằng để giảm drift phần cứng; giữ failed trials trong báo cáo.
5. Giữ Critic tốt nhất, khảo sát actor .0001/.00025/.0005; sau đó gamma .90/.92/.94/.96/.98. Nếu muốn joint tuning, làm sau one-factor screening. Sigma .1 giữ nguyên trừ nghiên cứu exploration riêng.
6. Khảo sát Q/R/Qf nếu cần, dùng config/tuning.py đồng bộ Fixed/Adaptive và chạy lại baseline cùng bộ weights. Đừng vô tình dùng Fixed mạnh/yếu khác giữa trials. So sánh tác động actor-only/critic-only trên offline, chỉ mở ground sau kiểm chứng riêng.
7. Paper: trajectory plots toàn cục và inset ở đoạn chênh lệch thật, CTE/heading vs distance, boxplot/tables, weight evolution, timing histogram; mô tả odometry limitation, failure modes, tính lặp lại. Tách kết quả synthetic/offline/ground. Thêm spiral/zig-zag 7–9 m và held-out trajectories sau khi profile tương ứng được kiểm thử; hiện Open Racing là reference đã ground validated.

## 11. Quản lý file và hướng dẫn cho chat mới
- Đọc README này, config/tuning.py, tools/run_open_racing.sh, model và source đúng commit trước khi đề xuất patch. Hỏi dữ liệu thật nếu thiếu; không tự khẳng định đã build, push, chạy Pi nếu chưa có kết quả.
- User muốn lệnh cụ thể, ngắn gọn, làm từng bước có lý do, tránh lặp test không cần thiết; đóng băng C++ đã chạy được và thay tham số qua model; ưu tiên thực nghiệm và paper.
- Log lớn lưu Pi và backup, không đưa generated runs vào Git. Một số log model_pty_* và archive nhỏ đã lỡ push ở 3dfda0a, không cản trở pull; có thể dọn khỏi tracking bằng git rm --cached có chọn lọc và .gitignore, không xóa dữ liệu thật hoặc rewrite remote không cần thiết. Không dùng git add .; chọn source/model/config cần thiết. Không push --all vì nhánh backup chứa blob lớn.
- Cần theo dõi SHA model, reference, effective_settings, commit firmware/C++, seed, phần cứng và kết quả mọi trial. Giữ nguyên Original V20.
- Những mục đang mở: metrics đầy đủ x2, số solver attempts, hiệu quả mỗi Critic LR trên ground, độ nhạy noise/thay đổi cơ khí, repeatability, tuning Actor/gamma, reference mới, external position measurement nếu có. Nhiều kết quả trước đây là một lần chạy, chưa đủ khẳng định ý nghĩa thống kê.
- Khi handoff cho AI khác: gửi file này cùng link repo/branch, log mới nhất hoặc archive run cần phân tích, yêu cầu bắt đầu tại mục 10; không làm lại Stage32–37 nếu không có thay đổi hoặc lỗi mới.


## 12. Đồ thị học online tự động (cập nhật 16/12/2026)
- Sau mỗi lần chạy bằng tools/run_open_racing.sh, runner thoát trước, tools/plot_learning_diagnostics.py vẽ hai PNG vào cùng thư mục run, sau đó mới tạo tar.gz. Plot cả run dừng lỗi nếu có thư mục log, giữ exit code controller. Python cần numpy/matplotlib, backend Agg không cần màn hình. tools/test_adaptive_model.py cũng xuất hai PNG khi PTY pass.
- full_adapt_weights.png: Q (6), R (2), Qf/P (6) đã dùng ở proposal có feedback ghép đúng command_seq và encoder timestamp; trục x là progress (m).
- actor_learning_diagnostics.png: QX, QY, R steering sampled/applied vs deterministic tại latent mean; TD trước update và advantage đã dùng trong gradient gán về đúng transition gốc; cumulative sum actor_step_norm. Không lấy moving average thay cho latent mean. Cumulative norm không phải khoảng cách thẳng từ tham số gốc. Fixed không có Actor update.
- tracking_control.csv bổ sung actor_mu0..7, actor_sigma0..7, actor_latent0..7; tracking_transitions.csv bổ sung actor_advantage_first_transition, actor_advantages (semicolon-separated). Full-horizon collect 2*horizon-1, có thể chỉ tiêu thụ prefix; các mẫu không được dùng không có advantage, để NaN/gap. Legacy logs thiếu hai trường trên vẫn vẽ được weights/TD/update norm, ghi rõ dữ liệu thiếu.
- C++ chỉ thay đổi phần log ở src/tracking_pty_test.inc; không đổi update, solver, constraints, firmware, guards. Cần build lại hardware_runner và chạy regression/PTy sau pull; chưa có xác nhận timing trên Pi cho bản logging mới. PTY model tool kiểm tra schema, số advantage và chỉ số batch trước khi vẽ. Không cần chạy mọi model chỉ để xác nhận thay đổi logging.
- Vẽ lại từ run đã lưu: python3 tools/plot_learning_diagnostics.py hardware_runs/<run_name>. Không phải chạy xe lại để vẽ phần dữ liệu đã có.


## 13. Stage38 và Stage39 — khảo sát constraint (16/12/2026)
- Run Fixed comparison_20261216_191349_fixed dừng sau 10 transitions tại progress 0.167628 m, do raw_speed=0.259 m/s > host cap 0.25. V80 max=0.203686, window max=0.206820; missed_slots=0, STOP ACK/stationary=1. Model, effective settings và reference giống Stage36D. Packet 2938/2939/2940: raw speed 0.2006/0.1504/0.2590, PWM 2427/6937/0; NMPC request cuối 0.191239 m/s. Dấu hiệu giống Stage34 nhưng chưa xác định PID, encoder hay cơ khí là nguyên nhân gốc; ACK STOP reason=0 không chứng minh đã latch. Cần chẩn đoán tầng tốc độ trước khi chạy lại ground. Hai đồ thị và archive đã xuất trên run lỗi (10/10 feedback matched).
- Stage38: tools/screen_constraints_x4.py, commit ea40f2c; output offline_validation/stage38_constraints_x4_20261216_192041. 8/8 hoàn thành (seed 301, clean/high, fixed/full_adapt, x2/x4). RMSE CTE mm x2 và x4 giống nhau: clean Fixed 7.945352, Full 8.605807; high Fixed 8.306317, Full 8.680737. Max usage trên applied controls x2: a 12.32%, da 59.81%, ddelta 62.41%, không có near_bound >=99%. Chưa kiểm tra toàn prediction horizon; không kết luận tương đương cho mọi scenario. Giữ x2.
- Stage39: tools/screen_vx_upper.py, commit 79bd124; khảo sát **state_upper[0]** 0.24 vs 0.30 m/s, với cùng x2, cùng model, seed/noise, reference 0.2 m/s và command cap 0.1999 m/s. Không sửa max_speed mapping, firmware hoặc safety guards. Chạy từ deployment_cpp14: python tools/screen_vx_upper.py. Output offline_validation/stage39_vx_upper_*/summary.csv. Chưa có kết quả Stage39 trên Pi tại thời điểm cập nhật. Đây là thay đổi offline, không phải profile ground mới; nới prediction-state bound không xử lý raw speed fault. Không nâng host/STM32 overspeed limits để bỏ qua lỗi chưa rõ nguyên nhân.


## 14. Stage39 — profile vx030 trên runner thực nghiệm (16/12/2026)
- Stage39 offline output stage39_vx_upper_20261216_192930: 8/8 complete, zero failed solves. CTE RMSE mm vx024→vx030: clean Fixed 7.945352→7.944436, Full 8.605807→8.694884; high Fixed 8.306317→8.552282, Full 8.680737→8.861580. Seed 301 only. Fix validation commit 36b905c: reference CSV vx_ref_mps=.20, validation ceiling=.24.
- Runner now supports explicit --ground-vx-upper030 for bounded speed020 Open Racing ground or PTY rehearsal only. Wrapper fourth positional argument vx030 selects it; default vx024 preserved. State prediction ceiling .30, mapping/observed speed domain .24, command cap .1999, x2 input bounds unchanged. Raw .25, window .24, STM32 .26 independent latch unchanged. No firmware changes. Sensor error tolerance 10% is a hypothesis, not verified calibration; .259 spike is 29.5% above .20 reference. Prediction relaxation will NOT suppress raw_speed faults.
- Build: cmake --build build -j2. Targeted paired PTY: STAGE31_OUT="$PWD/offline_validation/stage39_pty_$(date +%Y%m%d_%H%M%S)" HARDWARE_RUNNER="$PWD/build/hardware_runner" python tests/test_tracking_pty.py TrackingPTY.test_stage39_open_racing_vx030. Original V20, same route, no physical serial. Asserts new prediction bound, old physical limits, completion, wire caps, STOP/stationarity. C++ compile/PTY not yet confirmed on Pi.
- Physical profile selection after successful regression and verified safe motor/encoder condition: tools/run_open_racing.sh fixed MODEL OUT vx030; analogous full_adapt only after successful Fixed, same start and model. Do not continue ground testing after recurrent overspeed without diagnosis. Existing YES/ARM/cutoff preflight and all safety guards preserved.


## 15. TRAIN transfer initialization — four modes (16/12/2026)
- Baseline for this experiment: models/T02.model (unchanged). Q=[12,3,120,6,153.75,152.5], R=[15,100], fixed Qf=[24,6,240,12,400,500]. T02 actor LR=.0001, critic rates=[75000,75000,15000,11250,2250000,2250000], gamma=.98, horizon20, design0. No change to NMPC x2/vx030, command caps, estimator, safety guards, firmware or tuning.py.
- models/T02_train_actor.model: all eight Actor tensors from results_v11_best/checkpoint_best_frozen.npz (TRAIN-only checkpoint episode 676, index675); restore original TRAIN Q/R and sigma bounds and observation train_length_m=7.97848491, do not recenter heads. Keep T02 P0 fixed, only Actor updates. models/T02_train_critic.model: exact fixed Q/R from T02; P0 from final TRAIN episode 700 (index699) in training_history.csv; only Critic updates. models/T02_train_full.model: trained Actor and final TRAIN P; both update. No checkpoint for Actor episode700 found in branch; selected Actor is episode676, not final Actor. P0=[359.9235355769927,89.9966027030743,749.8250778554498,179.7799259564807,7718.55289469119,6956.328240798711]. All within T02 deployment Critic bounds, which remain unchanged.
- models/T02_train_transfer.json records exact Git blob IDs, source and allowed changes. All committed model fields read back and checked against source NPZ (ZIP CRC/tensor shape) and final CSV row. Python tools/verify_train_transfer.py independently checks numeric equality, provenance, complete history and model hashes; no hardware. This Python test has not been executed on workstation/Pi. TRAIN Actor native bounds differ materially from T02, e.g. R steering 5..24 versus fixed 100; preserving the TRAIN map is necessary for authentic policy transfer. This is a pretrained initialization ablation, not matched initial applied Q/R/P between all four modes. Do not interpret it as isolating online learning alone.
- C++ transfer_init=1/2/3 requires matching mode and only relaxes nominal fixed Q/R vs Actor bound consistency when Actor is transferred; unrelated fixed fields are not changed. Critic-only transfer uses exact fixed Q/R; legacy models without marker retain behavior. Hardware runner/session and noise parity offline target restore TRAIN feature normalization for trained Actor. Existing wrapper now accepts all 4 modes using unchanged preflight/guards. Native contract test adds mode checks. New explicit PTY test uses four committed models. Build/native regression/offline/PTY/ground not run for transfer at time of commit.
- Workstation no hardware: python tools/verify_train_transfer.py (NumPy). Later build both targets: cmake --build build -j2; ctest --test-dir build -R online_contract --output-on-failure; python tools/screen_train_transfer.py (existing Stage32 nominal inputs, explicit --nominal and --binary if needed); then STAGE31_OUT="$PWD/offline_validation/train_transfer_pty_$(date +%Y%m%d_%H%M%S)" HARDWARE_RUNNER="$PWD/build/hardware_runner" python tests/test_tracking_pty.py TrackingPTY.test_train_transfer_vx030. Offline and PTY must be assessed before physical testing, especially large P, T02 LR and much smaller trained steering R. Do not change guards to make a failed transfer pass.
- Existing official comparison from 194949 onward: Fixed baseline peak corridor CTE=12.9225 mm, AC baseline=17.4359 mm; T01 AC=12.0556 mm; T02 AC=9.36361 mm (907 transitions), T02 Fixed=17.3555 mm (912 transitions); same T02 nominal weights, both completed; peak reduction 46.05% for this pair only, no independent ground-truth, repeated trials required. These reset-initialization results remain separate from new pretrained experiment; do not overwrite their models or logs.

## 16. Quyết định PA1 đã chốt và thứ tự thực hiện
- Người dùng xác nhận giữ miền training (PA1), không chọn PA2 remap hay PA3 hiệu chỉnh đầu ra. Không sinh lại model/reset heads: 3 model đã đúng PA1. Manifest models/T02_train_transfer.json ghi selected_protocol, observation_normalization, provenance và validation_status; kiểm tra lại 4 Git blob và numerical mode isolation PASS tại commit 0c8457f4. Không có thay đổi learning rate, gamma, constraints hay firmware ở bước chốt này.
- 17 features: physical [vx/.1, vy/.06, (psi-psi0)/pi, r/.5, (X-X0)/7.97848491, (Y-Y0)/7.97848491]; tracking errors / [.1,.06,.2,.5,.1,.1], wrap heading error; previous [a/2, delta/.55]; progress (s-s_start)/(s_end-s_start), curvature now/end /2. Actor output bounds: Q lower [6,1.5,7.5,3,50.375,50.375], Q upper [18,4.5,75,9,275.625,288.75], R lower [.3,5], upper [7.5,24], sigma [.02,.3]. Preserve training feature length for transferred Actor; actual route length remains 14.4265m. No feature clipping added.
- Next workstation (no hardware): git pull --ff-only origin experimental-deployment; cd deployment_cpp14; python tools/verify_train_transfer.py. NumPy required. Python script checks source NPZ/history blob and exact arrays. Git readback passed; script itself not yet executed on user machine. The default Stage32 nominal offline input directory is generated/local on Pi, not committed; for Windows offline closed-loop need that input directory + compiled native executable, use --nominal and --binary.
- Next Pi from deployment_cpp14: cmake --build build -j2; ctest --test-dir build --output-on-failure; python tools/verify_train_transfer.py; python tools/screen_train_transfer.py. Evaluate completion, guard, solve retries, RMSE/MAE/peak, P bounds and actor/critic update counts. Then explicit four-mode PTY:
  STAGE31_OUT="$PWD/offline_validation/train_transfer_pty_$(date +%Y%m%d_%H%M%S)" HARDWARE_RUNNER="$PWD/build/hardware_runner" python tests/test_tracking_pty.py TrackingPTY.test_train_transfer_vx030
- No new ground run yet. Use profile vx030, same route, seed0, physical preflight each run; choose model from table in section0, do not substitute another mode's model. Preserve old T02 logs/models. No automatic consecutive ground runs.
- Outstanding: retrieve hardware_runs/T02_vx030_full_adapt_20261216_201023.tar.gz when Pi available; compare against T02_vx030_fixed_20261216_201521.tar.gz. Inspect Qf late changes, CTE segments and true solve attempts. User hypothesis of update-rate discrepancy: Stage39 and native ground both one critic update per 80ms; original Python TRAIN Ts=.071, 14.08Hz versus 12.5Hz ground. Multi-update same sample is not new observation; multi-rate 40ms requires reward/discount and transition semantics, still only research idea. Revisit only after PA1 results.


## 17. PA2 — mở rộng miền Actor để chứa điểm T02 (19/12/2026)
- PA2_T02_actor.model và PA2_T02_full.model giữ nguyên PA1 ngoại trừ upper: [18,4.5,150,9,275.625,288.75,18.75,125]. lower giữ nguyên [6,1.5,7.5,3,50.375,50.375,.3,5]. Ba cận mở là Q[2], R[0], R[1] = 1.25 lần nominal T02; không reset/recenter/retrain Actor, không đổi Qf, LR, sigma, observation scaling, C++/firmware/guard. PA2 là remap output domain khi deployment, không phải Actor được train lại trên miền mới, cũng không bảo đảm Actor xuất đúng T02 ban đầu.
- Mode fixed: T02.model; actor_adapt: PA2_T02_actor.model; critic_adapt: T02_train_critic.model; full_adapt: PA2_T02_full.model. PA1 vẫn chọn mặc định cho backward compatibility. Verifier kiểm toán PA1 trước, rồi kiểm SHA và mọi trường PA2 (chỉ upper khác), kiểm fixed Q/R nằm trong miền. Screening ghi protocol, model SHA, manifest và thư mục riêng; exit nonzero nếu bất kỳ case nào không đạt guard.
- Từ deployment_cpp14 trên Pi: `python3 tools/verify_train_transfer.py --protocol PA2`; `cmake --build build -j2`; `ctest --test-dir build -R online_contract --output-on-failure`; `python3 tools/screen_train_transfer.py --protocol PA2`. Đọc summary.csv (8 case cùng seed301, clean/high, vx030). Sau khi review offline PASS, chạy PTY riêng: `STAGE31_OUT="$PWD/offline_validation/pa2_pty_$(date +%Y%m%d_%H%M%S)" HARDWARE_RUNNER="$PWD/build/hardware_runner" python3 tests/test_tracking_pty.py TrackingPTY.test_pa2_transfer_vx030`.
- Chưa mở ground test; kiểm tra offline và PTY, kết quả bám quỹ đạo, retry, clipping, update counts và P trước. Không nới guard nếu thất bại. Giữ PA1/T02 cũ để đối chứng, không ghi đè log.


## 18. PA2-B — selective Critic learning rates (19/12/2026)
- Từ archive người dùng `pa2_ab_20261219_153820.tar.gz`: 12 case so sánh PA2/PA2-A/PA2-B (seed301, Clean/High, Critic/Full), 8 case mới PASS, không failed solves. Hai model PA2-B khởi tạo trong archive khớp byte-for-byte với PA2 khi chỉ thay dòng critic_rates. Commit model riêng: PA2B_T02_critic.model và PA2B_T02_full.model. Rates [7500,75000,15000,5625,2250000,2250000]; PA2-A chỉ giảm eta_vx. Không đổi checkpoint Actor ep676, P ep700, bounds Q/R/P, sigma, LR Actor, gamma, C++/firmware, guard hay wrapper mặc định.
- Model PA2-B: fixed T02.model; actor_adapt PA2_T02_actor.model; critic_adapt PA2B_T02_critic.model; full_adapt PA2B_T02_full.model. Mặc định verifier/screen vẫn PA1. Protocol PA2-B chỉ khi chọn rõ.
- Full RMSE Clean/High (mm): PA2 2.786/4.899; PA2-A 3.054/4.966; PA2-B 3.144/5.235. Critic-only: PA2 3.691/5.741; PA2-A 3.802/5.251; PA2-B 4.183/5.596. PA2-B High Full p_peak_step_rel 41.25 -> 10.344; Pvx/Pr chạm cận theo dõi 64 -> 0; RMS delta steering 0.9834 -> 0.9822 deg, không cải thiện đáng kể. Đây là occupancy sau projection không phải số raw clipping; không chứng minh hội tụ hay ổn định Lyapunov. Không đạt tiêu chí RMSE +5%; giữ làm ứng viên, không chọn production. Không đưa log/trace/archive vào Git.
- Trên Pi, từ deployment_cpp14, `source .venv/bin/activate` (CasADi 3.7.2, ABI1 hiện có). `python tools/verify_train_transfer.py --protocol PA2-B`; `cmake --build build -j2`; `ctest --test-dir build -R online_contract --output-on-failure`. Chạy matched `python tools/screen_train_transfer.py --protocol PA2-B --seeds 301 302 303 304 305` và PA2 Original cùng seeds (có thể tái dùng seed301 nếu input/binary/model hashes khớp). Mỗi protocol 40 case Clean/High, 4 modes; summary.csv gộp, seed_* chứa manifest và trace. Kiểm tra RMSE, heading, reward, RMS du, failed solves, update counts, toàn bộ 12 cận P; occupancy không là điều kiện đủ của stability. `p_peak_update_rel` gồm cả update cuối; metric cũ `p_peak_step_rel` giữa hai hàng p trước update, chuẩn hóa fixed_qf.
- Ablation offline độc lập: `python tools/pa2_ab.py --baseline offline_validation/train_transfer_pa2_20261219_144840` (single seed, manifest/binary/reference/model hashes phải khớp; nếu không, tạo baseline mới). Script tái dùng settings PA2 và tạo PA2-A tạm trong output, dùng bản PA2-B đã verify; không ghi đè model gốc. Không chạy lại nếu không cần.
- Sau review offline: `STAGE31_OUT="$PWD/offline_validation/pa2b_pty_$(date +%Y%m%d_%H%M%S)" HARDWARE_RUNNER="$PWD/build/hardware_runner" python tests/test_tracking_pty.py TrackingPTY.test_pa2b_transfer_vx030`; regression `ctest --test-dir build --output-on-failure` (không set STAGE31_OUT cho regression chung). Chưa chạy PA2-B multi-seed/PTY/ground tại thời điểm cập nhật. Không thực hiện ground test. Frozen pretrained ablation còn pending; so sánh bốn mode hiện tại không tách riêng hiệu quả online learning.


## 19. Chốt PA2-B / full-map experimental deployment (19/12/2026)
- Người dùng chọn PA2-B sau khảo sát matched seeds301–305, clean/high, 4 modes. 80 rows đều PASS, 73.394 solves không lỗi. Settings từng cặp giống byte-for-byte, binary/reference SHA giống, Fixed/Actor RMSE giống. PA2-B Full mean RMSE Clean 3.12588 vs PA2 2.98225 (+4.82%); High 5.44222 vs 5.33248 (+2.06%). So Fixed giảm 61.66%/48.59%. Mean per-seed relative Clean +5.05%, Critic-only Clean +13.31%; không tuyên bố mọi case đạt ngưỡng 5%.
- Occupancy sau projection PA2 313 -> PA2-B 16 (-94.89%); Full 170 -> 0, Critic High seed305 Pr chạm 500 tại 16 mẫu. Worst relative update 41.25 -> 12.0721. Không chứng minh hội tụ hoặc Lyapunov. Steering RMS High Full 0.96188 -> 0.96344 deg; không cải thiện độ mượt rõ rệt. PTY PA2-B: compute max fixed 5.10576, actor 11.2963, critic 5.15127, full 10.848 ms; no missed slots, STOP ACK/stationary/goal confirmed. Regression 24/24 (Pi user log). Archive/log không đưa Git.
- Official launcher `bash tools/run_open_racing.sh --check fixed` và tương tự actor_adapt/critic_adapt/full_adapt; kiểm tra model provenance, SHA route/settings, full 1444 points / 14.4264934282m, binary/plot dependencies, output chưa tồn tại. --check không UART/ARM. Mặc định PA2-B vx030, reference v020 0.2 m/s, x2, N10, Ts80ms, seed0, original initial pose/guards, duration130s. Lệnh thực nghiệm sau xác nhận hardware preflight: `bash tools/run_open_racing.sh fixed`, từng mode riêng biệt, wrapper vẫn yêu cầu YES và runner interlocks. Review summary/raw log trước mode tiếp theo, không chạy nếu guard, cutoff hoặc preflight không đạt. Không thay hardware flags hay firmware. Explicit old model path vẫn mặc định vx024 như trước; dùng profile explicit vx030 cho so sánh. Output hardware_runs/PA2B_vx030_<mode>_<timestamp>.tar.gz.
- Full-map được kiểm thử offline và PTY, ground PA2-B chưa chạy; không dùng kết quả giả lập như hardware validation. Frozen pretrained ablation vẫn pending. Đừng tự động chạy cả 4 mode.
