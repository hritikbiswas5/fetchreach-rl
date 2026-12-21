# fetchreach-rl

Benchmarking **SAC + HER** (Stable-Baselines3) against a classical **Jacobian damped least-squares (DLS)** end-effector controller (`mujoco.mj_jac`) on MuJoCo **FetchReach-v4** under domain randomization (friction, mass, target noise).

## Demo

- **30 s README Demo:** `outputs/demo_30s.mp4` (480×480, 25 fps)

## Key Results (5 Seeds × 100 Episodes per Condition)

| Condition | Metric | SAC + HER (Baseline) | SAC + HER (DR, σ=0.02 m) | Jacobian (DLS) |
| :--- | :--- | :---: | :---: | :---: |
| **Nominal** | Success Rate | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | Time to Reach (steps) | 2.72 | — | 2.63 |
| | Action Smoothness (Δ) | 0.0424 | — | 0.0372 |
| **Friction (0.5×–5.0×)** | Success Rate | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| **Mass (0.5×–5.0×)** | Success Rate | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| **Target Noise (σ = 0.05 m)** | Success Rate | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| | Time to Reach (steps) | 4.30 | 4.16 | **3.98** |
| | Action Smoothness (Δ) | 1.994 | ~2.10 | **1.860** |

*Takeaway:* Friction and mass scaling (0.5×–5.0×) have negligible effect on FetchReach-v4 (100% success across all controllers). Under high target noise (σ = 0.05 m), DR training reaches slightly faster than the non-randomized baseline (4.16 vs. 4.30 steps) at the cost of slightly higher action jitter (~2.10 vs. 1.994 Δ), while the analytical Jacobian DLS controller achieves the best speed and smoothness overall.

## Figures

![Learning Curves](docs/plots/fig1_learning_curves.png)
![Target Noise Robustness](docs/plots/fig2_target_noise_robustness.png)
![Full Robustness Matrix](docs/plots/fig3_full_robustness_matrix.png)
https://github.com/user-attachments/assets/a3fb420f-a8e6-47ea-bb21-f69901e9f392



## Quickstart (Docker — Headless)

```bash
# Run smoke test
docker compose run --rm fetchreach pytest -q tests/test_smoke.py

# Train SAC+HER (baseline or DR)
docker compose run --rm fetchreach python src/train_sac_her.py --config configs/sac_her_baseline.yaml --device cpu
docker compose run --rm fetchreach python src/train_sac_her.py --config configs/sac_her_dr.yaml --device cpu

# Evaluate Jacobian baseline & full robustness sweeps
docker compose run --rm fetchreach python src/jacobian_controller.py --config configs/jacobian.yaml
docker compose run --rm fetchreach python src/eval.py --config configs/eval.yaml
docker compose run --rm fetchreach python src/eval.py --config configs/eval_dr.yaml

# Generate plots & record demo video
docker compose run --rm fetchreach python src/plot_results.py
docker compose run --rm fetchreach python src/record_video.py --model outputs/sac_her_baseline/seed_0/best_model/best_model.zip --out outputs/demo_30s.mp4 --steps 750
