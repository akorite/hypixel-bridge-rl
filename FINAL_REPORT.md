# GPU-Scale Hypixel 1.8.9 The Bridge RL — Final Research Report

- **Hardware:** NVIDIA A100-SXM4-80GB (`1024` parallel envs × `T=128`, Spatial-Recurrent 3D/1D Residual Conv + 512-GRU with LayerNorm, `2,478,650` params)
- **Benchmarked Full-PPO Throughput:** `63,716` env steps/sec (rollout `157,157` sps)
- **Total Wall-Clock & Spend:** `30.5` min (`$1.46` at `$2.87/hr`, strictly under `$14.50` hard cap)

## 1. Gate 3 Final Verification (500 Deterministic Matches, Official 100-Tick Cages, 95% Bootstrap CIs)

| Arm | vs. Uncapped Killaura WR [95% CI] (GD) | vs. Scripted Sweat WR [95% CI] (GD) | vs. Hybrid-Cheat WR [95% CI] (GD) | Solo 20b Bridge (b/s / Cross%) | 45° Yaw | W-Tap | Block-Stop | Staircase Bypass | Side-Wall Clutches | Hippo Blks | Pickaxe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ARM_A** | 0.0% [0.0–0.0%] (-2.96) | 0.0% [0.0–0.0%] (-2.22) | 0.0% [0.0–0.0%] (-0.39) | 0.00 b/s (0%) | 0.0% | 0.0% | 75.7% | 0.0% | 0.00/m | 0.1 | 0.0 |
| **ARM_B** | 1.0% [0.2–2.0%] (-0.79) | 4.8% [3.0–6.8%] (-0.45) | 10.0% [7.4–12.6%] (-0.05) | 0.00 b/s (0%) | 44.7% | 14.3% | 1.7% | 100.0% | 11.82/m | 145.6 | 0.0 |
| **ARM_C** | 4.2% [2.6–6.0%] (-0.01) | 41.0% [36.8–45.2%] (+0.52) | 4.2% [2.6–6.0%] (+0.01) | 0.00 b/s (0%) | 56.6% | 95.8% | 13.3% | 0.0% | 0.00/m | 0.0 | 0.0 |

## 2. Bradley-Terry Elo Ratings (Anchored: Scripted Sweat-Bot = 1500)

| Competitor | Bradley-Terry Elo |
|---|---:|
| Uncapped Killaura-Bot | 1613 |
| ArmC-Polished | 1568 |
| ArmC-80M | 1554 |
| Hybrid-Cheat-Bot | 1509 |
| Scripted Sweat-Bot | 1500 |
| Best-ARM_C-Pre | 1477 |
| ArmC-60M | 1446 |
| Best-ARM_B | 1439 |
| ArmC-20M | 1410 |
| ArmC-40M | 1376 |
| Best-ARM_A | 1218 |

## 3. Bonus Sweep: Human-Motor vs. Aimbot Phase Boundary (200 Matches/Cell)

| CPS Cap \ Latency | 0 ms | 50 ms | 100 ms | 150 ms | 200 ms |
|---|---:|---:|---:|---:|---:|
| **6 CPS** | 7.0% (11.0%) | 3.0% (3.5%) | 0.0% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) |
| **8 CPS** | 10.0% (18.0%) | 2.5% (6.0%) | 0.5% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) |
| **10 CPS** | 6.5% (11.5%) | 2.5% (4.5%) | 0.5% (0.0%) | 0.0% (0.5%) | 0.0% (0.0%) |
| **12 CPS** | 7.0% (20.0%) | 2.0% (4.5%) | 0.0% (0.5%) | 0.0% (0.0%) | 0.0% (0.0%) |
| **14 CPS** | 6.5% (22.0%) | 2.0% (4.0%) | 0.5% (0.0%) | 0.0% (0.0%) | 0.0% (0.0%) |
*Format: Win Rate vs. Uncapped Killaura-Bot (Win Rate vs. Hybrid-Cheat-Bot in parentheses).*

## 4. Exported Artifacts
- **Figure 1 (3-Panel Learning, Emergent Tech & Phase Boundary):** `figures/fig1_learning_and_tech.png`
- **Figure 2 (Champion Replay vs. KILLAURA, Score 1–0):** `figures/fig2_match_replay.mp4`, `figures/fig2_match_replay.gif`, `figures/fig2_replay_keyframe.png`
- **Champion Weights:** `exports/best_policy_weights.npz` & `exports/best_policy_meta.json`
- **Tick-by-Tick 1.8.9 Match Trace:** `exports/best_match_trace.json`
- **Verification Summaries:** `results/gate3_eval_summary.json`, `results/elo_archive.json`, `results/phase_boundary_sweep.json`, `status.json`
