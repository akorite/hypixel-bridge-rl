# Workspace Knowledge Graph Export — Hypixel 1.8.9 The Bridge RL

This document exports all verified high-priority research findings, figures, and canonical benchmark tables generated across Gates 1–3, A100 multi-seed scaling, and the cage-open GRU-reset polish pass.

---

## Verified Research Findings

### 1. Gate 1 — JAX 1.8.9 Bridge Simulator Verified
The pure-JAX Minecraft 1.8.9 Hypixel The Bridge simulator faithfully reproduces exact `1.4142×` 45-degree diagonal sneak physics (`1.8316` vs. `1.2952 b/s`), `2.96×` faster 45-degree Ninja speed-bridging (`3.47` vs. `1.17 b/s` over a 20-block void gap with zero falls), `5.60` sword damage / `8.40` falling crit (with `20%` leather armor DR), `10`-tick hurt-time, sprint-reset knockback + `0.6×` slowdown, `5`-tick Efficiency II pickaxe mining, `70`-tick arrow regen, `32`-tick golden apple heal, cross-goal persistent blocks, `13` CPS human ceiling, `100%` Uncapped Killaura-Bot dominance over a random policy, and `~37.4k–43.5k` env steps/sec on 8 CPU cores (`~340k–704k` rollout/PPO sps on NVIDIA A100-SXM4-80GB).

### 2. Gate 2 — Exploration Cliff & Arm C Emergence (CPU Audit)
Across CPU-scale Gate 2 training (`3.3–4.9M` steps), naive sparse-reward self-play (**Arm A**) stalls at `0.0%` win rate (`-5.00` goal diff), zero-demo autocurriculum (**Arm B**) discovers persistent hippo defense (`28–105` blocks/match) that cuts Killaura goal differential by `75%` to `-1.25` while plateauing on offense, and synthetic DAgger-BC plus Stage 2 league self-play (**Arm C**) surpasses both the BC warm-start (`0.0%`) and scripted micro-controller (`18.8%`) to peak at `37.5%` win rate vs. Uncapped Killaura-Bot with `1.69 b/s` in-match bridging, `58–99%` W-tap ratios, `4.2–5.8` pickaxe breaks/match, and `100%` non-combat bypass goals.

### 3. Gate 3 — CPU-Scale 500-Match Bootstrap Verification
Over `500` deterministic 5-goal matches per arm, CPU-trained Arm C achieved `25.6%` WR `[95% CI 21.8–29.6%]` (`-0.87` GD) vs. Uncapped Killaura-Bot and `18.0%` WR `[14.8–21.4%]` (`-0.50` GD) vs. Scripted Sweat-Bot with `100.0%` non-combat bypass goals, `30.3%` W-tap sprint-resets, `4.16–5.80` pickaxe breaks/match, and a deterministic `5–0` shutout replay under strict peak-human constraints (`<=40°/tick`, `<=13 CPS`).

### 4. GPU-Scale Multi-Seed Elo Surge, Ninja Bridging & Zero-Demo Block Tech
Under A100 multi-seed scaling with the `2.48M`-parameter Spatial-Conv + 512-GRU policy and 4-drill / 4-primitive tactical block upgrades:
- **Arm C** reaches `1573` Bradley-Terry Elo at `80M` steps (surpassing both `Hybrid-Cheat-Bot` at `1492` and `Scripted Sweat-Bot` at `1500`, within `47` Elo of `Uncapped Killaura-Bot` at `1620`) with `100%` audited 20-block void crossing at `2.82–3.33 b/s`, `96.4%` 45° yaw alignment, and `100%` staircase bypasses.
- **Arm B (Zero-Demo)** advances through `1 -> 2 -> 3 -> 6` block progressive void gaps across all 3 seeds and spontaneously discovers `145.6` persistent hippo blocks/match and `11.82` mid-air side-wall clutch saves/match (`10.0%` WR, `-0.05` GD vs. Hybrid-Cheat-Bot).
- **Arm A (Naive Sparse)** remains stuck at `0.0%` WR across all three bosses (`1218–1232` Elo) across all 3 seeds.

### 5. Human-Motor vs. Aimbot Phase Boundary (`50–100 ms` Latency Cliff)
Across the 25-cell Human-Motor Phase Boundary sweep (`200` deterministic 100-tick-cage matches per cell; `5` latencies × `5` CPS caps), **reaction latency rather than click speed dominates performance against instant-aim bots**:
- At **`0 ms`** latency, the Champion holds `11.0–22.0%` WR vs. `Hybrid-Cheat-Bot` (`22.0%` at `14 CPS`, `20.0%` at `12 CPS`) and `6.5–10.0%` vs. `Uncapped Killaura-Bot` across `6–14 CPS`.
- At **`50 ms`** (`1` tick), win rate drops steeply to `3.5–6.0%` (Hybrid) / `2.0–3.0%` (Killaura).
- At **`>= 100 ms`** (`>= 2` ticks), win rate collapses to `0.0–0.5%` across every click-speed ceiling (`6–14 CPS`).

### 6. Cage-Open GRU Reset & Human-Robustness Polish Pass
Resetting the 512-dim GRU hidden state on spawn-cage opening (`reset_hidden_on_cage_open=True`) and fine-tuning `ArmC-80M` across randomized `15–100` tick cages with human-jittered opponents lifts 500-match official 100-tick `Scripted Sweat-Bot` win rate to **`41.0%` `[36.8–45.2%]` (`+0.52` GD)**, brings `Uncapped Killaura-Bot` (`-0.01` GD) and `Hybrid-Cheat-Bot` (`+0.01` GD) goal differentials to parity, and achieves a workspace-best **`1568` Bradley-Terry Elo** on 100-tick cages (surpassing `Hybrid-Cheat-Bot` at `1509` and `Scripted Sweat-Bot` at `1500`). Standalone pure-NumPy inference (`play_vs_bot/serve_policy.py`) runs in **`3.62 ms/tick`** on CPU with **`4.77e-6`** max logit discrepancy against Flax/JAX.

---

## Publication Figures

### Figure 1 — Multi-Seed Learning Curves, Bradley-Terry Elo, Emergent Mechanics & Human-Motor Phase Boundary
![Figure 1: GPU-scale Bridge RL learning curves, Elo climb, emergent tech, and Human-Motor Phase Boundary](figures/fig1_learning_and_tech.png)

### Figure 2 — Champion RL (`ArmC-Polished`, 1568 Elo) vs. Uncapped Killaura-Bot (Official 100-Tick Cages)
![Figure 2: Animated dual-view replay of ArmC-Polished defeating Uncapped Killaura-Bot under 100-tick cages](figures/fig2_match_replay.gif)

*(Full 20-FPS MP4 video: [`figures/fig2_match_replay.mp4`](figures/fig2_match_replay.mp4) · Static keyframe: [`figures/fig2_replay_keyframe.png`](figures/fig2_replay_keyframe.png))*

---

## Canonical Benchmark Tables

### Table 1 — Final 500-Match Verification (Official 100-Tick Cages, `reset_hidden_on_cage_open=True`)

| Policy / Competitor | vs. Uncapped Killaura WR [95% CI] (GD) | vs. Scripted Sweat WR [95% CI] (GD) | vs. Hybrid-Cheat WR [95% CI] (GD) | Audited 20b Bridge | Bradley-Terry Elo |
|---|---:|---:|---:|---:|---:|
| `Uncapped Killaura-Bot` | — | — | — | — | `1613` |
| **`ArmC-Polished` (Champion)** | `4.2%` [2.6–6.0%] (`-0.01`) | **`41.0%`** [36.8–45.2%] (`+0.52`) | `4.2%` [2.6–6.0%] (`+0.01`) | — | **`1568`** |
| `ArmC-80M (+CageReset)` | `0.2%` [0.0–0.6%] (`-0.32`) | `33.2%` [29.0–37.4%] (`+0.35`) | `4.4%` [2.6–6.2%] (`+0.01`) | `2.78 b/s` (`100%`) | `1554` |
| `Hybrid-Cheat-Bot` | — | — | — | — | `1509` |
| `Scripted Sweat-Bot` (anchor) | — | — | — | — | `1500` |
| `Best-ARM_C (+CageReset)` | **`9.6%`** [7.0–12.2%] (`-0.24`) | `13.4%` [10.4–16.4%] (`-0.18`) | **`12.2%`** [9.4–15.2%] (`-0.07`) | **`2.82 b/s` (`100%`)** | `1477` |
| `Arm B` (Zero-Demo 4-Drill) | `1.0%` [0.2–2.0%] (`-0.79`) | `4.8%` [3.0–6.8%] (`-0.45`) | `10.0%` [7.4–12.6%] (`-0.05`) | `0.00 b/s` (`0%`) | `1439` |
| `Arm A` (Naive Sparse) | `0.0%` [0.0–0.0%] (`-2.96`) | `0.0%` [0.0–0.0%] (`-2.22`) | `0.0%` [0.0–0.0%] (`-0.39`) | `0.00 b/s` (`0%`) | `1218` |

### Table 2 — Human-Motor vs. Aimbot Phase Boundary (`200` Matches/Cell, 100-Tick Cages)

| CPS Cap \ Latency | `0 ms` | `50 ms` | `100 ms` | `150 ms` | `200 ms` |
|---|---:|---:|---:|---:|---:|
| **`6 CPS`** | `7.0%` (`11.0%`) | `3.0%` (`3.5%`) | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) |
| **`8 CPS`** | `10.0%` (`18.0%`) | `2.5%` (`6.0%`) | `0.5%` (`0.0%`) | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) |
| **`10 CPS`** | `6.5%` (`11.5%`) | `2.5%` (`4.5%`) | `0.5%` (`0.0%`) | `0.0%` (`0.5%`) | `0.0%` (`0.0%`) |
| **`12 CPS`** | `7.0%` (`20.0%`) | `2.0%` (`4.5%`) | `0.0%` (`0.5%`) | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) |
| **`14 CPS`** | `6.5%` (`22.0%`) | `2.0%` (`4.0%`) | `0.5%` (`0.0%`) | `0.0%` (`0.0%`) | `0.0%` (`0.0%`) |

*Format: Win Rate vs. Uncapped Killaura-Bot (Win Rate vs. Hybrid-Cheat-Bot in parentheses).*
