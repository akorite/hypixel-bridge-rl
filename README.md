# Pure-JAX GPU-Vectorized Minecraft 1.8.9 Hypixel The Bridge RL

A pure-JAX (`vmap` + `jit` + `lax.scan`) GPU-vectorized simulator and multi-seed self-play RL suite for **Minecraft 1.8.9 Hypixel The Bridge (1v1 Duels)**, training strictly human-constrained policies (`<= 40°/tick` aim delta, `<= 13 CPS` click ceiling) against three benchmark bosses—including uncapped 360° aimbot agents—plus a ready-to-run **`play_vs_bot/`** live PvP package for real Minecraft 1.8.9 and local play.

## Final Verified Benchmarks (500 Deterministic Matches, Official 100-Tick Cages, 95% Bootstrap CIs)

All evaluations use official 5-second (`100`-tick) glass spawn cages with `reset_hidden_on_cage_open=True` (eliminating recurrent hidden-state drift across spawn waits) and 10,000-sample 95% bootstrap confidence intervals:

| Policy / Arm | vs. Uncapped Killaura WR [95% CI] (GD) | vs. Scripted Sweat WR [95% CI] (GD) | vs. Hybrid-Cheat WR [95% CI] (GD) | Audited 20b Bridge | Bradley-Terry Elo |
|---|---:|---:|---:|---:|---:|
| **Arm A** (Naive Sparse) | `0.0%` [0.0–0.0%] (`-2.96`) | `0.0%` [0.0–0.0%] (`-2.22`) | `0.0%` [0.0–0.0%] (`-0.39`) | `0.00 b/s` (`0%`) | `1218` |
| **Arm B** (Zero-Demo 4-Drill + PFSP) | `1.0%` [0.2–2.0%] (`-0.79`) | `4.8%` [3.0–6.8%] (`-0.45`) | `10.0%` [7.4–12.6%] (`-0.05`) | `0.00 b/s` (`0%`) | `1439` |
| **Arm C Pre-Polish (+CageReset)** | `9.6%` [7.0–12.2%] (`-0.24`) | `13.4%` [10.4–16.4%] (`-0.18`) | **`12.2%`** [9.4–15.2%] (`-0.07`) | **`2.82 b/s` (`100%`)** | `1477` |
| **ArmC-80M (+CageReset)** | `0.2%` [0.0–0.6%] (`-0.32`) | `33.2%` [29.0–37.4%] (`+0.35`) | `4.4%` [2.6–6.2%] (`+0.01`) | **`2.78 b/s` (`100%`)** | `1554` |
| **ArmC-Polished (Champion)** | `4.2%` [2.6–6.0%] (**`-0.01`**) | **`41.0%`** [36.8–45.2%] (**`+0.52`**) | `4.2%` [2.6–6.0%] (**`+0.01`**) | — | **`1568`** |

**Boss Elo Anchors (100-Tick Cages, `Scripted Sweat-Bot = 1500`):**
`Uncapped Killaura-Bot = 1613` · **`ArmC-Polished = 1568`** · `ArmC-80M = 1554` · `Hybrid-Cheat-Bot = 1509` · `Scripted Sweat-Bot = 1500` · `Best-ARM_C-Pre = 1477` · `Best-ARM_B = 1439` · `Best-ARM_A = 1218`.

## Figures & Verified Research Findings

See **[`KNOWLEDGE.md`](KNOWLEDGE.md)** for the full exported knowledge graph (all 6 verified high-priority findings across Gates 1–3, A100 scaling, Phase Boundary sweep, and cage-open GRU reset) and **[`FINAL_REPORT.md`](FINAL_REPORT.md)** for the raw quantitative report.

### Figure 1 — Multi-Seed Win Rate, Bradley-Terry Elo, Emergent Mechanics & Human-Motor Phase Boundary
![Figure 1: GPU-scale Bridge RL learning curves, Elo climb, emergent tech, and Human-Motor Phase Boundary](figures/fig1_learning_and_tech.png)

### Figure 2 — Live Dual-View Replay: `ArmC-Polished` (1568 Elo) vs. Uncapped Killaura-Bot (100-Tick Cages)
![Figure 2: Animated dual-view replay of ArmC-Polished defeating Uncapped Killaura-Bot under official 100-tick cages](figures/fig2_match_replay.gif)

*(Full 20-FPS MP4: [`figures/fig2_match_replay.mp4`](figures/fig2_match_replay.mp4) · Static keyframe: [`figures/fig2_replay_keyframe.png`](figures/fig2_replay_keyframe.png))*

### Summary of Key Findings
- **Exploration Cliff Confirmed at Scale:** Naive sparse self-play (**Arm A**) remains stuck at `0.0%` WR (`1218` Elo) across 3 seeds and all 3 bosses.
- **Zero-Demo Block Emergence (Arm B):** Progressive `1 -> 2 -> 3 -> 6` block gaps and the 4-drill tactical motor suite enable zero-demo RL to spontaneously discover `145.6` persistent hippo blocks/match, `11.82` side-wall clutch saves/match, `100%` staircase bypasses, and `10.0%` WR (`-0.05` GD) vs. `Hybrid-Cheat-Bot`.
- **Cage-Open GRU Reset & Elo Surge (Arm C):** Resetting the 512-dim GRU hidden state on cage opening plus randomized `15–100` tick cage & human-jitter fine-tuning lifts 500-match 100-tick `Scripted Sweat-Bot` WR to `41.0%` (`+0.52` GD), achieves parity goal differentials against `Uncapped Killaura-Bot` (`-0.01` GD) and `Hybrid-Cheat-Bot` (`+0.01` GD), and reaches `1568` Bradley-Terry Elo.
- **Human-Motor Phase Boundary:** Across `25` `(Latency × CPS)` cells (`200` matches/cell), reaction latency—not click speed—governs the cliff against instant-aim bots: WR holds at `11–22%` vs. `Hybrid-Cheat` at `0 ms`, drops to `3.5–6.0%` at `50 ms`, and collapses to `0.0–0.5%` at `>= 100 ms` regardless of CPS (`6–14`).

## Architecture Overview

- **Exact 1.8.9 Physics & Arena (`bridge_rl/`):** Persistent `33 × 35 × 77` voxel grid (blocks survive across all 5 goals), exact `1.4142×` 45° diagonal sneak acceleration, authentic W-tap sprint-reset knockback + `0.6×` attacker slowdown, 10-tick hurt-time, Efficiency II pickaxe (5-tick terracotta break), regenerating bow (70-tick arrow cd), golden apples (32-tick eat, 20 HP + 4 absorption), 3×3 recessed goal pits, and strict human caps (`<= 40°/tick`, `<= 13 CPS`).
- **Spatial-Recurrent Policy (`bridge_rl/ppo.py`, `2,478,650` params):**
  - Local `7 × 5 × 7` persistent voxel encoder (2D Residual ConvNet treating the 5 vertical height slices as channels)
  - Global `41`-block bridge centerline profile encoder (1D Residual ConvNet)
  - Self/opponent kinematics, kit, cooldowns & global island/hippo Residual MLP
  - **512-dim GRU with LayerNorm** (`reset_hidden_on_cage_open=True`) -> separate Actor & Critic residual heads (`10` multi-discrete heads, `41` logits).
- **Pure-NumPy Deployment (`play_vs_bot/serve_policy.py`):** Exact Flax-parity NumPy engine running in **`3.62 ms/tick`** on CPU (`max |NumPy - JAX| = 4.77e-6`, zero JAX/GPU required on your gaming PC).

## Repository Structure

```text
bridge_rl/                  # Pure-JAX 1.8.9 simulator, obs builder, 3 bosses, Spatial-Conv + 512-GRU PPO
scripts/                    # Gate 1 verification, multi-seed GPU orchestrator, polish pass, report/figure utils
play_vs_bot/
  serve_policy.py           # Standalone pure-NumPy 20-TPS inference server (<5 ms/tick on CPU)
  mineflayer_bridge_bot.js  # Node.js Mineflayer 1.8.9 client for live Minecraft 1.8.8/1.8.9 PvP
  package.json              # Node dependencies (mineflayer, vec3)
  play_local_arena.py       # Zero-server Pygame local 20-TPS playable arena (Human vs. Champion RL)
exports/
  best_policy_weights.npz   # Champion 512-GRU weights (8.8 MB compressed)
  best_policy_meta.json     # Champion metadata & verified 500-match summary
  best_match_trace.json     # Full tick-by-tick 1.8.9 replay trace (100-tick cages)
figures/
  fig1_learning_and_tech.png
  fig2_match_replay.{mp4,gif}
  fig2_replay_keyframe.png
results/                    # Verified JSON summaries (gate1, gate3, elo_archive, phase_boundary_sweep)
FINAL_REPORT.md             # Auto-generated quantitative summary report
```

---

## Play 1v1 Against the Champion Bot (`play_vs_bot/`)

### Option 1: Live 1v1 in Real Minecraft 1.8.9 (Local Paper/Spigot/LAN Server)

**Terminal 1 — Start the Pure-NumPy 20-TPS Policy Server (CPU only, no GPU/JAX needed):**
```bash
pip install numpy
python play_vs_bot/serve_policy.py --weights exports/best_policy_weights.npz --port 8765
```
*(Optional sanity check: `python play_vs_bot/serve_policy.py --selftest` verifies `<5 ms/tick` CPU latency.)*

**Terminal 2 — Connect the Mineflayer 1.8.9 Bot to Your Local Server (`localhost:25565`):**
```bash
cd play_vs_bot
npm install
# Set ORIGIN_X/Y/Z so world (ORIGIN_X, ORIGIN_Y+92, ORIGIN_Z) aligns with bridge center (0, 92, 0)
MC_HOST=127.0.0.1 MC_PORT=25565 BOT_USER=BridgeRLBot BOT_TEAM=blue \
ORIGIN_X=0 ORIGIN_Y=0 ORIGIN_Z=0 \
node mineflayer_bridge_bot.js
```
Join `localhost:25565` in your Minecraft 1.8.9 client and 1v1 `BridgeRLBot` live!

### Option 2: Zero-Server Instant Local Play (Pygame Arena Wrapping `bridge_rl/env.py`)

Play immediately against the 512-GRU Champion at 20 TPS with mouse-look, no Java server required:
```bash
pip install pygame numpy jax
PYTHONPATH=. python play_vs_bot/play_local_arena.py --weights exports/best_policy_weights.npz
```
**Controls:** Click window to grab mouse-look (`ESC` to release), `W/A/S/D` move, `Space` jump, `Left Shift` sneak, `Left Ctrl` sprint, `LMB` attack/mine, `RMB` place/bow/gapple, `1–5` hotbar slots, `R` restart, `Q` quit.
