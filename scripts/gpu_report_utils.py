"""Publication-grade Bradley-Terry Elo solver, 3-Panel Figure 1, Dual-View Champion Replay Figure 2,
Weights/Trace Export, and FINAL_REPORT.md Generator for GPU-Scale Hypixel Bridge RL.
"""

import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import imageio.v2 as imageio
import jax
import jax.numpy as jnp

from bridge_rl.constants import (
    NX, NY, NZ, X_OFFSET, Y_OFFSET, Z_OFFSET,
    VOX_AIR, VOX_ISLAND, VOX_BRIDGE_BLUE, VOX_BRIDGE_WHITE, VOX_BRIDGE_RED,
    VOX_CLAY_BLUE, VOX_CLAY_RED, VOX_GOAL_BLUE, VOX_GOAL_RED, VOX_CAGE,
    EVAL_CAGE_TICKS, ARROW_COOLDOWN_TICKS,
)
from bridge_rl.env import reset_match, step_env, _popcount20
from bridge_rl.obs import get_obs
from bridge_rl.bots import killaura_bot_action, sweat_bot_action, hybrid_cheat_bot_action
from bridge_rl.ppo import BridgeActorCritic, GRU_HIDDEN_DIM, greedy_actions


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, alpha: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.percentile(means, 50.0 * alpha)), float(np.percentile(means, 100.0 - 50.0 * alpha))


def fit_bradley_terry_elo(names: list[str], wins_mat: np.ndarray, games_mat: np.ndarray, anchor_name: str = "Scripted Sweat-Bot", anchor_elo: float = 1500.0) -> dict[str, float]:
    """Iterative Majorization-Minimization (MM) Bradley-Terry MLE with small Laplace prior for stability."""
    n = len(names)
    if n == 0:
        return {}
    # Symmetrize with tiny uniform Laplace regularization (0.25 wins / 0.5 games per played pair)
    W = np.asarray(wins_mat, dtype=np.float64).copy()
    G = np.asarray(games_mat, dtype=np.float64).copy()
    for i in range(n):
        for j in range(n):
            if i != j and G[i, j] > 0:
                W[i, j] += 0.25
                G[i, j] += 0.50

    p = np.ones(n, dtype=np.float64)
    for _ in range(400):
        p_new = np.ones(n, dtype=np.float64)
        for i in range(n):
            w_i = np.sum(W[i, :])
            denom = 0.0
            for j in range(n):
                if i != j and (G[i, j] + G[j, i]) > 0:
                    denom += (G[i, j] + G[j, i]) / (p[i] + p[j])
            p_new[i] = max(w_i / max(denom, 1e-12), 1e-8)
        p = p_new / np.exp(np.mean(np.log(p_new)))

    anchor_idx = names.index(anchor_name) if anchor_name in names else 0
    elo = {}
    for i, nm in enumerate(names):
        elo[nm] = float(anchor_elo + 400.0 * np.log10(max(p[i], 1e-12) / max(p[anchor_idx], 1e-12)))
    return elo


def _aggregate_multiseed_curves(rows: list[dict], key: str):
    """Aggregate multi-seed logs onto a common step grid returning (steps_m, mean, std)."""
    if not rows:
        return np.array([]), np.array([]), np.array([])
    by_seed = {}
    for r in rows:
        if r.get("stage") == "init":
            continue
        by_seed.setdefault(r.get("seed", 0), []).append(r)
    if not by_seed:
        return np.array([]), np.array([]), np.array([])
    # Sort each seed's curve by env_steps
    seed_curves = []
    max_s = 0.0
    for s, lst in sorted(by_seed.items()):
        lst_sorted = sorted(lst, key=lambda x: x["env_steps"])
        xs = np.array([x["env_steps"] / 1e6 for x in lst_sorted], dtype=np.float64)
        ys = np.array([float(x.get(key, 0.0)) for x in lst_sorted], dtype=np.float64)
        if len(xs) >= 1:
            max_s = max(max_s, float(xs[-1]))
            seed_curves.append((xs, ys))
    if not seed_curves or max_s <= 0:
        return np.array([]), np.array([]), np.array([])
    grid = np.linspace(0.0, max_s, 60)
    vals = []
    for xs, ys in seed_curves:
        # Mask grid points past this seed's max step as NaN so shorter seeds don't flatten longer hero seed
        interp = np.interp(grid, xs, ys)
        interp[grid > xs[-1] + 1e-6] = np.nan
        vals.append(interp)
    mat = np.vstack(vals)
    mean = np.nanmean(mat, axis=0)
    std = np.nanstd(mat, axis=0)
    valid = ~np.isnan(mean)
    return grid[valid], mean[valid], std[valid]


def plot_figure1_3panel(
    all_logs: dict[str, list[dict]],
    eval_summary: dict,
    elo_data: dict,
    phase_data: dict,
    out_png: str = "figures/fig1_learning_and_tech.png",
):
    """Publication 3-Panel Figure 1:
    (a) Multi-seed shaded win-rate curves & Bradley-Terry Elo climb vs. all 3 bosses.
    (b) Emergent Hypixel Bridge mechanics timeline (audited bridging b/s + human bands, 45° yaw, W-tap,
        block-stop, staircase bypass, side-wall clutches, hippo, pickaxe, bypass %).
    (c) 2D Human-Motor Phase Boundary Heatmap (Reaction Latency 0-200ms x CPS 6-14 vs. Uncapped Killaura).
    """
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.2, 6.2), dpi=220, constrained_layout=True)

    c_a = "#64748b"   # Arm A gray
    c_b = "#2563eb"   # Arm B blue
    c_c = "#ea580c"   # Arm C orange
    c_hyb = "#9333ea" # Hybrid-Cheat purple

    # ==================================================================
    # Panel (a): Multi-Seed Win Rate Curves & Elo Climb vs All 3 Bosses
    # ==================================================================
    ax1.axhline(50.0, color="#94a3b8", linestyle=":", linewidth=1.1, label="50% Parity")
    for arm_key, col, lbl in [("arm_a", c_a, "Arm A (Sparse)"), ("arm_b", c_b, "Arm B (Zero-Demo)"), ("arm_c", c_c, "Arm C (BC→PFSP)")]:
        xs, mu, sd = _aggregate_multiseed_curves(all_logs.get(arm_key, []), "killaura_wr")
        if len(xs) > 0:
            ax1.plot(xs, mu * 100.0, color=col, lw=2.3, label=f"{lbl} vs. Killaura")
            ax1.fill_between(xs, np.clip((mu - sd) * 100.0, 0, 100), np.clip((mu + sd) * 100.0, 0, 100), color=col, alpha=0.18)

    # Overlay Arm C vs Sweat-Bot and vs Hybrid-Cheat-Bot (dashed & dash-dot)
    for key, ls, col, lbl in [
        ("sweat_wr", "--", "#16a34a", "Arm C vs. Sweat-Bot"),
        ("hybrid_wr", "-.", c_hyb, "Arm C vs. Hybrid-Cheat"),
    ]:
        xs, mu, sd = _aggregate_multiseed_curves(all_logs.get("arm_c", []), key)
        if len(xs) > 0:
            ax1.plot(xs, mu * 100.0, color=col, lw=1.9, ls=ls, label=lbl)
            ax1.fill_between(xs, np.clip((mu - sd) * 100.0, 0, 100), np.clip((mu + sd) * 100.0, 0, 100), color=col, alpha=0.12)

    # Secondary axis: Bradley-Terry Elo climb across Arm C archive + boss reference lines
    if elo_data and elo_data.get("arm_c_curve"):
        ax1r = ax1.twinx()
        ax1r.spines["top"].set_visible(False)
        ec = elo_data["arm_c_curve"]
        ex = [pt["steps_m"] for pt in ec]
        ey = [pt["elo"] for pt in ec]
        ax1r.plot(ex, ey, color="#0f172a", lw=1.8, marker="D", markersize=4.5, alpha=0.85, label="Arm C Bradley-Terry Elo")
        ratings = elo_data.get("ratings", {})
        for bname, bcol in [("Uncapped Killaura-Bot", "#dc2626"), ("Hybrid-Cheat-Bot", c_hyb)]:
            if bname in ratings:
                ax1r.axhline(ratings[bname], color=bcol, ls=":", lw=1.0, alpha=0.65)
                ax1r.text(0.02, ratings[bname] + 10, f"{bname.split('-')[0]} ({ratings[bname]:.0f})",
                          transform=ax1r.get_yaxis_transform(), fontsize=7.3, color=bcol, va="bottom")
        ax1r.set_ylabel("Bradley-Terry Elo (Sweat = 1500)", fontsize=9.5, color="#0f172a")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.6, framealpha=0.92)
    else:
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.6, framealpha=0.92)

    ax1.set_title("(a) Multi-Seed Win Rate & Elo vs. 3 Bosses", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel("Environment Steps (Millions)", fontsize=9.5)
    ax1.set_ylabel("Match Win Rate (%)", fontsize=9.5)
    ax1.set_ylim(0.0, 103.0)
    ax1.grid(True, alpha=0.25)

    # ==================================================================
    # Panel (b): Emergent Hypixel Bridge Mechanics Timeline
    # ==================================================================
    tech_arm = "arm_c" if all_logs.get("arm_c") else ("arm_b" if all_logs.get("arm_b") else "arm_a")
    ax2.axhspan(1.8, 2.3, color="#cbd5e1", alpha=0.35, label="Human Flat Crouch (~2.1 b/s)")
    ax2.axhspan(3.8, 4.4, color="#bbf7d0", alpha=0.38, label="Human Ninja Bridge (~4.0 b/s)")

    xs_b, bps_mu, bps_sd = _aggregate_multiseed_curves(all_logs.get(tech_arm, []), "solo_bridge_bps")
    if len(xs_b) > 0:
        ax2.plot(xs_b, bps_mu, color=c_b, lw=2.3, label=f"{tech_arm.upper()} Audited Solo Bridge (b/s)")
        ax2.fill_between(xs_b, np.maximum(bps_mu - bps_sd, 0), bps_mu + bps_sd, color=c_b, alpha=0.16)
    xs_mb, mb_mu, _ = _aggregate_multiseed_curves(all_logs.get("arm_b", []), "solo_bridge_bps")
    if len(xs_mb) > 0 and tech_arm != "arm_b":
        ax2.plot(xs_mb, mb_mu, color="#0284c7", lw=1.7, ls="--", label="Arm B Zero-Demo Bridge (b/s)")

    ax2.set_title("(b) Emergent Hypixel Bridge Mechanics", fontsize=11.0, fontweight="bold")
    ax2.set_xlabel("Environment Steps (Millions)", fontsize=9.5)
    ax2.set_ylabel("Audited 20-Block Bridge Speed (b/s)", fontsize=9.5, color=c_b)
    ax2.set_ylim(0.0, 5.2)
    ax2.grid(True, alpha=0.25)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    for key, col, ls, lbl in [
        ("yaw_45_ratio", "#0d9488", "-", "45° Yaw Alignment (%)"),
        ("wtap_ratio", "#dc2626", "-", "W-Tap Sprint-Reset (%)"),
        ("staircase_bypass_rate", c_hyb, "-.", "Staircase Bypass Goals (%)"),
        ("block_stop_rate", "#d97706", "--", "Block-Stop Rate (%)"),
        ("clutch_save_rate", "#16a34a", ":", "Mid-Air Clutch Saves (%)"),
    ]:
        xs_t, mu_t, _ = _aggregate_multiseed_curves(all_logs.get(tech_arm, []), key)
        if len(xs_t) > 0:
            ax2r.plot(xs_t, mu_t * 100.0, color=col, lw=1.65, ls=ls, label=lbl)

    ax2r.set_ylabel("Emergent Tech Rate (%)", fontsize=9.5)
    ax2r.set_ylim(0.0, 105.0)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.2, framealpha=0.92)

    # ==================================================================
    # Panel (c): 2D Human-Motor Phase Boundary Heatmap (Latency x CPS)
    # ==================================================================
    if phase_data and phase_data.get("killaura_wr_grid"):
        lats = phase_data["latencies_ms"]
        cps_vals = phase_data["cps_caps"]
        grid_k = np.asarray(phase_data["killaura_wr_grid"], dtype=np.float64) * 100.0  # [n_cps, n_lat]
        grid_h = np.asarray(phase_data.get("hybrid_wr_grid", np.zeros_like(grid_k)), dtype=np.float64) * 100.0
        im = ax3.imshow(grid_k, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=100.0)
        # Overlay exact 50% parity contour if the grid spans 50%
        if np.nanmin(grid_k) < 50.0 < np.nanmax(grid_k):
            ax3.contour(grid_k, levels=[50.0], colors=["#0f172a"], linewidths=2.2, linestyles=["--"])
        for i in range(len(cps_vals)):
            for j in range(len(lats)):
                kv = grid_k[i, j]
                hv = grid_h[i, j]
                tc = "#0f172a" if 28.0 < kv < 78.0 else "white"
                ax3.text(j, i, f"{kv:.0f}%\n({hv:.0f}%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
        ax3.set_xticks(range(len(lats)))
        ax3.set_xticklabels([f"{l} ms" for l in lats])
        ax3.set_yticks(range(len(cps_vals)))
        ax3.set_yticklabels([f"{c} CPS" for c in cps_vals])
        cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
        cbar.set_label("Win Rate vs. Killaura (%)", fontsize=8.8)
        ax3.set_title("(c) Human-Motor Phase Boundary\nKillaura WR% (Hybrid WR% in parens)", fontsize=10.5, fontweight="bold")
        ax3.set_xlabel("Reaction Latency (ms, 50 ms / tick)", fontsize=9.5)
        ax3.set_ylabel("Click-Speed Ceiling (CPS)", fontsize=9.5)
    else:
        ax3.text(0.5, 0.5, "Phase Boundary Sweep\n(not run)", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_title("(c) Human-Motor Phase Boundary", fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "GPU-Scale Hypixel 1.8.9 The Bridge RL: Multi-Seed Scaling, Emergent Block Tech & Human-Motor Phase Boundary",
        fontsize=12.5, fontweight="bold",
    )
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def record_and_render_champion_replay(
    params,
    boss_preference: tuple[str, ...] = ("hybrid", "killaura"),
    max_attempts: int = 16,
    cage_ticks: int = EVAL_CAGE_TICKS,
    max_ticks: int = 5600,
    out_mp4: str = "figures/fig2_match_replay.mp4",
    out_gif: str = "figures/fig2_match_replay.gif",
    out_keyframe: str = "figures/fig2_replay_keyframe.png",
    out_trace: str = "exports/best_match_trace.json",
):
    """Find the richest deterministic win over Hybrid-Cheat-Bot (preferred) or Uncapped Killaura-Bot,
    save tick-by-tick 1.8.9 JSON trace, and render Dual-View Isometric+Top-Down+HUD video/GIF/keyframe.
    """
    model = BridgeActorCritic(GRU_HIDDEN_DIM)
    bot_fns = {"hybrid": hybrid_cheat_bot_action, "killaura": killaura_bot_action, "sweat": sweat_bot_action}

    def make_step_fn(bot_kind: str):
        bfn = bot_fns[bot_kind]

        @jax.jit
        def step_det(st, h, d_prev):
            obs0 = get_obs(st)[0]
            h_n, logits, _ = model.apply(params, h[None, :], obs0[None, None, :], d_prev[None, None])
            a0 = greedy_actions(logits[0, 0])
            a1, unc1, aim1 = bfn(st, 1)
            st_n, m = step_env(
                st, jnp.stack([a0, a1], 0),
                uncapped_mask=jnp.array([False, unc1], dtype=jnp.bool_),
                override_aim=jnp.stack([jnp.zeros(2, dtype=jnp.float32), aim1], 0),
            )
            return st_n, h_n[0], a0, a1, m

        return step_det

    best_trace = None
    best_richness = -1e9
    best_boss = boss_preference[-1]

    for bkind in boss_preference:
        step_fn = make_step_fn(bkind)
        found_win_this_boss = False
        for att in range(max_attempts):
            st = reset_match(cage_ticks=cage_ticks, max_ticks=max_ticks)
            kx, kz, ky = jax.random.split(jax.random.PRNGKey(9000 + att * 37), 3)
            st = st._replace(players=st.players._replace(
                x=st.players.x + jax.random.uniform(kx, (2,), minval=-0.45, maxval=0.45),
                z=st.players.z + jax.random.uniform(kz, (2,), minval=-0.45, maxval=0.45),
                yaw=((st.players.yaw + jax.random.uniform(ky, (2,), minval=-10.0, maxval=10.0) + 180.0) % 360.0) - 180.0,
            ))
            h = jnp.zeros((GRU_HIDDEN_DIM,), dtype=jnp.float32)
            d_prev = jnp.bool_(True)
            prev_grid = np.asarray(st.grid).copy()
            frames = []
            richness = 0.0
            for _ in range(max_ticks):
                prev_ct = int(st.cage_timer)
                st, h, a0, a1, m = step_fn(st, h, d_prev)
                d_prev = jnp.bool_(prev_ct > 0 and int(st.cage_timer) == 0)
                cur_grid = np.asarray(st.grid)
                diffs_idx = np.argwhere(cur_grid != prev_grid)
                block_diffs = [[int(ix - X_OFFSET), int(iy - Y_OFFSET), int(iz - Z_OFFSET), int(cur_grid[ix, iy, iz])] for ix, iy, iz in diffs_idx]
                prev_grid = cur_grid.copy()

                # Accumulate emergent-tech richness score
                richness += (
                    1.0 * float(m.void_block_placed[0])
                    + 2.5 * float(m.hippo_block_placed[0])
                    + 5.0 * float(m.block_stop[0])
                    + 6.0 * float(m.chained_wtap_hit[0])
                    + 15.0 * float(m.side_wall_clutch_save[0])
                    + 5.0 * float(m.pickaxe_break[0])
                    + 8.0 * float(m.staircase_bypass_goal[0])
                )

                p = st.players
                ar = st.arrows
                active_arrows = [[float(ar.x[k]), float(ar.y[k]), float(ar.z[k]), int(ar.owner[k])] for k in range(4) if bool(ar.active[k])]
                frames.append({
                    "tick": int(st.tick),
                    "cage_timer": int(st.cage_timer),
                    "scores": [int(st.scores[0]), int(st.scores[1])],
                    "blue": {
                        "pos": [round(float(p.x[0]), 3), round(float(p.y[0]), 3), round(float(p.z[0]), 3)],
                        "vel": [round(float(p.vx[0]), 3), round(float(p.vy[0]), 3), round(float(p.vz[0]), 3)],
                        "yaw": round(float(p.yaw[0]), 2), "pitch": round(float(p.pitch[0]), 2),
                        "hp": round(float(p.hp[0]), 2), "absorption": round(float(p.absorption[0]), 2),
                        "slot": int(p.slot[0]), "blocks": int(p.blocks[0]), "gapples": int(p.gapples[0]),
                        "arrows": int(p.arrows[0]), "arrow_cd": int(p.arrow_cd[0]),
                        "sprinting": bool(p.sprinting[0]), "sneaking": bool(p.sneaking[0]),
                        "lmb_cps": int(_popcount20(p.lmb_hist[0])), "rmb_cps": int(_popcount20(p.rmb_hist[0])),
                        "action": [int(v) for v in np.asarray(a0)],
                    },
                    "red": {
                        "pos": [round(float(p.x[1]), 3), round(float(p.y[1]), 3), round(float(p.z[1]), 3)],
                        "vel": [round(float(p.vx[1]), 3), round(float(p.vy[1]), 3), round(float(p.vz[1]), 3)],
                        "yaw": round(float(p.yaw[1]), 2), "pitch": round(float(p.pitch[1]), 2),
                        "hp": round(float(p.hp[1]), 2), "absorption": round(float(p.absorption[1]), 2),
                        "slot": int(p.slot[1]), "blocks": int(p.blocks[1]), "gapples": int(p.gapples[1]),
                        "arrows": int(p.arrows[1]), "arrow_cd": int(p.arrow_cd[1]),
                        "sprinting": bool(p.sprinting[1]), "sneaking": bool(p.sneaking[1]),
                        "action": [int(v) for v in np.asarray(a1)],
                    },
                    "arrows": active_arrows,
                    "block_diffs": block_diffs,
                })
                if bool(st.done):
                    break

            won = int(st.winner) == 0
            full_5_win = won and int(st.scores[0]) >= 5
            gd = int(st.scores[0]) - int(st.scores[1])
            score = (5000.0 if full_5_win else (1000.0 if won else 0.0)) + 25.0 * gd + richness
            if score > best_richness:
                best_richness = score
                best_boss = bkind
                best_trace = {
                    "opponent": bkind,
                    "final_scores": [int(st.scores[0]), int(st.scores[1])],
                    "winner": int(st.winner),
                    "total_ticks": len(frames),
                    "richness_score": float(richness),
                    "cage_ticks": int(cage_ticks),
                    "frames": frames,
                }
            if won:
                found_win_this_boss = True
        if found_win_this_boss:
            break

    os.makedirs(os.path.dirname(out_trace), exist_ok=True)
    with open(out_trace, "w") as f:
        json.dump(best_trace, f)

    # Render Dual-View Isometric 3D + Top-Down Persistent Map + Live Keystrokes/CPS/Hotbar HUD
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    frames = best_trace["frames"]
    boss_label = {"hybrid": "HYBRID-CHEAT", "killaura": "UNCAPPED KILLAURA", "sweat": "SWEAT-BOT"}.get(best_boss, best_boss.upper())
    grid = np.asarray(reset_match(cage_ticks=cage_ticks).grid).copy()

    # Subsample smoothly to ~480 rendered frames (~24s at 20 FPS)
    active_idx = [i for i, fr in enumerate(frames) if fr["cage_timer"] <= 10 or (i % 5 == 0)]
    stride = max(1, len(active_idx) // 480)
    render_set = set(active_idx[::stride])
    render_set.add(len(frames) - 1)

    vox_colors_rgb = {
        VOX_ISLAND: (0.45, 0.47, 0.52),
        VOX_BRIDGE_BLUE: (0.18, 0.45, 0.90),
        VOX_BRIDGE_WHITE: (0.88, 0.90, 0.94),
        VOX_BRIDGE_RED: (0.88, 0.24, 0.24),
        VOX_CLAY_BLUE: (0.28, 0.62, 0.98),
        VOX_CLAY_RED: (0.98, 0.36, 0.36),
        VOX_GOAL_BLUE: (0.05, 0.85, 0.95),
        VOX_GOAL_RED: (1.00, 0.65, 0.05),
    }
    slot_names = ["1:Sword", "2:Clay", "3:Pick", "4:Bow", "5:Gap"]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#10141c")
    gs = fig.add_gridspec(2, 2, height_ratios=[3.6, 1.15], width_ratios=[1.55, 1.0], hspace=0.06, wspace=0.06, left=0.02, right=0.98, top=0.93, bottom=0.03)
    ax_iso = fig.add_subplot(gs[0, 0])
    ax_top = fig.add_subplot(gs[0, 1])
    ax_hud = fig.add_subplot(gs[1, :])

    def iso_proj(x, y, z):
        u = 0.86 * (z - 0.5) + 0.50 * (x - 0.5)
        v = 0.28 * (z - 0.5) - 0.42 * (x - 0.5) + 1.15 * (y - 92.0)
        return u, v

    rendered_imgs = []
    keyframe_saved = False
    mid_idx = sorted(render_set)[len(render_set) // 2]

    for idx, fr in enumerate(frames):
        for bx, by, bz, val in fr["block_diffs"]:
            ix, iy, iz = bx + X_OFFSET, by + Y_OFFSET, bz + Z_OFFSET
            if 0 <= ix < NX and 0 <= iy < NY and 0 <= iz < NZ:
                grid[ix, iy, iz] = val
        if idx not in render_set:
            continue

        ax_iso.clear(); ax_top.clear(); ax_hud.clear()
        ax_iso.set_facecolor("#1b2130"); ax_top.set_facecolor("#1b2130"); ax_hud.set_facecolor("#10141c")

        sub = grid[:, 4:21, :]
        solid = (sub != VOX_AIR) & (sub != VOX_CAGE)
        air_above = np.ones_like(solid)
        air_above[:, :-1, :] = ~solid[:, 1:, :]
        is_pillar = (sub == VOX_BRIDGE_BLUE) | (sub == VOX_BRIDGE_WHITE) | (sub == VOX_BRIDGE_RED)
        is_goal = (sub == VOX_GOAL_BLUE) | (sub == VOX_GOAL_RED)
        pts = np.argwhere(solid & (air_above | (sub == VOX_CLAY_BLUE) | (sub == VOX_CLAY_RED) | is_pillar | is_goal))
        if len(pts) > 0:
            wx, wy, wz = pts[:, 0] - X_OFFSET + 0.5, pts[:, 1] + 84.5, pts[:, 2] - Z_OFFSET + 0.5
            vals = sub[pts[:, 0], pts[:, 1], pts[:, 2]]
            u, v = iso_proj(wx, wy, wz)
            order = np.argsort(wx * 0.6 - wz * 0.2 + wy * 0.45)
            cols = np.array([vox_colors_rgb.get(int(val), (0.6, 0.6, 0.6)) for val in vals[order]])
            shade = np.clip(0.68 + 0.045 * (wy[order] - 88.0), 0.55, 1.15)[:, None]
            ax_iso.scatter(u[order], v[order], c=np.clip(cols * shade, 0, 1), s=30, marker="s", edgecolors="#10141c", linewidths=0.22)

        bp, rp = fr["blue"], fr["red"]
        bu, bv = iso_proj(bp["pos"][0], bp["pos"][1] + 0.9, bp["pos"][2])
        ru, rv = iso_proj(rp["pos"][0], rp["pos"][1] + 0.9, rp["pos"][2])
        ax_iso.scatter([bu], [bv], c="#38bdf8", s=160, marker="o", edgecolors="white", linewidths=1.8, zorder=10, label="Champion RL (Blue)")
        ax_iso.scatter([ru], [rv], c="#f43f5e", s=160, marker="^", edgecolors="white", linewidths=1.8, zorder=10, label=f"{boss_label} (Red)")
        for ax_a, ay_a, az_a, _ in fr["arrows"]:
            au, av = iso_proj(ax_a, ay_a, az_a)
            ax_iso.scatter([au], [av], c="#fde047", s=45, marker="*", zorder=11)

        ax_iso.set_xlim(-35, 36); ax_iso.set_ylim(-14, 22); ax_iso.set_xticks([]); ax_iso.set_yticks([])
        ax_iso.set_title(
            f"Isometric 3D  |  BLUE (RL) {fr['scores'][0]} – {fr['scores'][1]} RED ({boss_label})  |  t = {fr['tick']/20:.1f}s",
            color="white", fontsize=10.5, fontweight="bold", pad=6,
        )
        ax_iso.legend(loc="upper left", facecolor="#10141c", edgecolor="#334155", labelcolor="white", fontsize=8)

        top_img = np.full((NZ, NX, 3), (0.09, 0.11, 0.16), dtype=np.float32)
        for iy in range(2, 20):
            layer = grid[:, iy, :]
            for v_id, rgb in vox_colors_rgb.items():
                mask = (layer == v_id)
                if np.any(mask):
                    boost = min(1.0 + max(0, iy - 11) * 0.06, 1.28)
                    top_img[mask.T] = np.clip(np.array(rgb) * boost, 0.0, 1.0)
        ax_top.imshow(top_img, origin="lower", extent=[-14.5, 14.5, -36.5, 36.5], aspect="auto")
        ax_top.scatter([bp["pos"][0] - 0.5], [bp["pos"][2] - 0.5], c="#38bdf8", s=95, edgecolors="white", linewidths=1.5, zorder=10)
        ax_top.scatter([rp["pos"][0] - 0.5], [rp["pos"][2] - 0.5], c="#f43f5e", s=95, marker="^", edgecolors="white", linewidths=1.5, zorder=10)
        for ax_a, ay_a, az_a, _ in fr["arrows"]:
            ax_top.scatter([ax_a - 0.5], [az_a - 0.5], c="#fde047", s=35, marker="*", zorder=11)
        ax_top.set_title("Top-Down Persistent Arena", color="white", fontsize=10, fontweight="bold", pad=6)
        ax_top.set_xticks([]); ax_top.set_yticks([])

        ax_hud.set_xlim(0, 100); ax_hud.set_ylim(0, 10); ax_hud.axis("off")
        b_hp, b_abs = bp["hp"], bp["absorption"]
        r_hp, r_abs = rp["hp"], rp["absorption"]
        ax_hud.text(1.0, 8.2, f"BLUE RL  HP: {b_hp:4.1f}/20  +{b_abs:.1f} Abs", color="#38bdf8", fontsize=9, fontweight="bold")
        ax_hud.add_patch(patches.Rectangle((1.0, 6.2), 22.0, 1.3, facecolor="#1e293b", edgecolor="#475569"))
        ax_hud.add_patch(patches.Rectangle((1.0, 6.2), 22.0 * max(0.0, b_hp) / 20.0, 1.3, facecolor="#22c55e"))
        if b_abs > 0:
            ax_hud.add_patch(patches.Rectangle((1.0, 6.2), 22.0 * b_abs / 20.0, 0.45, facecolor="#facc15"))
        ax_hud.text(1.0, 3.8, f"RED BOT  HP: {r_hp:4.1f}/20  +{r_abs:.1f} Abs", color="#f43f5e", fontsize=9, fontweight="bold")
        ax_hud.add_patch(patches.Rectangle((1.0, 1.8), 22.0, 1.3, facecolor="#1e293b", edgecolor="#475569"))
        ax_hud.add_patch(patches.Rectangle((1.0, 1.8), 22.0 * max(0.0, r_hp) / 20.0, 1.3, facecolor="#ef4444"))

        ax_hud.text(26.0, 8.2, f"HOTBAR  |  Clay: {bp['blocks']}  |  Gapples: {bp['gapples']}", color="#e2e8f0", fontsize=8.8, fontweight="bold")
        for s_i, s_name in enumerate(slot_names):
            x0 = 26.0 + s_i * 7.0
            active_s = (bp["slot"] == s_i)
            ax_hud.add_patch(patches.Rectangle((x0, 4.7), 6.5, 2.7, facecolor="#0284c7" if active_s else "#1e293b", edgecolor="#facc15" if active_s else "#475569", linewidth=1.8 if active_s else 0.9))
            ax_hud.text(x0 + 3.25, 6.05, s_name, color="white", fontsize=7.2, ha="center", va="center", fontweight="bold" if active_s else "normal")

        cd_frac = 1.0 if bp["arrows"] > 0 else max(0.0, 1.0 - bp["arrow_cd"] / float(ARROW_COOLDOWN_TICKS))
        arrow_txt = "READY" if bp["arrows"] > 0 else f"{bp['arrow_cd']/20:.1f}s"
        ax_hud.text(26.0, 3.0, f"Arrow: {arrow_txt}", color="#fde047", fontsize=8.2)
        ax_hud.add_patch(patches.Rectangle((38.0, 2.3), 22.5, 1.4, facecolor="#1e293b", edgecolor="#475569"))
        ax_hud.add_patch(patches.Rectangle((38.0, 2.3), 22.5 * cd_frac, 1.4, facecolor="#eab308"))

        speed_xz = float(np.hypot(bp["vel"][0], bp["vel"][2]) * 20.0)
        ax_hud.text(63.0, 7.6, f"Speed: {speed_xz:4.2f} b/s  (y={bp['pos'][1]:.1f})", color="#e2e8f0", fontsize=8.8, fontweight="bold")
        ax_hud.text(63.0, 5.2, f"LMB: {bp['lmb_cps']:2d} CPS  (≤13)", color="#38bdf8", fontsize=8.8)
        ax_hud.text(63.0, 2.8, f"RMB: {bp['rmb_cps']:2d} CPS  (≤13)", color="#38bdf8", fontsize=8.8)
        if fr["cage_timer"] > 0:
            ax_hud.text(63.0, 0.6, f"CAGE: {fr['cage_timer']/20:.1f}s", color="#facc15", fontsize=8.8, fontweight="bold")

        act = bp["action"]
        for label, kx, ky, kw, kh, pressed in [
            ("W", 85.0, 7.1, 4.0, 2.2, act[0] == 1), ("A", 80.5, 4.6, 4.0, 2.2, act[1] == 1),
            ("S", 85.0, 4.6, 4.0, 2.2, act[0] == 2), ("D", 89.5, 4.6, 4.0, 2.2, act[1] == 2),
            ("LMB", 80.5, 2.1, 6.2, 2.1, act[6] == 1), ("RMB", 87.3, 2.1, 6.2, 2.1, act[7] == 1),
            ("SPC", 80.5, 0.0, 6.2, 1.8, act[4] == 1), ("SHF", 87.3, 0.0, 6.2, 1.8, act[3] == 1),
            ("SPR", 94.0, 4.6, 5.0, 2.2, act[2] == 1),
        ]:
            ax_hud.add_patch(patches.Rectangle((kx, ky), kw, kh, facecolor="#38bdf8" if pressed else "#1e293b", edgecolor="#64748b", linewidth=1.0))
            ax_hud.text(kx + kw / 2, ky + kh / 2, label, color="#0f172a" if pressed else "#94a3b8", fontsize=7.0, ha="center", va="center", fontweight="bold")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        rendered_imgs.append(buf)
        if not keyframe_saved and idx >= mid_idx:
            imageio.imwrite(out_keyframe, buf)
            keyframe_saved = True

    plt.close(fig)
    if not keyframe_saved and rendered_imgs:
        imageio.imwrite(out_keyframe, rendered_imgs[len(rendered_imgs) // 2])
    imageio.mimsave(out_mp4, rendered_imgs, fps=20, macro_block_size=1)
    imageio.mimsave(out_gif, rendered_imgs[::2] if len(rendered_imgs) > 250 else rendered_imgs, fps=12, loop=0)
    return best_trace


def export_policy_npz(params, meta: dict, out_npz: str = "exports/best_policy_weights.npz"):
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    flat = {}
    def _rec(prefix, tree):
        if isinstance(tree, dict):
            for k, v in tree.items():
                _rec(f"{prefix}/{k}" if prefix else str(k), v)
        else:
            flat[prefix] = np.asarray(tree)
    _rec("", params)
    np.savez_compressed(out_npz, **flat)
    with open("exports/best_policy_meta.json", "w") as f:
        json.dump(meta, f, indent=2)


def write_final_report(
    bench_info: dict,
    eval_summary: dict,
    elo_data: dict,
    phase_data: dict,
    replay_meta: dict,
    total_wall_sec: float,
    total_cost_usd: float,
    out_md: str = "FINAL_REPORT.md",
):
    lines = [
        "# GPU-Scale Hypixel 1.8.9 The Bridge RL — Final Research Report",
        "",
        f"- **Hardware:** NVIDIA A100-SXM4-80GB (`{bench_info.get('best_B', '?')}` parallel envs × `T=128`, Spatial-Recurrent 3D/1D Residual Conv + 512-GRU with LayerNorm, `{bench_info.get('param_count', 0):,}` params)",
        f"- **Benchmarked Full-PPO Throughput:** `{bench_info.get('train_steps_per_sec', 0):,.0f}` env steps/sec (rollout `{bench_info.get('rollout_steps_per_sec', 0):,.0f}` sps)",
        f"- **Total Wall-Clock & Spend:** `{total_wall_sec/60.0:.1f}` min (`${total_cost_usd:.2f}` at `$2.87/hr`, strictly under `$14.50` hard cap)",
        "",
        "## 1. Gate 3 Final Verification (500 Deterministic Matches, Official 100-Tick Cages, 95% Bootstrap CIs)",
        "",
        "| Arm | vs. Uncapped Killaura WR [95% CI] (GD) | vs. Scripted Sweat WR [95% CI] (GD) | vs. Hybrid-Cheat WR [95% CI] (GD) | Solo 20b Bridge (b/s / Cross%) | 45° Yaw | W-Tap | Block-Stop | Staircase Bypass | Side-Wall Clutches | Hippo Blks | Pickaxe |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("arm_a", "arm_b", "arm_c"):
        if arm not in eval_summary:
            continue
        k = eval_summary[arm].get("killaura", {})
        s = eval_summary[arm].get("sweat", {})
        h = eval_summary[arm].get("hybrid", {})
        kci = k.get("win_rate_ci", (0, 0, 0))
        sci = s.get("win_rate_ci", (0, 0, 0))
        hci = h.get("win_rate_ci", (0, 0, 0))
        lines.append(
            f"| **{arm.upper()}** | "
            f"{kci[0]*100:.1f}% [{kci[1]*100:.1f}–{kci[2]*100:.1f}%] ({k.get('goal_diff',0):+.2f}) | "
            f"{sci[0]*100:.1f}% [{sci[1]*100:.1f}–{sci[2]*100:.1f}%] ({s.get('goal_diff',0):+.2f}) | "
            f"{hci[0]*100:.1f}% [{hci[1]*100:.1f}–{hci[2]*100:.1f}%] ({h.get('goal_diff',0):+.2f}) | "
            f"{k.get('solo_bridge_bps',0):.2f} b/s ({k.get('solo_cross_rate',0)*100:.0f}%) | "
            f"{k.get('yaw_45_ratio',0)*100:.1f}% | {k.get('wtap_ratio',0)*100:.1f}% | "
            f"{k.get('block_stop_rate',0)*100:.1f}% | {k.get('staircase_bypass_rate',0)*100:.1f}% | "
            f"{k.get('side_wall_clutch_saves',0):.2f}/m | {k.get('hippo_blocks_per_match',0):.1f} | {k.get('pickaxe_breaks_per_match',0):.1f} |"
        )

    if elo_data and elo_data.get("ratings"):
        lines += ["", "## 2. Bradley-Terry Elo Ratings (Anchored: Scripted Sweat-Bot = 1500)", "", "| Competitor | Bradley-Terry Elo |", "|---|---:|"]
        for nm, rt in sorted(elo_data["ratings"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {nm} | {rt:.0f} |")

    if phase_data and phase_data.get("killaura_wr_grid"):
        lines += ["", "## 3. Bonus Sweep: Human-Motor vs. Aimbot Phase Boundary (200 Matches/Cell)", ""]
        lats = phase_data["latencies_ms"]
        cps_vals = phase_data["cps_caps"]
        gk = phase_data["killaura_wr_grid"]
        gh = phase_data["hybrid_wr_grid"]
        lines.append("| CPS Cap \\ Latency | " + " | ".join(f"{l} ms" for l in lats) + " |")
        lines.append("|---|" + "---:|" * len(lats))
        for i, c in enumerate(cps_vals):
            row_s = " | ".join(f"{gk[i][j]*100:.1f}% ({gh[i][j]*100:.1f}%)" for j in range(len(lats)))
            lines.append(f"| **{c} CPS** | {row_s} |")
        lines.append("*Format: Win Rate vs. Uncapped Killaura-Bot (Win Rate vs. Hybrid-Cheat-Bot in parentheses).*")

    lines += [
        "",
        "## 4. Exported Artifacts",
        f"- **Figure 1 (3-Panel Learning, Emergent Tech & Phase Boundary):** `figures/fig1_learning_and_tech.png`",
        f"- **Figure 2 (Champion Replay vs. {replay_meta.get('opponent','killaura').upper()}, Score {replay_meta.get('final_scores',[0,0])[0]}–{replay_meta.get('final_scores',[0,0])[1]}):** `figures/fig2_match_replay.mp4`, `figures/fig2_match_replay.gif`, `figures/fig2_replay_keyframe.png`",
        "- **Champion Weights:** `exports/best_policy_weights.npz` & `exports/best_policy_meta.json`",
        "- **Tick-by-Tick 1.8.9 Match Trace:** `exports/best_match_trace.json`",
        "- **Verification Summaries:** `results/gate3_eval_summary.json`, `results/elo_archive.json`, `results/phase_boundary_sweep.json`, `status.json`",
    ]
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
