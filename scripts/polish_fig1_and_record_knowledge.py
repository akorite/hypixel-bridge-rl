"""Polish Panel (c) color scale in Figure 1 from saved GPU artifacts and record verified GPU Gate 3,
Bradley-Terry Elo, and Human-Motor Phase Boundary tables into the Qualia knowledge graph (CPU, $0).
"""

import asyncio
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import qualia

from scripts.gpu_report_utils import _aggregate_multiseed_curves


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def render_polished_fig1(all_logs, elo_data, phase_data, out_png="figures/fig1_learning_and_tech.png"):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.2, 6.2), dpi=220, constrained_layout=True)

    c_a, c_b, c_c, c_hyb = "#64748b", "#2563eb", "#ea580c", "#9333ea"

    # Panel (a): Multi-Seed Win Rate & Elo vs All 3 Bosses
    ax1.axhline(50.0, color="#94a3b8", linestyle=":", linewidth=1.1, label="50% Parity")
    for arm_key, col, lbl in [("arm_a", c_a, "Arm A (Sparse)"), ("arm_b", c_b, "Arm B (Zero-Demo)"), ("arm_c", c_c, "Arm C (BC→PFSP)")]:
        xs, mu, sd = _aggregate_multiseed_curves(all_logs.get(arm_key, []), "killaura_wr")
        if len(xs) > 0:
            ax1.plot(xs, mu * 100.0, color=col, lw=2.3, label=f"{lbl} vs. Killaura")
            ax1.fill_between(xs, np.clip((mu - sd) * 100.0, 0, 100), np.clip((mu + sd) * 100.0, 0, 100), color=col, alpha=0.18)

    for key, ls, col, lbl in [("sweat_wr", "--", "#16a34a", "Arm C vs. Sweat-Bot"), ("hybrid_wr", "-.", c_hyb, "Arm C vs. Hybrid-Cheat")]:
        xs, mu, sd = _aggregate_multiseed_curves(all_logs.get("arm_c", []), key)
        if len(xs) > 0:
            ax1.plot(xs, mu * 100.0, color=col, lw=1.9, ls=ls, label=lbl)
            ax1.fill_between(xs, np.clip((mu - sd) * 100.0, 0, 100), np.clip((mu + sd) * 100.0, 0, 100), color=col, alpha=0.12)

    if elo_data and elo_data.get("arm_c_curve"):
        ax1r = ax1.twinx()
        ax1r.spines["top"].set_visible(False)
        ec = elo_data["arm_c_curve"]
        ax1r.plot([p["steps_m"] for p in ec], [p["elo"] for p in ec], color="#0f172a", lw=2.0, marker="D", markersize=5.0, label="Arm C Bradley-Terry Elo")
        ratings = elo_data.get("ratings", {})
        for bname, bcol, dy in [("Uncapped Killaura-Bot", "#dc2626", 6), ("Scripted Sweat-Bot", "#16a34a", 6), ("Hybrid-Cheat-Bot", c_hyb, -15)]:
            if bname in ratings:
                ax1r.axhline(ratings[bname], color=bcol, ls=":", lw=1.0, alpha=0.7)
                ax1r.text(0.02, ratings[bname] + dy, f"{bname.split('-')[0]} ({ratings[bname]:.0f})",
                          transform=ax1r.get_yaxis_transform(), fontsize=7.4, color=bcol, va="bottom", fontweight="bold")
        ax1r.set_ylabel("Bradley-Terry Elo (Sweat = 1500)", fontsize=9.5, color="#0f172a")
        ax1r.set_ylim(1280, 1665)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax1r.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.6, framealpha=0.92)

    ax1.set_title("(a) Multi-Seed Win Rate & Bradley-Terry Elo", fontsize=11.0, fontweight="bold")
    ax1.set_xlabel("Environment Steps (Millions)", fontsize=9.5)
    ax1.set_ylabel("Match Win Rate (%)", fontsize=9.5)
    ax1.set_ylim(0.0, 58.0)
    ax1.grid(True, alpha=0.25)

    # Panel (b): Emergent Hypixel Bridge Mechanics
    ax2.axhspan(1.8, 2.3, color="#cbd5e1", alpha=0.35, label="Human Flat Crouch (~2.1 b/s)")
    ax2.axhspan(3.8, 4.4, color="#bbf7d0", alpha=0.38, label="Human Ninja Bridge (~4.0 b/s)")
    xs_b, bps_mu, bps_sd = _aggregate_multiseed_curves(all_logs.get("arm_c", []), "solo_bridge_bps")
    if len(xs_b) > 0:
        ax2.plot(xs_b, bps_mu, color=c_b, lw=2.3, label="Arm C Audited 20b Bridge (b/s)")
        ax2.fill_between(xs_b, np.maximum(bps_mu - bps_sd, 0), bps_mu + bps_sd, color=c_b, alpha=0.16)
    ax2.set_title("(b) Emergent Hypixel Bridge Mechanics (Arm C)", fontsize=11.0, fontweight="bold")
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
    ]:
        xs_t, mu_t, _ = _aggregate_multiseed_curves(all_logs.get("arm_c", []), key)
        if len(xs_t) > 0:
            ax2r.plot(xs_t, mu_t * 100.0, color=col, lw=1.75, ls=ls, label=lbl)
    ax2r.set_ylabel("Emergent Tech Rate (%)", fontsize=9.5)
    ax2r.set_ylim(0.0, 105.0)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.4, framealpha=0.92)

    # Panel (c): 2D Human-Motor Phase Boundary Heatmap (Hybrid WR color scale 0-25% so latency cliff pops clearly!)
    lats = phase_data["latencies_ms"]
    cps_vals = phase_data["cps_caps"]
    grid_k = np.asarray(phase_data["killaura_wr_grid"], dtype=np.float64) * 100.0
    grid_h = np.asarray(phase_data["hybrid_wr_grid"], dtype=np.float64) * 100.0
    im = ax3.imshow(grid_h, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=24.0)
    ax3.contour(grid_h, levels=[5.0], colors=["#facc15"], linewidths=2.0, linestyles=["--"])
    for i in range(len(cps_vals)):
        for j in range(len(lats)):
            hv, kv = grid_h[i, j], grid_k[i, j]
            tc = "#0f172a" if hv >= 14.0 else "white"
            ax3.text(j, i, f"{hv:.1f}%\n(K:{kv:.1f}%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=tc)
    ax3.set_xticks(range(len(lats)))
    ax3.set_xticklabels([f"{l} ms" for l in lats])
    ax3.set_yticks(range(len(cps_vals)))
    ax3.set_yticklabels([f"{c} CPS" for c in cps_vals])
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
    cbar.set_label("Win Rate vs. Hybrid-Cheat (%)", fontsize=8.8)
    ax3.set_title("(c) Human-Motor Phase Boundary (200m/cell)\nHybrid WR% (Killaura WR% in parens)", fontsize=10.4, fontweight="bold")
    ax3.set_xlabel("Reaction Latency (ms, 50 ms / tick)", fontsize=9.5)
    ax3.set_ylabel("Click-Speed Ceiling (CPS)", fontsize=9.5)

    fig.suptitle(
        "GPU-Scale Hypixel 1.8.9 The Bridge RL: Multi-Seed Scaling, Emergent Block Tech & Human-Motor Phase Boundary",
        fontsize=12.5, fontweight="bold",
    )
    qualia.save_figure(fig, out_png, dpi=220)
    plt.close(fig)
    print(f"Re-rendered polished Figure 1 -> {out_png}")


async def main():
    all_logs = {a: load_jsonl(f"results/gpu_orch_{a}_log.jsonl") for a in ("arm_a", "arm_b", "arm_c")}
    with open("results/gate3_eval_summary.json") as f:
        eval_summary = json.load(f)
    with open("results/elo_archive.json") as f:
        elo_data = json.load(f)
    with open("results/phase_boundary_sweep.json") as f:
        phase_data = json.load(f)

    render_polished_fig1(all_logs, elo_data, phase_data)

    # 1. Record GPU Gate 3 500-match 3-boss 100-tick evaluation table
    g3_rows, g3_ids = [], []
    for arm in ("arm_a", "arm_b", "arm_c"):
        if arm not in eval_summary:
            continue
        k = eval_summary[arm]["killaura"]
        s = eval_summary[arm]["sweat"]
        h = eval_summary[arm]["hybrid"]
        g3_rows.append({
            "arm": arm,
            "num_matches": int(eval_summary[arm]["num_matches"]),
            "cage_ticks": int(eval_summary[arm]["cage_ticks"]),
            "killaura_wr": float(k["win_rate"]),
            "killaura_wr_ci_lo": float(k["win_rate_ci"][1]),
            "killaura_wr_ci_hi": float(k["win_rate_ci"][2]),
            "killaura_gd": float(k["goal_diff"]),
            "sweat_wr": float(s["win_rate"]),
            "sweat_wr_ci_lo": float(s["win_rate_ci"][1]),
            "sweat_wr_ci_hi": float(s["win_rate_ci"][2]),
            "sweat_gd": float(s["goal_diff"]),
            "hybrid_wr": float(h["win_rate"]),
            "hybrid_wr_ci_lo": float(h["win_rate_ci"][1]),
            "hybrid_wr_ci_hi": float(h["win_rate_ci"][2]),
            "hybrid_gd": float(h["goal_diff"]),
            "solo_bridge_bps": float(k["solo_bridge_bps"]),
            "solo_cross_rate": float(k["solo_cross_rate"]),
            "yaw_45_ratio": float(k["yaw_45_ratio"]),
            "wtap_ratio": float(k["wtap_ratio"]),
            "block_stop_rate": float(k["block_stop_rate"]),
            "staircase_bypass_rate": float(k["staircase_bypass_rate"]),
            "side_wall_clutch_saves": float(k["side_wall_clutch_saves"]),
            "hippo_blocks": float(k["hippo_blocks_per_match"]),
            "pickaxe_breaks": float(k["pickaxe_breaks_per_match"]),
        })
        g3_ids.append(f"gpu_gate3:{arm}:500m_100tick")
    t_g3 = qualia.table("bridge-rl-gpu-gate3-500m-3boss", title="GPU Gate 3 500-match 100-tick evaluation vs 3 bosses")
    r_g3 = await t_g3.write(g3_rows, row_ids=g3_ids)
    await t_g3.flush()
    print("TABLE_GPU_GATE3:", r_g3)

    # 2. Record Bradley-Terry Elo ratings table
    elo_rows, elo_ids = [], []
    for nm, rt in sorted(elo_data["ratings"].items(), key=lambda kv: -kv[1]):
        elo_rows.append({"competitor": nm, "bradley_terry_elo": float(rt)})
        elo_ids.append(f"elo:{nm}")
    t_elo = qualia.table("bridge-rl-gpu-elo-ratings", title="Bradley-Terry Elo ratings across league archive and 3 bosses")
    r_elo = await t_elo.write(elo_rows, row_ids=elo_ids)
    await t_elo.flush()
    print("TABLE_GPU_ELO:", r_elo)

    # 3. Record 25-cell Human-Motor Phase Boundary table
    pb_rows, pb_ids = [], []
    for i, c in enumerate(phase_data["cps_caps"]):
        for j, l in enumerate(phase_data["latencies_ms"]):
            pb_rows.append({
                "cps_cap": int(c),
                "latency_ms": int(l),
                "killaura_wr": float(phase_data["killaura_wr_grid"][i][j]),
                "hybrid_wr": float(phase_data["hybrid_wr_grid"][i][j]),
            })
            pb_ids.append(f"pb:cps{c}:lat{l}")
    t_pb = qualia.table("bridge-rl-gpu-phase-boundary", title="Human-motor phase boundary sweep (200m/cell, Latency x CPS)")
    r_pb = await t_pb.write(pb_rows, row_ids=pb_ids)
    await t_pb.flush()
    print("TABLE_GPU_PHASE:", r_pb)


if __name__ == "__main__":
    asyncio.run(main())
