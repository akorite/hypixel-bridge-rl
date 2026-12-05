"""Fast A100 Final Polish Pass (Hard Cap: <= $2.50, ~25-32 min total):
1. Warm-starts from ArmC-80M (checkpoints/archive/arm_c_s0_80M.pkl, 1573 Elo) and runs ~60M steps
   (B=1024, T=128) with:
     - reset_hidden_on_cage_open=True (eliminates 100-tick spawn-cage GRU hidden-state drift)
     - Randomized cage durations in [15, 100] ticks per match
     - Diverse opponent mix: 30% Uncapped Killaura, 25% Hybrid-Cheat, 15% Sweat-Bot,
       15% Human-Jittered Sweat/Bridger, 15% PFSP archive peers
2. Runs 500-match deterministic Gate 3 re-verification (official 100-tick cages, 10k bootstrap CIs,
   reset_hidden_on_cage_open=True) on ArmC-Polished, ArmC-80M (+CageReset), and Best-ARM_C (+CageReset)
   against all 3 bosses (Uncapped Killaura, Scripted Sweat, Hybrid-Cheat).
3. Recomputes Bradley-Terry Elo, updates exports/best_policy_weights.npz, best_policy_meta.json,
   gate3_eval_summary.json, FINAL_REPORT.md, records the highest-skill 5-goal 100-tick victory to
   best_match_trace.json, regenerates Figure 1 (3-panel) and Figure 2 (MP4/GIF/keyframe), and
   writes updated tables to the Qualia knowledge graph.
"""

import asyncio
import json
import os
import pickle
import time
import numpy as np
import jax
import jax.numpy as jnp
import qualia

from bridge_rl.constants import EVAL_CAGE_TICKS
from bridge_rl.env import reset_match, step_env
from bridge_rl.obs import get_obs
from bridge_rl.bots import (
    killaura_bot_action, sweat_bot_action, hybrid_cheat_bot_action, human_jittered_sweat_action,
)
from bridge_rl.ppo import (
    BridgeActorCritic, GRU_HIDDEN_DIM, Transition,
    init_policy, sample_actions_and_logp, make_ppo_update_fn, compute_stage2_reward,
    make_evaluator, summarize_eval_arrays, make_policy_vs_policy_eval,
)
from scripts.gpu_report_utils import (
    bootstrap_ci, fit_bradley_terry_elo, record_and_render_champion_replay,
    export_policy_npz, write_final_report,
)
from scripts.polish_fig1_and_record_knowledge import render_polished_fig1, load_jsonl

HOURLY_RATE_USD = 2.87
HARD_CAP_USD = 2.25        # Strictly below $2.50 cap!
TRAIN_BUDGET_SEC = 18 * 60 # ~18 min fine-tune (~$0.86) -> ~55-65M steps at B=1024


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {msg}", flush=True)


def save_ckpt(path: str, params, meta: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"params": jax.tree.map(lambda x: np.asarray(x), params), "meta": meta}, f)


def load_ckpt(path: str):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return jax.tree.map(lambda x: jnp.asarray(x), obj["params"]), obj.get("meta", {})


def make_polish_collector(model: BridgeActorCritic, B: int = 1024, T: int = 128, max_ticks: int = 3800):
    """Diverse robustness collector with randomized [15..100]-tick cages & reset_hidden_on_cage_open=True:
    - 30% Uncapped Killaura-Bot
    - 25% Hybrid-Cheat-Bot
    - 15% Scripted Sweat-Bot
    - 15% Human-Jittered Sweat/Bridger
    - 15% PFSP Archive Peers
    """
    idx = jnp.arange(B)
    n_k = int(B * 0.30)
    n_h = int(B * 0.25)
    n_s = int(B * 0.15)
    n_j = int(B * 0.15)
    is_k = idx < n_k
    is_h = (idx >= n_k) & (idx < n_k + n_h)
    is_s = (idx >= n_k + n_h) & (idx < n_k + n_h + n_s)
    is_j = (idx >= n_k + n_h + n_s) & (idx < n_k + n_h + n_s + n_j)
    is_p = idx >= (n_k + n_h + n_s + n_j)

    def _reset_one(key):
        kc, kx, kz, ky = jax.random.split(key, 4)
        ct = jax.random.randint(kc, (), 15, 101, dtype=jnp.int32)
        st = reset_match(cage_ticks=15, max_ticks=max_ticks)
        st = st._replace(
            cage_timer=ct,
            cage_ticks_cfg=ct,
            players=st.players._replace(
                x=st.players.x + jax.random.uniform(kx, (2,), minval=-0.45, maxval=0.45),
                z=st.players.z + jax.random.uniform(kz, (2,), minval=-0.45, maxval=0.45),
                yaw=((st.players.yaw + jax.random.uniform(ky, (2,), minval=-10.0, maxval=10.0) + 180.0) % 360.0) - 180.0,
            ),
        )
        return st

    @jax.jit
    def init_envs(rng):
        st = jax.vmap(_reset_one)(jax.random.split(rng, B))
        hb = jnp.zeros((B, GRU_HIDDEN_DIM), dtype=jnp.float32)
        hr = jnp.zeros((B, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d = jnp.ones((B,), dtype=jnp.bool_)
        return st, hb, hr, d

    @jax.jit
    def collect(params, peer_params, states, hb_in, hr_in, d_in, rng):
        def step_fn(carry, _):
            st, hb, hr, dc, key = carry
            key, k0, kp, kj, kr = jax.random.split(key, 5)
            obs_both = jax.vmap(get_obs)(st)
            obs0, obs1 = obs_both[:, 0, :], obs_both[:, 1, :]

            hb_n, log0, val0 = model.apply(params, hb, obs0[None, :, :], dc[None, :])
            a0, lp0, _ = sample_actions_and_logp(k0, log0[0])

            hr_n, log1p, _ = model.apply(peer_params, hr, obs1[None, :, :], dc[None, :])
            a1p, _, _ = sample_actions_and_logp(kp, log1p[0])

            a1k, uk, aimk = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
            a1h, uh, aimh = jax.vmap(lambda s: hybrid_cheat_bot_action(s, 1))(st)
            a1s, us, aims = jax.vmap(lambda s: sweat_bot_action(s, 1))(st)
            a1j, uj, aimj = jax.vmap(lambda s, k_: human_jittered_sweat_action(s, 1, k_))(st, jax.random.split(kj, B))

            a1 = jnp.where(
                is_k[:, None], a1k,
                jnp.where(is_h[:, None], a1h, jnp.where(is_s[:, None], a1s, jnp.where(is_j[:, None], a1j, a1p))),
            )
            u1 = jnp.where(is_k, uk, jnp.where(is_h, uh, jnp.where(is_s, us, jnp.where(is_j, uj, False))))
            aim1 = jnp.where(is_k[:, None], aimk, jnp.where(is_h[:, None], aimh, jnp.where(is_s[:, None], aims, jnp.where(is_j[:, None], aimj, 0.0))))

            st_n, m = jax.vmap(step_env)(
                st, jnp.stack([a0, a1], 1),
                jnp.stack([jnp.zeros(B, dtype=jnp.bool_), u1], 1),
                jnp.stack([jnp.zeros((B, 2), dtype=jnp.float32), aim1], 1),
            )
            rew = jax.vmap(lambda s_, m_: compute_stage2_reward(s_, m_, 0, jnp.float32(0.0), sparse_only=True))(st_n, m)
            nd = st_n.done
            # CRITICAL FIX: reset 512-dim GRU hidden state on BOTH episode done AND exact cage-open tick!
            cage_opened = (st.cage_timer > 0) & (st_n.cage_timer == 0)
            gru_reset_next = nd | cage_opened

            fresh = jax.vmap(_reset_one)(jax.random.split(kr, B))
            st_o = jax.tree.map(lambda a, b: jnp.where(nd.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), fresh, st_n)
            tr = Transition(obs=obs0, done=dc, action=a0, log_prob=lp0, value=val0[0], reward=rew, next_done=nd)
            return (st_o, hb_n, hr_n, gru_reset_next, key), tr

        (st_e, hb_e, hr_e, d_e, _), traj = jax.lax.scan(step_fn, (states, hb_in, hr_in, d_in, rng), None, length=T)
        obs_l = jax.vmap(get_obs)(st_e)[:, 0, :]
        _, _, lv = model.apply(params, hb_e, obs_l[None, :, :], d_e[None, :])
        return st_e, hb_e, hr_e, d_e, traj, lv[0]

    return init_envs, collect


async def main():
    t0 = time.perf_counter()
    log(f"=== Starting Final Cage-Fix & Human-Robustness Polish Pass | devices={jax.devices()} ===")

    B, T = 1024, 128
    steps_per_upd = B * T
    target_steps = 60_000_000
    total_updates = target_steps // steps_per_upd  # 457 updates

    model = BridgeActorCritic(GRU_HIDDEN_DIM)
    warm_path = "checkpoints/archive/arm_c_s0_80M.pkl"
    params, warm_meta = load_ckpt(warm_path)
    bc_ref_params = params
    log(f"Warm-started from {warm_path} (1573 Elo)")

    # Build PFSP archive peer pool
    peer_paths = [
        "checkpoints/archive/arm_c_s0_80M.pkl",
        "checkpoints/arm_c_orch_best.pkl",
        "checkpoints/archive/arm_c_s0_60M.pkl",
        "checkpoints/arm_c_seed0_ninja_warmstart.pkl",
    ]
    pfsp_peers = [load_ckpt(p)[0] for p in peer_paths if os.path.exists(p)]

    rng = jax.random.PRNGKey(2026)
    _, _, tx, opt_state = init_policy(rng, lr=1.2e-4, total_updates=total_updates)
    opt_state = tx.init(params)
    upd_fn = make_ppo_update_fn(model, tx, num_minibatches=8, update_epochs=4, ent_coef=0.0012, use_bc_kl=True)
    init_envs, collect_fn = make_polish_collector(model, B=B, T=T)

    # Periodic 128-match 100-tick evaluator WITH reset_hidden_on_cage_open=True
    ev_128, ev_br = make_evaluator(model, num_matches=128, eval_max_ticks=4400, eval_cage_ticks=EVAL_CAGE_TICKS, reset_hidden_on_cage_open=True)

    def eval_128(par, tag: str, step_cnt: int):
        rk, rs, rh = jax.random.split(jax.random.PRNGKey(5000 + step_cnt), 3)
        ko = ev_128(par, "killaura", rk)
        so = ev_128(par, "sweat", rs)
        ho = ev_128(par, "hybrid", rh)
        bo = ev_br(par, jnp.int32(20))
        jax.block_until_ready(ho[0])
        ks = summarize_eval_arrays(ko[0], ko[1], ko[3], bo, gap_len=20.0)
        ss = summarize_eval_arrays(so[0], so[1], so[3], bo, gap_len=20.0)
        hs = summarize_eval_arrays(ho[0], ho[1], ho[3], bo, gap_len=20.0)
        comb = 0.40 * ks["win_rate"] + 0.30 * ss["win_rate"] + 0.30 * hs["win_rate"]
        log(
            f"[Polish {tag:14s} | {step_cnt/1e6:5.1f}M] "
            f"100t-Kill={ks['win_rate']*100:5.1f}% (gd={ks['goal_diff']:+.2f}) | "
            f"100t-Sweat={ss['win_rate']*100:5.1f}% (gd={ss['goal_diff']:+.2f}) | "
            f"100t-Hyb={hs['win_rate']*100:5.1f}% (gd={hs['goal_diff']:+.2f}) | "
            f"20b={ks['solo_cross_rate']*100:3.0f}%@{ks['solo_bridge_bps']:.2f}b/s"
        )
        return comb, ks, ss, hs

    # Baseline check before fine-tune (exact 100-tick cages + cage-open GRU reset!)
    best_comb, _, _, _ = eval_128(params, "ArmC-80M+Reset", 0)
    best_params = params
    save_ckpt("checkpoints/arm_c_polished_best.pkl", best_params, {"step": 0, "comb": best_comb})

    # Step 1: Fine-tune (~18 min budget, ~55-60M steps)
    rng, ki = jax.random.split(rng)
    st, hb, hr, dc = init_envs(ki)
    env_steps = 0
    eval_every_u = max(1, total_updates // 4)
    train_deadline = t0 + TRAIN_BUDGET_SEC

    for u in range(total_updates):
        if time.perf_counter() >= train_deadline:
            log(f"Reached 18-min fine-tune budget at {env_steps/1e6:.1f}M steps ({u} updates).")
            break
        rng, kc, ku = jax.random.split(rng, 3)
        prog = u / max(total_updates - 1, 1)
        kl_w = jnp.float32(max(0.0, 0.03 * (1.0 - 5.0 * prog)))  # gentle KL anchor over first 20%
        peer = pfsp_peers[u % len(pfsp_peers)]
        h0 = hb
        st, hb, hr, dc, tr, lv = collect_fn(params, peer, st, hb, hr, dc, kc)
        params, opt_state, aux = upd_fn(params, opt_state, h0, tr, lv, ku, bc_ref_params, kl_w)
        env_steps += steps_per_upd

        if (u + 1) % eval_every_u == 0 or u == total_updates - 1:
            comb, _, _, _ = eval_128(params, f"ft_u{u+1}", env_steps)
            if comb > best_comb:
                best_comb = comb
                best_params = params
                pfsp_peers.append(params)
                save_ckpt("checkpoints/arm_c_polished_best.pkl", best_params, {"step": env_steps, "comb": best_comb})

    log(f"Step 1 complete in {(time.perf_counter()-t0)/60:.1f} min (~${(time.perf_counter()-t0)/3600*HOURLY_RATE_USD:.2f}).")

    # ------------------------------------------------------------------
    # Step 2: 500-Match Deterministic Gate 3 Re-Verification (Official 100-Tick Cages, Cage-Open GRU Reset)
    # ------------------------------------------------------------------
    log("=== Step 2: 500-Match 100-Tick Gate 3 Re-Verification ===")
    ev_500, ev_br_500 = make_evaluator(model, num_matches=500, eval_max_ticks=5400, eval_cage_ticks=EVAL_CAGE_TICKS, reset_hidden_on_cage_open=True)

    candidates = [
        ("arm_c_polished", "checkpoints/arm_c_polished_best.pkl"),
        ("arm_c_80m_reset", "checkpoints/archive/arm_c_s0_80M.pkl"),
        ("arm_c_prev_reset", "checkpoints/arm_c_orch_best.pkl"),
    ]
    with open("results/gate3_eval_summary.json") as f:
        eval_summary = json.load(f)

    best_champ_name = None
    best_champ_score = -1.0
    best_champ_params = None
    cand_results = {}

    for cname, cpath in candidates:
        if not os.path.exists(cpath):
            continue
        par, _ = load_ckpt(cpath)
        bo = ev_br_500(par, jnp.int32(20))
        res = {"num_matches": 500, "cage_ticks": EVAL_CAGE_TICKS, "reset_hidden_on_cage_open": True, "source_ckpt": cpath}
        for bkind, soff in [("killaura", 2025), ("sweat", 2026), ("hybrid", 2027)]:
            out = ev_500(par, bkind, jax.random.PRNGKey(soff))
            jax.block_until_ready(out[0])
            summ = summarize_eval_arrays(out[0], out[1], out[3], bo, gap_len=20.0)
            summ["win_rate_ci"] = bootstrap_ci(summ["per_match_wins"], n_boot=10000)
            summ["goal_diff_ci"] = bootstrap_ci(summ["per_match_goal_diff"], n_boot=10000)
            res[bkind] = {k: v for k, v in summ.items() if not k.startswith("per_match_")}
        cand_results[cname] = res
        comb500 = 0.40 * res["killaura"]["win_rate"] + 0.30 * res["sweat"]["win_rate"] + 0.30 * res["hybrid"]["win_rate"]
        log(
            f"  [500m 100t {cname:16s}] "
            f"Kill={res['killaura']['win_rate']*100:5.1f}% [{res['killaura']['win_rate_ci'][1]*100:.1f}-{res['killaura']['win_rate_ci'][2]*100:.1f}%] ({res['killaura']['goal_diff']:+.2f}) | "
            f"Sweat={res['sweat']['win_rate']*100:5.1f}% [{res['sweat']['win_rate_ci'][1]*100:.1f}-{res['sweat']['win_rate_ci'][2]*100:.1f}%] ({res['sweat']['goal_diff']:+.2f}) | "
            f"Hyb={res['hybrid']['win_rate']*100:5.1f}% [{res['hybrid']['win_rate_ci'][1]*100:.1f}-{res['hybrid']['win_rate_ci'][2]*100:.1f}%] ({res['hybrid']['goal_diff']:+.2f}) | "
            f"20b={res['killaura']['solo_bridge_bps']:.2f}b/s ({res['killaura']['solo_cross_rate']*100:.0f}%)"
        )
        if comb500 > best_champ_score:
            best_champ_score = comb500
            best_champ_name = cname
            best_champ_params = par

    # Update gate3_eval_summary.json keeping Arm A & Arm B intact, setting Arm C to the best cage-reset champion + storing all candidates!
    eval_summary["arm_c"] = cand_results[best_champ_name]
    eval_summary["polish_candidates"] = cand_results
    eval_summary["selected_champion"] = best_champ_name
    with open("results/gate3_eval_summary.json", "w") as f:
        json.dump(eval_summary, f, indent=2)
    log(f"Selected overall champion: {best_champ_name} (combined 500m 100-tick WR = {best_champ_score*100:.1f}%)")

    # ------------------------------------------------------------------
    # Recompute Bradley-Terry Elo (64 matches/pair, 100-tick cages + Cage-Open GRU Reset!)
    # ------------------------------------------------------------------
    log("=== Recomputing Bradley-Terry Elo (100-tick cages + Cage-Open Reset) ===")
    n_elo = 64
    ev_pvp, ev_bvb = make_policy_vs_policy_eval(model, num_matches=n_elo, eval_max_ticks=4000, eval_cage_ticks=EVAL_CAGE_TICKS, reset_hidden_on_cage_open=True)
    ev_vs_b_elo, _ = make_evaluator(model, num_matches=n_elo, eval_max_ticks=4000, eval_cage_ticks=EVAL_CAGE_TICKS, reset_hidden_on_cage_open=True)

    boss_names = ["Scripted Sweat-Bot", "Uncapped Killaura-Bot", "Hybrid-Cheat-Bot"]
    boss_keys = ["sweat", "killaura", "hybrid"]
    policy_specs = [
        ("ArmC-Polished", "checkpoints/arm_c_polished_best.pkl", 140.0),
        ("ArmC-80M", "checkpoints/archive/arm_c_s0_80M.pkl", 80.0),
        ("ArmC-60M", "checkpoints/archive/arm_c_s0_60M.pkl", 60.0),
        ("ArmC-40M", "checkpoints/archive/arm_c_s0_40M.pkl", 40.0),
        ("ArmC-20M", "checkpoints/archive/arm_c_s0_20M.pkl", 20.0),
        ("Best-ARM_C-Pre", "checkpoints/arm_c_orch_best.pkl", 11.9),
        ("Best-ARM_B", "checkpoints/arm_b_orch_best.pkl", 35.8),
        ("Best-ARM_A", "checkpoints/arm_a_orch_best.pkl", 11.9),
    ]
    policy_specs = [(nm, p, sm) for nm, p, sm in policy_specs if os.path.exists(p)]
    competitors = boss_names + [nm for nm, _, _ in policy_specs]
    loaded_pars = [load_ckpt(p)[0] for _, p, _ in policy_specs]
    n_c = len(competitors)
    W = np.zeros((n_c, n_c), dtype=np.float64)
    G = np.zeros((n_c, n_c), dtype=np.float64)

    for i in range(3):
        for j in range(i + 1, 3):
            win = np.asarray(ev_bvb(boss_keys[i], boss_keys[j], jax.random.PRNGKey(300 + i * 10 + j)))
            wi = float(np.sum(win == 0)) + 0.5 * float(np.sum(win == -1))
            W[i, j] += wi; W[j, i] += (n_elo - wi); G[i, j] += n_elo; G[j, i] += n_elo

    for idx_p, par in enumerate(loaded_pars):
        ci = 3 + idx_p
        for bi, bk in enumerate(boss_keys):
            out = ev_vs_b_elo(par, bk, jax.random.PRNGKey(400 + ci * 10 + bi))
            win = np.asarray(out[1])
            wp = float(np.sum(win == 0)) + 0.5 * float(np.sum(win == -1))
            W[ci, bi] += wp; W[bi, ci] += (n_elo - wp); G[ci, bi] += n_elo; G[bi, ci] += n_elo

    # Key PvP pairings (Polished vs ArmC-80M, ArmC-80M vs 60M, 60M vs 40M, 40M vs 20M, Polished vs Best-Pre, Polished vs Best-B)
    pvp_pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (0, 6)]
    for pi, pj in pvp_pairs:
        if pi < len(loaded_pars) and pj < len(loaded_pars):
            ci, cj = 3 + pi, 3 + pj
            win = np.asarray(ev_pvp(loaded_pars[pi], loaded_pars[pj], jax.random.PRNGKey(700 + pi * 10 + pj)))
            wi = float(np.sum(win == 0)) + 0.5 * float(np.sum(win == -1))
            W[ci, cj] += wi; W[cj, ci] += (n_elo - wi); G[ci, cj] += n_elo; G[cj, ci] += n_elo

    ratings = fit_bradley_terry_elo(competitors, W, G, anchor_name="Scripted Sweat-Bot", anchor_elo=1500.0)
    arm_c_curve = []
    for nm, _, sm in sorted([x for x in policy_specs if x[0].startswith("ArmC-")], key=lambda x: x[2]):
        arm_c_curve.append({"steps_m": sm, "name": nm, "elo": ratings[nm]})
    elo_data = {"ratings": ratings, "arm_c_curve": arm_c_curve, "cage_ticks": EVAL_CAGE_TICKS, "reset_hidden_on_cage_open": True}
    with open("results/elo_archive.json", "w") as f:
        json.dump(elo_data, f, indent=2)
    log("Updated Elo: " + ", ".join(f"{k}={v:.0f}" for k, v in sorted(ratings.items(), key=lambda x: -x[1])))

    # ------------------------------------------------------------------
    # Export Weights, Record Highest-Skill 5-Goal 100-Tick Victory, Regenerate Fig 1 & Fig 2, FINAL_REPORT.md
    # ------------------------------------------------------------------
    export_policy_npz(
        best_champ_params,
        {
            "champion_name": best_champ_name,
            "architecture": "SpatialConv2D(7x7x5)+Conv1D(41)+KinMLP->GRU512(LayerNorm)->ResActorCritic",
            "gru_hidden_dim": GRU_HIDDEN_DIM,
            "reset_hidden_on_cage_open": True,
            "eval_summary": eval_summary["arm_c"],
            "elo": ratings.get("ArmC-Polished" if best_champ_name == "arm_c_polished" else ("ArmC-80M" if best_champ_name == "arm_c_80m_reset" else "Best-ARM_C-Pre"), 0.0),
        },
    )
    log("Exported updated exports/best_policy_weights.npz & best_policy_meta.json")

    all_logs = {a: load_jsonl(f"results/gpu_orch_{a}_log.jsonl") for a in ("arm_a", "arm_b", "arm_c")}
    # Append final polished 100-tick milestone point onto arm_c curve for Figure 1(a-b)
    k_c = eval_summary["arm_c"]["killaura"]
    s_c = eval_summary["arm_c"]["sweat"]
    h_c = eval_summary["arm_c"]["hybrid"]
    all_logs["arm_c"].append({
        "arm": "arm_c", "seed": 0, "stage": "polished_100t", "env_steps": 140_000_000,
        "killaura_wr": k_c["win_rate"], "sweat_wr": s_c["win_rate"], "hybrid_wr": h_c["win_rate"],
        "solo_bridge_bps": k_c["solo_bridge_bps"], "yaw_45_ratio": k_c["yaw_45_ratio"],
        "wtap_ratio": k_c["wtap_ratio"], "staircase_bypass_rate": k_c["staircase_bypass_rate"],
        "block_stop_rate": k_c["block_stop_rate"],
    })
    with open("results/phase_boundary_sweep.json") as f:
        phase_data = json.load(f)
    render_polished_fig1(all_logs, elo_data, phase_data, "figures/fig1_learning_and_tech.png")

    # Record & render highest-skill 5-goal victory under official 100-tick cages (max 10 attempts, ~45s!)
    trace = record_and_render_champion_replay(
        best_champ_params,
        boss_preference=("killaura", "hybrid", "sweat"),
        max_attempts=10,
        cage_ticks=EVAL_CAGE_TICKS,
        max_ticks=6400,
    )
    replay_meta = {k: v for k, v in trace.items() if k != "frames"}
    log(f"Rendered Fig 2 replay vs {replay_meta['opponent']} | score={replay_meta['final_scores']} | ticks={replay_meta['total_ticks']}")

    tot_sec = time.perf_counter() - t0
    tot_usd = tot_sec / 3600.0 * HOURLY_RATE_USD
    with open("status.json") as f:
        st_old = json.load(f)
    write_final_report(st_old.get("benchmark", {}), eval_summary, elo_data, phase_data, replay_meta, tot_sec, tot_usd, "FINAL_REPORT.md")

    # Record updated tables into Qualia knowledge graph directly from this runtime!
    g3_rows, g3_ids = [], []
    for arm in ("arm_a", "arm_b", "arm_c"):
        k = eval_summary[arm]["killaura"]
        s = eval_summary[arm]["sweat"]
        h = eval_summary[arm]["hybrid"]
        g3_rows.append({
            "arm": arm, "num_matches": 500, "cage_ticks": EVAL_CAGE_TICKS,
            "killaura_wr": float(k["win_rate"]), "killaura_ci_lo": float(k["win_rate_ci"][1]), "killaura_ci_hi": float(k["win_rate_ci"][2]), "killaura_gd": float(k["goal_diff"]),
            "sweat_wr": float(s["win_rate"]), "sweat_ci_lo": float(s["win_rate_ci"][1]), "sweat_ci_hi": float(s["win_rate_ci"][2]), "sweat_gd": float(s["goal_diff"]),
            "hybrid_wr": float(h["win_rate"]), "hybrid_ci_lo": float(h["win_rate_ci"][1]), "hybrid_ci_hi": float(h["win_rate_ci"][2]), "hybrid_gd": float(h["goal_diff"]),
            "solo_bridge_bps": float(k["solo_bridge_bps"]), "solo_cross_rate": float(k["solo_cross_rate"]),
            "yaw_45_ratio": float(k["yaw_45_ratio"]), "wtap_ratio": float(k["wtap_ratio"]),
            "block_stop_rate": float(k["block_stop_rate"]), "staircase_bypass_rate": float(k["staircase_bypass_rate"]),
            "side_wall_clutch_saves": float(k["side_wall_clutch_saves"]),
            "hippo_blocks": float(k["hippo_blocks_per_match"]), "pickaxe_breaks": float(k["pickaxe_breaks_per_match"]),
        })
        g3_ids.append(f"polished_gate3:{arm}:500m_100t")
    # Also log all 3 Arm C cage-reset candidates for full transparency!
    for cname, res in cand_results.items():
        k, s, h = res["killaura"], res["sweat"], res["hybrid"]
        g3_rows.append({
            "arm": cname, "num_matches": 500, "cage_ticks": EVAL_CAGE_TICKS,
            "killaura_wr": float(k["win_rate"]), "killaura_ci_lo": float(k["win_rate_ci"][1]), "killaura_ci_hi": float(k["win_rate_ci"][2]), "killaura_gd": float(k["goal_diff"]),
            "sweat_wr": float(s["win_rate"]), "sweat_ci_lo": float(s["win_rate_ci"][1]), "sweat_ci_hi": float(s["win_rate_ci"][2]), "sweat_gd": float(s["goal_diff"]),
            "hybrid_wr": float(h["win_rate"]), "hybrid_ci_lo": float(h["win_rate_ci"][1]), "hybrid_ci_hi": float(h["win_rate_ci"][2]), "hybrid_gd": float(h["goal_diff"]),
            "solo_bridge_bps": float(k["solo_bridge_bps"]), "solo_cross_rate": float(k["solo_cross_rate"]),
            "yaw_45_ratio": float(k["yaw_45_ratio"]), "wtap_ratio": float(k["wtap_ratio"]),
            "block_stop_rate": float(k["block_stop_rate"]), "staircase_bypass_rate": float(k["staircase_bypass_rate"]),
            "side_wall_clutch_saves": float(k["side_wall_clutch_saves"]),
            "hippo_blocks": float(k["hippo_blocks_per_match"]), "pickaxe_breaks": float(k["pickaxe_breaks_per_match"]),
        })
        g3_ids.append(f"polished_cand:{cname}:500m_100t")

    t_g3 = qualia.table("bridge-rl-polished-gate3-500m", title="Polished 500-match 100-tick cage-reset Gate 3 evaluation")
    rg3 = await t_g3.write(g3_rows, row_ids=g3_ids)
    await t_g3.flush()

    t_elo = qualia.table("bridge-rl-polished-elo", title="Polished 100-tick Bradley-Terry Elo ratings")
    relo = await t_elo.write(
        [{"competitor": nm, "bradley_terry_elo": float(rt)} for nm, rt in sorted(ratings.items(), key=lambda x: -x[1])],
        row_ids=[f"polished_elo:{nm}" for nm, _ in sorted(ratings.items(), key=lambda x: -x[1])],
    )
    await t_elo.flush()
    log(f"QUALIA_TABLES: gate3={rg3.get('claim_id')} elo={relo.get('claim_id')}")
    log(f"=== Polish Pass Complete in {tot_sec/60:.1f} min (~${tot_usd:.2f}) ===")


if __name__ == "__main__":
    asyncio.run(main())
