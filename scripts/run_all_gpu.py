"""Self-Contained, Fault-Tolerant Multi-Seed Billion-Step GPU Orchestrator for Hypixel 1.8.9 The Bridge RL.

Runs unattended on NVIDIA A100-80GB under a strict wall-clock budget (4.2h ~= $12.05, hard stop <$14.50):
  1. 30-second throughput re-benchmark of upgraded Spatial-Conv + 512-GRU policy at B=4096 (fallback B=2048).
  2. Multi-seed Arm A (Naive Sparse, 3 seeds), Arm B (Zero-Demo 4-Drill Tactical Autocurriculum + PFSP, 3 seeds),
     and Arm C (4-Primitive Transition-Weighted DAgger-BC -> Annealed BC-KL + PFSP + Hybrid-Cheat-Bot, 3 seeds).
  3. 50M-step League Archive + Bradley-Terry Elo Rating Matrix across archive & all 3 bosses.
  4. Bonus Scientific Sweep: Human-Motor vs. Aimbot Phase Boundary (Latency 0-200ms x CPS 6-14, 200 matches/cell).
  5. Final Gate 3 500-Match Verification (100-tick cages, 10k bootstrap CIs), 3-Panel Figure 1, Dual-View
     Champion Replay Figure 2 (MP4/GIF/keyframe), exports, status.json, and FINAL_REPORT.md.
"""

import argparse
import json
import os
import pickle
import time
import traceback
import numpy as np
import jax
import jax.numpy as jnp
import optax

from bridge_rl.constants import TRAIN_CAGE_TICKS, EVAL_CAGE_TICKS, SLOT_BLOCKS
from bridge_rl.env import reset_match, reset_solo_drill, step_env
from bridge_rl.obs import get_obs
from bridge_rl.bots import (
    killaura_bot_action, sweat_bot_action, hybrid_cheat_bot_action,
    ninja_speed_bridge_action, bridge_micro_controller_action, tactical_block_stop_and_clutch_action,
)
from bridge_rl.ppo import (
    BridgeActorCritic, GRU_HIDDEN_DIM, Transition,
    init_policy, sample_actions_and_logp, greedy_actions, make_ppo_update_fn,
    compute_stage1_reward, compute_stage2_reward,
    make_evaluator, summarize_eval_arrays, split_logits,
    make_policy_vs_policy_eval, make_phase_boundary_evaluator,
)
from scripts.gpu_report_utils import (
    bootstrap_ci, fit_bradley_terry_elo, plot_figure1_3panel,
    record_and_render_champion_replay, export_policy_npz, write_final_report,
)

HOURLY_RATE_USD = 2.87
TOTAL_BUDGET_SEC = 2.50 * 3600.0   # ~$7.18 pivot run (~$14.18 total session spend; strictly under $14.50 hard cap!)
RESERVE_EVAL_SEC = 36.0 * 60.0     # Final 36 min reserved strictly for Gate 3 + Elo + Phase Sweep + Figures


def log(msg: str):
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts}] {msg}", flush=True)


def write_status(status_obj: dict, t0: float):
    elapsed = time.perf_counter() - t0
    status_obj["elapsed_sec"] = round(elapsed, 1)
    status_obj["elapsed_min"] = round(elapsed / 60.0, 2)
    status_obj["est_spend_usd"] = round(elapsed / 3600.0 * HOURLY_RATE_USD, 2)
    status_obj["remaining_budget_sec"] = round(max(0.0, TOTAL_BUDGET_SEC - elapsed), 1)
    status_obj["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = "status.json.tmp"
    with open(tmp, "w") as f:
        json.dump(status_obj, f, indent=2)
    os.replace(tmp, "status.json")


def save_ckpt(path: str, params, meta: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"params": jax.tree.map(lambda x: np.asarray(x), params), "meta": meta}, f)


def load_ckpt(path: str):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return jax.tree.map(lambda x: jnp.asarray(x), obj["params"]), obj.get("meta", {})


def count_params(params) -> int:
    return int(sum(x.size for x in jax.tree.leaves(params)))


def make_4drill_stage1_fn(model: BridgeActorCritic, num_envs: int, rollout_len: int):
    """Arm B Stage 1: 4-Drill Fast Tactical Motor Suite (rotational sampling until mastery):
      - 40% Drill 0: Progressive Speed-Bridge (3 -> 6 -> 12 -> 20 void gap)
      - 20% Drill 1: Overhead Bypass / Staircase Drill (blocked mid + active bot)
      - 20% Drill 2: Block-Stop & Side-Wall Void-Clutch Drill
      - 20% Drill 3: Gap-Clear (5-block mined gap) & Wall-Break (2-thick hippo wall)
    """
    n0 = int(num_envs * 0.40)
    n1 = int(num_envs * 0.20)
    n2 = int(num_envs * 0.20)
    n3 = num_envs - n0 - n1 - n2
    drill_ids = jnp.concatenate([
        jnp.full(n0, 0, dtype=jnp.int32),
        jnp.full(n1, 1, dtype=jnp.int32),
        jnp.full(n2, 2, dtype=jnp.int32),
        jnp.full(n3, 3, dtype=jnp.int32),
    ])

    @jax.jit
    def init_s1(rng, gap_len: jnp.ndarray):
        states = jax.vmap(reset_solo_drill)(jax.random.split(rng, num_envs), drill_ids, jnp.full(num_envs, gap_len, dtype=jnp.int32))
        return states, jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32), jnp.ones((num_envs,), dtype=jnp.bool_)

    @jax.jit
    def collect_s1(params, states, h, d_prev, gap_len: jnp.ndarray, rng):
        gaps = jnp.full(num_envs, gap_len, dtype=jnp.int32)

        def step_fn(carry, _):
            st, hc, dc, key = carry
            key, ka, kr = jax.random.split(key, 3)
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            hn, logits, vals = model.apply(params, hc, obs0[None, :, :], dc[None, :])
            a0, lp0, _ = sample_actions_and_logp(ka, logits[0])

            # Active rushing Killaura bot in Drill 1 (overhead bypass) & Drill 2 (block-stop), idle in Drill 0 & 3
            a1_k, u1_k, aim1_k = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
            a1_idle = jnp.zeros_like(a0).at[:, 8].set(5).at[:, 9].set(4)
            active_opp = (st.drill_mode == 1) | ((st.drill_mode == 2) & (~st.players.clutch_active[:, 0]))
            a1 = jnp.where(active_opp[:, None], a1_k, a1_idle)
            u1 = jnp.where(active_opp, u1_k, False)
            aim1 = jnp.where(active_opp[:, None], aim1_k, 0.0)

            st_n, m = jax.vmap(step_env)(
                st, jnp.stack([a0, a1], 1),
                jnp.stack([jnp.zeros(num_envs, dtype=jnp.bool_), u1], 1),
                jnp.stack([jnp.zeros((num_envs, 2), dtype=jnp.float32), aim1], 1),
            )
            rew = jax.vmap(compute_stage1_reward)(st, st_n, m)
            nd = st_n.done
            fresh = jax.vmap(reset_solo_drill)(jax.random.split(kr, num_envs), drill_ids, gaps)
            st_o = jax.tree.map(lambda a, b: jnp.where(nd.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), fresh, st_n)
            tr = Transition(obs=obs0, done=dc, action=a0, log_prob=lp0, value=vals[0], reward=rew, next_done=nd)
            return (st_o, hn, nd, key), tr

        (st_e, h_e, d_e, _), traj = jax.lax.scan(step_fn, (states, h, d_prev, rng), None, length=rollout_len)
        obs_l = jax.vmap(get_obs)(st_e)[:, 0, :]
        _, _, lv = model.apply(params, h_e, obs_l[None, :, :], d_e[None, :])
        return st_e, h_e, d_e, traj, lv[0]

    return init_s1, collect_s1


def make_pfsp_stage2_fn(
    model: BridgeActorCritic,
    num_envs: int,
    rollout_len: int,
    sparse_only: bool = False,
    league_mode: bool = True,
    max_match_ticks: int = 3600,
):
    """Stage 2 Boss-Anchored PFSP League Self-Play (prevents melee-farming weak self-play peers):
    - 35% Uncapped Killaura-Bot
    - 15% -> 20% Hybrid-Cheat-Bot (scaled dynamically via late_hybrid flag)
    - 20% -> 15% Scripted Sweat-Bot
    - 15% current policy self-play
    - 15% PFSP-weighted peak-WR historical pool
    """
    env_idx = jnp.arange(num_envs)
    n_self = int(num_envs * 0.15) if league_mode else num_envs
    n_hist = int(num_envs * 0.15) if league_mode else 0
    n_kill_base = int(num_envs * 0.35) if league_mode else 0
    n_hyb_base = int(num_envs * 0.15) if league_mode else 0
    n_flex = int(num_envs * 0.05) if league_mode else 0  # Sweat early -> Hybrid-Cheat late!

    is_self = env_idx < n_self
    is_hist = (env_idx >= n_self) & (env_idx < n_self + n_hist)
    is_kill_base = (env_idx >= n_self + n_hist) & (env_idx < n_self + n_hist + n_kill_base)
    is_hyb_base = (env_idx >= n_self + n_hist + n_kill_base) & (env_idx < n_self + n_hist + n_kill_base + n_hyb_base)
    is_flex = (env_idx >= n_self + n_hist + n_kill_base + n_hyb_base) & (env_idx < n_self + n_hist + n_kill_base + n_hyb_base + n_flex)
    is_sweat_base = env_idx >= (n_self + n_hist + n_kill_base + n_hyb_base + n_flex)

    @jax.jit
    def init_s2(rng):
        st = jax.vmap(lambda _: reset_match(cage_ticks=TRAIN_CAGE_TICKS, max_ticks=max_match_ticks))(jnp.arange(num_envs))
        kx, kz, ky = jax.random.split(rng, 3)
        st = st._replace(players=st.players._replace(
            x=st.players.x + jax.random.uniform(kx, (num_envs, 2), minval=-0.45, maxval=0.45),
            z=st.players.z + jax.random.uniform(kz, (num_envs, 2), minval=-0.45, maxval=0.45),
            yaw=((st.players.yaw + jax.random.uniform(ky, (num_envs, 2), minval=-10.0, maxval=10.0) + 180.0) % 360.0) - 180.0,
        ))
        return st, jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32), jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32), jnp.ones((num_envs,), dtype=jnp.bool_)

    @jax.jit
    def collect_s2(params, hist_params, states, h_blue, h_red, d_prev, shaping_w: jnp.ndarray, late_hybrid: jnp.ndarray, rng: jax.Array):
        fresh_one = reset_match(cage_ticks=TRAIN_CAGE_TICKS, max_ticks=max_match_ticks)
        is_kill = is_kill_base
        is_hyb = is_hyb_base | (is_flex & late_hybrid)
        is_sweat = is_sweat_base | (is_flex & (~late_hybrid))

        def step_fn(carry, _):
            st, hb, hr, dc, key = carry
            key, k0, k1s, k1h, kr = jax.random.split(key, 5)
            obs_both = jax.vmap(get_obs)(st)
            obs0, obs1 = obs_both[:, 0, :], obs_both[:, 1, :]

            hb_n, log0, val0 = model.apply(params, hb, obs0[None, :, :], dc[None, :])
            a0, lp0, _ = sample_actions_and_logp(k0, log0[0])

            hr_s, log1s, _ = model.apply(params, hr, obs1[None, :, :], dc[None, :])
            a1s, _, _ = sample_actions_and_logp(k1s, log1s[0])

            if league_mode:
                hr_h, log1h, _ = model.apply(hist_params, hr, obs1[None, :, :], dc[None, :])
                a1h, _, _ = sample_actions_and_logp(k1h, log1h[0])
                a1k, uk, aimk = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
                a1hy, uhy, aimhy = jax.vmap(lambda s: hybrid_cheat_bot_action(s, 1))(st)
                a1sw, usw, aimsw = jax.vmap(lambda s: sweat_bot_action(s, 1))(st)

                a1 = jnp.where(
                    is_self[:, None], a1s,
                    jnp.where(
                        is_hist[:, None], a1h,
                        jnp.where(is_kill[:, None], a1k, jnp.where(is_hyb[:, None], a1hy, a1sw)),
                    ),
                )
                hr_n = jnp.where(is_hist[:, None], hr_h, hr_s)
                u1 = jnp.where(is_kill, uk, jnp.where(is_hyb, uhy, jnp.where(is_sweat, usw, False)))
                aim1 = jnp.where(is_kill[:, None], aimk, jnp.where(is_hyb[:, None], aimhy, jnp.where(is_sweat[:, None], aimsw, 0.0)))
            else:
                a1, hr_n = a1s, hr_s
                u1 = jnp.zeros(num_envs, dtype=jnp.bool_)
                aim1 = jnp.zeros((num_envs, 2), dtype=jnp.float32)

            st_n, m = jax.vmap(step_env)(
                st, jnp.stack([a0, a1], 1),
                jnp.stack([jnp.zeros(num_envs, dtype=jnp.bool_), u1], 1),
                jnp.stack([jnp.zeros((num_envs, 2), dtype=jnp.float32), aim1], 1),
            )
            rew = jax.vmap(lambda s_, m_: compute_stage2_reward(s_, m_, 0, shaping_w, sparse_only=sparse_only))(st_n, m)
            nd = st_n.done
            hist_done = nd & is_hist
            hist_win = hist_done & (st_n.winner == 0)

            kx, kz, ky = jax.random.split(kr, 3)
            jx = jax.random.uniform(kx, (num_envs, 2), minval=-0.45, maxval=0.45)
            jz = jax.random.uniform(kz, (num_envs, 2), minval=-0.45, maxval=0.45)
            jy = jax.random.uniform(ky, (num_envs, 2), minval=-10.0, maxval=10.0)
            st_o = jax.tree.map(lambda a, b: jnp.where(nd.reshape((-1,) + (1,) * (b.ndim - 1)), a[None, ...], b), fresh_one, st_n)
            st_o = st_o._replace(players=st_o.players._replace(
                x=jnp.where(nd[:, None], st_o.players.x + jx, st_o.players.x),
                z=jnp.where(nd[:, None], st_o.players.z + jz, st_o.players.z),
                yaw=jnp.where(nd[:, None], ((st_o.players.yaw + jy + 180.0) % 360.0) - 180.0, st_o.players.yaw),
            ))
            tr = Transition(obs=obs0, done=dc, action=a0, log_prob=lp0, value=val0[0], reward=rew, next_done=nd)
            return (st_o, hb_n, hr_n, nd, key), (tr, jnp.sum(hist_win), jnp.sum(hist_done))

        (st_e, hb_e, hr_e, d_e, _), (traj, h_wins, h_dones) = jax.lax.scan(
            step_fn, (states, h_blue, h_red, d_prev, rng), None, length=rollout_len
        )
        obs_l = jax.vmap(get_obs)(st_e)[:, 0, :]
        _, _, lv = model.apply(params, hb_e, obs_l[None, :, :], d_e[None, :])
        return st_e, hb_e, hr_e, d_e, traj, lv[0], jnp.sum(h_wins), jnp.sum(h_dones)

    return init_s2, collect_s2


def run_4primitive_dagger_bc(
    model: BridgeActorCritic,
    params,
    eval_vs_bot,
    eval_void_bridging,
    rng: jax.Array,
    max_bc_steps: int = 260,
    num_envs: int = 512,
    smoke: bool = False,
):
    """Arm C Strengthened 4-Primitive Transition-Weighted Synthetic DAgger-BC (zero external datasets):
      - 35% 45-degree Ninja speed-bridging over 20-block void gap
      - 20% Block-stop vs rushing Killaura + Mid-air side-wall clutching onto y=82..92 bridge pillar
      - 45% Full 1v1 Bridge micro-controller (staircase overhead bypass, Ninja skybridge, pickaxe, W-tap, bow)
    Upweights critical motor transitions by 5x until >80% solo 20b crossing at >3.0 b/s AND >20% Killaura WR.
    """
    n_bridge = int(num_envs * 0.35)
    n_tac = int(num_envs * 0.20)
    n_match = num_envs - n_bridge - n_tac
    n_m_kill = int(n_match * 0.70)
    seq_len = 64 if smoke else 128
    bc_epochs = 2 if smoke else 4

    bc_sched = optax.cosine_decay_schedule(init_value=1.2e-3, decay_steps=max(max_bc_steps * bc_epochs * 4, 1), alpha=0.1)
    tx_bc = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(bc_sched))
    opt_bc = tx_bc.init(params)

    kb0, kt0, km0 = jax.random.split(rng, 3)
    st_b = jax.vmap(lambda k: reset_solo_drill(k, jnp.int32(0), jnp.int32(20)))(jax.random.split(kb0, n_bridge))
    st_b = st_b._replace(players=st_b.players._replace(
        z=st_b.players.z.at[:, 0].set(-20.8),
        yaw=jnp.where(jnp.arange(n_bridge)[:, None] < (n_bridge // 2), 0.0, st_b.players.yaw),
        pitch=jnp.where(jnp.arange(n_bridge)[:, None] < (n_bridge // 2), 0.0, st_b.players.pitch),
        slot=st_b.players.slot.at[:, 0].set(SLOT_BLOCKS),
    ))
    st_t = jax.vmap(lambda k: reset_solo_drill(k, jnp.int32(2), jnp.int32(20)))(jax.random.split(kt0, n_tac))
    st_m = jax.vmap(lambda _: reset_match(cage_ticks=15, max_ticks=3000))(jnp.arange(n_match))
    kx, kz, ky = jax.random.split(km0, 3)
    st_m = st_m._replace(players=st_m.players._replace(
        x=st_m.players.x + jax.random.uniform(kx, (n_match, 2), minval=-0.45, maxval=0.45),
        z=st_m.players.z + jax.random.uniform(kz, (n_match, 2), minval=-0.45, maxval=0.45),
        yaw=((st_m.players.yaw + jax.random.uniform(ky, (n_match, 2), minval=-10.0, maxval=10.0) + 180.0) % 360.0) - 180.0,
    ))
    h_bc = jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32)
    h_roll = jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32)
    is_kill_m = jnp.arange(n_match) < n_m_kill

    @jax.jit
    def collect_bc(par, st_b_in, st_t_in, st_m_in, h_roll_in, dag_p: jnp.ndarray, key):
        fresh_m = reset_match(cage_ticks=15, max_ticks=3000)

        def step_bridge(carry, _):
            st, hr, k = carry
            k, kr, kd = jax.random.split(k, 3)
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            a_exp = jax.vmap(lambda s: ninja_speed_bridge_action(s, 0))(st)
            hr_n, logits, _ = model.apply(par, hr, obs0[None, :, :], st.done[None, :])
            a0 = jnp.where(jax.random.bernoulli(kd, dag_p, (n_bridge,))[:, None], greedy_actions(logits[0]), a_exp)
            a1 = jnp.zeros_like(a0).at[:, 8].set(5).at[:, 9].set(4)
            st_n, _ = jax.vmap(step_env)(st, jnp.stack([a0, a1], 1))
            crit = (a_exp[:, 3] != st.players.sneaking[:, 0].astype(jnp.int32)) | (a_exp[:, 7] == 1) | (a_exp[:, 8] != 5) | (a_exp[:, 9] != 4)
            wt = jnp.where(crit, 5.0, 1.0).astype(jnp.float32)
            rst = st_n.done | (st_n.players.z[:, 0] >= 1.0) | (st_n.players.y[:, 0] < 87.0)
            fb = jax.vmap(lambda k_: reset_solo_drill(k_, jnp.int32(0), jnp.int32(20)))(jax.random.split(kr, n_bridge))
            fb = fb._replace(players=fb.players._replace(
                z=fb.players.z.at[:, 0].set(-20.8),
                yaw=jnp.where(jnp.arange(n_bridge)[:, None] < (n_bridge // 2), 0.0, fb.players.yaw),
                pitch=jnp.where(jnp.arange(n_bridge)[:, None] < (n_bridge // 2), 0.0, fb.players.pitch),
                slot=fb.players.slot.at[:, 0].set(SLOT_BLOCKS),
            ))
            st_o = jax.tree.map(lambda a, b: jnp.where(rst.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), fb, st_n)
            return (st_o, jnp.where(rst[:, None], 0.0, hr_n), k), (obs0, a_exp, st.done, wt)

        def step_tac(carry, _):
            st, hr, k = carry
            k, kr, kd = jax.random.split(k, 3)
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            a_exp = jax.vmap(lambda s: tactical_block_stop_and_clutch_action(s, 0))(st)
            hr_n, logits, _ = model.apply(par, hr, obs0[None, :, :], st.done[None, :])
            a0 = jnp.where(jax.random.bernoulli(kd, dag_p, (n_tac,))[:, None], greedy_actions(logits[0]), a_exp)
            a1k, uk, aimk = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
            a1i = jnp.zeros_like(a0).at[:, 8].set(5).at[:, 9].set(4)
            act_opp = ~st.players.clutch_active[:, 0]
            a1 = jnp.where(act_opp[:, None], a1k, a1i)
            u1 = jnp.where(act_opp, uk, False)
            aim1 = jnp.where(act_opp[:, None], aimk, 0.0)
            st_n, _ = jax.vmap(step_env)(st, jnp.stack([a0, a1], 1), jnp.stack([jnp.zeros(n_tac, dtype=jnp.bool_), u1], 1), jnp.stack([jnp.zeros((n_tac, 2), dtype=jnp.float32), aim1], 1))
            wt = jnp.where((a_exp[:, 7] == 1) | (a_exp[:, 8] != 5) | (a_exp[:, 9] != 4), 5.0, 1.0).astype(jnp.float32)
            ft = jax.vmap(lambda k_: reset_solo_drill(k_, jnp.int32(2), jnp.int32(20)))(jax.random.split(kr, n_tac))
            st_o = jax.tree.map(lambda a, b: jnp.where(st_n.done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), ft, st_n)
            return (st_o, jnp.where(st_n.done[:, None], 0.0, hr_n), k), (obs0, a_exp, st.done, wt)

        def step_match(carry, _):
            st, hr, k = carry
            k, kd = jax.random.split(k)
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            a_exp = jax.vmap(lambda s: bridge_micro_controller_action(s, 0))(st)
            hr_n, logits, _ = model.apply(par, hr, obs0[None, :, :], st.done[None, :])
            a0 = jnp.where(jax.random.bernoulli(kd, dag_p, (n_match,))[:, None], greedy_actions(logits[0]), a_exp)
            a1k, uk, aimk = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
            a1s, us, aims = jax.vmap(lambda s: sweat_bot_action(s, 1))(st)
            a1 = jnp.where(is_kill_m[:, None], a1k, a1s)
            u1 = jnp.where(is_kill_m, uk, us)
            aim1 = jnp.where(is_kill_m[:, None], aimk, aims)
            st_n, _ = jax.vmap(step_env)(st, jnp.stack([a0, a1], 1), jnp.stack([jnp.zeros(n_match, dtype=jnp.bool_), u1], 1), jnp.stack([jnp.zeros((n_match, 2), dtype=jnp.float32), aim1], 1))
            crit = (a_exp[:, 3] != st.players.sneaking[:, 0].astype(jnp.int32)) | (a_exp[:, 5] != st.players.slot[:, 0]) | (a_exp[:, 4] == 1) | (a_exp[:, 6] == 1) | (a_exp[:, 7] == 1)
            wt = jnp.where(crit, 4.5, 1.0).astype(jnp.float32)
            st_o = jax.tree.map(lambda a, b: jnp.where(st_n.done.reshape((-1,) + (1,) * (b.ndim - 1)), a[None, ...], b), fresh_m, st_n)
            return (st_o, jnp.where(st_n.done[:, None], 0.0, hr_n), k), (obs0, a_exp, st.done, wt)

        kb, kt, km = jax.random.split(key, 3)
        (sb, hb, _), (ob, ab, db, wb) = jax.lax.scan(step_bridge, (st_b_in, h_roll_in[:n_bridge], kb), None, length=seq_len)
        (st_, ht, _), (ot, at, dt, wt) = jax.lax.scan(step_tac, (st_t_in, h_roll_in[n_bridge:n_bridge + n_tac], kt), None, length=seq_len)
        (sm, hm, _), (om, am, dm, wm) = jax.lax.scan(step_match, (st_m_in, h_roll_in[n_bridge + n_tac:], km), None, length=seq_len)
        return (
            sb, st_, sm, jnp.concatenate([hb, ht, hm], 0),
            jnp.concatenate([ob, ot, om], 1), jnp.concatenate([ab, at, am], 1),
            jnp.concatenate([db, dt, dm], 1), jnp.concatenate([wb, wt, wm], 1),
        )

    @jax.jit
    def bc_upd(par, opt_s, h_in, obs, act, done, wt):
        wt_n = wt / (jnp.mean(wt) + 1e-6)
        B_bc = obs.shape[1]
        n_bc_mb = 4
        mb_sz = B_bc // n_bc_mb

        def ep(carry, _):
            p, o = carry

            def mb_step(mc, m_idx):
                pm, om = mc
                sl = m_idx * mb_sz
                mh = jax.lax.dynamic_slice(h_in, (sl, 0), (mb_sz, GRU_HIDDEN_DIM))
                mo = jax.lax.dynamic_slice(obs, (0, sl, 0), (obs.shape[0], mb_sz, obs.shape[2]))
                ma = jax.lax.dynamic_slice(act, (0, sl, 0), (act.shape[0], mb_sz, act.shape[2]))
                md = jax.lax.dynamic_slice(done, (0, sl), (done.shape[0], mb_sz))
                mw = jax.lax.dynamic_slice(wt_n, (0, sl), (wt_n.shape[0], mb_sz))

                def loss_fn(p_):
                    hn, logits, _ = model.apply(p_, mh, mo, md)
                    loss = 0.0
                    for i, hl in enumerate(split_logits(logits)):
                        lp = jax.nn.log_softmax(hl, axis=-1)
                        nll = -jnp.take_along_axis(lp, ma[..., i:i + 1], axis=-1)[..., 0]
                        loss = loss + jnp.mean(nll * mw)
                    return loss, hn

                (loss, ho), grads = jax.value_and_grad(loss_fn, has_aux=True)(pm)
                up, om_n = tx_bc.update(grads, om, pm)
                return (optax.apply_updates(pm, up), om_n), (loss, ho)

            (p_n, o_n), (ls_m, hs_m) = jax.lax.scan(mb_step, (p, o), jnp.arange(n_bc_mb))
            h_full = hs_m.reshape((B_bc, GRU_HIDDEN_DIM))
            return (p_n, o_n), (jnp.mean(ls_m), h_full)

        (pn, on), (ls, hs) = jax.lax.scan(ep, (par, opt_s), None, length=bc_epochs)
        return pn, on, hs[-1], ls[-1]

    best_par, best_sc = params, -1.0
    check_every = max(1, max_bc_steps // 4)
    for step in range(max_bc_steps):
        rng, k = jax.random.split(rng)
        dag_p = jnp.float32(0.0 if step < 30 else min(0.70, (step - 30) / 120.0))
        st_b, st_t, st_m, h_roll, obs, act, done, wt = collect_bc(params, st_b, st_t, st_m, h_roll, dag_p, k)
        params, opt_bc, h_bc, loss = bc_upd(params, opt_bc, h_bc, obs, act, done, wt)
        if (step + 1) % check_every == 0 or step == max_bc_steps - 1:
            b_out = eval_void_bridging(params, jnp.int32(20))
            k_out = eval_vs_bot(params, "killaura", jax.random.PRNGKey(555 + step))
            ks = summarize_eval_arrays(k_out[0], k_out[1], k_out[3], b_out, gap_len=20.0)
            sc = ks["solo_cross_rate"] + (ks["solo_bridge_bps"] / 4.0) + 2.5 * ks["win_rate"]
            if sc > best_sc:
                best_sc, best_par = sc, params
            log(f"  [BC {step+1}/{max_bc_steps}] loss={float(loss):.3f} | 20b={ks['solo_cross_rate']*100:.0f}%@{ks['solo_bridge_bps']:.2f}b/s | Kill WR={ks['win_rate']*100:.1f}%")
            if not smoke and ks["solo_cross_rate"] >= 0.80 and ks["solo_bridge_bps"] >= 3.0 and ks["win_rate"] >= 0.20:
                log("  >>> 4-Primitive BC readiness gates PASSED (>80% cross @ >3.0 b/s AND >20% Killaura WR)!")
                best_par = params
                break
    return best_par


def benchmark_upgraded_arch(smoke: bool = False):
    """Step 1: Fast throughput verification at B=1024, T=128 (~3.5x more PPO updates/hr than B=4096)."""
    candidates = (256,) if smoke else (1024,)
    T = 32 if smoke else 128
    best = None
    for B in candidates:
        try:
            n_mb = 4 if smoke else 8
            rng = jax.random.PRNGKey(0)
            model, params, tx, opt_state = init_policy(rng, lr=3e-4, total_updates=500)
            p_cnt = count_params(params)
            upd_fn = make_ppo_update_fn(model, tx, num_minibatches=n_mb, update_epochs=2 if smoke else 4, ent_coef=0.0012, use_bc_kl=False)
            init_s2, collect_s2 = make_pfsp_stage2_fn(model, B, T, sparse_only=False, league_mode=True)
            st, hb, hr, d = init_s2(jax.random.PRNGKey(1))

            c0 = time.perf_counter()
            h0 = hb
            st, hb, hr, d, tr, lv, _, _ = collect_s2(params, params, st, hb, hr, d, jnp.float32(0.5), jnp.bool_(False), jax.random.PRNGKey(2))
            params, opt_state, _ = upd_fn(params, opt_state, h0, tr, lv, jax.random.PRNGKey(3))
            jax.block_until_ready(lv)
            comp_s = time.perf_counter() - c0

            iters = 2 if smoke else 4
            t0 = time.perf_counter()
            for i in range(iters):
                h0 = hb
                st, hb, hr, d, tr, lv, _, _ = collect_s2(params, params, st, hb, hr, d, jnp.float32(0.5), jnp.bool_(False), jax.random.PRNGKey(10 + i))
                params, opt_state, _ = upd_fn(params, opt_state, h0, tr, lv, jax.random.PRNGKey(20 + i))
            jax.block_until_ready(lv)
            dt = time.perf_counter() - t0
            train_sps = (iters * B * T) / dt

            t1 = time.perf_counter()
            for i in range(iters):
                st, hb, hr, d, tr, lv, _, _ = collect_s2(params, params, st, hb, hr, d, jnp.float32(0.5), jnp.bool_(False), jax.random.PRNGKey(50 + i))
            jax.block_until_ready(lv)
            roll_sps = (iters * B * T) / (time.perf_counter() - t1)

            info = {
                "best_B": B, "T": T, "num_minibatches": n_mb, "param_count": p_cnt,
                "compile_s": round(comp_s, 1), "sec_per_update": round(dt / iters, 2),
                "train_steps_per_sec": round(train_sps, 1), "rollout_steps_per_sec": round(roll_sps, 1),
            }
            log(f"[Bench] B={B}, T={T}, params={p_cnt:,} | compile={comp_s:.1f}s | rollout={roll_sps:,.0f} sps | full-PPO={train_sps:,.0f} sps ({dt/iters:.2f}s/upd)")
            if best is None or train_sps > best["train_steps_per_sec"]:
                best = info
            if not smoke and B == 4096 and train_sps >= 120_000:
                break  # B=4096 succeeded cleanly at high throughput; no need to spend extra compile time!
        except Exception as e:
            log(f"[Bench] B={B} failed ({e}); falling back...")
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    smoke = args.smoke_test

    t0 = time.perf_counter()
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints/archive", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("exports", exist_ok=True)

    status = {
        "mode": "smoke_test" if smoke else "full_gpu_orchestrator",
        "stage": "benchmark",
        "devices": [str(d) for d in jax.devices()],
        "budget_sec": TOTAL_BUDGET_SEC,
        "reserve_eval_sec": RESERVE_EVAL_SEC,
        "arms_progress": {},
        "best_checkpoints": {},
        "errors": [],
    }
    write_status(status, t0)
    log(f"=== Starting GPU Orchestrator ({status['mode']}) | devices={status['devices']} ===")

    # ------------------------------------------------------------------
    # Step 1: Architecture Throughput Re-Benchmark & Dynamic Budget Plan
    # ------------------------------------------------------------------
    bench = benchmark_upgraded_arch(smoke=smoke)
    B = bench["best_B"]
    T = bench["T"]
    n_mb = bench["num_minibatches"]
    train_sps = max(bench["train_steps_per_sec"], 10_000.0)
    steps_per_upd = B * T
    status["benchmark"] = bench

    # Dynamic step allocation across ~3.6 hours of training (accounting for ~15% eval/BC overhead)
    train_deadline = t0 + (TOTAL_BUDGET_SEC - RESERVE_EVAL_SEC)
    avail_train_sec = max(30.0, train_deadline - time.perf_counter())
    eff_total_steps = avail_train_sec * train_sps * 0.80

    if smoke:
        arm_plan = {
            "arm_a": [B * T * 2],
            "arm_b": [B * T * 4],
            "arm_c": [B * T * 4],
        }
        eval_matches_periodic = 8
        eval_ticks_periodic = 240
        archive_every = B * T * 2
        bc_steps = 3
    else:
        # Allocate ~10% Arm A (3x 30M), ~35% Arm B (3x ~90-120M), ~55% Arm C (Hero + 2 seeds -> ~250M+ updates!)
        arm_a_per = int(min(50_000_000, max(20_000_000, (eff_total_steps * 0.10) / 3.0)))
        arm_b_per = int(min(200_000_000, max(60_000_000, (eff_total_steps * 0.35) / 3.0)))
        arm_c_tot = eff_total_steps * 0.55
        arm_c_hero = int(min(400_000_000, max(120_000_000, arm_c_tot * 0.55)))
        arm_c_side = int(min(200_000_000, max(60_000_000, arm_c_tot * 0.225)))
        arm_plan = {
            "arm_a": [arm_a_per, arm_a_per, arm_a_per],
            "arm_b": [arm_b_per, arm_b_per, arm_b_per],
            "arm_c": [arm_c_hero, arm_c_side, arm_c_side],
        }
        eval_matches_periodic = 128
        eval_ticks_periodic = 3600
        archive_every = 20_000_000
        bc_steps = 220

    status["arm_step_plan"] = arm_plan
    log(f"Dynamic step plan (eff_total={eff_total_steps/1e6:.0f}M): A={[s//1_000_000 for s in arm_plan['arm_a']]}M | B={[s//1_000_000 for s in arm_plan['arm_b']]}M | C={[s//1_000_000 for s in arm_plan['arm_c']]}M")
    write_status(status, t0)

    # Shared model & periodic evaluator
    model = BridgeActorCritic(GRU_HIDDEN_DIM)
    eval_vs_bot, eval_void_bridging = make_evaluator(
        model, num_matches=eval_matches_periodic, eval_max_ticks=eval_ticks_periodic, eval_cage_ticks=15,
    )
    init_s1, collect_s1 = make_4drill_stage1_fn(model, B, T)
    init_s2_sparse, collect_s2_sparse = make_pfsp_stage2_fn(model, B, T, sparse_only=True, league_mode=False)
    init_s2_league_dense, collect_s2_league_dense = make_pfsp_stage2_fn(model, B, T, sparse_only=False, league_mode=True)
    init_s2_league_sparse, collect_s2_league_sparse = make_pfsp_stage2_fn(model, B, T, sparse_only=True, league_mode=True)

    all_logs = {"arm_a": [], "arm_b": [], "arm_c": []}
    best_per_arm = {}   # arm -> (score, ckpt_path)
    archive_entries = []  # [{"name": ..., "arm": ..., "seed": ..., "steps_m": ..., "path": ...}]

    def eval_checkpoint(arm: str, seed_idx: int, stage_lbl: str, params, step_cnt: int):
        k_r, s_r, h_r = jax.random.split(jax.random.PRNGKey(step_cnt + seed_idx * 997 + 13), 3)
        k_o = eval_vs_bot(params, "killaura", k_r)
        s_o = eval_vs_bot(params, "sweat", s_r)
        h_o = eval_vs_bot(params, "hybrid", h_r)
        b_o = eval_void_bridging(params, jnp.int32(20))
        jax.block_until_ready(h_o[0])
        ks = summarize_eval_arrays(k_o[0], k_o[1], k_o[3], b_o, gap_len=20.0)
        ss = summarize_eval_arrays(s_o[0], s_o[1], s_o[3], b_o, gap_len=20.0)
        hs = summarize_eval_arrays(h_o[0], h_o[1], h_o[3], b_o, gap_len=20.0)
        comb = 0.40 * ks["win_rate"] + 0.25 * ss["win_rate"] + 0.35 * hs["win_rate"]
        rec = {
            "arm": arm, "seed": seed_idx, "stage": stage_lbl, "env_steps": int(step_cnt),
            "wall_sec": round(time.perf_counter() - t0, 1),
            "killaura_wr": ks["win_rate"], "killaura_gd": ks["goal_diff"],
            "sweat_wr": ss["win_rate"], "sweat_gd": ss["goal_diff"],
            "hybrid_wr": hs["win_rate"], "hybrid_gd": hs["goal_diff"],
            "combined_wr": comb,
            "solo_bridge_bps": ks["solo_bridge_bps"], "solo_cross_rate": ks["solo_cross_rate"],
            "match_bridge_bps": ks["match_bridge_bps"], "yaw_45_ratio": ks["yaw_45_ratio"],
            "wtap_ratio": ks["wtap_ratio"], "clutch_save_rate": ks["clutch_save_rate"],
            "side_wall_clutch_saves": ks["side_wall_clutch_saves"],
            "block_stop_rate": ks["block_stop_rate"], "staircase_bypass_rate": ks["staircase_bypass_rate"],
            "hippo_blocks": ks["hippo_blocks_per_match"], "pickaxe_breaks": ks["pickaxe_breaks_per_match"],
            "bow_hit_rate": ks["bow_hit_rate"], "bypass_goal_rate": ks["bypass_goal_rate"],
        }
        all_logs[arm].append(rec)
        with open(f"results/gpu_orch_{arm}_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(
            f"[{arm.upper()} s{seed_idx} | {stage_lbl:9s} | {step_cnt/1e6:6.1f}M] "
            f"Kill={ks['win_rate']*100:5.1f}% | Sweat={ss['win_rate']*100:5.1f}% | Hyb={hs['win_rate']*100:5.1f}% | "
            f"20b={ks['solo_cross_rate']*100:3.0f}%@{ks['solo_bridge_bps']:.2f}b/s | "
            f"Wtap={ks['wtap_ratio']*100:3.0f}% | Stop={ks['block_stop_rate']*100:3.0f}% | Stair={ks['staircase_bypass_rate']*100:3.0f}%"
        )
        prev_best = best_per_arm.get(arm, (-1.0, ""))[0]
        if comb > prev_best or arm not in best_per_arm:
            bpath = f"checkpoints/{arm}_orch_best.pkl"
            save_ckpt(bpath, params, rec)
            best_per_arm[arm] = (comb, bpath)
            status["best_checkpoints"][arm] = {"path": bpath, "combined_wr": round(comb, 4), "killaura_wr": round(ks["win_rate"], 4), "hybrid_wr": round(hs["win_rate"], 4), "steps_m": round(step_cnt / 1e6, 1)}
        return rec

    # Clear old orchestrator logs on fresh run
    for a in ("arm_a", "arm_b", "arm_c"):
        lp = f"results/gpu_orch_{a}_log.jsonl"
        if os.path.exists(lp):
            os.remove(lp)

    # ------------------------------------------------------------------
    # Step 2: Multi-Seed Training Order: Arm C Hero -> Arm B s0 -> Arm A s0 -> Remaining Seeds
    # (Guarantees all 3 arms have strong trained seeds even if budget tightens!)
    # ------------------------------------------------------------------
    schedule_queue = []
    max_seeds = max(len(v) for v in arm_plan.values())
    for s_idx in range(max_seeds):
        for arm in ("arm_c", "arm_b", "arm_a"):
            if s_idx < len(arm_plan[arm]):
                schedule_queue.append((arm, s_idx, arm_plan[arm][s_idx]))

    # Compute exact per-run time slices proportional to planned steps so every scheduled run gets fair compute
    total_planned_steps = sum(st for _, _, st in schedule_queue)

    for arm, seed_idx, target_steps in schedule_queue:
        if not smoke and time.perf_counter() >= train_deadline:
            log("Reached training deadline; transitioning cleanly to reserved Eval & Figures window.")
            break
        try:
            run_start = time.perf_counter()
            rem_train = max(10.0, train_deadline - run_start)
            rem_steps_queue = sum(st for a_, s_, st in schedule_queue[schedule_queue.index((arm, seed_idx, target_steps)):])
            run_time_cap = rem_train * (target_steps / max(rem_steps_queue, 1)) if not smoke else 120.0
            run_deadline = min(train_deadline, run_start + run_time_cap * 1.15) if not smoke else (run_start + 120.0)

            status["stage"] = f"train_{arm}_seed{seed_idx}"
            write_status(status, t0)
            log(f"\n--- Starting {arm.upper()} Seed {seed_idx} (target={target_steps/1e6:.1f}M steps, slice={run_time_cap/60:.1f} min) ---")

            rng = jax.random.PRNGKey(1000 + seed_idx * 137 + {"arm_a": 1, "arm_b": 2, "arm_c": 3}[arm])
            total_updates = max(1, target_steps // steps_per_upd)
            _, params, tx, opt_state = init_policy(rng, lr=3e-4, total_updates=total_updates)
            env_steps = 0
            bc_params = None

            # Stage 1 (Arm B 4-Drill Progressive Autocurriculum) OR 4-Primitive DAgger-BC (Arm C)
            if arm == "arm_b":
                s1_updates = max(1, int(total_updates * 0.40))
                s2_updates = max(1, total_updates - s1_updates)
                upd_s1 = make_ppo_update_fn(model, tx, num_minibatches=n_mb, update_epochs=2 if smoke else 4, ent_coef=0.0012, use_bc_kl=False)
                gap_sched = [1, 2, 3, 6, 12, 20]
                g_idx = 0
                cur_gap = gap_sched[g_idx]
                rng, ki1 = jax.random.split(rng)
                s1_st, s1_h, s1_d = init_s1(ki1, jnp.int32(cur_gap))
                s1_eval_every = max(1, s1_updates // 4)
                for u in range(s1_updates):
                    if not smoke and time.perf_counter() >= run_deadline:
                        break
                    rng, kc, ku = jax.random.split(rng, 3)
                    h0 = s1_h
                    s1_st, s1_h, s1_d, tr, lv = collect_s1(params, s1_st, s1_h, s1_d, jnp.int32(cur_gap), kc)
                    params, opt_state, aux = upd_s1(params, opt_state, h0, tr, lv, ku)
                    env_steps += steps_per_upd
                    if (u + 1) % 8 == 0:
                        b_chk = eval_void_bridging(params, jnp.int32(cur_gap))
                        ct, fl, _, vb, _, _, _ = [np.asarray(x) for x in b_chk]
                        min_b = 0 if cur_gap == 1 else max(cur_gap - 2, 1)
                        cr = float(np.mean((ct > 0) & (~fl) & (vb >= min_b)))
                        if cr >= 0.65 and g_idx < len(gap_sched) - 1:
                            g_idx += 1
                            cur_gap = gap_sched[g_idx]
                            rng, kng = jax.random.split(rng)
                            s1_st, s1_h, s1_d = init_s1(kng, jnp.int32(cur_gap))
                            log(f"  >>> Arm B s{seed_idx} Progressive Gap -> {cur_gap} blocks (cross={cr*100:.0f}%) at {env_steps/1e6:.1f}M")
                    if (u + 1) % s1_eval_every == 0 or u == s1_updates - 1:
                        eval_checkpoint(arm, seed_idx, f"s1_g{cur_gap}", params, env_steps)
                _, _, tx, opt_state = init_policy(rng, lr=2.5e-4, total_updates=s2_updates)

            elif arm == "arm_c":
                s2_updates = total_updates
                warm_path = "checkpoints/arm_c_seed0_ninja_warmstart.pkl"
                if (not smoke) and seed_idx == 0 and os.path.exists(warm_path):
                    log(f"  >>> Warm-starting Arm C Hero Seed 0 from verified 100%@3.33b/s Ninja checkpoint ({warm_path})")
                    params, _ = load_ckpt(warm_path)
                else:
                    rng, kbc = jax.random.split(rng)
                    params = run_4primitive_dagger_bc(
                        model, params, eval_vs_bot, eval_void_bridging, kbc,
                        max_bc_steps=bc_steps, num_envs=min(B, 512), smoke=smoke,
                    )
                bc_params = params
                eval_checkpoint(arm, seed_idx, "bc_init", params, 0)
                _, _, tx, opt_state = init_policy(rng, lr=1.5e-4, total_updates=s2_updates)
            else:
                s2_updates = total_updates

            # Stage 2: Pure-Sparse Boss-Anchored PFSP (Arm C), Annealed Boss-Anchored PFSP (Arm B), or Naive Sparse (Arm A)
            use_bc_kl = (arm == "arm_c" and bc_params is not None)
            upd_s2 = make_ppo_update_fn(model, tx, num_minibatches=n_mb, update_epochs=2 if smoke else 4, ent_coef=0.0012, use_bc_kl=use_bc_kl)
            if arm == "arm_a":
                init_s2, collect_s2 = init_s2_sparse, collect_s2_sparse
            elif arm == "arm_c":
                init_s2, collect_s2 = init_s2_league_sparse, collect_s2_league_sparse
            else:
                init_s2, collect_s2 = init_s2_league_dense, collect_s2_league_dense
            rng, ki2 = jax.random.split(rng)
            s2_st, hb, hr, dp = init_s2(ki2)

            pfsp_pool = [{"params": params, "wins": 1.0, "games": 2.0, "peak": True}]
            cur_h_idx = 0
            best_seed_comb = -1.0
            eval_every_u = max(1, int((12_000_000 if not smoke else steps_per_upd * 2) // steps_per_upd))
            hist_add_u = max(1, s2_updates // 20)
            next_archive_step = archive_every

            for u in range(s2_updates):
                if not smoke and time.perf_counter() >= run_deadline:
                    log(f"  [{arm.upper()} s{seed_idx}] Reached time slice at {env_steps/1e6:.1f}M steps.")
                    break
                rng, kc, ku = jax.random.split(rng, 3)
                prog = u / max(s2_updates - 1, 1)
                if arm == "arm_a":
                    sh_w, kl_w = jnp.float32(0.0), jnp.float32(0.0)
                elif arm == "arm_c":
                    # Pure sparse goal+win reward from step 1 (zero melee-farming trap!) + gentle BC-KL over first 15%
                    kl_w = jnp.float32(max(0.0, 0.04 * (1.0 - (1.0 / 0.15) * prog)))
                    sh_w = jnp.float32(0.0)
                else:
                    kl_w = jnp.float32(0.0)
                    sh_w = jnp.float32(max(0.0, 0.8 * (1.0 - 2.0 * prog)))
                late_hyb = jnp.bool_(prog >= 0.45)

                if arm != "arm_a" and u > 0 and (u % hist_add_u == 0):
                    pfsp_pool.append({"params": params, "wins": 1.0, "games": 2.0, "peak": False})
                    if len(pfsp_pool) > 16:
                        non_p = [i for i, x in enumerate(pfsp_pool) if not x["peak"]]
                        pfsp_pool.pop(non_p[0] if non_p else 0)
                if arm != "arm_a" and (u % 4 == 0):
                    wrs = np.array([x["wins"] / max(x["games"], 1.0) for x in pfsp_pool])
                    w = (1.0 - wrs + 0.05) ** 2
                    cur_h_idx = int(np.random.choice(len(pfsp_pool), p=w / np.sum(w)))

                h0 = hb
                s2_st, hb, hr, dp, tr, lv, hw, hd = collect_s2(params, pfsp_pool[cur_h_idx]["params"], s2_st, hb, hr, dp, sh_w, late_hyb, kc)
                if arm != "arm_a" and float(hd) > 0:
                    pfsp_pool[cur_h_idx]["wins"] += float(hw)
                    pfsp_pool[cur_h_idx]["games"] += float(hd)
                params, opt_state, aux = upd_s2(params, opt_state, h0, tr, lv, ku, bc_params, kl_w)
                env_steps += steps_per_upd

                if (u + 1) % eval_every_u == 0 or u == s2_updates - 1:
                    rec = eval_checkpoint(arm, seed_idx, "stage2", params, env_steps)
                    if rec["combined_wr"] > best_seed_comb:
                        best_seed_comb = rec["combined_wr"]
                        if arm != "arm_a" and best_seed_comb > 0.15:
                            pfsp_pool.append({"params": params, "wins": 1.0, "games": 2.0, "peak": True})
                    status["arms_progress"][f"{arm}_s{seed_idx}"] = {
                        "env_steps": env_steps, "killaura_wr": round(rec["killaura_wr"], 4),
                        "sweat_wr": round(rec["sweat_wr"], 4), "hybrid_wr": round(rec["hybrid_wr"], 4),
                        "solo_bridge_bps": round(rec["solo_bridge_bps"], 2),
                    }
                    write_status(status, t0)

                if env_steps >= next_archive_step:
                    sm = round(env_steps / 1e6, 1)
                    apath = f"checkpoints/archive/{arm}_s{seed_idx}_{int(round(sm))}M.pkl"
                    save_ckpt(apath, params, {"arm": arm, "seed": seed_idx, "steps_m": sm})
                    if seed_idx == 0 and arm == "arm_c":
                        archive_entries.append({"name": f"ArmC-{int(round(sm))}M", "arm": arm, "seed": seed_idx, "steps_m": sm, "path": apath})
                    next_archive_step += archive_every

            log(f"--- Completed {arm.upper()} Seed {seed_idx} ({env_steps/1e6:.1f}M steps in {(time.perf_counter()-run_start)/60:.1f} min) ---")
        except Exception as e:
            err = f"Error in {arm}_s{seed_idx}: {e}"
            log(err)
            traceback.print_exc()
            status["errors"].append(err)
            write_status(status, t0)

    # ------------------------------------------------------------------
    # Step 3: Gate 3 Final 500-Match Verification (Official 100-Tick Cages, All 3 Bosses)
    # ------------------------------------------------------------------
    status["stage"] = "gate3_500m_eval"
    write_status(status, t0)
    eval_summary = {}
    champ_arm, champ_score, champ_params = None, -1.0, None
    try:
        n_g3 = 16 if smoke else 500
        g3_ticks = 300 if smoke else 5400
        g3_cage = 15 if smoke else EVAL_CAGE_TICKS
        log(f"\n=== Step 3: Gate 3 Verification ({n_g3} matches, {g3_cage}-tick cages, all 3 bosses) ===")
        ev_g3, ev_br_g3 = make_evaluator(model, num_matches=n_g3, eval_max_ticks=g3_ticks, eval_cage_ticks=g3_cage)
        for arm in ("arm_a", "arm_b", "arm_c"):
            bpath = f"checkpoints/{arm}_orch_best.pkl"
            if not os.path.exists(bpath):
                continue
            par, meta = load_ckpt(bpath)
            b_out = ev_br_g3(par, jnp.int32(20))
            arm_res = {"num_matches": n_g3, "cage_ticks": g3_cage, "meta": meta}
            for bkind, seed_off in [("killaura", 2025), ("sweat", 2026), ("hybrid", 2027)]:
                out = ev_g3(par, bkind, jax.random.PRNGKey(seed_off))
                jax.block_until_ready(out[0])
                summ = summarize_eval_arrays(out[0], out[1], out[3], b_out, gap_len=20.0)
                summ["win_rate_ci"] = bootstrap_ci(summ["per_match_wins"], n_boot=500 if smoke else 10000)
                summ["goal_diff_ci"] = bootstrap_ci(summ["per_match_goal_diff"], n_boot=500 if smoke else 10000)
                arm_res[bkind] = {k: v for k, v in summ.items() if not k.startswith("per_match_")}
            eval_summary[arm] = arm_res
            sc = 0.5 * arm_res["killaura"]["win_rate"] + 0.5 * arm_res["hybrid"]["win_rate"]
            if sc > champ_score or champ_params is None:
                champ_arm, champ_score, champ_params = arm, sc, par
            log(
                f"  [Gate3 {arm.upper()}] Kill={arm_res['killaura']['win_rate']*100:.1f}% | "
                f"Sweat={arm_res['sweat']['win_rate']*100:.1f}% | Hyb={arm_res['hybrid']['win_rate']*100:.1f}% | "
                f"20b={arm_res['killaura']['solo_bridge_bps']:.2f}b/s ({arm_res['killaura']['solo_cross_rate']*100:.0f}%)"
            )
        with open("results/gate3_eval_summary.json", "w") as f:
            json.dump(eval_summary, f, indent=2)
    except Exception as e:
        log(f"Gate 3 error: {e}")
        traceback.print_exc()
        status["errors"].append(f"gate3: {e}")

    # ------------------------------------------------------------------
    # Step 4: Bradley-Terry / Elo Rating Curve Across Archive + 3 Bosses
    # ------------------------------------------------------------------
    status["stage"] = "elo_archive"
    write_status(status, t0)
    elo_data = {}
    try:
        log("\n=== Step 4: Computing Bradley-Terry Elo Archive & Boss Matrix ===")
        n_elo = 8 if smoke else 64
        elo_ticks = 240 if smoke else 3600
        ev_pvp, ev_bvb = make_policy_vs_policy_eval(model, num_matches=n_elo, eval_max_ticks=elo_ticks, eval_cage_ticks=15)
        ev_vs_b_elo, _ = make_evaluator(model, num_matches=n_elo, eval_max_ticks=elo_ticks, eval_cage_ticks=15)

        boss_names = ["Scripted Sweat-Bot", "Uncapped Killaura-Bot", "Hybrid-Cheat-Bot"]
        boss_keys = ["sweat", "killaura", "hybrid"]
        # Subsample up to 8 evenly spaced Arm C Hero milestones + best Arm A/B/C
        sel_arch = archive_entries[::max(1, len(archive_entries) // 8)][:8]
        extra_best = []
        for arm in ("arm_a", "arm_b", "arm_c"):
            bp = f"checkpoints/{arm}_orch_best.pkl"
            if os.path.exists(bp):
                extra_best.append({"name": f"Best-{arm.upper()}", "arm": arm, "steps_m": status["best_checkpoints"].get(arm, {}).get("steps_m", 0), "path": bp})

        competitors = boss_names + [e["name"] for e in sel_arch] + [e["name"] for e in extra_best]
        ckpts_loaded = [load_ckpt(e["path"])[0] for e in sel_arch] + [load_ckpt(e["path"])[0] for e in extra_best]
        n_c = len(competitors)
        W = np.zeros((n_c, n_c), dtype=np.float64)
        G = np.zeros((n_c, n_c), dtype=np.float64)

        # Boss vs Boss matches
        for i in range(3):
            for j in range(i + 1, 3):
                win = np.asarray(ev_bvb(boss_keys[i], boss_keys[j], jax.random.PRNGKey(300 + i * 10 + j)))
                w_i = float(np.sum(win == 0)) + 0.5 * float(np.sum(win == -1))
                W[i, j] += w_i; W[j, i] += (n_elo - w_i); G[i, j] += n_elo; G[j, i] += n_elo

        # Every policy vs all 3 bosses
        for p_idx, par in enumerate(ckpts_loaded):
            ci = 3 + p_idx
            for bi, bk in enumerate(boss_keys):
                out = ev_vs_b_elo(par, bk, jax.random.PRNGKey(400 + ci * 10 + bi))
                win = np.asarray(out[1])
                w_p = float(np.sum(win == 0)) + 0.5 * float(np.sum(win == -1))
                W[ci, bi] += w_p; W[bi, ci] += (n_elo - w_p); G[ci, bi] += n_elo; G[bi, ci] += n_elo

        # Adjacent archive milestones PvP + Best-Arm-C vs Best-Arm-B
        for p_idx in range(len(ckpts_loaded) - 1):
            ci, cj = 3 + p_idx, 3 + p_idx + 1
            win = np.asarray(ev_pvp(ckpts_loaded[p_idx], ckpts_loaded[p_idx + 1], jax.random.PRNGKey(700 + p_idx)))
            w_i = float(np.sum(win == 0)) + 0.5 * float(np.sum(win == -1))
            W[ci, cj] += w_i; W[cj, ci] += (n_elo - w_i); G[ci, cj] += n_elo; G[cj, ci] += n_elo

        ratings = fit_bradley_terry_elo(competitors, W, G, anchor_name="Scripted Sweat-Bot", anchor_elo=1500.0)
        arm_c_curve = [{"steps_m": e["steps_m"], "name": e["name"], "elo": ratings[e["name"]]} for e in sel_arch]
        elo_data = {"ratings": ratings, "arm_c_curve": arm_c_curve}
        with open("results/elo_archive.json", "w") as f:
            json.dump(elo_data, f, indent=2)
        log("Elo Ratings: " + ", ".join(f"{k}={v:.0f}" for k, v in sorted(ratings.items(), key=lambda x: -x[1])[:6]))
    except Exception as e:
        log(f"Elo error: {e}")
        traceback.print_exc()
        status["errors"].append(f"elo: {e}")

    # ------------------------------------------------------------------
    # Step 5: Bonus Scientific Sweep — Human-Motor vs. Aimbot Phase Boundary
    # ------------------------------------------------------------------
    status["stage"] = "phase_boundary_sweep"
    write_status(status, t0)
    phase_data = {}
    try:
        if champ_params is not None:
            lats_ticks = [0, 2, 4] if smoke else [0, 1, 2, 3, 4]
            cps_caps = [6, 10, 14] if smoke else [6, 8, 10, 12, 14]
            n_pb = 8 if smoke else 200
            pb_ticks = 240 if smoke else 4400
            pb_cage = 15 if smoke else EVAL_CAGE_TICKS
            log(f"\n=== Step 5: Human-Motor Phase Boundary Sweep ({len(cps_caps)}x{len(lats_ticks)} grid x {n_pb} matches vs Killaura & Hybrid) ===")
            ev_pb = make_phase_boundary_evaluator(model, num_matches=n_pb, eval_max_ticks=pb_ticks, eval_cage_ticks=pb_cage)
            gk = np.zeros((len(cps_caps), len(lats_ticks)), dtype=np.float64)
            gh = np.zeros((len(cps_caps), len(lats_ticks)), dtype=np.float64)
            for i, c in enumerate(cps_caps):
                for j, lt in enumerate(lats_ticks):
                    _, wk = ev_pb(champ_params, "killaura", jnp.int32(lt), jnp.int32(c), jax.random.PRNGKey(8000 + i * 20 + j))
                    _, wh = ev_pb(champ_params, "hybrid", jnp.int32(lt), jnp.int32(c), jax.random.PRNGKey(8500 + i * 20 + j))
                    gk[i, j] = float(np.mean(np.asarray(wk) == 0))
                    gh[i, j] = float(np.mean(np.asarray(wh) == 0))
                log(f"  [PhaseSweep CPS={c:2d}] Killaura=" + ",".join(f"{v*100:.0f}%" for v in gk[i]) + " | Hybrid=" + ",".join(f"{v*100:.0f}%" for v in gh[i]))
            phase_data = {
                "champion_arm": champ_arm,
                "num_matches_per_cell": n_pb,
                "latencies_ms": [lt * 50 for lt in lats_ticks],
                "cps_caps": cps_caps,
                "killaura_wr_grid": gk.tolist(),
                "hybrid_wr_grid": gh.tolist(),
            }
            with open("results/phase_boundary_sweep.json", "w") as f:
                json.dump(phase_data, f, indent=2)
    except Exception as e:
        log(f"Phase Boundary Sweep error: {e}")
        traceback.print_exc()
        status["errors"].append(f"phase_sweep: {e}")

    # ------------------------------------------------------------------
    # Step 6: Figure 1 (3-Panel), Figure 2 (Champion Replay), Exports & FINAL_REPORT.md
    # ------------------------------------------------------------------
    status["stage"] = "figures_and_exports"
    write_status(status, t0)
    replay_meta = {}
    try:
        log("\n=== Step 6: Rendering 3-Panel Figure 1, Dual-View Champion Replay Figure 2, Exports & FINAL_REPORT.md ===")
        plot_figure1_3panel(all_logs, eval_summary, elo_data, phase_data, "figures/fig1_learning_and_tech.png")
        log("Saved figures/fig1_learning_and_tech.png")

        if champ_params is not None:
            export_policy_npz(champ_params, {"champion_arm": champ_arm, "eval_summary": eval_summary.get(champ_arm, {})})
            log("Exported exports/best_policy_weights.npz")
            trace = record_and_render_champion_replay(
                champ_params,
                boss_preference=("hybrid", "killaura"),
                max_attempts=2 if smoke else 16,
                cage_ticks=15 if smoke else EVAL_CAGE_TICKS,
                max_ticks=300 if smoke else 5600,
            )
            replay_meta = {k: v for k, v in trace.items() if k != "frames"}
            log(f"Rendered Figure 2 replay vs {replay_meta['opponent']} (score {replay_meta['final_scores']}, {replay_meta['total_ticks']} ticks)")

        tot_sec = time.perf_counter() - t0
        tot_usd = tot_sec / 3600.0 * HOURLY_RATE_USD
        write_final_report(bench, eval_summary, elo_data, phase_data, replay_meta, tot_sec, tot_usd, "FINAL_REPORT.md")
        log(f"Wrote FINAL_REPORT.md | Total elapsed: {tot_sec/60:.1f} min (~${tot_usd:.2f})")
    except Exception as e:
        log(f"Figures/Export error: {e}")
        traceback.print_exc()
        status["errors"].append(f"figures: {e}")

    status["stage"] = "completed"
    write_status(status, t0)
    log("=== GPU Orchestrator Finished Cleanly ===")


if __name__ == "__main__":
    main()
