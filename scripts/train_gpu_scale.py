"""GPU-Scale Gate 2 Training: Arm A (50M), Arm B (150-200M Progressive Autocurriculum + PFSP),
and Arm C (Transition-Weighted DAgger-BC -> Annealed BC-KL + PFSP League Self-Play, 150-250M).
"""

import argparse
import asyncio
import json
import os
import pickle
import time
from tqdm import tqdm
import numpy as np
import jax
import jax.numpy as jnp
import optax
import qualia

from bridge_rl.constants import ACTION_DIMS, TRAIN_CAGE_TICKS, SLOT_BLOCKS
from bridge_rl.env import BridgeState, reset_match, reset_solo_drill, step_env
from bridge_rl.obs import get_obs, OBS_DIM
from bridge_rl.bots import (
    killaura_bot_action, sweat_bot_action, drill3_target_bot_action,
    ninja_speed_bridge_action, bridge_micro_controller_action,
)
from bridge_rl.ppo import (
    BridgeActorCritic, GRU_HIDDEN_DIM, Transition,
    init_policy, sample_actions_and_logp, greedy_actions, make_ppo_update_fn,
    compute_stage1_reward, compute_stage2_reward,
    make_evaluator, summarize_eval_arrays, split_logits,
)

HOURLY_RATE_USD = 2.87


def save_ckpt(path: str, params, meta: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    params_np = jax.tree.map(lambda x: np.asarray(x), params)
    with open(path, "wb") as f:
        pickle.dump({"params": params_np, "meta": meta}, f)


def load_ckpt(path: str):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    params = jax.tree.map(lambda x: jnp.asarray(x), obj["params"])
    return params, obj.get("meta", {})


def make_progressive_stage1_fn(model: BridgeActorCritic, num_envs: int, rollout_len: int):
    """Arm B Stage 1: Progressive gap-length void bridging (3->6->12->20) + clutch + pickaxe + bow."""
    n0 = int(num_envs * 0.50)  # 50% progressive void bridging
    n1 = int(num_envs * 0.20)  # 20% mid-air void clutch
    n2 = int(num_envs * 0.15)  # 15% pickaxe hippo wall-break
    n3 = num_envs - n0 - n1 - n2
    drill_ids = jnp.concatenate([
        jnp.full(n0, 0, dtype=jnp.int32),
        jnp.full(n1, 1, dtype=jnp.int32),
        jnp.full(n2, 2, dtype=jnp.int32),
        jnp.full(n3, 3, dtype=jnp.int32),
    ])

    @jax.jit
    def init_s1(rng, gap_len: jnp.ndarray):
        keys = jax.random.split(rng, num_envs)
        gaps = jnp.full(num_envs, gap_len, dtype=jnp.int32)
        states = jax.vmap(reset_solo_drill)(keys, drill_ids, gaps)
        h = jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d = jnp.ones((num_envs,), dtype=jnp.bool_)
        return states, h, d

    @jax.jit
    def collect_s1(params, states, h, d_prev, gap_len: jnp.ndarray, rng):
        gaps = jnp.full(num_envs, gap_len, dtype=jnp.int32)

        def step_fn(carry, _):
            st, hc, dc, key = carry
            key, ka, kr = jax.random.split(key, 3)
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            hn, logits, vals = model.apply(params, hc, obs0[None, :, :], dc[None, :])
            a0, lp0, _ = sample_actions_and_logp(ka, logits[0])

            a1_d3, _, _ = jax.vmap(lambda s: drill3_target_bot_action(s, 1))(st)
            a1_idle = jnp.zeros_like(a0).at[:, 8].set(5).at[:, 9].set(4)
            a1 = jnp.where((st.drill_mode == 3)[:, None], a1_d3, a1_idle)

            st_n, m = jax.vmap(step_env)(st, jnp.stack([a0, a1], axis=1))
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
    """Stage 2 PFSP League Self-Play collector:
    - 35% current policy self-play
    - 35% PFSP-weighted historical checkpoints (explicitly retaining peak-WR checkpoints)
    - 20% Uncapped Killaura-Bot (zero handicaps)
    - 10% Scripted Hypixel Sweat-Bot
    """
    if not league_mode:
        n_self, n_hist, n_kill = num_envs, 0, 0
    else:
        n_self = int(num_envs * 0.35)
        n_hist = int(num_envs * 0.35)
        n_kill = int(num_envs * 0.20)
    # Remaining 10% = Sweat-Bot
    env_idx = jnp.arange(num_envs)
    is_self = env_idx < n_self
    is_hist = (env_idx >= n_self) & (env_idx < n_self + n_hist)
    is_kill = (env_idx >= n_self + n_hist) & (env_idx < n_self + n_hist + n_kill)
    is_sweat = env_idx >= n_self + n_hist + n_kill

    @jax.jit
    def init_s2(rng):
        st = jax.vmap(lambda _: reset_match(cage_ticks=TRAIN_CAGE_TICKS, max_ticks=max_match_ticks))(jnp.arange(num_envs))
        kx, kz, ky = jax.random.split(rng, 3)
        st = st._replace(players=st.players._replace(
            x=st.players.x + jax.random.uniform(kx, (num_envs, 2), minval=-0.45, maxval=0.45),
            z=st.players.z + jax.random.uniform(kz, (num_envs, 2), minval=-0.45, maxval=0.45),
            yaw=((st.players.yaw + jax.random.uniform(ky, (num_envs, 2), minval=-10.0, maxval=10.0) + 180.0) % 360.0) - 180.0,
        ))
        hb = jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32)
        hr = jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d = jnp.ones((num_envs,), dtype=jnp.bool_)
        return st, hb, hr, d

    @jax.jit
    def collect_s2(params, hist_params, states, h_blue, h_red, d_prev, shaping_w: jnp.ndarray, rng: jax.Array):
        fresh_one = reset_match(cage_ticks=TRAIN_CAGE_TICKS, max_ticks=max_match_ticks)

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
                a1sw, usw, aimsw = jax.vmap(lambda s: sweat_bot_action(s, 1))(st)

                a1 = jnp.where(
                    is_self[:, None], a1s,
                    jnp.where(is_hist[:, None], a1h, jnp.where(is_kill[:, None], a1k, a1sw)),
                )
                hr_n = jnp.where(is_hist[:, None], hr_h, hr_s)
                u1 = jnp.where(is_kill, uk, jnp.where(is_sweat, usw, False))
                aim1 = jnp.where(is_kill[:, None], aimk, jnp.where(is_sweat[:, None], aimsw, 0.0))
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

            # Track PFSP win/loss outcomes on historical-pool cohort
            hist_done = nd & is_hist
            hist_win = hist_done & (st_n.winner == 0)

            # Auto-reset with symmetric jitter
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


def run_strengthened_dagger_bc(
    model: BridgeActorCritic,
    params,
    eval_vs_bot,
    eval_void_bridging,
    rng: jax.Array,
    max_bc_steps: int = 360,
    num_envs: int = 512,
):
    """Arm C Strengthened Transition-Weighted Synthetic DAgger-BC (zero external datasets).

    Upweights critical edge-crouch, block-place, uncrouch, jump, attack, and slot-switch ticks by 5x.
    Continues until BOTH readiness gates pass BEFORE Stage 2 PFSP PPO:
      1) solo_cross_rate >= 0.80 at solo_bridge_bps >= 3.0 b/s (20-block void gap)
      2) killaura_wr >= 0.20 (deterministic matches vs Uncapped Killaura-Bot)
    """
    n_bridge = num_envs // 2
    n_match = num_envs - n_bridge
    n_m_kill = int(n_match * 0.75)
    seq_len = 128
    bc_epochs = 4

    bc_sched = optax.cosine_decay_schedule(init_value=1.5e-3, decay_steps=max(max_bc_steps * bc_epochs, 1), alpha=0.1)
    tx_bc = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(bc_sched))
    opt_bc = tx_bc.init(params)

    kb0, km0 = jax.random.split(rng)
    st_b = jax.vmap(lambda k: reset_solo_drill(k, jnp.int32(0), jnp.int32(20)))(jax.random.split(kb0, n_bridge))
    # Mix standard z=-20.8 facing +Z (0,0) with slight random poses so BC masters BOTH turning & fast Ninja crossing!
    p0b = st_b.players._replace(
        z=st_b.players.z.at[:, 0].set(-20.8),
        yaw=jnp.where(jnp.arange(n_bridge)[:, None] < (n_bridge // 2), jnp.zeros_like(st_b.players.yaw), st_b.players.yaw),
        pitch=jnp.where(jnp.arange(n_bridge)[:, None] < (n_bridge // 2), jnp.zeros_like(st_b.players.pitch), st_b.players.pitch),
        slot=st_b.players.slot.at[:, 0].set(SLOT_BLOCKS),
    )
    st_b = st_b._replace(players=p0b)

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
    def collect_bc_batch(par, st_b_in, st_m_in, h_roll_in, dagger_prob: jnp.ndarray, key):
        fresh_m = reset_match(cage_ticks=15, max_ticks=3000)

        def step_bridge(carry, _):
            st, hr, k = carry
            k, kr, kd = jax.random.split(k, 3)
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            a_exp = jax.vmap(lambda s: ninja_speed_bridge_action(s, 0))(st)
            hr_n, logits, _ = model.apply(par, hr, obs0[None, :, :], st.done[None, :])
            a_pol = greedy_actions(logits[0])
            use_pol = jax.random.bernoulli(kd, dagger_prob, shape=(n_bridge,))
            a0 = jnp.where(use_pol[:, None], a_pol, a_exp)
            a1 = jnp.zeros_like(a0).at[:, 8].set(5).at[:, 9].set(4)
            st_n, _ = jax.vmap(step_env)(st, jnp.stack([a0, a1], axis=1))

            # Critical transition mask: crouch/uncrouch edge transitions, block place (RMB), aim snaps
            sneak_chg = (a_exp[:, 3] != st.players.sneaking[:, 0].astype(jnp.int32))
            crit = sneak_chg | (a_exp[:, 7] == 1) | (a_exp[:, 8] != 5) | (a_exp[:, 9] != 4)
            wt = jnp.where(crit, 5.0, 1.0).astype(jnp.float32)

            rst = st_n.done | (st_n.players.z[:, 0] >= 1.0) | (st_n.players.y[:, 0] < 87.0)
            fresh_b = jax.vmap(lambda k_: reset_solo_drill(k_, jnp.int32(0), jnp.int32(20)))(jax.random.split(kr, n_bridge))
            pfb = fresh_b.players._replace(
                z=fresh_b.players.z.at[:, 0].set(-20.8),
                yaw=jnp.where(jnp.arange(n_bridge)[:, None] < (n_bridge // 2), jnp.zeros_like(fresh_b.players.yaw), fresh_b.players.yaw),
                pitch=jnp.where(jnp.arange(n_bridge)[:, None] < (n_bridge // 2), jnp.zeros_like(fresh_b.players.pitch), fresh_b.players.pitch),
                slot=fresh_b.players.slot.at[:, 0].set(SLOT_BLOCKS),
            )
            fresh_b = fresh_b._replace(players=pfb)
            st_out = jax.tree.map(lambda a, b: jnp.where(rst.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), fresh_b, st_n)
            return (st_out, jnp.where(rst[:, None], 0.0, hr_n), k), (obs0, a_exp, st.done, wt)

        def step_match(carry, _):
            st, hr, k = carry
            k, kd = jax.random.split(k)
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            a_exp = jax.vmap(lambda s: bridge_micro_controller_action(s, 0))(st)
            hr_n, logits, _ = model.apply(par, hr, obs0[None, :, :], st.done[None, :])
            a_pol = greedy_actions(logits[0])
            use_pol = jax.random.bernoulli(kd, dagger_prob, shape=(n_match,))
            a0 = jnp.where(use_pol[:, None], a_pol, a_exp)
            a1_k, u1_k, aim1_k = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
            a1_s, u1_s, aim1_s = jax.vmap(lambda s: sweat_bot_action(s, 1))(st)
            a1 = jnp.where(is_kill_m[:, None], a1_k, a1_s)
            u1 = jnp.where(is_kill_m, u1_k, u1_s)
            aim1 = jnp.where(is_kill_m[:, None], aim1_k, aim1_s)
            unc = jnp.stack([jnp.zeros(n_match, dtype=jnp.bool_), u1], axis=1)
            aim = jnp.stack([jnp.zeros((n_match, 2), dtype=jnp.float32), aim1], axis=1)
            st_n, _ = jax.vmap(step_env)(st, jnp.stack([a0, a1], axis=1), unc, aim)

            sneak_chg = (a_exp[:, 3] != st.players.sneaking[:, 0].astype(jnp.int32))
            slot_chg = (a_exp[:, 5] != st.players.slot[:, 0])
            crit = sneak_chg | slot_chg | (a_exp[:, 4] == 1) | (a_exp[:, 6] == 1) | (a_exp[:, 7] == 1)
            wt = jnp.where(crit, 4.5, 1.0).astype(jnp.float32)

            st_out = jax.tree.map(lambda a, b: jnp.where(st_n.done.reshape((-1,) + (1,) * (b.ndim - 1)), a[None, ...], b), fresh_m, st_n)
            return (st_out, jnp.where(st_n.done[:, None], 0.0, hr_n), k), (obs0, a_exp, st.done, wt)

        kb, km = jax.random.split(key)
        (st_b_e, hb_e, _), (obs_b, act_b, done_b, wt_b) = jax.lax.scan(step_bridge, (st_b_in, h_roll_in[:n_bridge], kb), None, length=seq_len)
        (st_m_e, hm_e, _), (obs_m, act_m, done_m, wt_m) = jax.lax.scan(step_match, (st_m_in, h_roll_in[n_bridge:], km), None, length=seq_len)
        return (
            st_b_e, st_m_e, jnp.concatenate([hb_e, hm_e], axis=0),
            jnp.concatenate([obs_b, obs_m], axis=1),
            jnp.concatenate([act_b, act_m], axis=1),
            jnp.concatenate([done_b, done_m], axis=1),
            jnp.concatenate([wt_b, wt_m], axis=1),
        )

    @jax.jit
    def bc_update(par, opt_s, h_in, obs, act, done, wt):
        wt_norm = wt / (jnp.mean(wt) + 1e-6)

        def epoch_step(carry, _):
            p, o = carry
            def loss_fn(p_):
                h_new, logits, _ = model.apply(p_, h_in, obs, done)
                heads = split_logits(logits)
                loss = 0.0
                for i, h_log in enumerate(heads):
                    log_p = jax.nn.log_softmax(h_log, axis=-1)
                    nll = -jnp.take_along_axis(log_p, act[..., i : i + 1], axis=-1)[..., 0]
                    loss = loss + jnp.mean(nll * wt_norm)
                return loss, h_new

            (loss, h_out), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            updates, o_n = tx_bc.update(grads, o, p)
            return (optax.apply_updates(p, updates), o_n), (loss, h_out)

        (par_n, opt_n), (losses, h_outs) = jax.lax.scan(epoch_step, (par, opt_s), None, length=bc_epochs)
        return par_n, opt_n, h_outs[-1], losses[-1]

    best_bc_params = params
    best_bc_score = -1.0
    pbar = tqdm(range(max_bc_steps), desc="Arm C Transition-Weighted DAgger-BC")
    for step in pbar:
        rng, k = jax.random.split(rng)
        dag_p = jnp.float32(0.0 if step < 40 else min(0.70, (step - 40) / 140.0))
        st_b, st_m, h_roll, obs, act, done, wt = collect_bc_batch(params, st_b, st_m, h_roll, dag_p, k)
        params, opt_bc, h_bc, loss = bc_update(params, opt_bc, h_bc, obs, act, done, wt)

        if (step + 1) % 20 == 0:
            pbar.set_postfix(bc_loss=f"{float(loss):.3f}", dag=f"{float(dag_p):.2f}")

        if (step + 1) % 60 == 0 or step == max_bc_steps - 1:
            b_out = eval_void_bridging(params, jnp.int32(20))
            k_out = eval_vs_bot(params, "killaura", jax.random.PRNGKey(555 + step))
            s_out = eval_vs_bot(params, "sweat", jax.random.PRNGKey(666 + step))
            ks = summarize_eval_arrays(k_out[0], k_out[1], k_out[3], b_out, gap_len=20.0)
            ss = summarize_eval_arrays(s_out[0], s_out[1], s_out[3], b_out, gap_len=20.0)
            sc = ks["solo_cross_rate"] + (ks["solo_bridge_bps"] / 4.0) + 2.0 * ks["win_rate"] + ss["win_rate"]
            if sc > best_bc_score:
                best_bc_score = sc
                best_bc_params = params
            print(
                f"  [BC step {step+1:3d}/{max_bc_steps}] loss={float(loss):.3f} | "
                f"20b cross={ks['solo_cross_rate']*100:5.1f}% @ {ks['solo_bridge_bps']:.2f} b/s | "
                f"vs Killaura WR={ks['win_rate']*100:5.1f}% (gd={ks['goal_diff']:+.2f}) | "
                f"vs Sweat WR={ss['win_rate']*100:5.1f}% (gd={ss['goal_diff']:+.2f})"
            )
            if ks["solo_cross_rate"] >= 0.80 and ks["solo_bridge_bps"] >= 3.0 and ks["win_rate"] >= 0.20:
                print("  >>> BC READINESS GATES PASSED (>80% solo cross @ >3.0 b/s AND >20% Killaura WR)! Advancing to Stage 2 PFSP PPO.")
                best_bc_params = params
                break

    return best_bc_params


async def run_gpu_training(args):
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    rng = jax.random.PRNGKey(args.seed)

    B = args.num_envs
    T = args.rollout_len
    steps_per_update = B * T
    total_updates = max(1, args.total_steps // steps_per_update)

    print(f"=== GPU SCALE {args.arm.upper()} | devices={jax.devices()} | B={B}, T={T}, total_steps={total_updates*steps_per_update:,} ({total_updates} updates) ===")

    model, params, tx, opt_state = init_policy(rng, lr=args.lr, total_updates=total_updates)
    eval_vs_bot, eval_void_bridging = make_evaluator(
        model,
        num_matches=args.eval_matches,
        eval_max_ticks=args.eval_max_ticks,
        eval_cage_ticks=15,
    )

    eval_table = qualia.table(
        args.table_name,
        title="GPU-scale Hypixel Bridge RL curves (PFSP + progressive curriculum)",
    )
    log_path = f"results/gpu_{args.arm}_log.jsonl"
    if not args.resume_ckpt and os.path.exists(log_path):
        os.remove(log_path)

    best_combined_wr = -1.0
    env_steps = 0
    t_start = time.perf_counter()

    # Persistent PFSP historical checkpoint pool: list of {"params": ..., "wins": 1.0, "games": 2.0, "peak": bool}
    pfsp_pool = []

    def add_to_pfsp(par, is_peak: bool = False):
        pfsp_pool.append({"params": par, "wins": 1.0, "games": 2.0, "peak": is_peak})
        # Cap at 16 checkpoints while NEVER evicting peak-WR checkpoints!
        if len(pfsp_pool) > 16:
            non_peaks = [i for i, item in enumerate(pfsp_pool) if not item["peak"]]
            if non_peaks:
                pfsp_pool.pop(non_peaks[0])
            else:
                pfsp_pool.pop(0)

    def sample_pfsp_idx():
        wrs = np.array([item["wins"] / max(item["games"], 1.0) for item in pfsp_pool], dtype=np.float64)
        # PFSP priority: focus on opponents current policy beats less often
        weights = (1.0 - wrs + 0.05) ** 2
        probs = weights / np.sum(weights)
        return int(np.random.choice(len(pfsp_pool), p=probs))

    async def do_eval(stage_label: str, cur_params, step_count: int):
        nonlocal best_combined_wr
        e0 = time.perf_counter()
        k_rng, s_rng = jax.random.split(jax.random.PRNGKey(step_count + 77))
        k_out = eval_vs_bot(cur_params, "killaura", k_rng)
        s_out = eval_vs_bot(cur_params, "sweat", s_rng)
        b_out = eval_void_bridging(cur_params, jnp.int32(20))
        jax.block_until_ready(k_out[0])

        ks = summarize_eval_arrays(k_out[0], k_out[1], k_out[3], b_out, gap_len=20.0)
        ss = summarize_eval_arrays(s_out[0], s_out[1], s_out[3], b_out, gap_len=20.0)
        comb_wr = 0.5 * (ks["win_rate"] + ss["win_rate"])
        eval_s = time.perf_counter() - e0

        rec = {
            "arm": args.arm,
            "stage": stage_label,
            "env_steps": int(step_count),
            "wall_sec": float(time.perf_counter() - t_start),
            "est_usd": float((time.perf_counter() - t_start) / 3600.0 * HOURLY_RATE_USD),
            "killaura_wr": float(ks["win_rate"]),
            "killaura_goal_diff": float(ks["goal_diff"]),
            "sweat_wr": float(ss["win_rate"]),
            "sweat_goal_diff": float(ss["goal_diff"]),
            "combined_wr": float(comb_wr),
            "solo_bridge_bps": float(ks["solo_bridge_bps"]),
            "solo_cross_rate": float(ks["solo_cross_rate"]),
            "match_bridge_bps": float(ks["match_bridge_bps"]),
            "yaw_45_ratio": float(ks["yaw_45_ratio"]),
            "sneak_cadence_hz": float(ks["sneak_cadence_hz"]),
            "wtap_ratio": float(ks["wtap_ratio"]),
            "clutch_save_rate": float(ks["clutch_save_rate"]),
            "hippo_blocks": float(ks["hippo_blocks_per_match"]),
            "pickaxe_breaks": float(ks["pickaxe_breaks_per_match"]),
            "bow_hit_rate": float(ks["bow_hit_rate"]),
            "gapple_efficiency": float(ks["gapple_efficiency"]),
            "bypass_goal_rate": float(ks["bypass_goal_rate"]),
            "void_kills": float(ks["void_kills_per_match"]),
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        row_id = f"gpu:{args.arm}:{stage_label}:step-{step_count}"
        receipt = await eval_table.write([rec], row_ids=[row_id])
        await eval_table.flush()
        if step_count == 0 and stage_label in ("init", "bc_warmstart"):
            print(f"GPU_EVAL_TABLE_ID: {receipt.get('table_id') or receipt.get('claim_id')}")

        print(
            f"[GPU {args.arm} | {stage_label:12s} | {step_count/1e6:6.2f}M | {eval_s:4.1f}s] "
            f"Kill WR={rec['killaura_wr']*100:5.1f}% (gd={rec['killaura_goal_diff']:+.2f}) | "
            f"Sweat WR={rec['sweat_wr']*100:5.1f}% (gd={rec['sweat_goal_diff']:+.2f}) | "
            f"20b={rec['solo_cross_rate']*100:4.0f}%@{rec['solo_bridge_bps']:.2f}b/s | "
            f"W-tap={rec['wtap_ratio']*100:4.0f}% | Byp={rec['bypass_goal_rate']*100:4.0f}% | "
            f"Hippo={rec['hippo_blocks']:4.1f} | Pick={rec['pickaxe_breaks']:4.1f} | Bow={rec['bow_hit_rate']*100:3.0f}%"
        )
        save_ckpt(f"checkpoints/{args.arm}_gpu_latest.pkl", cur_params, rec)
        if comb_wr > best_combined_wr or (comb_wr == best_combined_wr and rec["killaura_wr"] > 0.0):
            best_combined_wr = comb_wr
            save_ckpt(f"checkpoints/{args.arm}_gpu_best.pkl", cur_params, rec)
            if stage_label == "stage2" and comb_wr > 0.15:
                add_to_pfsp(cur_params, is_peak=True)
        return rec

    await do_eval("init", params, 0)

    # ------------------------------------------------------------------
    # Stage 1 (Arm B Progressive Gap Curriculum) OR BC Warm-Start (Arm C)
    # ------------------------------------------------------------------
    bc_params = None
    if args.arm == "arm_b":
        s1_updates = max(1, int(total_updates * 0.25))
        s2_updates = max(1, total_updates - s1_updates)
        update_s1 = make_ppo_update_fn(model, tx, num_minibatches=args.num_minibatches, update_epochs=args.update_epochs, ent_coef=args.ent_coef, use_bc_kl=False)
        init_s1, collect_s1 = make_progressive_stage1_fn(model, B, T)

        gap_schedule = [3, 6, 12, 20]
        gap_stage_idx = 0
        cur_gap = gap_schedule[gap_stage_idx]
        rng, k_i1 = jax.random.split(rng)
        s1_states, s1_h, s1_d = init_s1(k_i1, jnp.int32(cur_gap))

        s1_eval_every = max(1, s1_updates // 5)
        pbar1 = tqdm(range(s1_updates), desc=f"Arm B Stage 1 (gap={cur_gap}b)")
        for u in pbar1:
            rng, k_col, k_upd = jax.random.split(rng, 3)
            h_init = s1_h
            s1_states, s1_h, s1_d, traj, lv = collect_s1(params, s1_states, s1_h, s1_d, jnp.int32(cur_gap), k_col)
            params, opt_state, aux = update_s1(params, opt_state, h_init, traj, lv, k_upd)
            env_steps += steps_per_update

            if (u + 1) % 10 == 0:
                b_chk = eval_void_bridging(params, jnp.int32(cur_gap))
                c_tick, fell, _, vb, _, _, _ = [np.asarray(x) for x in b_chk]
                crossed = (c_tick > 0) & (~fell) & (vb >= max(cur_gap - 2, 1))
                cr = float(np.mean(crossed))
                bps = float(np.mean((cur_gap + 0.8) / (c_tick[crossed] / 20.0))) if np.any(crossed) else 0.0
                pbar1.set_postfix(gap=cur_gap, cr=f"{cr*100:.0f}%", bps=f"{bps:.2f}", ent=f"{float(aux['entropy']):.2f}")
                if cr >= 0.70 and gap_stage_idx < len(gap_schedule) - 1:
                    gap_stage_idx += 1
                    cur_gap = gap_schedule[gap_stage_idx]
                    rng, k_ng = jax.random.split(rng)
                    s1_states, s1_h, s1_d = init_s1(k_ng, jnp.int32(cur_gap))
                    pbar1.set_description(f"Arm B Stage 1 (gap={cur_gap}b)")
                    print(f"  >>> Arm B Progressive Gap Advanced -> {cur_gap} blocks (prev cross={cr*100:.1f}% @ {bps:.2f} b/s) at {env_steps/1e6:.2f}M steps!")

            if (u + 1) % s1_eval_every == 0 or u == s1_updates - 1:
                await do_eval(f"stage1_g{cur_gap}", params, env_steps)

        save_ckpt("checkpoints/arm_b_gpu_stage1.pkl", params, {"env_steps": env_steps, "final_gap": cur_gap})
        # Fresh cosine LR schedule for Stage 2 PFSP League
        _, _, tx, opt_state = init_policy(rng, lr=args.lr, total_updates=s2_updates)

    elif args.arm == "arm_c":
        s2_updates = total_updates
        rng, k_bc = jax.random.split(rng)
        params = run_strengthened_dagger_bc(
            model, params, eval_vs_bot, eval_void_bridging, k_bc,
            max_bc_steps=args.bc_steps, num_envs=min(B, 512),
        )
        bc_params = params  # Frozen reference for annealed KL penalty during first 10% of Stage 2!
        await do_eval("bc_warmstart", params, 0)
        save_ckpt("checkpoints/arm_c_gpu_bc.pkl", params, {"env_steps": 0, "stage": "bc_warmstart"})
        _, _, tx, opt_state = init_policy(rng, lr=args.lr * 0.75, total_updates=s2_updates)

    else:
        # Arm A: Naive sparse-reward self-play PPO
        s2_updates = total_updates

    # ------------------------------------------------------------------
    # Stage 2: PFSP League Self-Play PPO (35% self / 35% PFSP hist / 20% Killaura / 10% Sweat)
    # ------------------------------------------------------------------
    use_bc_kl = (args.arm == "arm_c" and bc_params is not None)
    update_s2 = make_ppo_update_fn(
        model, tx,
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        ent_coef=args.ent_coef,
        use_bc_kl=use_bc_kl,
    )
    sparse_only = (args.arm == "arm_a")
    league_mode = (args.arm != "arm_a")
    init_s2, collect_s2 = make_pfsp_stage2_fn(
        model, B, T, sparse_only=sparse_only, league_mode=league_mode, max_match_ticks=args.train_max_ticks,
    )
    rng, k_i2 = jax.random.split(rng)
    s2_states, hb, hr, d_prev = init_s2(k_i2)

    add_to_pfsp(params, is_peak=True)
    cur_hist_idx = 0
    hist_add_every = max(1, s2_updates // 20)
    eval_every_updates = max(1, int(args.eval_every_steps // steps_per_update))

    pbar2 = tqdm(range(s2_updates), desc=f"GPU {args.arm.upper()} Stage 2 (PFSP)")
    for u in pbar2:
        # Strict spend-cap guard
        elapsed_usd = (time.perf_counter() - t_start) / 3600.0 * HOURLY_RATE_USD
        if elapsed_usd >= args.max_usd:
            print(f"Reached per-arm spend guard (${elapsed_usd:.2f} >= ${args.max_usd:.2f}); stopping cleanly.")
            break

        rng, k_col, k_upd = jax.random.split(rng, 3)
        prog = u / max(s2_updates - 1, 1)

        if args.arm == "arm_a":
            shaping_w = jnp.float32(0.0)
            kl_w = jnp.float32(0.0)
        elif args.arm == "arm_c":
            # Anneal BC-KL penalty 0.08 -> 0.0 across first 10% of Stage 2; light shaping 0.30 -> 0.0 across first 30%
            kl_w = jnp.float32(max(0.0, 0.08 * (1.0 - 10.0 * prog)))
            shaping_w = jnp.float32(max(0.0, 0.30 * (1.0 - (1.0 / 0.30) * prog)))
        else:
            kl_w = jnp.float32(0.0)
            shaping_w = jnp.float32(max(0.0, 1.0 - 2.0 * prog))

        if league_mode and u > 0 and (u % hist_add_every == 0):
            add_to_pfsp(params, is_peak=False)
        if league_mode and (u % 4 == 0):
            cur_hist_idx = sample_pfsp_idx()
        hist_params = pfsp_pool[cur_hist_idx]["params"]

        h_init = hb
        s2_states, hb, hr, d_prev, traj, lv, h_wins, h_dones = collect_s2(
            params, hist_params, s2_states, hb, hr, d_prev, shaping_w, k_col
        )
        if league_mode and float(h_dones) > 0:
            pfsp_pool[cur_hist_idx]["wins"] += float(h_wins)
            pfsp_pool[cur_hist_idx]["games"] += float(h_dones)

        params, opt_state, aux = update_s2(params, opt_state, h_init, traj, lv, k_upd, bc_params, kl_w)
        env_steps += steps_per_update

        if (u + 1) % 5 == 0 or u == s2_updates - 1:
            sps = env_steps / max(time.perf_counter() - t_start, 1e-3)
            pbar2.set_postfix(
                rew=f"{float(jnp.mean(traj.reward)):.4f}",
                ent=f"{float(aux['entropy']):.2f}",
                kl=f"{float(kl_w):.3f}",
                sps=f"{sps/1e3:.0f}k",
            )
        if (u + 1) % eval_every_updates == 0 or u == s2_updates - 1:
            await do_eval("stage2", params, env_steps)

    await eval_table.flush()
    wall_min = (time.perf_counter() - t_start) / 60.0
    print(f"=== Finished GPU {args.arm.upper()} | {env_steps:,} steps in {wall_min:.2f} min (~${wall_min/60*HOURLY_RATE_USD:.2f}) | best combined WR={best_combined_wr*100:.1f}% ===")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["arm_a", "arm_b", "arm_c"], required=True)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--rollout-len", type=int, default=128)
    parser.add_argument("--total-steps", type=int, default=150_000_000)
    parser.add_argument("--eval-every-steps", type=int, default=10_000_000)
    parser.add_argument("--eval-matches", type=int, default=128)
    parser.add_argument("--eval-max-ticks", type=int, default=3600)
    parser.add_argument("--train-max-ticks", type=int, default=3600)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.0012)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--bc-steps", type=int, default=360)
    parser.add_argument("--max-usd", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-ckpt", type=str, default="")
    parser.add_argument("--table-name", type=str, default="bridge-rl-gpu-scale-curves")
    args = parser.parse_args()
    asyncio.run(run_gpu_training(args))


if __name__ == "__main__":
    main()
