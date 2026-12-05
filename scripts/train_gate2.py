"""Gate 2: Exploration-Cliff Ablation (Arm A vs Arm B + Optional Arm C) in Pure-JAX PPO."""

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

from bridge_rl.constants import ACTION_DIMS, TRAIN_CAGE_TICKS, EVAL_CAGE_TICKS
from bridge_rl.env import BridgeState, reset_match, reset_solo_drill, step_env
from bridge_rl.obs import get_obs, OBS_DIM
from bridge_rl.bots import (
    killaura_bot_action, sweat_bot_action, drill3_target_bot_action,
    ninja_speed_bridge_action, bridge_micro_controller_action,
)
from bridge_rl.ppo import (
    BridgeActorCritic, GRU_HIDDEN_DIM, Transition,
    init_policy, sample_actions_and_logp, make_ppo_update_fn,
    compute_stage1_reward, compute_stage2_reward,
    make_evaluator, summarize_eval_arrays, split_logits,
)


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


def make_stage1_rollout_fn(model: BridgeActorCritic, num_envs: int, rollout_len: int):
    """JIT-compiled Stage 1 solo 4-drill rollout collector."""
    # Drill distribution: 40% Drill 0 (void bridge), 20% Drill 1 (clutch), 20% Drill 2 (pickaxe), 20% Drill 3 (bow/combat)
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
    def init_stage1_envs(rng):
        keys = jax.random.split(rng, num_envs)
        states = jax.vmap(reset_solo_drill)(keys, drill_ids)
        h = jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d = jnp.ones((num_envs,), dtype=jnp.bool_)
        return states, h, d

    @jax.jit
    def collect_stage1(params, states, h, d_prev, rng):
        def step_fn(carry, _):
            st, h_c, d_c, key = carry
            key, k_act, k_rst = jax.random.split(key, 3)

            obs0 = jax.vmap(get_obs)(st)[:, 0, :]  # [B, OBS_DIM]
            h_next, logits, vals = model.apply(params, h_c, obs0[None, :, :], d_c[None, :])
            a0, lp0, _ = sample_actions_and_logp(k_act, logits[0])
            val0 = vals[0]

            # Opponent is moving target in Drill 3, idle in Drills 0-2
            a1_d3, _, _ = jax.vmap(lambda s: drill3_target_bot_action(s, 1))(st)
            a1_idle = jnp.zeros_like(a0).at[:, 8].set(5).at[:, 9].set(4)
            a1 = jnp.where((st.drill_mode == 3)[:, None], a1_d3, a1_idle)

            actions = jnp.stack([a0, a1], axis=1)
            st_next, m = jax.vmap(step_env)(st, actions)
            rew = jax.vmap(compute_stage1_reward)(st, st_next, m)
            ndone = st_next.done

            # Auto-reset finished solo drills
            rst_keys = jax.random.split(k_rst, num_envs)
            fresh = jax.vmap(reset_solo_drill)(rst_keys, drill_ids)
            st_out = jax.tree.map(
                lambda a, b: jnp.where(ndone.reshape((-1,) + (1,) * (a.ndim - 1)), a, b),
                fresh, st_next,
            )

            tr = Transition(
                obs=obs0, done=d_c, action=a0, log_prob=lp0,
                value=val0, reward=rew, next_done=ndone,
            )
            return (st_out, h_next, ndone, key), tr

        (st_end, h_end, d_end, _), traj = jax.lax.scan(
            step_fn, (states, h, d_prev, rng), None, length=rollout_len
        )
        # Bootstrap value
        obs_last = jax.vmap(get_obs)(st_end)[:, 0, :]
        _, _, last_v = model.apply(params, h_end, obs_last[None, :, :], d_end[None, :])
        return st_end, h_end, d_end, traj, last_v[0]

    return init_stage1_envs, collect_stage1


def make_stage2_rollout_fn(
    model: BridgeActorCritic,
    num_envs: int,
    rollout_len: int,
    sparse_only: bool = False,
    league_mode: bool = True,
    max_match_ticks: int = 3600,
    boss_heavy: bool = False,
):
    """JIT-compiled Stage 2 full 5-goal Hypixel The Bridge 1v1 rollout collector.

    When league_mode=True:
      - Standard (Section 6): 50% self-play, 30% historical pool, 15% Uncapped Killaura, 5% Sweat-Bot
      - Boss-heavy fine-tune: 25% self-play, 15% historical pool, 40% Uncapped Killaura, 20% Sweat-Bot
    When league_mode=False (Arm A naive self-play):
      - 100% envs: Red = current policy (pure naive self-play, sparse rewards only)
    """
    if not league_mode:
        n_self, n_hist, n_kill = num_envs, 0, 0
    elif boss_heavy:
        n_self = int(num_envs * 0.25)
        n_hist = int(num_envs * 0.15)
        n_kill = int(num_envs * 0.40)
    else:
        n_self = int(num_envs * 0.50)
        n_hist = int(num_envs * 0.30)
        n_kill = int(num_envs * 0.15)
    i_self_end = n_self
    i_hist_end = n_self + n_hist
    i_kill_end = n_self + n_hist + n_kill

    env_idx = jnp.arange(num_envs)
    is_self_opp = env_idx < i_self_end
    is_hist_opp = (env_idx >= i_self_end) & (env_idx < i_hist_end)
    is_kill_opp = (env_idx >= i_hist_end) & (env_idx < i_kill_end)
    is_sweat_opp = env_idx >= i_kill_end

    @jax.jit
    def init_stage2_envs(rng):
        states = jax.vmap(lambda _: reset_match(cage_ticks=TRAIN_CAGE_TICKS, max_ticks=max_match_ticks))(
            jnp.arange(num_envs)
        )
        kx, kz, ky = jax.random.split(rng, 3)
        jx = jax.random.uniform(kx, (num_envs, 2), minval=-0.45, maxval=0.45)
        jz = jax.random.uniform(kz, (num_envs, 2), minval=-0.45, maxval=0.45)
        jyaw = jax.random.uniform(ky, (num_envs, 2), minval=-10.0, maxval=10.0)
        states = states._replace(
            players=states.players._replace(
                x=states.players.x + jx,
                z=states.players.z + jz,
                yaw=((states.players.yaw + jyaw + 180.0) % 360.0) - 180.0,
            )
        )
        h_blue = jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32)
        h_red = jnp.zeros((num_envs, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d = jnp.ones((num_envs,), dtype=jnp.bool_)
        return states, h_blue, h_red, d

    @jax.jit
    def collect_stage2(params, hist_params, states, h_blue, h_red, d_prev, shaping_w: jnp.ndarray, rng: jax.Array):
        def step_fn(carry, _):
            st, hb, hr, d_c, key = carry
            key, k0, k1_self, k1_hist = jax.random.split(key, 4)

            obs_both = jax.vmap(get_obs)(st)  # [B, 2, OBS_DIM]
            obs0 = obs_both[:, 0, :]
            obs1 = obs_both[:, 1, :]

            # Player 0 (Blue = learner)
            hb_next, logits0, vals0 = model.apply(params, hb, obs0[None, :, :], d_c[None, :])
            a0, lp0, _ = sample_actions_and_logp(k0, logits0[0])
            val0 = vals0[0]

            # Player 1 (Red = league opponent)
            hr_self, logits1_self, _ = model.apply(params, hr, obs1[None, :, :], d_c[None, :])
            a1_self, _, _ = sample_actions_and_logp(k1_self, logits1_self[0])

            if league_mode:
                hr_hist, logits1_hist, _ = model.apply(hist_params, hr, obs1[None, :, :], d_c[None, :])
                a1_hist, _, _ = sample_actions_and_logp(k1_hist, logits1_hist[0])
                a1_kill, unc_kill, aim_kill = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
                a1_sweat, unc_sweat, aim_sweat = jax.vmap(lambda s: sweat_bot_action(s, 1))(st)

                a1 = jnp.where(
                    is_self_opp[:, None], a1_self,
                    jnp.where(
                        is_hist_opp[:, None], a1_hist,
                        jnp.where(is_kill_opp[:, None], a1_kill, a1_sweat),
                    ),
                )
                hr_next = jnp.where(is_hist_opp[:, None], hr_hist, hr_self)
                unc1 = jnp.where(is_kill_opp, unc_kill, jnp.where(is_sweat_opp, unc_sweat, False))
                aim1 = jnp.where(is_kill_opp[:, None], aim_kill, jnp.where(is_sweat_opp[:, None], aim_sweat, 0.0))
            else:
                a1 = a1_self
                hr_next = hr_self
                unc1 = jnp.zeros(num_envs, dtype=jnp.bool_)
                aim1 = jnp.zeros((num_envs, 2), dtype=jnp.float32)

            actions = jnp.stack([a0, a1], axis=1)
            unc = jnp.stack([jnp.zeros(num_envs, dtype=jnp.bool_), unc1], axis=1)
            aim = jnp.stack([jnp.zeros((num_envs, 2), dtype=jnp.float32), aim1], axis=1)

            st_next, m = jax.vmap(step_env)(st, actions, unc, aim)
            rew = jax.vmap(lambda s_, m_: compute_stage2_reward(s_, m_, 0, shaping_w, sparse_only=sparse_only))(st_next, m)
            ndone = st_next.done

            # Auto-reset finished 5-goal matches
            fresh_one = reset_match(cage_ticks=TRAIN_CAGE_TICKS, max_ticks=max_match_ticks)
            st_out = jax.tree.map(
                lambda a, b: jnp.where(ndone.reshape((-1,) + (1,) * (b.ndim - 1)), a[None, ...], b),
                fresh_one, st_next,
            )

            tr = Transition(
                obs=obs0, done=d_c, action=a0, log_prob=lp0,
                value=val0, reward=rew, next_done=ndone,
            )
            return (st_out, hb_next, hr_next, ndone, key), tr

        (st_end, hb_end, hr_end, d_end, _), traj = jax.lax.scan(
            step_fn, (states, h_blue, h_red, d_prev, rng), None, length=rollout_len
        )
        obs_last = jax.vmap(get_obs)(st_end)[:, 0, :]
        _, _, last_v = model.apply(params, hb_end, obs_last[None, :, :], d_end[None, :])
        return st_end, hb_end, hr_end, d_end, traj, last_v[0]

    return init_stage2_envs, collect_stage2


def run_synthetic_bc_warmstart(model: BridgeActorCritic, params, rng: jax.Array, bc_steps: int = 160, num_envs: int = 128):
    """Arm C: Converged in-simulator synthetic micro-controller BC + DAgger warm-start (zero external datasets).

    Collects stateful continuous trajectories from tiny scripted in-sim controllers across full match arcs:
      - 35% Drill 0: 45-deg Ninja speed-bridger across 20-block void gap
      - 65% Full 1v1 Bridge: Human-constrained bridge_micro_controller_action vs Uncapped Killaura & Sweat-Bot
    Runs 4 gradient epochs per batch + DAgger rollout mixing on the second half for zero-drift 1-wide bridge control.
    """
    n_bridge = int(num_envs * 0.35)
    n_match = num_envs - n_bridge
    n_m_kill = int(n_match * 0.70)
    seq_len = 96
    bc_epochs = 4

    bc_schedule = optax.cosine_decay_schedule(init_value=1.5e-3, decay_steps=max(bc_steps * bc_epochs, 1), alpha=0.1)
    tx_bc = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(bc_schedule))
    opt_bc = tx_bc.init(params)

    kb0, km0 = jax.random.split(rng)
    st_b = jax.vmap(lambda k: reset_solo_drill(k, jnp.int32(0)))(jax.random.split(kb0, n_bridge))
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
            a_pol = jnp.stack([jnp.argmax(h_l, axis=-1).astype(jnp.int32) for h_l in split_logits(logits[0])], axis=-1)
            use_pol = jax.random.bernoulli(kd, dagger_prob, shape=(n_bridge,))
            a0 = jnp.where(use_pol[:, None], a_pol, a_exp)
            a1 = jnp.zeros_like(a0).at[:, 8].set(5).at[:, 9].set(4)
            st_n, _ = jax.vmap(step_env)(st, jnp.stack([a0, a1], axis=1))
            rst = st_n.done | (st_n.players.z[:, 0] >= 1.0)
            fresh_b = jax.vmap(lambda k_: reset_solo_drill(k_, jnp.int32(0)))(jax.random.split(kr, n_bridge))
            st_out = jax.tree.map(lambda a, b: jnp.where(rst.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), fresh_b, st_n)
            return (st_out, hr_n, k), (obs0, a_exp, st.done)

        def step_match(carry, _):
            st, hr, k = carry
            k, kd = jax.random.split(k)
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            a_exp = jax.vmap(lambda s: bridge_micro_controller_action(s, 0))(st)
            hr_n, logits, _ = model.apply(par, hr, obs0[None, :, :], st.done[None, :])
            a_pol = jnp.stack([jnp.argmax(h_l, axis=-1).astype(jnp.int32) for h_l in split_logits(logits[0])], axis=-1)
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
            st_out = jax.tree.map(lambda a, b: jnp.where(st_n.done.reshape((-1,) + (1,) * (b.ndim - 1)), a[None, ...], b), fresh_m, st_n)
            return (st_out, hr_n, k), (obs0, a_exp, st.done)

        kb, km = jax.random.split(key)
        (st_b_end, hb_end, _), (obs_b, act_b, done_b) = jax.lax.scan(step_bridge, (st_b_in, h_roll_in[:n_bridge], kb), None, length=seq_len)
        (st_m_end, hm_end, _), (obs_m, act_m, done_m) = jax.lax.scan(step_match, (st_m_in, h_roll_in[n_bridge:], km), None, length=seq_len)
        obs = jnp.concatenate([obs_b, obs_m], axis=1)
        act = jnp.concatenate([act_b, act_m], axis=1)
        done = jnp.concatenate([done_b, done_m], axis=1)
        return st_b_end, st_m_end, jnp.concatenate([hb_end, hm_end], axis=0), obs, act, done

    @jax.jit
    def bc_update(par, opt_s, h_in, obs, act, done):
        def epoch_step(carry, _):
            p, o = carry
            def loss_fn(p_):
                h_new, logits, _ = model.apply(p_, h_in, obs, done)
                heads = split_logits(logits)
                loss = 0.0
                for i, h_log in enumerate(heads):
                    log_p = jax.nn.log_softmax(h_log, axis=-1)
                    nll = -jnp.take_along_axis(log_p, act[..., i : i + 1], axis=-1)[..., 0]
                    loss = loss + jnp.mean(nll)
                return loss, h_new

            (loss, h_out), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            updates, o_n = tx_bc.update(grads, o, p)
            return (optax.apply_updates(p, updates), o_n), (loss, h_out)

        (par_n, opt_n), (losses, h_outs) = jax.lax.scan(epoch_step, (par, opt_s), None, length=bc_epochs)
        return par_n, opt_n, h_outs[-1], losses[-1]

    pbar = tqdm(range(bc_steps), desc="Arm C DAgger-BC warm-start")
    for step in pbar:
        rng, k = jax.random.split(rng)
        # First 45% pure expert BC -> second 55% DAgger mixing (0 -> 0.65 policy execution)
        dag_p = jnp.float32(0.0 if step < int(bc_steps * 0.45) else min(0.65, (step - bc_steps * 0.45) / (bc_steps * 0.40)))
        st_b, st_m, h_roll, obs, act, done = collect_bc_batch(params, st_b, st_m, h_roll, dag_p, k)
        params, opt_bc, h_bc, loss = bc_update(params, opt_bc, h_bc, obs, act, done)
        if (step + 1) % 10 == 0 or step == bc_steps - 1:
            pbar.set_postfix(bc_loss=f"{float(loss):.3f}", dag=f"{float(dag_p):.2f}")
    return params


async def run_training(args):
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    rng = jax.random.PRNGKey(args.seed)

    B = args.num_envs
    T = args.rollout_len
    steps_per_update = B * T
    total_updates = max(1, args.total_steps // steps_per_update)
    eval_every = max(1, total_updates // args.num_evals)

    print(f"=== Starting {args.arm.upper()} | devices={jax.devices()} | B={B}, T={T}, total_steps={total_updates * steps_per_update:,} ({total_updates} updates) ===")

    model, params, tx, opt_state = init_policy(rng, lr=args.lr, total_updates=total_updates)
    update_fn = make_ppo_update_fn(
        model, tx,
        num_minibatches=args.num_minibatches,
        update_epochs=args.update_epochs,
        ent_coef=args.ent_coef,
    )
    eval_vs_bot, eval_void_bridging = make_evaluator(
        model,
        num_matches=args.eval_matches,
        eval_max_ticks=args.eval_max_ticks,
        eval_cage_ticks=15,
    )

    # Open shared canonical Qualia table for live tracking across all arms!
    eval_table = None
    if not args.smoke_test:
        eval_table = qualia.table(
            args.table_name,
            title="Hypixel Bridge RL ablation and emergent tech curves",
        )

    log_path = f"results/gate2_{args.arm}_log.jsonl"
    best_killaura_wr = -1.0
    env_steps = 0
    t_start = time.perf_counter()

    async def do_eval(stage_label: str, cur_params, step_count: int):
        nonlocal best_killaura_wr
        e0 = time.perf_counter()
        k_rng, s_rng = jax.random.split(jax.random.PRNGKey(step_count + 17))
        k_out = eval_vs_bot(cur_params, "killaura", k_rng)
        s_out = eval_vs_bot(cur_params, "sweat", s_rng)
        b_out = eval_void_bridging(cur_params)
        jax.block_until_ready(k_out[0])

        k_sum = summarize_eval_arrays(k_out[0], k_out[1], k_out[3], b_out)
        s_sum = summarize_eval_arrays(s_out[0], s_out[1], s_out[3], b_out)
        eval_s = time.perf_counter() - e0

        rec = {
            "arm": args.arm,
            "stage": stage_label,
            "env_steps": int(step_count),
            "wall_sec": float(time.perf_counter() - t_start),
            "killaura_wr": float(k_sum["win_rate"]),
            "killaura_goal_diff": float(k_sum["goal_diff"]),
            "sweat_wr": float(s_sum["win_rate"]),
            "sweat_goal_diff": float(s_sum["goal_diff"]),
            "solo_bridge_bps": float(k_sum["solo_bridge_bps"]),
            "solo_cross_rate": float(k_sum["solo_cross_rate"]),
            "match_bridge_bps": float(k_sum["match_bridge_bps"]),
            "yaw_45_ratio": float(k_sum["yaw_45_ratio"]),
            "sneak_cadence_hz": float(k_sum["sneak_cadence_hz"]),
            "wtap_ratio": float(k_sum["wtap_ratio"]),
            "clutch_save_rate": float(k_sum["clutch_save_rate"]),
            "hippo_blocks": float(k_sum["hippo_blocks_per_match"]),
            "pickaxe_breaks": float(k_sum["pickaxe_breaks_per_match"]),
            "bow_hit_rate": float(k_sum["bow_hit_rate"]),
            "gapple_efficiency": float(k_sum["gapple_efficiency"]),
            "bypass_goal_rate": float(k_sum["bypass_goal_rate"]),
            "void_kills": float(k_sum["void_kills_per_match"]),
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        if eval_table is not None:
            row_id = f"{args.arm}:{stage_label}:step-{step_count}"
            receipt = await eval_table.write([rec], row_ids=[row_id])
            await eval_table.flush()
            if step_count == 0:
                print(f"EVAL_TABLE_ID: {receipt.get('table_id') or receipt.get('claim_id')}")

        print(
            f"[{args.arm} | {stage_label} | step {step_count:>10,d} | {eval_s:.1f}s eval] "
            f"vs Killaura WR={rec['killaura_wr']*100:5.1f}% (gd={rec['killaura_goal_diff']:+.2f}) | "
            f"vs Sweat WR={rec['sweat_wr']*100:5.1f}% | "
            f"Bridge={rec['solo_bridge_bps']:.2f} b/s (45°={rec['yaw_45_ratio']*100:.0f}%) | "
            f"W-tap={rec['wtap_ratio']*100:.0f}% | Clutch={rec['clutch_save_rate']*100:.0f}% | "
            f"Bypass={rec['bypass_goal_rate']*100:.0f}% | Hippo={rec['hippo_blocks']:.1f} | Bow={rec['bow_hit_rate']*100:.0f}%"
        )
        save_ckpt(f"checkpoints/{args.arm}_latest.pkl", cur_params, rec)
        if rec["killaura_wr"] >= best_killaura_wr:
            best_killaura_wr = rec["killaura_wr"]
            save_ckpt(f"checkpoints/{args.arm}_best.pkl", cur_params, rec)
        return rec

    # Initial step-0 evaluation (or resume from checkpoint!)
    if args.resume_ckpt:
        params, prev_meta = load_ckpt(args.resume_ckpt)
        env_steps = int(prev_meta.get("env_steps", 0))
        best_killaura_wr = float(prev_meta.get("killaura_wr", -1.0))
        print(f"Resumed {args.arm} from {args.resume_ckpt} at step={env_steps:,}, prev_best_wr={best_killaura_wr*100:.1f}%")
    else:
        await do_eval("init", params, 0)

    # ------------------------------------------------------------------
    # Optional Stage 1 (Arm B) or Synthetic BC Warm-Start (Arm C)
    # ------------------------------------------------------------------
    if args.arm == "arm_b" and not args.resume_ckpt:
        s1_updates = max(1, int(total_updates * 0.20))
        s2_updates = max(1, total_updates - s1_updates)

        init_s1, collect_s1 = make_stage1_rollout_fn(model, B, T)
        rng, k_init = jax.random.split(rng)
        s1_states, s1_h, s1_d = init_s1(k_init)

        pbar1 = tqdm(range(s1_updates), desc="Arm B Stage 1 (Solo)")
        s1_eval_every = max(1, s1_updates // 4)
        for u in pbar1:
            rng, k_col, k_upd = jax.random.split(rng, 3)
            h_init = s1_h
            s1_states, s1_h, s1_d, traj, last_v = collect_s1(params, s1_states, s1_h, s1_d, k_col)
            params, opt_state, aux = update_fn(params, opt_state, h_init, traj, last_v, k_upd)
            env_steps += steps_per_update
            if (u + 1) % 5 == 0 or u == s1_updates - 1:
                pbar1.set_postfix(rew=f"{float(jnp.mean(traj.reward)):.3f}", ent=f"{float(aux['entropy']):.2f}")
            if (u + 1) % s1_eval_every == 0 or u == s1_updates - 1:
                await do_eval("stage1", params, env_steps)
        save_ckpt("checkpoints/arm_b_stage1.pkl", params, {"env_steps": env_steps})

    elif args.arm == "arm_c" and not args.resume_ckpt:
        s2_updates = total_updates
        rng, k_bc = jax.random.split(rng)
        params = run_synthetic_bc_warmstart(
            model, params, k_bc,
            bc_steps=10 if args.smoke_test else args.bc_steps,
            num_envs=min(B, 256),
        )
        await do_eval("bc_warmstart", params, 0)
        save_ckpt("checkpoints/arm_c_bc.pkl", params, {"env_steps": 0, "stage": "bc_warmstart"})
        # Re-init optimizer for sparse Stage 2 RL fine-tuning
        _, _, tx, opt_state = init_policy(rng, lr=args.lr * 0.5, total_updates=s2_updates)
        update_fn = make_ppo_update_fn(
            model, tx,
            num_minibatches=args.num_minibatches,
            update_epochs=args.update_epochs,
            ent_coef=args.ent_coef,
        )
    else:
        # Arm A: Naive sparse-reward self-play PPO directly in full 1v1 Bridge
        s2_updates = total_updates

    # ------------------------------------------------------------------
    # Stage 2: Full 5-Goal Persistent-Block Hypixel The Bridge Self-Play
    # ------------------------------------------------------------------
    sparse_only = (args.arm == "arm_a") or args.sparse_only
    league_mode = (args.arm != "arm_a")
    init_s2, collect_s2 = make_stage2_rollout_fn(
        model, B, T,
        sparse_only=sparse_only,
        league_mode=league_mode,
        max_match_ticks=args.train_max_ticks,
        boss_heavy=args.boss_heavy,
    )
    rng, k_s2_init = jax.random.split(rng)
    s2_states, hb, hr, d_prev = init_s2(k_s2_init)

    # Historical opponent pool (ring buffer of 8 snapshots)
    hist_pool = [params]
    hist_params = params
    hist_add_every = max(1, s2_updates // 16)
    s2_eval_every = max(1, s2_updates // max(args.num_evals - 4 if args.arm == "arm_b" else args.num_evals, 1))

    pbar2 = tqdm(range(s2_updates), desc=f"{args.arm.upper()} Stage 2 (1v1)")
    for u in pbar2:
        rng, k_col, k_upd = jax.random.split(rng, 3)
        prog = u / max(s2_updates - 1, 1)
        # Linearly anneal dense shaping to 0 across the first half of Stage 2!
        if args.arm == "arm_c":
            # Arm C runs Stage 2 League Self-Play PPO (light shaping 0.4 -> 0 in first 50%, pure sparse in second 50%)
            shaping_w = jnp.float32(max(0.0, 0.40 * (1.0 - 2.0 * prog)))
        elif args.arm == "arm_a":
            shaping_w = jnp.float32(0.0)
        else:
            shaping_w = jnp.float32(max(0.0, 1.0 - 2.0 * prog))

        # Refresh historical opponent snapshot periodically
        if league_mode and u > 0 and (u % hist_add_every == 0):
            hist_pool.append(params)
            if len(hist_pool) > 8:
                hist_pool.pop(0)
        if league_mode and (u % 5 == 0):
            hist_params = hist_pool[int(np.random.randint(0, len(hist_pool)))]

        h_init = hb
        s2_states, hb, hr, d_prev, traj, last_v = collect_s2(
            params, hist_params, s2_states, hb, hr, d_prev, shaping_w, k_col
        )
        params, opt_state, aux = update_fn(params, opt_state, h_init, traj, last_v, k_upd)
        env_steps += steps_per_update

        if (u + 1) % 5 == 0 or u == s2_updates - 1:
            sps = env_steps / max(time.perf_counter() - t_start, 1e-3)
            pbar2.set_postfix(
                rew=f"{float(jnp.mean(traj.reward)):.4f}",
                shp=f"{float(shaping_w):.2f}",
                ent=f"{float(aux['entropy']):.2f}",
                sps=f"{sps/1e3:.0f}k",
            )
        if (u + 1) % s2_eval_every == 0 or u == s2_updates - 1:
            await do_eval("stage2", params, env_steps)

    if eval_table is not None:
        await eval_table.flush()
    print(f"=== Finished {args.arm.upper()} in {(time.perf_counter() - t_start)/60:.2f} min | best Killaura WR={best_killaura_wr*100:.1f}% ===")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["arm_a", "arm_b", "arm_c"], required=True)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-len", type=int, default=128)
    parser.add_argument("--total-steps", type=int, default=100_000_000)
    parser.add_argument("--num-evals", type=int, default=16)
    parser.add_argument("--eval-matches", type=int, default=64)
    parser.add_argument("--eval-max-ticks", type=int, default=3600)
    parser.add_argument("--train-max-ticks", type=int, default=3600)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--bc-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--table-name", type=str, default="bridge-rl-ablation-curves")
    parser.add_argument("--resume-ckpt", type=str, default="")
    parser.add_argument("--boss-heavy", action="store_true")
    parser.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.num_envs = 16
        args.rollout_len = 16
        args.total_steps = 512
        args.num_evals = 2
        args.eval_matches = 4
        args.eval_max_ticks = 200
        args.train_max_ticks = 200
        args.num_minibatches = 2
        args.update_epochs = 1

    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
