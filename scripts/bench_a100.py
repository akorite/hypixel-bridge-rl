"""Step 1: A100 GPU Throughput Pilot at B=2048 & B=4096, T=128 with wall-clock & cost projections."""

import asyncio
import json
import os
import time
import jax
import jax.numpy as jnp
import qualia

from bridge_rl.constants import TRAIN_CAGE_TICKS
from bridge_rl.env import reset_match, step_env
from bridge_rl.obs import get_obs
from bridge_rl.bots import killaura_bot_action, sweat_bot_action
from bridge_rl.ppo import init_policy, make_ppo_update_fn, Transition, compute_stage2_reward, sample_actions_and_logp, GRU_HIDDEN_DIM

HOURLY_RATE_USD = 2.87  # a100x1-12c170g reserved


def benchmark_config(B: int, T: int = 128):
    """Benchmark full GRU-PPO training throughput (PFSP rollout + obs + 4-epoch PPO update) on GPU."""
    rng = jax.random.PRNGKey(0)
    model, params, tx, opt_state = init_policy(rng, lr=3e-4, total_updates=500)
    update_fn = make_ppo_update_fn(model, tx, num_minibatches=8, update_epochs=4, ent_coef=0.0012, use_bc_kl=False)

    n_self = int(B * 0.35)
    n_hist = int(B * 0.35)
    n_kill = int(B * 0.20)
    env_idx = jnp.arange(B)
    is_self = env_idx < n_self
    is_hist = (env_idx >= n_self) & (env_idx < n_self + n_hist)
    is_kill = (env_idx >= n_self + n_hist) & (env_idx < n_self + n_hist + n_kill)
    is_sweat = env_idx >= n_self + n_hist + n_kill

    @jax.jit
    def init_envs():
        st = jax.vmap(lambda _: reset_match(cage_ticks=TRAIN_CAGE_TICKS, max_ticks=3600))(jnp.arange(B))
        hb = jnp.zeros((B, GRU_HIDDEN_DIM), dtype=jnp.float32)
        hr = jnp.zeros((B, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d = jnp.ones((B,), dtype=jnp.bool_)
        return st, hb, hr, d

    @jax.jit
    def rollout_fn(par, hpar, st_in, hb_in, hr_in, d_in, key):
        fresh = reset_match(cage_ticks=TRAIN_CAGE_TICKS, max_ticks=3600)

        def step_fn(carry, _):
            st, hb, hr, dc, k = carry
            k, k0, k1, k2 = jax.random.split(k, 4)
            obs_both = jax.vmap(get_obs)(st)
            obs0, obs1 = obs_both[:, 0, :], obs_both[:, 1, :]
            hb_n, log0, val0 = model.apply(par, hb, obs0[None, :, :], dc[None, :])
            a0, lp0, _ = sample_actions_and_logp(k0, log0[0])

            hr_s, log1s, _ = model.apply(par, hr, obs1[None, :, :], dc[None, :])
            a1s, _, _ = sample_actions_and_logp(k1, log1s[0])
            hr_h, log1h, _ = model.apply(hpar, hr, obs1[None, :, :], dc[None, :])
            a1h, _, _ = sample_actions_and_logp(k2, log1h[0])
            a1k, uk, aimk = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
            a1sw, usw, aimsw = jax.vmap(lambda s: sweat_bot_action(s, 1))(st)

            a1 = jnp.where(is_self[:, None], a1s, jnp.where(is_hist[:, None], a1h, jnp.where(is_kill[:, None], a1k, a1sw)))
            hr_n = jnp.where(is_hist[:, None], hr_h, hr_s)
            u1 = jnp.where(is_kill, uk, jnp.where(is_sweat, usw, False))
            aim1 = jnp.where(is_kill[:, None], aimk, jnp.where(is_sweat[:, None], aimsw, 0.0))

            st_n, m = jax.vmap(step_env)(
                st, jnp.stack([a0, a1], 1),
                jnp.stack([jnp.zeros(B, dtype=jnp.bool_), u1], 1),
                jnp.stack([jnp.zeros((B, 2), dtype=jnp.float32), aim1], 1),
            )
            rew = jax.vmap(lambda s_, m_: compute_stage2_reward(s_, m_, 0, jnp.float32(0.5), False))(st_n, m)
            nd = st_n.done
            st_o = jax.tree.map(lambda a, b: jnp.where(nd.reshape((-1,) + (1,) * (b.ndim - 1)), a[None, ...], b), fresh, st_n)
            tr = Transition(obs=obs0, done=dc, action=a0, log_prob=lp0, value=val0[0], reward=rew, next_done=nd)
            return (st_o, hb_n, hr_n, nd, k), tr

        (st_e, hb_e, hr_e, d_e, _), traj = jax.lax.scan(step_fn, (st_in, hb_in, hr_in, d_in, key), None, length=T)
        obs_l = jax.vmap(get_obs)(st_e)[:, 0, :]
        _, _, lv = model.apply(par, hb_e, obs_l[None, :, :], d_e[None, :])
        return st_e, hb_e, hr_e, d_e, traj, lv[0]

    st, hb, hr, d = init_envs()
    # Warmup compile
    c0 = time.perf_counter()
    h0 = hb
    st, hb, hr, d, traj, lv = rollout_fn(params, params, st, hb, hr, d, jax.random.PRNGKey(1))
    params, opt_state, aux = update_fn(params, opt_state, h0, traj, lv, jax.random.PRNGKey(2))
    jax.block_until_ready(lv)
    compile_s = time.perf_counter() - c0

    # Timed 4 updates
    n_iters = 4
    t0 = time.perf_counter()
    for i in range(n_iters):
        h0 = hb
        st, hb, hr, d, traj, lv = rollout_fn(params, params, st, hb, hr, d, jax.random.PRNGKey(10 + i))
        params, opt_state, aux = update_fn(params, opt_state, h0, traj, lv, jax.random.PRNGKey(20 + i))
    jax.block_until_ready(lv)
    dt = time.perf_counter() - t0
    train_sps = (n_iters * B * T) / dt
    sec_per_upd = dt / n_iters

    # Rollout-only sim throughput
    t1 = time.perf_counter()
    for i in range(n_iters):
        st, hb, hr, d, traj, lv = rollout_fn(params, params, st, hb, hr, d, jax.random.PRNGKey(50 + i))
    jax.block_until_ready(lv)
    sim_sps = (n_iters * B * T) / (time.perf_counter() - t1)

    return {
        "B": B, "T": T,
        "compile_s": compile_s,
        "sec_per_update": sec_per_upd,
        "train_steps_per_sec": train_sps,
        "rollout_steps_per_sec": sim_sps,
    }


async def main():
    print("JAX devices:", jax.devices())
    results = {}
    best_train_sps = 0.0
    best_B = 2048
    for B in (2048, 4096):
        try:
            r = benchmark_config(B, T=128)
            results[str(B)] = r
            if r["train_steps_per_sec"] > best_train_sps:
                best_train_sps = r["train_steps_per_sec"]
                best_B = B
            eta_200m_min = (200_000_000 / r["train_steps_per_sec"]) / 60.0
            cost_200m = (eta_200m_min / 60.0) * HOURLY_RATE_USD
            print(
                f"[A100 Bench] B={B}, T=128 | compile={r['compile_s']:.1f}s | "
                f"rollout={r['rollout_steps_per_sec']:,.0f} sps | full-PPO={r['train_steps_per_sec']:,.0f} sps ({r['sec_per_update']:.2f}s/upd) | "
                f"200M steps ~ {eta_200m_min:.1f} min (${cost_200m:.2f})"
            )
        except Exception as e:
            print(f"[A100 Bench] B={B} failed: {e}")

    # Total projection for 50M (Arm A) + 200M (Arm B) + 200M (Arm C) = 450M steps + eval overhead (~15%)
    tot_min = (450_000_000 / max(best_train_sps, 1.0)) / 60.0 * 1.20
    tot_cost = (tot_min / 60.0) * HOURLY_RATE_USD
    print(f"\nOptimal batch size: B={best_B} ({best_train_sps:,.0f} full-PPO train_steps/sec)")
    print(f"Projected wall-clock for 450M total steps (Arm A 50M + Arm B 200M + Arm C 200M + evals): {tot_min:.1f} min (~${tot_cost:.2f} at ${HOURLY_RATE_USD}/hr)")

    os.makedirs("results", exist_ok=True)
    with open("results/a100_bench.json", "w") as f:
        json.dump({"devices": [str(d) for d in jax.devices()], "best_B": best_B, "best_train_sps": best_train_sps, "proj_450m_min": tot_min, "proj_450m_usd": tot_cost, "configs": results}, f, indent=2)

    rec = await qualia.submit_variable(variable_name="a100_steps_per_sec", value=float(best_train_sps))
    print("Submitted a100_steps_per_sec:", rec)


if __name__ == "__main__":
    asyncio.run(main())
