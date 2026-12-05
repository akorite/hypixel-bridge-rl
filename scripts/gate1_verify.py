"""Gate 1: Standardized Hypixel 1.8.9 Bridge Verification & GPU Throughput Pilot."""

import argparse
import asyncio
import functools
import json
import os
import time
import numpy as np
import jax
import jax.numpy as jnp
import qualia

from bridge_rl.constants import (
    SLOT_SWORD, SLOT_BLOCKS, SLOT_PICKAXE, SLOT_BOW, SLOT_GAPPLE,
    VOX_AIR, VOX_CLAY_BLUE, VOX_BRIDGE_WHITE,
    GOALS_TO_WIN, MAX_MATCH_TICKS, ACTION_DIMS,
    ARROW_COOLDOWN_TICKS, GAPPLE_EAT_TICKS, ABSORPTION_COOLDOWN_TICKS,
    HURT_TIME_TICKS,
)
from bridge_rl.map_builder import build_base_arena, verify_arena_symmetry
from bridge_rl.physics import get_voxel, step_player_movement
from bridge_rl.env import reset_match, reset_solo_drill, step_env
from bridge_rl.obs import get_obs, OBS_DIM
from bridge_rl.bots import (
    killaura_bot_action, sweat_bot_action,
    flat_crouch_bridge_action, ninja_speed_bridge_action,
)


def _act(fwd=0, strafe=0, sprint=0, sneak=0, jump=0, slot=0, lmb=0, rmb=0, dyaw=5, dpitch=4):
    """Build single-player discrete action int32[10] (dyaw=5 -> 0 deg, dpitch=4 -> 0 deg)."""
    return jnp.array([fwd, strafe, sprint, sneak, jump, slot, lmb, rmb, dyaw, dpitch], dtype=jnp.int32)


def test_diagonal_sneak_and_bridging():
    """Verify 45-degree diagonal sneak ~1.414x speedup and Ninja speed-bridge vs flat crouch-bridge."""
    grid, _, _ = build_base_arena()
    grid_j = jnp.asarray(grid, dtype=jnp.uint8)

    @jax.jit
    def measure_sneak_speed(yaw_deg, fwd, strafe):
        def body(_, carry):
            x, y, z, vx, vy, vz, og = carry
            x, y, z, vx, vy, vz, og, _ = step_player_movement(
                grid_j, x, y, z, vx, vy, vz,
                jnp.float32(yaw_deg), og, jnp.bool_(False), jnp.bool_(True), jnp.bool_(False),
                jnp.int32(fwd), jnp.int32(strafe), jnp.bool_(False),
            )
            return (x, y, z, vx, vy, vz, og)

        # Start on wide flat Blue island apron at (0.5, 92.0, -25.5), run 25 ticks to reach steady state
        init = (jnp.float32(0.5), jnp.float32(92.0), jnp.float32(-25.5),
                jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0), jnp.bool_(True))
        s20 = jax.lax.fori_loop(0, 20, body, init)
        s21 = body(0, s20)
        disp = jnp.sqrt((s21[0] - s20[0]) ** 2 + (s21[2] - s20[2]) ** 2)
        return disp * 20.0  # blocks/sec

    straight_bps = float(measure_sneak_speed(0.0, 1, 0))
    diag_bps = float(measure_sneak_speed(45.0, 1, 1))
    ratio = diag_bps / straight_bps
    print(f"[Test 1a] Straight sneak: {straight_bps:.4f} b/s | 45-deg diag sneak: {diag_bps:.4f} b/s | ratio = {ratio:.4f}x")
    assert 1.39 <= ratio <= 1.43, f"Expected ~1.414x diagonal sneak ratio, got {ratio:.4f}"

    # 20-block void gap bridging test (z = -21 -> z = 0)
    @functools.partial(jax.jit, static_argnums=(0,))
    def run_bridge_controller(is_ninja: bool):
        st = reset_solo_drill(jax.random.PRNGKey(0), jnp.int32(0))
        # Start near edge z=-20.7 facing +Z
        p = st.players._replace(
            z=st.players.z.at[0].set(-20.8),
            yaw=st.players.yaw.at[0].set(135.0 if is_ninja else 180.0),
            pitch=st.players.pitch.at[0].set(79.5 if is_ninja else 79.0),
            slot=st.players.slot.at[0].set(SLOT_BLOCKS),
        )
        st = st._replace(players=p)

        def step_fn(carry, _):
            s, crossed_tick, fell, nan_seen = carry
            a0 = ninja_speed_bridge_action(s, 0) if is_ninja else flat_crouch_bridge_action(s, 0)
            a1 = _act()
            actions = jnp.stack([a0, a1], axis=0)
            s_next, m = step_env(s, actions)
            z0 = s_next.players.z[0]
            y0 = s_next.players.y[0]
            has_nan = jnp.isnan(z0) | jnp.isnan(y0) | jnp.isnan(s_next.players.x[0])
            crossed = (z0 >= 0.0) & (crossed_tick < 0)
            crossed_tick = jnp.where(crossed, s_next.tick, crossed_tick)
            fell = fell | (y0 < 85.0)
            return (s_next, crossed_tick, fell, nan_seen | has_nan), z0

        (s_end, c_tick, fell, nan_seen), zs = jax.lax.scan(
            step_fn, (st, jnp.int32(-1), jnp.bool_(False), jnp.bool_(False)), None, length=450
        )
        return c_tick, fell, nan_seen, s_end.players.z[0], 128 - s_end.players.blocks[0]

    flat_ticks, flat_fell, flat_nan, flat_z, flat_blocks = [x.item() for x in run_bridge_controller(False)]
    ninja_ticks, ninja_fell, ninja_nan, ninja_z, ninja_blocks = [x.item() for x in run_bridge_controller(True)]

    flat_bps_gap = 20.8 / (flat_ticks / 20.0) if flat_ticks > 0 else 0.0
    ninja_bps_gap = 20.8 / (ninja_ticks / 20.0) if ninja_ticks > 0 else 0.0
    print(
        f"[Test 1b] 20-block void gap:\n"
        f"  Flat crouch-bridge : ticks={flat_ticks}, speed={flat_bps_gap:.2f} b/s, fell={flat_fell}, blocks={flat_blocks}, end_z={flat_z:.2f}\n"
        f"  45-deg Ninja-bridge: ticks={ninja_ticks}, speed={ninja_bps_gap:.2f} b/s, fell={ninja_fell}, blocks={ninja_blocks}, end_z={ninja_z:.2f}"
    )
    assert not flat_nan and not ninja_nan, "NaN detected during bridging!"
    assert not flat_fell and flat_ticks > 0, f"Flat crouch-bridger failed to cross: ticks={flat_ticks}, fell={flat_fell}"
    assert not ninja_fell and ninja_ticks > 0, f"Ninja speed-bridger failed to cross: ticks={ninja_ticks}, fell={ninja_fell}"
    assert ninja_bps_gap > flat_bps_gap * 1.4, f"Ninja bridge ({ninja_bps_gap:.2f} b/s) not significantly faster than flat ({flat_bps_gap:.2f} b/s)!"
    return ratio, flat_bps_gap, ninja_bps_gap


def test_combat_kit_and_persistence():
    """Verify 1.8.9 sprint-reset KB, 0.6x slowdown, 10-tick hurt-time, bow + 3.5s regen,
    gapple full-heal + 60s absorption cd, persistent blocks across goals, CPS cap, zero tunneling.
    """
    # 1) Sprint-reset knockback, 0.6x attacker slowdown, 10-tick hurt-time, armor damage
    st = reset_match(cage_ticks=0)
    # Place Blue at (0.5, 92.0, 0.0) facing +Z (yaw=0), Red at (0.5, 92.0, 2.2) facing -Z
    p = st.players._replace(
        x=jnp.array([0.5, 0.5], dtype=jnp.float32),
        y=jnp.array([92.0, 92.0], dtype=jnp.float32),
        z=jnp.array([0.0, 2.2], dtype=jnp.float32),
        vx=jnp.zeros(2, dtype=jnp.float32),
        vy=jnp.zeros(2, dtype=jnp.float32),
        vz=jnp.array([0.25, 0.0], dtype=jnp.float32),
        yaw=jnp.array([0.0, 180.0], dtype=jnp.float32),
        pitch=jnp.array([0.0, 0.0], dtype=jnp.float32),
        on_ground=jnp.ones(2, dtype=jnp.bool_),
        sprinting=jnp.array([True, False], dtype=jnp.bool_),
        prev_forward=jnp.array([1, 0], dtype=jnp.int32),
        prev_sprint_btn=jnp.array([True, False], dtype=jnp.bool_),
    )
    st_sp = st._replace(players=p)

    # Tick 1: Blue sprint-hits Red with Iron Sword
    a_hit = jnp.stack([_act(fwd=1, sprint=1, slot=SLOT_SWORD, lmb=1), _act()], axis=0)
    s1, m1 = step_env(st_sp, a_hit)
    dmg_taken = float(20.0 - s1.players.hp[1])
    print(f"[Test 2a] Sword hit dmg={dmg_taken:.2f} (exp 5.60), Red hurt_time={int(s1.players.hurt_time[1])}, "
          f"Red vz={float(s1.players.vz[1]):.3f}, Blue sprinting_after={bool(s1.players.sprinting[0])}")
    assert abs(dmg_taken - 5.6) < 1e-4, f"Expected 5.6 damage after 20% leather armor, got {dmg_taken}"
    assert int(s1.players.hurt_time[1]) == HURT_TIME_TICKS
    assert bool(m1.sprint_melee_hit[0]) is True
    assert bool(s1.players.sprinting[0]) is False, "Sprint must clear immediately after sprint-hit!"
    # Compare KB against non-sprint hit from identical setup
    st_nosp = st._replace(players=p._replace(sprinting=jnp.array([False, False], dtype=jnp.bool_)))
    s1_nosp, _ = step_env(st_nosp, jnp.stack([_act(fwd=1, sprint=0, slot=SLOT_SWORD, lmb=1), _act()], axis=0))
    assert float(s1.players.vz[1]) > float(s1_nosp.players.vz[1]) + 0.35, "Sprint KB must add +0.5 extra horizontal KB!"
    assert float(s1.players.vz[0]) < float(s1_nosp.players.vz[0]) * 0.85, "Attacker must suffer 0.6x slowdown on sprint-hit!"

    # Verify 10-tick hurt-time invulnerability & W-tap sprint re-engagement
    s_cur = s1
    for t in range(HURT_TIME_TICKS - 1):
        # Hold W+Sprint continuously (NO W-tap!) and keep trying to hit
        s_cur = s_cur._replace(players=s_cur.players._replace(z=jnp.array([0.0, 2.0], dtype=jnp.float32)))
        s_cur, m_t = step_env(s_cur, a_hit)
        assert float(s_cur.players.hp[1]) == float(s1.players.hp[1]), f"Hurt-time violated at tick {t+1}!"
        assert bool(s_cur.players.sprinting[0]) is False, "Holding W+sprint without W-tap must NOT re-enable sprint!"

    # On tick 10 (hurt_time reaches 0), holding W+sprint hits WITHOUT sprint; doing a 1-tick W-tap re-enables sprint!
    s_wtap = s_cur._replace(players=s_cur.players._replace(z=jnp.array([0.0, 2.0], dtype=jnp.float32)))
    s_wtap, _ = step_env(s_wtap, jnp.stack([_act(fwd=0, sprint=0), _act()], axis=0))  # 1-tick W release
    s_wtap = s_wtap._replace(players=s_wtap.players._replace(z=jnp.array([0.0, 2.0], dtype=jnp.float32)))
    s_wtap, m_wtap = step_env(s_wtap, a_hit)
    assert bool(m_wtap.melee_hit[0]) and bool(m_wtap.sprint_melee_hit[0]) and bool(m_wtap.chained_wtap_hit[0]), \
        "1-tick W-tap must re-enable sprint-reset KB!"

    # Falling critical hit test (8.4 damage) — aim downward +15 deg from elevated jump height
    st_crit = st_nosp._replace(players=st_nosp.players._replace(
        y=jnp.array([92.5, 92.0], dtype=jnp.float32),
        vy=jnp.array([-0.15, 0.0], dtype=jnp.float32),
        pitch=jnp.array([15.0, 0.0], dtype=jnp.float32),
        on_ground=jnp.array([False, True], dtype=jnp.bool_),
    ))
    s_crit, _ = step_env(st_crit, jnp.stack([_act(slot=SLOT_SWORD, lmb=1), _act()], axis=0))
    crit_dmg = float(20.0 - s_crit.players.hp[1])
    print(f"[Test 2b] Falling crit dmg={crit_dmg:.2f} (exp 8.40) | W-tap sprint reset verified!")
    assert abs(crit_dmg - 8.4) < 1e-4, f"Expected 8.4 crit damage, got {crit_dmg}"

    # 2) Bow trajectory + 3.5s (70-tick) arrow regen
    st_bow = st._replace(players=p._replace(
        z=jnp.array([-5.0, 5.0], dtype=jnp.float32),
        vx=jnp.zeros(2, dtype=jnp.float32),
        vz=jnp.zeros(2, dtype=jnp.float32),
        pitch=jnp.array([-2.5, 0.0], dtype=jnp.float32),
        slot=jnp.array([SLOT_BOW, SLOT_SWORD], dtype=jnp.int32),
    ))
    s_b = st_bow
    for _ in range(20):
        s_b, _ = step_env(s_b, jnp.stack([_act(slot=SLOT_BOW, rmb=1), _act()], axis=0))
    s_b, m_fire = step_env(s_b, jnp.stack([_act(slot=SLOT_BOW, rmb=0), _act()], axis=0))
    assert bool(m_fire.arrow_fired[0]) and int(s_b.players.arrows[0]) == 0 and int(s_b.players.arrow_cd[0]) == ARROW_COOLDOWN_TICKS
    arrow_landed = False
    for t in range(ARROW_COOLDOWN_TICKS):
        s_b, m_b = step_env(s_b, jnp.stack([_act(slot=SLOT_BOW, rmb=0), _act()], axis=0))
        if bool(m_b.arrow_hit[0]):
            arrow_landed = True
    assert arrow_landed, "Full-draw arrow failed to hit target 10 blocks down the bridge!"
    assert int(s_b.players.arrows[0]) == 1, "Arrow failed to regenerate after 70 ticks (3.5s)!"
    print(f"[Test 2c] Bow hit & 70-tick (3.5s) arrow regen verified! Target HP after arrow={float(s_b.players.hp[1]):.2f}")

    # 3) Golden apple full-heal + 60s (1200-tick) absorption cooldown
    st_gap = st._replace(players=p._replace(
        hp=jnp.array([6.0, 20.0], dtype=jnp.float32),
        slot=jnp.array([SLOT_GAPPLE, SLOT_SWORD], dtype=jnp.int32),
    ))
    s_g = st_gap
    for t in range(GAPPLE_EAT_TICKS):
        s_g, m_g = step_env(s_g, jnp.stack([_act(slot=SLOT_GAPPLE, rmb=1), _act()], axis=0))
    assert bool(m_g.gapple_eaten[0]) and float(s_g.players.hp[0]) == 20.0 and float(s_g.players.absorption[0]) == 4.0
    assert int(s_g.players.absorption_cd[0]) == ABSORPTION_COOLDOWN_TICKS
    # Eat a 2nd apple while absorption cooldown is active: HP heals to 20, absorption stays 0!
    s_g = s_g._replace(players=s_g.players._replace(hp=jnp.array([8.0, 20.0], dtype=jnp.float32), absorption=jnp.zeros(2, dtype=jnp.float32)))
    for t in range(GAPPLE_EAT_TICKS):
        s_g, _ = step_env(s_g, jnp.stack([_act(slot=SLOT_GAPPLE, rmb=1), _act()], axis=0))
    assert float(s_g.players.hp[0]) == 20.0 and float(s_g.players.absorption[0]) == 0.0
    print("[Test 2d] Golden apple 32-tick full-heal + 60s absorption cooldown verified!")

    # 4) Persistent placed blocks & mined bridge gaps across goal resets + Efficiency II pickaxe mining
    st_per = reset_match(cage_ticks=10)
    # Open cage first
    for _ in range(10):
        st_per, _ = step_env(st_per, jnp.stack([_act(), _act()], axis=0))
    # Manually place a terracotta block at (0, 92, 0) and mine bridge block (0, 91, 1) with pickaxe
    p_mine = st_per.players._replace(
        x=jnp.array([0.5, 0.5], dtype=jnp.float32),
        y=jnp.array([92.0, 92.0], dtype=jnp.float32),
        z=jnp.array([-0.5, 25.5], dtype=jnp.float32),
        yaw=jnp.array([0.0, 180.0], dtype=jnp.float32),
        pitch=jnp.array([50.0, 0.0], dtype=jnp.float32),
        slot=jnp.array([SLOT_PICKAXE, SLOT_SWORD], dtype=jnp.int32),
    )
    st_per = st_per._replace(players=p_mine)
    # Place Blue clay at (2, 92, -23) directly to test persistence across goal reset
    ix_c, iy_c, iz_c = 2 + 14, 92 - 80, -23 + 36
    st_per = st_per._replace(grid=st_per.grid.at[ix_c, iy_c, iz_c].set(jnp.uint8(VOX_CLAY_BLUE)))
    broke_tick = -1
    for t in range(1, 8):
        st_per, m_m = step_env(st_per, jnp.stack([_act(slot=SLOT_PICKAXE, lmb=1), _act()], axis=0))
        if bool(m_m.pickaxe_break[0]):
            broke_tick = t
            break
    assert 4 <= broke_tick <= 6, f"Efficiency II pickaxe should break bridge/clay in ~5 ticks, took {broke_tick}"
    mined_xyz = st_per.players.mine_xyz[0]
    assert int(get_voxel(st_per.grid, mined_xyz[0], mined_xyz[1], mined_xyz[2])) == VOX_AIR

    # Now Blue steps into Red's 3x3 goal pit -> scores goal #1 -> cage reset!
    st_goal = st_per._replace(players=st_per.players._replace(
        x=jnp.array([0.5, 0.5], dtype=jnp.float32),
        y=jnp.array([90.0, 92.0], dtype=jnp.float32),
        z=jnp.array([30.0, -25.5], dtype=jnp.float32),
    ))
    st_after_goal, m_goal = step_env(st_goal, jnp.stack([_act(), _act()], axis=0))
    assert bool(m_goal.goal_scored[0]) and int(st_after_goal.scores[0]) == 1
    assert int(st_after_goal.cage_timer) == 10
    assert int(st_after_goal.grid[ix_c, iy_c, iz_c]) == VOX_CLAY_BLUE, "Placed terracotta MUST persist across goals!"
    assert int(get_voxel(st_after_goal.grid, mined_xyz[0], mined_xyz[1], mined_xyz[2])) == VOX_AIR, "Mined bridge gap MUST persist across goals!"
    print(f"[Test 2e] Efficiency II pickaxe ({broke_tick} ticks) + cross-goal block/gap persistence verified!")

    # 5) 12-14 CPS ceiling verification & Spawn cage drop zero-tunneling check
    st_cps = reset_match(cage_ticks=20)
    clicks_20 = 0
    for t in range(20):
        st_cps, _ = step_env(st_cps, jnp.stack([_act(slot=SLOT_SWORD, lmb=1), _act()], axis=0))
    from bridge_rl.env import _popcount20
    cps_val = int(_popcount20(st_cps.players.lmb_hist[0]))
    assert 12 <= cps_val <= 14, f"Expected 12-14 CPS ceiling under spam, got {cps_val} CPS"
    # Let player drop out of y=100 cage onto y=92 island floor (8-block drop) -> verify zero tunneling!
    for _ in range(30):
        st_cps, _ = step_env(st_cps, jnp.stack([_act(), _act()], axis=0))
    y_land = float(st_cps.players.y[0])
    assert abs(y_land - 92.0) < 1e-3 and bool(st_cps.players.on_ground[0]), f"Cage drop tunneled! y={y_land}"
    assert not bool(jnp.any(jnp.isnan(get_obs(st_cps)))), "Observation contains NaN!"
    print(f"[Test 2f] Human click ceiling={cps_val} CPS (in 12-14 band), 8-block cage drop landed at y={y_land:.3f} (zero tunneling), obs_dim={OBS_DIM} clean!")


def test_killaura_vs_random_and_benchmark(cpu_only: bool = False):
    """Verify Uncapped Killaura-Bot >95% win rate vs Random over 5-goal matches & benchmark throughput."""
    num_matches = 32 if cpu_only else 128
    eval_ticks = 3600

    @jax.jit
    def eval_killaura_vs_random(rng):
        states = jax.vmap(lambda _: reset_match(cage_ticks=10, max_ticks=eval_ticks))(jnp.arange(num_matches))

        def step_batch(carry, _):
            st, key = carry
            key, k_act = jax.random.split(key)

            def step_one(s, k):
                # Player 0 = Uncapped Killaura-Bot, Player 1 = Random Policy
                a0, unc0, aim0 = killaura_bot_action(s, 0)
                ks = jax.random.split(k, len(ACTION_DIMS))
                a1 = jnp.array([jax.random.randint(ks[i], (), 0, d) for i, d in enumerate(ACTION_DIMS)], dtype=jnp.int32)
                actions = jnp.stack([a0, a1], axis=0)
                unc = jnp.array([unc0, False], dtype=jnp.bool_)
                aim = jnp.stack([aim0, jnp.zeros(2, dtype=jnp.float32)], axis=0)
                s_next, _ = step_env(s, actions, uncapped_mask=unc, override_aim=aim)
                # Freeze finished matches
                s_out = jax.tree.map(lambda a, b: jnp.where(s.done, a, b), s, s_next)
                return s_out

            keys = jax.random.split(k_act, num_matches)
            st_next = jax.vmap(step_one)(st, keys)
            return (st_next, key), None

        (st_final, _), _ = jax.lax.scan(step_batch, (states, rng), None, length=eval_ticks)
        return st_final.scores, st_final.winner, st_final.done, st_final.tick

    t0 = time.perf_counter()
    scores, winners, dones, ticks = eval_killaura_vs_random(jax.random.PRNGKey(42))
    jax.block_until_ready(scores)
    t1 = time.perf_counter()

    wins = int(jnp.sum(winners == 0))
    losses = int(jnp.sum(winners == 1))
    wr = wins / num_matches
    avg_score0 = float(jnp.mean(scores[:, 0]))
    avg_score1 = float(jnp.mean(scores[:, 1]))
    print(
        f"[Test 3] Uncapped Killaura-Bot vs Random ({num_matches} 5-goal matches, {t1 - t0:.2f}s): "
        f"WR={wr * 100:.1f}% ({wins}W-{losses}L), avg score={avg_score0:.2f}-{avg_score1:.2f}, done={int(jnp.sum(dones))}/{num_matches}"
    )
    assert wr > 0.95, f"Expected Uncapped Killaura-Bot >95% WR vs Random, got {wr * 100:.1f}%"

    # Throughput benchmark
    best_sps = 0.0
    bench_results = {}
    batch_sizes = (64,) if cpu_only else (1024, 2048)
    for B in batch_sizes:
        n_steps = 64 if cpu_only else 128

        @jax.jit
        def bench_rollout(rng):
            states = jax.vmap(lambda _: reset_match(cage_ticks=10, max_ticks=6000))(jnp.arange(B))

            def step_batch(carry, _):
                st, key = carry
                key, _ = jax.random.split(key)

                def step_one(s):
                    obs = get_obs(s)
                    a0, unc0, aim0 = sweat_bot_action(s, 0)
                    a1, unc1, aim1 = killaura_bot_action(s, 1)
                    actions = jnp.stack([a0, a1], axis=0)
                    unc = jnp.array([unc0, unc1], dtype=jnp.bool_)
                    aim = jnp.stack([aim0, aim1], axis=0)
                    s_next, _ = step_env(s, actions, uncapped_mask=unc, override_aim=aim)
                    return s_next, obs[0, 0]

                st_next, dummy = jax.vmap(step_one)(st)
                return (st_next, key), jnp.mean(dummy)

            (st_end, _), out = jax.lax.scan(step_batch, (states, rng), None, length=n_steps)
            return out

        # Warmup JIT compile
        w0 = time.perf_counter()
        out = bench_rollout(jax.random.PRNGKey(1))
        jax.block_until_ready(out)
        compile_s = time.perf_counter() - w0

        # Timed measurement over 3 rollouts
        t_start = time.perf_counter()
        for r in range(3):
            out = bench_rollout(jax.random.PRNGKey(r + 10))
            jax.block_until_ready(out)
        elapsed = time.perf_counter() - t_start
        sps = (3 * B * n_steps) / elapsed
        bench_results[B] = {"steps_per_sec": sps, "compile_s": compile_s}
        best_sps = max(best_sps, sps)
        print(f"[Throughput] B={B}: {sps:,.0f} env steps/sec (compile {compile_s:.1f}s)")

    return wr, best_sps, bench_results


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-check", action="store_true", help="Run full unit tests + smaller batch on CPU without submitting gpu_steps_per_sec")
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}")
    g, _, p = build_base_arena()
    assert verify_arena_symmetry(g, p), "Arena symmetry failed!"
    print("[Test 0] Arena mirror symmetry PASSED.")

    diag_sneak_ratio, flat_bps, ninja_bps = test_diagonal_sneak_and_bridging()
    test_combat_kit_and_persistence()
    killaura_vs_random_wr, steps_per_sec, bench_results = test_killaura_vs_random_and_benchmark(cpu_only=args.cpu_check)

    # Estimate Gate 2 wall-clock runtime (e.g. 200M env steps total across Arm A + Arm B)
    eta_200m_min = (200_000_000 / max(steps_per_sec, 1.0)) / 60.0
    print(f"\n=== GATE 1 ALL TESTS PASSED ===")
    print(f"Peak throughput ({'CPU' if args.cpu_check else 'GPU'}): {steps_per_sec:,.0f} env steps/sec | Est. sim time for 200M steps: {eta_200m_min:.1f} min")

    os.makedirs("results", exist_ok=True)
    summary = {
        "devices": [str(d) for d in jax.devices()],
        "diag_sneak_ratio": diag_sneak_ratio,
        "flat_crouch_bridge_bps": flat_bps,
        "ninja_speed_bridge_bps": ninja_bps,
        "killaura_vs_random_wr": killaura_vs_random_wr,
        "steps_per_sec": steps_per_sec,
        "bench_results": bench_results,
        "est_gate2_200m_sim_min": eta_200m_min,
        "is_gpu": not args.cpu_check,
    }
    with open("results/gate1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Submit declared Gate 1 task outputs + undeclared bridging speeds to Qualia Knowledge
    r1 = await qualia.submit_variable(variable_name="diag_sneak_ratio", value=float(diag_sneak_ratio))
    r2 = await qualia.submit_variable(variable_name="killaura_vs_random_wr", value=float(killaura_vs_random_wr))
    r3 = await qualia.submit_variable(variable_name="sim_steps_per_sec", value=float(steps_per_sec))
    r4 = await qualia.add_evidence("flat_bps", description="Scripted flat crouch-bridge speed over 20-block void gap (blocks/sec)")
    r5 = await qualia.add_evidence("ninja_bps", description="Scripted 45-degree Ninja speed-bridge speed over 20-block void gap (blocks/sec)")
    print("Submitted Gate 1 evidence:", r1, r2, r3, r4, r5)


if __name__ == "__main__":
    asyncio.run(main())
