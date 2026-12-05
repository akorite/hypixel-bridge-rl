"""Pure-JAX GPU-vectorized Boss Baselines (Uncapped Killaura-Bot, Scripted Hypixel Sweat-Bot)
and scripted bridging micro-controllers for Gate 1 verification and optional Arm C.
"""

import jax
import jax.numpy as jnp

from bridge_rl.constants import (
    SLOT_SWORD, SLOT_BLOCKS, SLOT_PICKAXE, SLOT_BOW, SLOT_GAPPLE,
    EYE_HEIGHT_STAND, EYE_HEIGHT_SNEAK, ATTACK_REACH, BLOCK_REACH,
    DYAW_BINS, DPITCH_BINS, DEG2RAD, RAD2DEG,
)
from bridge_rl.env import BridgeState, DYAW_BINS_JNP, DPITCH_BINS_JNP
from bridge_rl.physics import (
    get_voxel, is_solid_vox, is_breakable_vox,
    look_dir_from_yaw_pitch, raycast_voxels, ray_aabb_intersect,
)


def _wrap_deg(a: jnp.ndarray) -> jnp.ndarray:
    return ((a + 180.0) % 360.0) - 180.0


def _quantize_aim_delta(cur_yaw: jnp.ndarray, cur_pitch: jnp.ndarray, tgt_yaw: jnp.ndarray, tgt_pitch: jnp.ndarray):
    """Map desired (tgt_yaw, tgt_pitch) to nearest human-bounded discrete (dyaw_idx, dpitch_idx)."""
    dy = _wrap_deg(tgt_yaw - cur_yaw)
    dp = jnp.clip(tgt_pitch, -90.0, 90.0) - cur_pitch
    dy_idx = jnp.argmin(jnp.abs(DYAW_BINS_JNP - dy)).astype(jnp.int32)
    dp_idx = jnp.argmin(jnp.abs(DPITCH_BINS_JNP - dp)).astype(jnp.int32)
    return dy_idx, dp_idx


def _move_keys_toward(
    yaw_deg: jnp.ndarray,
    wx: jnp.ndarray,
    wz: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Convert desired world XZ move vector (wx, wz) into discrete (forward, strafe) keys
    relative to current player yaw (0=none, 1=+1 W/A, 2=-1 S/D).
    """
    yr = yaw_deg * DEG2RAD
    # Facing (+fwd): (-sin, cos); Left (+strafe): (cos, sin)
    fwd_proj = -wx * jnp.sin(yr) + wz * jnp.cos(yr)
    str_proj = wx * jnp.cos(yr) + wz * jnp.sin(yr)

    fwd_key = jnp.where(fwd_proj > 0.15, 1, jnp.where(fwd_proj < -0.15, 2, 0)).astype(jnp.int32)
    str_key = jnp.where(str_proj > 0.15, 1, jnp.where(str_proj < -0.15, 2, 0)).astype(jnp.int32)
    return fwd_key, str_key


def _check_front_obstacles(grid: jnp.ndarray, x: jnp.ndarray, y: jnp.ndarray, z: jnp.ndarray, dir_x: jnp.ndarray, dir_z: jnp.ndarray):
    """Inspect voxels ~0.9 blocks ahead along (dir_x, dir_z) for 1-block step, 2-block wall, and floor gap."""
    norm = jnp.maximum(jnp.sqrt(dir_x * dir_x + dir_z * dir_z), 1e-4)
    ux, uz = dir_x / norm, dir_z / norm
    fx = jnp.floor(x + ux * 0.95).astype(jnp.int32)
    fz = jnp.floor(z + uz * 0.95).astype(jnp.int32)
    fy = jnp.floor(y + 0.05).astype(jnp.int32)

    v_floor = get_voxel(grid, fx, fy - 1, fz)
    v_feet = get_voxel(grid, fx, fy, fz)
    v_head = get_voxel(grid, fx, fy + 1, fz)

    has_gap = ~is_solid_vox(v_floor)
    wall_1 = is_solid_vox(v_feet) & (~is_solid_vox(v_head))
    wall_2 = is_solid_vox(v_feet) & is_solid_vox(v_head)
    wall_breakable = is_breakable_vox(v_feet) | is_breakable_vox(v_head)
    return has_gap, wall_1, wall_2, wall_breakable


def killaura_bot_action(state: BridgeState, p_idx: int) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Uncapped Killaura-Bot (ZERO artificial handicaps):
    - Instant 360-degree aim lock onto opponent hitbox (bypasses human turn-rate cap)
    - Frame-perfect melee attack on the exact tick opponent enters <= 3.0 reach outside hurt-time (uncapped CPS)
    - Continuous sprint pursuit along bridge/islands (and straight into opponent 3x3 goal when ahead/opp dead)
    - Automatically jumps obstacles, mines blocking terracotta walls, bridges gaps, and eats gapple at critical HP.

    Returns:
        action: int32[10]
        uncapped: bool scalar (True)
        override_aim: float32[2] absolute (yaw, pitch) in degrees
    """
    p = state.players
    opp = 1 - p_idx
    sign = 1.0 if p_idx == 0 else -1.0  # +1 for Blue (attacks +Z), -1 for Red (attacks -Z)

    sx, sy, sz = p.x[p_idx], p.y[p_idx], p.z[p_idx]
    ox, oy, oz = p.x[opp], p.y[opp], p.z[opp]
    eye_y = sy + jnp.where(p.sneaking[p_idx], EYE_HEIGHT_SNEAK, EYE_HEIGHT_STAND)

    # Exact 360-degree aim vector to opponent chest center
    rx, ry, rz = ox - sx, (oy + 1.0) - eye_y, oz - sz
    hdist = jnp.sqrt(rx * rx + rz * rz)
    opp_yaw = jnp.arctan2(-rx, rz) * RAD2DEG
    opp_pitch = -jnp.arctan2(ry, jnp.maximum(hdist, 1e-4)) * RAD2DEG

    # Exact nearest distance & LOS to opponent under locked aim
    ldx, ldy, ldz = look_dir_from_yaw_pitch(opp_yaw, opp_pitch)
    r_hit, r_dist, _, _ = raycast_voxels(state.grid, sx, eye_y, sz, ldx, ldy, ldz, BLOCK_REACH, 16)
    a_ray, a_t, a_nearest = ray_aabb_intersect(sx, eye_y, sz, ldx, ldy, ldz, ox, oy, oz)
    opp_los = (~r_hit) | (r_dist >= a_t - 0.05)
    in_attack_reach = (a_nearest <= ATTACK_REACH) & a_ray & opp_los

    # Decide navigation target: rush opponent's 3x3 goal pit if past opponent or opponent is off-bridge/respawning,
    # otherwise pursue opponent aggressively!
    opp_goal_z = 30.5 if p_idx == 0 else -29.5
    self_ahead = (sz - oz) * sign > 2.5
    opp_falling = oy < 89.0
    opp_far_behind = (oz * sign < -22.0) & (sz * sign > 0.0)
    rush_goal = self_ahead | opp_falling | opp_far_behind

    tgt_x = jnp.where(rush_goal, 0.5, ox)
    tgt_z = jnp.where(rush_goal, opp_goal_z, oz)

    # Stay centered on 1-wide bridge when traversing z in [-20, 20], and route through front archway
    # (0.5, ±25.0) if approaching the goal room from lateral flanks so pillars at x=±4..5 never snag!
    on_bridge_z = (sz > -20.5) & (sz < 21.5)
    target_on_bridge_or_far = on_bridge_z & (jnp.abs(tgt_z - sz) > 2.5)
    archway_z = 24.5 if p_idx == 0 else -23.5
    approaching_from_side = rush_goal & ((sz * sign) < 25.0) & ((sz * sign) > 19.0) & (jnp.abs(sx - 0.5) > 2.2)
    nav_x = jnp.where(target_on_bridge_or_far | approaching_from_side, 0.5, tgt_x)
    nav_z = jnp.where(approaching_from_side, archway_z, tgt_z)

    wx = nav_x - sx
    wz = nav_z - sz
    wnorm = jnp.maximum(jnp.sqrt(wx * wx + wz * wz), 1e-4)
    ux, uz = wx / wnorm, wz / wnorm

    has_gap, wall_1, wall_2, wall_breakable = _check_front_obstacles(state.grid, sx, sy, sz, ux, uz)
    need_mine = wall_2 & wall_breakable & (~in_attack_reach)

    # Never jump over the opponent's recessed 3x3 goal pit — drop straight into it!
    near_opp_goal = (jnp.abs(sz - opp_goal_z) < 4.5) & (jnp.abs(sx - 0.5) < 3.0)

    # Emergency gapple ONLY at critical HP (<= 7.0) when not in immediate melee range or already eating
    want_gapple = (p.gapples[p_idx] > 0) & (
        ((p.hp[p_idx] <= 7.0) & (a_nearest > 3.6))
        | (p.eat_ticks[p_idx] > 0) & (p.hp[p_idx] <= 12.0) & (a_nearest > 2.8)
    )

    # Aim override: instant 360-deg lock on opponent whenever within 8 blocks or fighting; else face navigation/wall
    nav_yaw = jnp.arctan2(-ux, uz) * RAD2DEG
    mine_pitch = jnp.float32(12.0)
    lock_opp = (a_nearest <= 10.0) & (~need_mine) & (~want_gapple)
    aim_yaw = jnp.where(lock_opp, opp_yaw, nav_yaw)
    aim_pitch = jnp.where(lock_opp, opp_pitch, jnp.where(need_mine, mine_pitch, 0.0))

    # Movement keys relative to aim_yaw so Killaura runs cleanly along 1-wide bridge even while aim-locked!
    fwd_key, str_key = _move_keys_toward(aim_yaw, ux, uz)
    # Keep sprinting continuously when moving forward
    sprint_key = (fwd_key == 1).astype(jnp.int32)
    sneak_key = jnp.int32(0)
    # Jump over 1-block obstacles or bridge gaps, NEVER over the opponent's 3x3 goal pit!
    jump_key = (
        (wall_1 | (has_gap & (~near_opp_goal)) | ((a_nearest > 5.5) & (~on_bridge_z) & (~near_opp_goal)))
        & (~want_gapple)
        & (~need_mine)
    ).astype(jnp.int32)

    # Slot selection
    slot = jnp.where(
        want_gapple, SLOT_GAPPLE,
        jnp.where(need_mine, SLOT_PICKAXE, SLOT_SWORD),
    ).astype(jnp.int32)

    # Frame-perfect attack on exact tick opponent enters <= 3.0 reach outside hurt-time (or mine wall)
    lmb = jnp.where(
        want_gapple, 0,
        jnp.where(
            in_attack_reach & (p.hurt_time[opp] == 0), 1,
            jnp.where(need_mine, 1, 0),
        ),
    ).astype(jnp.int32)
    rmb = want_gapple.astype(jnp.int32)

    dy_idx, dp_idx = _quantize_aim_delta(p.yaw[p_idx], p.pitch[p_idx], aim_yaw, aim_pitch)
    action = jnp.array([fwd_key, str_key, sprint_key, sneak_key, jump_key, slot, lmb, rmb, dy_idx, dp_idx], dtype=jnp.int32)
    override_aim = jnp.array([aim_yaw, aim_pitch], dtype=jnp.float32)
    return action, jnp.bool_(True), override_aim


def sweat_bot_action(state: BridgeState, p_idx: int) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Scripted Hypixel Sweat-Bot (human-constrained):
    - Fixed-interval W-tapping (releases W for 1 tick after landing a hit to reset sprint KB)
    - Fires regenerating bow shots along the bridge corridor with ballistic pitch lead
    - Places defensive 2-block terracotta walls / basic hippo cover near own goal entrance
    - Uses Efficiency II Diamond Pickaxe to mine through blocking terracotta
    - Uses Golden Apples at <= 10 HP when opponent is > 5 blocks away.
    """
    p = state.players
    opp = 1 - p_idx
    sign = 1.0 if p_idx == 0 else -1.0

    sx, sy, sz = p.x[p_idx], p.y[p_idx], p.z[p_idx]
    ox, oy, oz = p.x[opp], p.y[opp], p.z[opp]
    eye_y = sy + jnp.where(p.sneaking[p_idx], EYE_HEIGHT_SNEAK, EYE_HEIGHT_STAND)

    rx, ry, rz = ox - sx, (oy + 1.0) - eye_y, oz - sz
    hdist = jnp.sqrt(rx * rx + rz * rz)
    opp_yaw = jnp.arctan2(-rx, rz) * RAD2DEG
    opp_pitch = -jnp.arctan2(ry, jnp.maximum(hdist, 1e-4)) * RAD2DEG

    # Crosshair LOS/reach check
    ldx, ldy, ldz = look_dir_from_yaw_pitch(p.yaw[p_idx], p.pitch[p_idx])
    r_hit, r_dist, _, _ = raycast_voxels(state.grid, sx, eye_y, sz, ldx, ldy, ldz, BLOCK_REACH, 16)
    a_ray, a_t, a_nearest = ray_aabb_intersect(sx, eye_y, sz, ldx, ldy, ldz, ox, oy, oz)
    opp_los = (~r_hit) | (r_dist >= a_t - 0.05)
    in_reach = (a_nearest <= ATTACK_REACH) & a_ray & opp_los

    # 1) Defensive hippo / entrance walling: briefly place 2-block defensive cover right after cage drop
    # (only for first 20 ticks after dropping onto island floor if front entrance at z=±24 is clear!)
    canon_sz = sz if p_idx == 0 else (1.0 - sz)
    canon_oz = oz if p_idx == 0 else (1.0 - oz)
    hippo_bz = -24 if p_idx == 0 else 24
    hippo_done = (
        is_solid_vox(get_voxel(state.grid, jnp.int32(0), jnp.int32(92), jnp.int32(hippo_bz)))
        | is_solid_vox(get_voxel(state.grid, jnp.int32(0), jnp.int32(92), jnp.int32(hippo_bz + (-1 if p_idx == 0 else 1))))
    )
    want_hippo = (
        (~hippo_done) & (p.blocks[p_idx] > 100)
        & (canon_sz < -23.0) & (canon_sz > -27.0) & (canon_oz > 5.0)
        & (state.cage_timer == 0) & (sy <= 92.2) & ((state.tick % 400) < 60)
    )

    # 2) Golden apple when low HP and safe
    want_gapple = (p.gapples[p_idx] > 0) & (
        ((p.hp[p_idx] <= 10.0) & (a_nearest > 5.0))
        | ((p.eat_ticks[p_idx] > 0) & (a_nearest > 3.8))
    )

    # 3) Regenerating bow shot along bridge corridor (7..28 blocks away, aligned, arrow ready)
    bow_window = (
        (p.arrows[p_idx] > 0) & (~want_gapple) & (~want_hippo)
        & (hdist >= 7.0) & (hdist <= 28.0)
        & (jnp.abs(ox - sx) <= 4.5)
        & (sy >= 91.5) & (oy >= 90.0)
    )
    want_bow_draw = bow_window & (p.bow_charge[p_idx] < 16)
    want_bow_release = (p.slot[p_idx] == SLOT_BOW) & (p.bow_charge[p_idx] >= 16)
    bow_pitch = opp_pitch - jnp.clip(hdist * 0.42, 1.0, 14.0)  # ballistic gravity lead

    # 4) Navigation & obstacle handling
    opp_goal_z = 30.5 if p_idx == 0 else -29.5
    self_ahead = (sz - oz) * sign > 2.5
    rush_goal = self_ahead | (oy < 89.0)
    tgt_x = jnp.where(rush_goal, 0.5, ox)
    tgt_z = jnp.where(rush_goal, opp_goal_z, oz)

    on_bridge_z = (sz > -20.5) & (sz < 21.5)
    archway_z = 24.5 if p_idx == 0 else -23.5
    approaching_from_side = rush_goal & ((sz * sign) < 25.0) & ((sz * sign) > 19.0) & (jnp.abs(sx - 0.5) > 2.2)
    nav_x = jnp.where((on_bridge_z & (jnp.abs(tgt_z - sz) > 2.5)) | approaching_from_side, 0.5, tgt_x)
    nav_z = jnp.where(approaching_from_side, archway_z, tgt_z)
    wx, wz = nav_x - sx, nav_z - sz
    wnorm = jnp.maximum(jnp.sqrt(wx * wx + wz * wz), 1e-4)
    ux, uz = wx / wnorm, wz / wnorm
    has_gap, wall_1, wall_2, wall_breakable = _check_front_obstacles(state.grid, sx, sy, sz, ux, uz)
    need_mine = wall_2 & wall_breakable & (~in_reach) & (~want_gapple)
    near_opp_goal = (jnp.abs(sz - opp_goal_z) < 4.5) & (jnp.abs(sx - 0.5) < 3.0)

    # Target aim (bounded by human dyaw/dpitch bins!)
    nav_yaw = jnp.arctan2(-ux, uz) * RAD2DEG
    hippo_yaw = jnp.where(p_idx == 0, 0.0, 180.0)
    hippo_pitch = jnp.float32(55.0)

    tgt_yaw = jnp.where(
        want_hippo, hippo_yaw,
        jnp.where(want_bow_draw | want_bow_release | (a_nearest <= 8.0), opp_yaw, nav_yaw),
    )
    tgt_pitch = jnp.where(
        want_hippo, hippo_pitch,
        jnp.where(
            want_bow_draw | want_bow_release, bow_pitch,
            jnp.where(need_mine, 12.0, jnp.where(a_nearest <= 8.0, opp_pitch, 0.0)),
        ),
    )
    dy_idx, dp_idx = _quantize_aim_delta(p.yaw[p_idx], p.pitch[p_idx], tgt_yaw, tgt_pitch)

    # Fixed-interval W-tapping: release W for 1 tick right after landing a melee hit!
    ticks_since_hit = state.tick - p.last_hit_tick[p_idx]
    wtap_release = (ticks_since_hit >= 1) & (ticks_since_hit <= 2) & (a_nearest <= 4.2)

    fwd_raw, str_raw = _move_keys_toward(p.yaw[p_idx], ux, uz)
    fwd_key = jnp.where(wtap_release | want_hippo | want_bow_draw, jnp.int32(0), fwd_raw)
    str_key = jnp.where(want_hippo, jnp.int32(0), str_raw)
    sprint_key = ((fwd_key == 1) & (~wtap_release)).astype(jnp.int32)
    sneak_key = jnp.int32(0)
    jump_key = ((wall_1 | (has_gap & (~near_opp_goal))) & (~want_gapple) & (~want_bow_draw) & (~want_hippo)).astype(jnp.int32)

    slot = jnp.where(
        want_gapple, SLOT_GAPPLE,
        jnp.where(
            want_hippo, SLOT_BLOCKS,
            jnp.where(
                want_bow_draw | want_bow_release, SLOT_BOW,
                jnp.where(need_mine, SLOT_PICKAXE, SLOT_SWORD),
            ),
        ),
    ).astype(jnp.int32)

    lmb = jnp.where(
        want_gapple | want_bow_draw | want_bow_release | want_hippo, 0,
        jnp.where(in_reach & (p.hurt_time[opp] == 0), 1, jnp.where(need_mine, 1, 0)),
    ).astype(jnp.int32)
    rmb = (want_gapple | want_bow_draw | want_hippo).astype(jnp.int32)

    action = jnp.array([fwd_key, str_key, sprint_key, sneak_key, jump_key, slot, lmb, rmb, dy_idx, dp_idx], dtype=jnp.int32)
    return action, jnp.bool_(False), jnp.zeros(2, dtype=jnp.float32)


def drill3_target_bot_action(state: BridgeState, p_idx: int) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Simple moving target along the bridge for Stage 1 Drill 3 (bow & melee combat practice)."""
    p = state.players
    sx, sz = p.x[p_idx], p.z[p_idx]
    # Oscillate smoothly along bridge z in [0, 14] facing Blue
    target_z = 7.0 + 6.0 * jnp.sin(state.tick.astype(jnp.float32) * 0.05)
    wz = target_z - sz
    wx = 0.5 - sx
    dy_idx, dp_idx = _quantize_aim_delta(p.yaw[p_idx], p.pitch[p_idx], jnp.float32(180.0), jnp.float32(0.0))
    fwd_key, str_key = _move_keys_toward(p.yaw[p_idx], wx, wz)
    action = jnp.array([fwd_key, str_key, 0, 0, 0, SLOT_SWORD, 0, 0, dy_idx, dp_idx], dtype=jnp.int32)
    return action, jnp.bool_(False), jnp.zeros(2, dtype=jnp.float32)


def flat_crouch_bridge_action(state: BridgeState, p_idx: int = 0) -> jnp.ndarray:
    """Scripted flat straight crouch-bridger (yaw=180, pitch=79, continuous S+Sneak) moving toward +Z."""
    p = state.players
    sx, sy, sz = p.x[p_idx], p.y[p_idx], p.z[p_idx]
    # Align straight backward (yaw=180) and pitch=79 deg looking at block +Z side face
    dy_idx, dp_idx = _quantize_aim_delta(p.yaw[p_idx], p.pitch[p_idx], jnp.float32(180.0), jnp.float32(79.0))
    # Subtle x-centering strafe (at yaw=180, +strafe A pushes -X, -strafe D pushes +X)
    str_key = jnp.where(sx < 0.42, 2, jnp.where(sx > 0.58, 1, 0)).astype(jnp.int32)
    # Place block only when aligned & looking at side face (avoid placing on top of current block)
    frac_z = sz - jnp.floor(sz)
    at_edge = (frac_z > 0.85) | (frac_z < 0.35)
    aim_ready = (jnp.abs(_wrap_deg(p.yaw[p_idx] - 180.0)) < 5.0) & (jnp.abs(p.pitch[p_idx] - 79.0) < 5.0)
    rmb = (aim_ready & at_edge).astype(jnp.int32)
    fwd_key = jnp.where(aim_ready, 2, 0).astype(jnp.int32)  # S (-1) moves +Z
    return jnp.array([fwd_key, str_key, 0, 1, 0, SLOT_BLOCKS, 0, rmb, dy_idx, dp_idx], dtype=jnp.int32)


def ninja_speed_bridge_action(state: BridgeState, p_idx: int = 0) -> jnp.ndarray:
    """Scripted 45-degree Ninja speed-bridger (yaw=135, pitch=77.5, S+A diagonal + edge sneak-uncrouch oscillation).

    Crosses a 20-block void gap significantly faster than flat crouch-bridging without falling!
    """
    p = state.players
    sx, sy, sz = p.x[p_idx], p.y[p_idx], p.z[p_idx]
    # 45-degree diagonal backward aim: yaw=135 deg -> S(-1) + A(+1) moves purely along +Z!
    # pitch=79.5 deg is the exact geometric sweet spot: at overhang 0.21..0.30 the ray clears
    # y=92.0 (z_off=0.202) and hits the +Z side face before y=91.0 (z_off=0.333)!
    tgt_yaw = 135.0 + jnp.clip((sx - 0.5) * 18.0, -6.0, 6.0)
    tgt_pitch = jnp.float32(79.5)
    dy_idx, dp_idx = _quantize_aim_delta(p.yaw[p_idx], p.pitch[p_idx], tgt_yaw, tgt_pitch)

    aim_ready = (jnp.abs(_wrap_deg(p.yaw[p_idx] - tgt_yaw)) < 8.0) & (jnp.abs(p.pitch[p_idx] - tgt_pitch) < 6.0)

    # Check whether the NEXT block ahead in +Z at bridge level (by=91) already exists!
    cur_bz = jnp.floor(sz).astype(jnp.int32)
    next_solid = is_solid_vox(get_voxel(state.grid, jnp.int32(0), jnp.int32(91), cur_bz + 1))
    cur_solid = is_solid_vox(get_voxel(state.grid, jnp.int32(0), jnp.int32(91), cur_bz))

    # Authentic Ninja speed-bridge: unshift across supported block (~4.4 b/s diagonal walk),
    # tap Sneak right at the void edge (frac_z > 0.86 or overhanging) until new block lands!
    frac_z = sz - jnp.floor(sz)
    near_void_edge = (~next_solid) & (frac_z > 0.86)
    overhanging = (~cur_solid)
    sneak = (near_void_edge | overhanging | (~aim_ready)).astype(jnp.int32)

    # Place block right when overhanging & looking at +Z side face
    want_place = aim_ready & overhanging
    rmb = want_place.astype(jnp.int32)

    fwd_key = jnp.where(aim_ready, 2, 0).astype(jnp.int32)  # S (-1)
    str_key = jnp.where(aim_ready, 1, 0).astype(jnp.int32)  # A (+1)
    return jnp.array([fwd_key, str_key, 0, sneak, 0, SLOT_BLOCKS, 0, rmb, dy_idx, dp_idx], dtype=jnp.int32)


def bridge_micro_controller_action(state: BridgeState, p_idx: int = 0) -> jnp.ndarray:
    """Compact human-constrained Hypixel Bridge micro-controller (strictly <=40 deg/tick, <=13 CPS)
    used ONLY for Arm C synthetic BC warm-start (zero external datasets):
    - Staircases up to bypass altitude (y=97.0, below y=99 height limit and outside Killaura's 3.0b vertical reach)
    - Uses 45-degree Ninja speed-bridging across air gaps at bypass altitude
    - Drops through opponent's goal-room skylight into the 3x3 goal pit (non-combat bypass goal!)
    - Reuses persistent cross-round blocks on Rounds 2-5
    - Executes W-tapping sprint-reset combos, regenerating bow shots, and Efficiency II pickaxe wall-breaks.
    """
    p = state.players
    opp = 1 - p_idx
    sign = 1.0 if p_idx == 0 else -1.0  # +1 Blue -> +Z, -1 Red -> -Z

    sx, sy, sz = p.x[p_idx], p.y[p_idx], p.z[p_idx]
    ox, oy, oz = p.x[opp], p.y[opp], p.z[opp]
    eye_y = sy + jnp.where(p.sneaking[p_idx], EYE_HEIGHT_SNEAK, EYE_HEIGHT_STAND)
    canon_z = sz if p_idx == 0 else (1.0 - sz)
    canon_oz = oz if p_idx == 0 else (1.0 - oz)

    rx, ry, rz = ox - sx, (oy + 1.0) - eye_y, oz - sz
    hdist = jnp.sqrt(rx * rx + rz * rz)
    opp_yaw = jnp.arctan2(-rx, rz) * RAD2DEG
    opp_pitch = -jnp.arctan2(ry, jnp.maximum(hdist, 1e-4)) * RAD2DEG

    ldx, ldy, ldz = look_dir_from_yaw_pitch(p.yaw[p_idx], p.pitch[p_idx])
    r_hit, r_dist, _, _ = raycast_voxels(state.grid, sx, eye_y, sz, ldx, ldy, ldz, BLOCK_REACH, 16)
    a_ray, a_t, a_nearest = ray_aabb_intersect(sx, eye_y, sz, ldx, ldy, ldz, ox, oy, oz)
    opp_los = (~r_hit) | (r_dist >= a_t - 0.05)
    in_reach = (a_nearest <= ATTACK_REACH) & a_ray & opp_los

    # Target bypass altitude y=97.0 (block by=96 -> 5 blocks above bridge, >3.38m above Killaura's eye!)
    cur_bz = jnp.floor(sz).astype(jnp.int32)
    cur_by = jnp.floor(sy + 0.05).astype(jnp.int32)
    step_z_dir = jnp.int32(1 if p_idx == 0 else -1)

    # Check if there is solid ground ahead at current altitude (for Ninja skybridging vs sprinting on persistent skybridge!)
    next_floor_solid = is_solid_vox(get_voxel(state.grid, jnp.int32(0), cur_by - 1, cur_bz + step_z_dir))
    next2_floor_solid = is_solid_vox(get_voxel(state.grid, jnp.int32(0), cur_by - 1, cur_bz + 2 * step_z_dir))
    cur_floor_solid = is_solid_vox(get_voxel(state.grid, jnp.int32(0), cur_by - 1, cur_bz))
    front_step_solid = is_solid_vox(get_voxel(state.grid, jnp.int32(0), cur_by, cur_bz + step_z_dir))
    front_head_solid = is_solid_vox(get_voxel(state.grid, jnp.int32(0), cur_by + 1, cur_bz + step_z_dir))
    front_breakable = is_breakable_vox(get_voxel(state.grid, jnp.int32(0), cur_by, cur_bz + step_z_dir)) | is_breakable_vox(get_voxel(state.grid, jnp.int32(0), cur_by + 1, cur_bz + step_z_dir))

    # Phase 0 (Early defensive hippo wall-off): on Round 1 when z=-23 is clear and Killaura is rushing,
    # place 2 quick terracotta blocks at z=-22/-23 to force Killaura to switch to pickaxe & stall!
    hippo_bz = -23 if p_idx == 0 else 23
    hippo_wall_present = is_solid_vox(get_voxel(state.grid, jnp.int32(0), jnp.int32(92), jnp.int32(hippo_bz))) & is_solid_vox(get_voxel(state.grid, jnp.int32(0), jnp.int32(93), jnp.int32(hippo_bz)))
    # Also place a 1-wide hippo block right behind staircase at z=-22 while climbing!

    # Phase 1: Persistent 5-step Staircase up to y=97.0 along canon_z in [-21..-16]!
    # Target height steps up by +1 block at each integer z: z=-21 -> 93, -20 -> 94, -19 -> 95, -18 -> 96, -17 -> 97!
    # Because blocks persist across goals, Rounds 2-5 sprint straight back up this staircase in <2 seconds!
    stair_target_y = jnp.clip(93.0 + jnp.floor(canon_z - (-21.0)), 92.0, 97.0)
    in_stair_zone = (canon_z >= -21.5) & (canon_z <= -15.5) & (jnp.abs(sx - 0.5) < 0.45)
    need_pillar_up = (
        (sy < stair_target_y - 0.1) & (sy < 96.8) & (sy >= 91.5) & (state.cage_timer == 0)
        & (p.blocks[p_idx] > 10) & in_stair_zone & (~front_step_solid)
    )

    # Phase 2: At exact bypass altitude (sy >= 96.8, i.e. y=97.0!) traversing canon_z in [-18, +23.8]:
    # Stop Ninja-bridging at z=23.6; once z=23 block exists, turn forward cleanly and sprint-jump from
    # full speed across z=22.0->23.8 so Blue flies over Red's apron straight into the 3x3 goal pit (z=29..31)!
    sky_end_built = is_solid_vox(get_voxel(state.grid, jnp.int32(0), jnp.int32(96), jnp.int32(23 if p_idx == 0 else -23)))
    at_sky_height = (sy >= 96.8) & (canon_z < 23.8) & (state.cage_timer == 0)
    need_sky_bridge = at_sky_height & ((~next_floor_solid) | (~cur_floor_solid)) & (~sky_end_built) & (p.blocks[p_idx] > 0)

    # Phase 3: Turn forward cleanly once sky_end_built (or at canon_z >= 23.5), build full sprint speed,
    # and sprint-jump straight from y=97.0 into opponent's 3x3 goal pit (z=29..31)!
    opp_goal_z = 30.5 if p_idx == 0 else -29.5
    near_opp_goal = (jnp.abs(sz - opp_goal_z) < 4.5) & (jnp.abs(sx - 0.5) < 3.0)
    facing_goal = jnp.abs(_wrap_deg(p.yaw[p_idx] - (0.0 if p_idx == 0 else 180.0))) < 25.0
    at_sky_launch = (sy >= 96.8) & (canon_z >= 22.8) & (canon_z < 26.5) & facing_goal

    # 45-degree Ninja speed-bridge sub-controller (works symmetrically for Blue +Z and Red -Z!)
    ninja_base_yaw = 135.0 if p_idx == 0 else -45.0
    ninja_yaw = _wrap_deg(ninja_base_yaw + jnp.clip((sx - 0.5) * sign * 18.0, -6.0, 6.0))
    ninja_pitch = jnp.float32(79.5)
    ninja_aim_ready = (jnp.abs(_wrap_deg(p.yaw[p_idx] - ninja_yaw)) < 9.0) & (jnp.abs(p.pitch[p_idx] - ninja_pitch) < 6.0)
    frac_prog = (sz - jnp.floor(sz)) if p_idx == 0 else (1.0 - (sz - jnp.floor(sz)))
    ninja_near_edge = (~next_floor_solid) & (frac_prog > 0.84)
    ninja_overhang = ~cur_floor_solid
    ninja_sneak = (ninja_near_edge | ninja_overhang | (~ninja_aim_ready))
    ninja_rmb = ninja_aim_ready & ninja_overhang

    # Emergency gapple when low HP and out of reach
    want_gapple = (~need_pillar_up) & (~need_sky_bridge) & (p.gapples[p_idx] > 0) & (
        ((p.hp[p_idx] <= 9.0) & (a_nearest > 4.2))
        | ((p.eat_ticks[p_idx] > 0) & (a_nearest > 3.2))
    )

    # Regenerating bow shot when on bridge/skybridge & opponent is 10-24 blocks away on same level
    bow_ok = (
        (~need_pillar_up) & (~need_sky_bridge) & (~want_gapple)
        & (p.arrows[p_idx] > 0) & (hdist >= 10.0) & (hdist <= 24.0)
        & (jnp.abs(ox - sx) <= 2.5) & (jnp.abs(oy - sy) <= 2.5)
        & ((oz - sz) * sign > 0.0) & (canon_z < 18.0)
    )
    want_bow_draw = bow_ok & (p.bow_charge[p_idx] < 14)
    want_bow_release = (~need_pillar_up) & (~need_sky_bridge) & (p.slot[p_idx] == SLOT_BOW) & (p.bow_charge[p_idx] >= 14)
    bow_pitch = opp_pitch - jnp.clip(hdist * 0.40, 1.0, 12.0)

    # Pickaxe mine if blocked by 2-high terracotta wall
    need_mine = (~need_pillar_up) & (~need_sky_bridge) & front_step_solid & front_head_solid & front_breakable & (~in_reach) & (~want_gapple)

    # Standard forward navigation toward staircase start or opponent goal pit
    tgt_nav_z = jnp.where((sy < 96.5) & (canon_z < -21.0), -20.5 if p_idx == 0 else 21.5, opp_goal_z)
    wx, wz = 0.5 - sx, tgt_nav_z - sz
    wnorm = jnp.maximum(jnp.sqrt(wx * wx + wz * wz), 1e-4)
    ux, uz = wx / wnorm, wz / wnorm
    nav_yaw = jnp.arctan2(-ux, uz) * RAD2DEG

    # Wait briefly while turning around at skybridge end (canon_z >= 23.8) before sprinting off edge!
    turning_at_end = (sy >= 96.8) & (canon_z >= 23.6) & (canon_z < 25.0) & (~facing_goal)

    # Aim selection
    tgt_yaw = jnp.where(
        need_sky_bridge, ninja_yaw,
        jnp.where(
            need_pillar_up, nav_yaw,
            jnp.where(
                want_bow_draw | want_bow_release | ((a_nearest <= 4.0) & (jnp.abs(oy - sy) < 2.2)),
                opp_yaw, nav_yaw,
            ),
        ),
    )
    tgt_pitch = jnp.where(
        need_sky_bridge, ninja_pitch,
        jnp.where(
            need_pillar_up, 87.0,
            jnp.where(
                want_bow_draw | want_bow_release, bow_pitch,
                jnp.where(need_mine, 14.0, jnp.where((a_nearest <= 4.0) & (jnp.abs(oy - sy) < 2.2), opp_pitch, 0.0)),
            ),
        ),
    )
    dy_idx, dp_idx = _quantize_aim_delta(p.yaw[p_idx], p.pitch[p_idx], tgt_yaw, tgt_pitch)

    # W-tap sprint-reset on melee hits
    ticks_since_hit = state.tick - p.last_hit_tick[p_idx]
    wtap_release = (ticks_since_hit == 1) & (a_nearest <= 4.0)

    fwd_nav, str_nav = _move_keys_toward(p.yaw[p_idx], ux, uz)
    fwd_key = jnp.where(
        need_sky_bridge, jnp.where(ninja_aim_ready, 2, 0),
        jnp.where(need_pillar_up | turning_at_end | wtap_release | want_bow_draw | need_mine, 0, fwd_nav),
    ).astype(jnp.int32)
    str_key = jnp.where(
        need_sky_bridge, jnp.where(ninja_aim_ready, 1, 0),
        jnp.where(need_pillar_up | turning_at_end | need_mine, 0, str_nav),
    ).astype(jnp.int32)
    sprint_key = (
        (~need_sky_bridge) & (~need_pillar_up) & (~turning_at_end) & (fwd_key == 1) & (~wtap_release) & (~want_bow_draw)
    ).astype(jnp.int32)
    sneak_key = jnp.where(need_sky_bridge, ninja_sneak, turning_at_end).astype(jnp.int32)
    jump_key = (
        need_pillar_up
        | at_sky_launch
        | ((~need_sky_bridge) & (~need_mine) & (~want_gapple) & (~want_bow_draw) & (~near_opp_goal)
           & (front_step_solid | (at_sky_height & next_floor_solid & next2_floor_solid)))
    ).astype(jnp.int32)

    slot = jnp.where(
        need_pillar_up | need_sky_bridge, SLOT_BLOCKS,
        jnp.where(
            want_gapple, SLOT_GAPPLE,
            jnp.where(
                want_bow_draw | want_bow_release, SLOT_BOW,
                jnp.where(need_mine, SLOT_PICKAXE, SLOT_SWORD),
            ),
        ),
    ).astype(jnp.int32)

    lmb = jnp.where(
        need_pillar_up | need_sky_bridge | want_gapple | want_bow_draw | want_bow_release, 0,
        jnp.where(in_reach & (p.hurt_time[opp] == 0), 1, jnp.where(need_mine, 1, 0)),
    ).astype(jnp.int32)
    # Pillar-place only when airborne near apex of jump so block fits directly beneath feet!
    pillar_place = need_pillar_up & (~p.on_ground[p_idx]) & (p.pitch[p_idx] > 78.0)
    rmb = (pillar_place | (need_sky_bridge & ninja_rmb) | want_gapple | want_bow_draw).astype(jnp.int32)

    return jnp.array([fwd_key, str_key, sprint_key, sneak_key, jump_key, slot, lmb, rmb, dy_idx, dp_idx], dtype=jnp.int32)


def hybrid_cheat_bot_action(state: BridgeState, p_idx: int) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Boss #3 — Hybrid-Cheat-Bot (strictly stronger than Uncapped Killaura-Bot):
    - Instant 360-degree aim lock (uncapped=True, zero turn-rate or CPS caps)
    - Frame-perfect 3.0-block melee with sprint-reset KB & falling crits
    - Optimal ballistic bow aimbot (velocity-lead + gravity compensation, snipes skybridgers & rushers!)
    - Efficiency II pickaxe wall-mining (5-tick hippo/wall breach)
    - Basic defensive walling & bridge gap patching
    - Smart golden apple timing (heals at <=11 HP when outside melee range)
    """
    p = state.players
    opp = 1 - p_idx
    sign = 1.0 if p_idx == 0 else -1.0  # +1 Blue -> +Z, -1 Red -> -Z

    sx, sy, sz = p.x[p_idx], p.y[p_idx], p.z[p_idx]
    ox, oy, oz = p.x[opp], p.y[opp], p.z[opp]
    ovx, ovy, ovz = p.vx[opp], p.vy[opp], p.vz[opp]
    eye_y = sy + jnp.where(p.sneaking[p_idx], EYE_HEIGHT_SNEAK, EYE_HEIGHT_STAND)

    # 1. Exact 360-deg melee lock vector
    rx, ry, rz = ox - sx, (oy + 1.0) - eye_y, oz - sz
    hdist = jnp.sqrt(rx * rx + rz * rz)
    dist3 = jnp.sqrt(rx * rx + ry * ry + rz * rz)
    opp_yaw = jnp.arctan2(-rx, rz) * RAD2DEG
    opp_pitch = -jnp.arctan2(ry, jnp.maximum(hdist, 1e-4)) * RAD2DEG

    ldx, ldy, ldz = look_dir_from_yaw_pitch(opp_yaw, opp_pitch)
    r_hit, r_dist, _, _ = raycast_voxels(state.grid, sx, eye_y, sz, ldx, ldy, ldz, jnp.minimum(dist3 + 0.5, 32.0), 32)
    a_ray, a_t, a_nearest = ray_aabb_intersect(sx, eye_y, sz, ldx, ldy, ldz, ox, oy, oz)
    opp_los = (~r_hit) | (r_dist >= a_t - 0.15)
    in_attack_reach = (a_nearest <= ATTACK_REACH) & a_ray & opp_los

    # 2. Optimal ballistic bow aimbot (lead opponent velocity + arrow gravity 0.05 b/tick^2 at ~2.85 b/tick)
    t_flight = jnp.clip(dist3 / 2.85, 0.5, 14.0)
    lead_x = ox + ovx * t_flight * 0.85
    lead_z = oz + ovz * t_flight * 0.85
    lead_y = (oy + 1.05) + ovy * t_flight * 0.35 + 0.026 * (t_flight * t_flight)
    bx, by, bz = lead_x - sx, lead_y - eye_y, lead_z - sz
    bhdist = jnp.sqrt(bx * bx + bz * bz)
    bow_yaw = jnp.arctan2(-bx, bz) * RAD2DEG
    bow_pitch = jnp.clip(-jnp.arctan2(by, jnp.maximum(bhdist, 1e-4)) * RAD2DEG, -85.0, 85.0)

    # 3. Navigation target (rush opponent goal if ahead / opponent dead / falling; else intercept)
    opp_goal_z = 30.5 if p_idx == 0 else -29.5
    self_ahead = (sz - oz) * sign > 2.2
    opp_falling = oy < 89.0
    opp_far_behind = (oz * sign < -22.0) & (sz * sign > 0.0)
    rush_goal = self_ahead | opp_falling | opp_far_behind

    tgt_x = jnp.where(rush_goal, 0.5, ox)
    tgt_z = jnp.where(rush_goal, opp_goal_z, oz)
    on_bridge_z = (sz > -20.5) & (sz < 21.5)
    target_on_bridge_or_far = on_bridge_z & (jnp.abs(tgt_z - sz) > 2.5)
    archway_z = 24.5 if p_idx == 0 else -23.5
    approaching_from_side = rush_goal & ((sz * sign) < 25.0) & ((sz * sign) > 19.0) & (jnp.abs(sx - 0.5) > 2.2)
    nav_x = jnp.where(target_on_bridge_or_far | approaching_from_side, 0.5, tgt_x)
    nav_z = jnp.where(approaching_from_side, archway_z, tgt_z)

    wx = nav_x - sx
    wz = nav_z - sz
    wnorm = jnp.maximum(jnp.sqrt(wx * wx + wz * wz), 1e-4)
    ux, uz = wx / wnorm, wz / wnorm

    has_gap, wall_1, wall_2, wall_breakable = _check_front_obstacles(state.grid, sx, sy, sz, ux, uz)
    need_mine = wall_2 & wall_breakable & (~in_attack_reach)
    near_opp_goal = (jnp.abs(sz - opp_goal_z) < 4.5) & (jnp.abs(sx - 0.5) < 3.0)

    # 4. Smart Golden Apple timing (heal at <=11 HP when outside melee reach, or finish active eat)
    want_gapple = (p.gapples[p_idx] > 0) & (
        ((p.hp[p_idx] <= 11.0) & (a_nearest > 4.2))
        | ((p.eat_ticks[p_idx] > 0) & (p.hp[p_idx] <= 15.0) & (a_nearest > 3.1))
    )

    # 5. Optimal Bow Aimbot: snipe opponent at mid/long range (especially elevated skybridgers!)
    opp_elevated = (oy > 94.0) & (dist3 >= 5.0) & (dist3 <= 30.0)
    bow_window = (
        (p.arrows[p_idx] > 0)
        & (~want_gapple)
        & (~need_mine)
        & (state.cage_timer == 0)
        & opp_los
        & (opp_elevated | ((dist3 >= 7.5) & (dist3 <= 24.0) & (~rush_goal)))
    )
    want_bow_release = bow_window & (p.bow_charge[p_idx] >= 14)
    want_bow_draw = bow_window & (~want_bow_release)

    # 6. Basic defensive walling / bridge gap patching
    own_entrance_z = -21 if p_idx == 0 else 21
    cur_bz = jnp.floor(sz).astype(jnp.int32)
    cur_by = jnp.floor(sy + 0.05).astype(jnp.int32)
    entrance_open = ~is_solid_vox(get_voxel(state.grid, jnp.int32(0), jnp.int32(92), jnp.int32(own_entrance_z)))
    need_def_wall = (
        (p.blocks[p_idx] > 4)
        & (~want_gapple) & (~bow_window) & (~in_attack_reach) & (~need_mine)
        & entrance_open & (jnp.abs(sz - (float(own_entrance_z) - 2.0 * sign)) < 2.2)
        & ((oz - sz) * sign > 3.5) & ((oz - sz) * sign < 16.0)
    )
    need_gap_patch = has_gap & on_bridge_z & (~near_opp_goal) & (p.blocks[p_idx] > 0) & (~in_attack_reach) & (~want_gapple) & (~bow_window)

    # 7. Exact Aim Override
    nav_yaw = jnp.arctan2(-ux, uz) * RAD2DEG
    wall_yaw = jnp.float32(0.0 if p_idx == 0 else 180.0)
    aim_yaw = jnp.where(
        want_bow_draw | want_bow_release, bow_yaw,
        jnp.where(
            need_def_wall, wall_yaw,
            jnp.where(
                need_gap_patch, nav_yaw,
                jnp.where((a_nearest <= 12.0) & (~need_mine) & (~want_gapple), opp_yaw, nav_yaw),
            ),
        ),
    )
    aim_pitch = jnp.where(
        want_bow_draw | want_bow_release, bow_pitch,
        jnp.where(
            need_def_wall, jnp.float32(32.0),
            jnp.where(
                need_gap_patch, jnp.float32(72.0),
                jnp.where(need_mine, jnp.float32(12.0), jnp.where((a_nearest <= 12.0) & (~want_gapple), opp_pitch, 0.0)),
            ),
        ),
    )

    fwd_key, str_key = _move_keys_toward(aim_yaw, ux, uz)
    # Slow/pause briefly only while placing gap patch or aiming bow if near void edge
    fwd_key = jnp.where(need_gap_patch, jnp.int32(0), fwd_key)
    sprint_key = ((fwd_key == 1) & (~want_gapple) & (~want_bow_draw) & (~need_gap_patch)).astype(jnp.int32)
    sneak_key = need_gap_patch.astype(jnp.int32)
    # Jump over 1-block obstacles, or sprint-jump on bridge, or jump-crit right as opponent hurt_time hits 0
    want_crit_jump = in_attack_reach & (p.hurt_time[opp] <= 1) & p.on_ground[p_idx] & (~on_bridge_z)
    jump_key = (
        (~need_mine) & (~want_gapple) & (~want_bow_draw) & (~near_opp_goal) & (~need_gap_patch)
        & (wall_1 | want_crit_jump | (has_gap & (~on_bridge_z)))
    ).astype(jnp.int32)

    slot = jnp.where(
        want_gapple, SLOT_GAPPLE,
        jnp.where(
            want_bow_draw | want_bow_release, SLOT_BOW,
            jnp.where(
                need_def_wall | need_gap_patch, SLOT_BLOCKS,
                jnp.where(need_mine, SLOT_PICKAXE, SLOT_SWORD),
            ),
        ),
    ).astype(jnp.int32)

    lmb = jnp.where(
        want_gapple | want_bow_draw | want_bow_release | need_def_wall | need_gap_patch, 0,
        jnp.where(in_attack_reach & (p.hurt_time[opp] == 0), 1, jnp.where(need_mine, 1, 0)),
    ).astype(jnp.int32)
    rmb = (want_gapple | want_bow_draw | need_def_wall | need_gap_patch).astype(jnp.int32)

    action = jnp.array([fwd_key, str_key, sprint_key, sneak_key, jump_key, slot, lmb, rmb, 5, 4], dtype=jnp.int32)
    override_aim = jnp.array([aim_yaw, aim_pitch], dtype=jnp.float32)
    return action, jnp.bool_(True), override_aim


def tactical_block_stop_and_clutch_action(state: BridgeState, p_idx: int = 0) -> jnp.ndarray:
    """Strictly human-constrained (<=40 deg/tick, <=13 CPS) synthetic demonstration primitive for Arm C:
    - When knocked off the bridge edge (clutch_active / falling over void), snaps aim toward the
      y=82..92 bridge pillar side-wall and RMB-places terracotta to execute a mid-air side-wall block-clutch!
    - When a rushing opponent approaches on the bridge within <=3.8 blocks, snaps aim down-front and
      places a terracotta block <=2.5 blocks in front of them to break their sprint (block-stop)!
    - Otherwise transitions smoothly into overhead staircase bypass / Ninja speed-bridging.
    """
    p = state.players
    opp = 1 - p_idx
    sx, sy, sz = p.x[p_idx], p.y[p_idx], p.z[p_idx]
    ox, oy, oz = p.x[opp], p.y[opp], p.z[opp]

    # Mode A: Mid-air side-wall clutch onto the x=0, y=82..92 bridge pillar
    falling_off = p.clutch_active[p_idx] | ((~p.on_ground[p_idx]) & (jnp.abs(sx - 0.5) > 0.72) & (sy < 92.3))
    # Aim directly back at the side face of the bridge pillar at x=0.5, y=floor(sy-0.4)
    cx = 0.5 - sx
    cz = 0.0
    cy = (jnp.floor(sy) - 0.5) - (sy + EYE_HEIGHT_STAND)
    ch = jnp.maximum(jnp.sqrt(cx * cx + cz * cz), 1e-4)
    clutch_yaw = jnp.arctan2(-cx, cz) * RAD2DEG
    clutch_pitch = jnp.clip(-jnp.arctan2(cy, ch) * RAD2DEG, 10.0, 82.0)

    # Mode B: Front block-stop vs rushing opponent on bridge (place at feet/chest directly in front of opp)
    rx, rz = ox - sx, oz - sz
    hdist = jnp.sqrt(rx * rx + rz * rz)
    opp_front = (hdist <= 4.2) & (hdist >= 1.3) & (jnp.abs(oy - sy) < 1.8) & (p.blocks[p_idx] > 0)
    stop_yaw = jnp.arctan2(-rx, rz) * RAD2DEG
    stop_pitch = jnp.float32(36.0)

    # Fallback: full bridge micro-controller (staircase bypass + Ninja bridging + pickaxe)
    base_act = bridge_micro_controller_action(state, p_idx)

    # Build clutch / block-stop actions
    dy_c, dp_c = _quantize_aim_delta(p.yaw[p_idx], p.pitch[p_idx], clutch_yaw, clutch_pitch)
    fwd_c, str_c = _move_keys_toward(p.yaw[p_idx], cx, 0.0)
    clutch_act = jnp.array([fwd_c, str_c, 0, 0, 0, SLOT_BLOCKS, 0, 1, dy_c, dp_c], dtype=jnp.int32)

    dy_s, dp_s = _quantize_aim_delta(p.yaw[p_idx], p.pitch[p_idx], stop_yaw, stop_pitch)
    aim_close_s = jnp.abs(_wrap_deg(p.yaw[p_idx] - stop_yaw)) < 25.0
    stop_act = jnp.array([0, 0, 0, 0, 0, SLOT_BLOCKS, 0, aim_close_s.astype(jnp.int32), dy_s, dp_s], dtype=jnp.int32)

    return jnp.where(falling_off, clutch_act, jnp.where(opp_front, stop_act, base_act))


def human_jittered_sweat_action(state: BridgeState, p_idx: int, rng: jax.Array) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Human-style noisy Sweat/Bridger opponent for robustness fine-tuning:
    Adds randomized lateral strafing, unpredictable jump timing, +-1 aim bin wobble,
    and occasional 1-tick hesitation so the RL policy handles real human movement cleanly.
    """
    base_act, unc, aim = sweat_bot_action(state, p_idx)
    k1, k2, k3, k4, k5 = jax.random.split(rng, 5)
    # 25% chance to inject random A/D strafe juke; 12% chance random jump; +-1 bin aim wobble; 12% brief hesitation
    rand_str = jax.random.randint(k1, (), 0, 3, dtype=jnp.int32)
    str_key = jnp.where(jax.random.bernoulli(k2, 0.28), rand_str, base_act[1])
    jump_key = jnp.where(jax.random.bernoulli(k3, 0.10), jnp.int32(1), base_act[4])
    dy_jit = jnp.clip(base_act[8] + jax.random.randint(k4, (), -1, 2, dtype=jnp.int32), 0, len(DYAW_BINS) - 1)
    dp_jit = jnp.clip(base_act[9] + jax.random.randint(k5, (), -1, 2, dtype=jnp.int32), 0, len(DPITCH_BINS) - 1)
    hesitate = jax.random.bernoulli(k3, 0.10)
    fwd_key = jnp.where(hesitate, jnp.int32(0), base_act[0])
    act = base_act.at[0].set(fwd_key).at[1].set(str_key).at[4].set(jump_key).at[8].set(dy_jit).at[9].set(dp_jit)
    return act, unc, aim




