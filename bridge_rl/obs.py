"""Team-canonicalized egocentric observation builder for Hypixel 1.8.9 The Bridge."""

import jax
import jax.numpy as jnp

from bridge_rl.constants import (
    NX, NY, NZ, X_OFFSET, Y_OFFSET, Z_OFFSET,
    VOX_AIR, VOX_ISLAND, VOX_BRIDGE_BLUE, VOX_BRIDGE_WHITE, VOX_BRIDGE_RED,
    VOX_CLAY_BLUE, VOX_CLAY_RED, VOX_GOAL_BLUE, VOX_GOAL_RED,
    MAX_HP, ABSORPTION_HP, ABSORPTION_COOLDOWN_TICKS,
    HURT_TIME_TICKS, INIT_BLOCKS, INIT_GAPPLES,
    ARROW_COOLDOWN_TICKS, BOW_MAX_CHARGE_TICKS, GAPPLE_EAT_TICKS,
    GOALS_TO_WIN, MAX_MATCH_TICKS, MAX_CLICKS_PER_SEC,
    EYE_HEIGHT_STAND, EYE_HEIGHT_SNEAK, ATTACK_REACH, BLOCK_REACH,
    DEG2RAD, RAD2DEG, NUM_SLOTS,
)
from bridge_rl.env import BridgeState, _popcount20
from bridge_rl.physics import (
    get_voxel, is_solid_vox, is_breakable_vox,
    look_dir_from_yaw_pitch, has_ground_support,
    raycast_voxels, ray_aabb_intersect,
)

# Local 3D patch offsets: dx in [-3..3] (7), dy in [-2..2] (5), dz in [-3..3] (7) -> 245 voxels
_OFF_X = jnp.arange(-3, 4, dtype=jnp.int32)
_OFF_Y = jnp.arange(-2, 3, dtype=jnp.int32)
_OFF_Z = jnp.arange(-3, 4, dtype=jnp.int32)
_OX, _OY, _OZ = jnp.meshgrid(_OFF_X, _OFF_Y, _OFF_Z, indexing="ij")
_OX_FLAT = _OX.reshape(-1)  # [245]
_OY_FLAT = _OY.reshape(-1)
_OZ_FLAT = _OZ.reshape(-1)

# Observation dimension:
# 38 (self) + 27 (opponent) + 15 (match/goal/raycast) + 245 (local 7x5x7 voxels) + 41 (bridge profile) + 34 (hippo/lane summary) = 400
OBS_DIM = 400


def _build_single_obs(state: BridgeState, p_idx: int) -> jnp.ndarray:
    """Build canonicalized egocentric observation for player p_idx (0=Blue, 1=Red).

    Canonical frame:
      - Forward toward opponent goal is ALWAYS +Z (Red applies mirror transform x'=1-x, z'=1-z, yaw'=(yaw+180)).
      - Own team clay = +1.0, opponent clay = -1.0 in local/summary encodings.
    """
    p = state.players
    opp = 1 - p_idx
    sign = 1.0 if p_idx == 0 else -1.0
    is_red = (p_idx == 1)

    # Canonicalized self & opponent positions/velocities/yaw
    sx = jnp.where(is_red, 1.0 - p.x[p_idx], p.x[p_idx])
    sy = p.y[p_idx]
    sz = jnp.where(is_red, 1.0 - p.z[p_idx], p.z[p_idx])
    svx = sign * p.vx[p_idx]
    svy = p.vy[p_idx]
    svz = sign * p.vz[p_idx]
    syaw = ((p.yaw[p_idx] + (180.0 if is_red else 0.0) + 180.0) % 360.0) - 180.0
    spitch = p.pitch[p_idx]

    ox = jnp.where(is_red, 1.0 - p.x[opp], p.x[opp])
    oy = p.y[opp]
    oz = jnp.where(is_red, 1.0 - p.z[opp], p.z[opp])
    ovx = sign * p.vx[opp]
    ovy = p.vy[opp]
    ovz = sign * p.vz[opp]
    oyaw = ((p.yaw[opp] + (180.0 if is_red else 0.0) + 180.0) % 360.0) - 180.0

    # Trigonometric self aim
    syr = syaw * DEG2RAD
    spr = spitch * DEG2RAD
    sin_sy, cos_sy = jnp.sin(syr), jnp.cos(syr)
    sin_sp, cos_sp = jnp.sin(spr), jnp.cos(spr)

    # Distance to goals in canonical frame (opp goal at (0.5, 90.0, 30.5) or z_land+4.5 in solo drill 0)
    opp_gz = jnp.where(state.drill_mode == 0, -20.0 + state.gap_len.astype(jnp.float32) + 4.5, 30.5)
    own_gz = -29.5
    dg_x, dg_y, dg_z = 0.5 - sx, 90.0 - (sy + EYE_HEIGHT_STAND), opp_gz - sz
    dist_opp_goal = jnp.sqrt(dg_x * dg_x + dg_y * dg_y + dg_z * dg_z)
    dist_own_goal = jnp.sqrt((0.5 - sx) ** 2 + (own_gz - sz) ** 2)

    # Yaw error to opponent goal
    goal_yaw = jnp.arctan2(-dg_x, dg_z) * RAD2DEG
    dyaw_goal = ((goal_yaw - syaw + 180.0) % 360.0) - 180.0
    dyaw_goal_r = dyaw_goal * DEG2RAD

    # Ground edge indicator
    on_edge = (~has_ground_support(state.grid, p.x[p_idx], p.y[p_idx], p.z[p_idx])).astype(jnp.float32)

    # Self slot one-hot
    self_slot_oh = jax.nn.one_hot(p.slot[p_idx], NUM_SLOTS, dtype=jnp.float32)
    opp_slot_oh = jax.nn.one_hot(p.slot[opp], NUM_SLOTS, dtype=jnp.float32)

    using_item = ((p.bow_charge[p_idx] > 0) | (p.eat_ticks[p_idx] > 0)).astype(jnp.float32)
    lmb_budget = 1.0 - _popcount20(p.lmb_hist[p_idx]).astype(jnp.float32) / float(MAX_CLICKS_PER_SEC)
    rmb_budget = 1.0 - _popcount20(p.rmb_hist[p_idx]).astype(jnp.float32) / float(MAX_CLICKS_PER_SEC)

    self_vec = jnp.concatenate([
        jnp.array([
            (sx - 0.5) / 14.0,
            (sy - 92.0) / 10.0,
            (sz - 0.5) / 36.0,
            jnp.clip(svx * 3.0, -3.0, 3.0),
            jnp.clip(svy * 2.0, -3.0, 3.0),
            jnp.clip(svz * 3.0, -3.0, 3.0),
            sin_sy, cos_sy, sin_sp, cos_sp,
            p.on_ground[p_idx].astype(jnp.float32),
            p.sprinting[p_idx].astype(jnp.float32),
            p.sneaking[p_idx].astype(jnp.float32),
            using_item,
            p.hp[p_idx] / MAX_HP,
            p.absorption[p_idx] / ABSORPTION_HP,
            p.hurt_time[p_idx].astype(jnp.float32) / float(HURT_TIME_TICKS),
            p.blocks[p_idx].astype(jnp.float32) / float(INIT_BLOCKS),
            p.gapples[p_idx].astype(jnp.float32) / float(INIT_GAPPLES),
            p.arrows[p_idx].astype(jnp.float32),
            p.arrow_cd[p_idx].astype(jnp.float32) / float(ARROW_COOLDOWN_TICKS),
            p.bow_charge[p_idx].astype(jnp.float32) / float(BOW_MAX_CHARGE_TICKS),
            p.eat_ticks[p_idx].astype(jnp.float32) / float(GAPPLE_EAT_TICKS),
            p.absorption_cd[p_idx].astype(jnp.float32) / float(ABSORPTION_COOLDOWN_TICKS),
            p.mine_progress[p_idx],
            lmb_budget,
            rmb_budget,
            dist_opp_goal / 65.0,
            dist_own_goal / 65.0,
            state.cage_timer.astype(jnp.float32) / 100.0,
            on_edge,
            p.clutch_active[p_idx].astype(jnp.float32),
            (state.drill_mode >= 0).astype(jnp.float32),
        ], dtype=jnp.float32),
        self_slot_oh,
    ])  # 33 + 5 = 38 floats

    # Opponent relative kinematics + aim error
    rx, ry, rz = ox - sx, (oy + 1.0) - (sy + EYE_HEIGHT_STAND), oz - sz
    dist_opp = jnp.sqrt(rx * rx + ry * ry + rz * rz)
    hdist_opp = jnp.sqrt(rx * rx + rz * rz)
    opp_yaw_aim = jnp.arctan2(-rx, rz) * RAD2DEG
    opp_pitch_aim = -jnp.arctan2(ry, jnp.maximum(hdist_opp, 1e-4)) * RAD2DEG
    dyaw_opp = ((opp_yaw_aim - syaw + 180.0) % 360.0) - 180.0
    dpitch_opp = opp_pitch_aim - spitch
    dyaw_opp_r = dyaw_opp * DEG2RAD

    # Egocentric forward/right projection of opponent vector
    # Facing unit vector: (-sin_sy, cos_sy); Right unit vector: (-cos_sy, -sin_sy)
    ego_fwd = (-rx * sin_sy + rz * cos_sy) / 30.0
    ego_right = (-rx * cos_sy - rz * sin_sy) / 30.0

    oyr = oyaw * DEG2RAD
    opp_vec = jnp.concatenate([
        jnp.array([
            jnp.clip(rx / 30.0, -2.0, 2.0),
            jnp.clip(ry / 10.0, -2.0, 2.0),
            jnp.clip(rz / 30.0, -2.0, 2.0),
            jnp.clip(dist_opp / 40.0, 0.0, 2.0),
            jnp.clip(ego_fwd, -2.0, 2.0),
            jnp.clip(ego_right, -2.0, 2.0),
            jnp.sin(dyaw_opp_r),
            jnp.cos(dyaw_opp_r),
            jnp.clip(dpitch_opp / 90.0, -1.0, 1.0),
            jnp.clip(ovx * 3.0, -3.0, 3.0),
            jnp.clip(ovy * 2.0, -3.0, 3.0),
            jnp.clip(ovz * 3.0, -3.0, 3.0),
            jnp.sin(oyr),
            jnp.cos(oyr),
            p.hp[opp] / MAX_HP,
            p.absorption[opp] / ABSORPTION_HP,
            p.hurt_time[opp].astype(jnp.float32) / float(HURT_TIME_TICKS),
            p.on_ground[opp].astype(jnp.float32),
            p.sprinting[opp].astype(jnp.float32),
            p.sneaking[opp].astype(jnp.float32),
            p.bow_charge[opp].astype(jnp.float32) / float(BOW_MAX_CHARGE_TICKS),
            p.eat_ticks[opp].astype(jnp.float32) / float(GAPPLE_EAT_TICKS),
        ], dtype=jnp.float32),
        opp_slot_oh,
    ])  # 22 + 5 = 27 floats

    # World-space raycast for crosshair perception (block & melee reach/LOS)
    eye_y_w = p.y[p_idx] + jnp.where(p.sneaking[p_idx], EYE_HEIGHT_SNEAK, EYE_HEIGHT_STAND)
    ldx, ldy, ldz = look_dir_from_yaw_pitch(p.yaw[p_idx], p.pitch[p_idx])
    r_hit, r_dist, r_hxyz, _ = raycast_voxels(
        state.grid, p.x[p_idx], eye_y_w, p.z[p_idx], ldx, ldy, ldz, BLOCK_REACH, 16
    )
    r_vox = get_voxel(state.grid, r_hxyz[0], r_hxyz[1], r_hxyz[2])
    r_breakable = r_hit & is_breakable_vox(r_vox)

    a_ray_ok, a_t, a_nearest = ray_aabb_intersect(
        p.x[p_idx], eye_y_w, p.z[p_idx], ldx, ldy, ldz,
        p.x[opp], p.y[opp], p.z[opp],
    )
    opp_los = (~r_hit) | (r_dist >= a_t - 0.05)
    opp_in_reach = (a_nearest <= ATTACK_REACH) & a_ray_ok & opp_los

    # Check if an enemy arrow is currently flying nearby
    enemy_arrow = state.arrows.active & (state.arrows.owner == opp)
    adist = jnp.sqrt(
        (state.arrows.x - p.x[p_idx]) ** 2
        + (state.arrows.y - eye_y_w) ** 2
        + (state.arrows.z - p.z[p_idx]) ** 2
    )
    min_arrow_d = jnp.min(jnp.where(enemy_arrow, adist, 50.0))

    match_vec = jnp.array([
        state.scores[p_idx].astype(jnp.float32) / float(GOALS_TO_WIN),
        state.scores[opp].astype(jnp.float32) / float(GOALS_TO_WIN),
        (state.scores[p_idx] - state.scores[opp]).astype(jnp.float32) / float(GOALS_TO_WIN),
        state.tick.astype(jnp.float32) / float(MAX_MATCH_TICKS),
        jnp.sin(dyaw_goal_r),
        jnp.cos(dyaw_goal_r),
        jnp.clip((sx - 0.5) / 14.0, -1.0, 1.0),
        r_hit.astype(jnp.float32),
        r_breakable.astype(jnp.float32),
        r_dist / BLOCK_REACH,
        opp_in_reach.astype(jnp.float32),
        opp_los.astype(jnp.float32),
        jnp.clip(a_nearest / 10.0, 0.0, 2.0),
        jnp.any(enemy_arrow).astype(jnp.float32),
        jnp.clip(min_arrow_d / 30.0, 0.0, 1.0),
    ], dtype=jnp.float32)  # 15 floats

    # Local 7 x 5 x 7 voxel patch centered on player feet in canonical orientation (245 floats)
    pbx = jnp.floor(p.x[p_idx]).astype(jnp.int32)
    pby = jnp.floor(p.y[p_idx]).astype(jnp.int32)
    pbz = jnp.floor(p.z[p_idx]).astype(jnp.int32)
    dir_i = jnp.int32(-1 if is_red else 1)

    qbx = pbx + dir_i * _OX_FLAT
    qby = pby + _OY_FLAT
    qbz = pbz + dir_i * _OZ_FLAT
    patch_vox = jax.vmap(lambda x_, y_, z_: get_voxel(state.grid, x_, y_, z_))(qbx, qby, qbz)

    # Compact semantic encoding: air=0.0, solid_static=0.5, breakable_bridge/clay=1.0, opp_goal=-1.0, own_goal=-0.5
    opp_goal_vox = VOX_GOAL_BLUE if is_red else VOX_GOAL_RED
    own_goal_vox = VOX_GOAL_RED if is_red else VOX_GOAL_BLUE
    local_vox = jnp.where(
        patch_vox == VOX_AIR, 0.0,
        jnp.where(
            patch_vox == opp_goal_vox, -1.0,
            jnp.where(
                patch_vox == own_goal_vox, -0.5,
                jnp.where(is_breakable_vox(patch_vox), 1.0, 0.5),
            ),
        ),
    ).astype(jnp.float32)  # 245 floats

    # Compressed Full-Bridge Profile: 41 floats along canonical z = -20..+20 at x=0
    # Value = (highest_solid_y - 91) / 8.0, or -1.0 if broken/air at bridge surface!
    canon_bzs = jnp.arange(-20, 21, dtype=jnp.int32)
    world_bzs = dir_i * canon_bzs + Z_OFFSET  # [41]
    # Slice column at bx=0 -> ix = X_OFFSET, iy in [82..98] - Y_OFFSET = [2..19]
    col_slice = state.grid[X_OFFSET, 2:19, :][:, world_bzs]  # uint8[17, 41]
    solid_col = is_solid_vox(col_slice)  # bool[17, 41]
    y_vals = (jnp.arange(17, dtype=jnp.float32) + 82.0 - 91.0) / 8.0  # [-1.125 .. +0.875]
    top_y = jnp.max(jnp.where(solid_col, y_vals[:, None], -2.0), axis=0)
    bridge_profile = jnp.where(jnp.any(solid_col, axis=0), top_y, -1.0).astype(jnp.float32)  # 41 floats

    # Compressed Lateral & Hippo Zone Summary (34 floats):
    # 1) Lateral wing occupancy along 8 bridge segments (left x<0 & right x>0 -> 16 floats)
    def _box_density(x0, x1, y0, y1, z0, z1):
        # Canonical coordinates -> world indices
        wx0 = dir_i * x0
        wx1 = dir_i * x1
        wz0 = dir_i * z0
        wz1 = dir_i * z1
        ix0, ix1 = jnp.minimum(wx0, wx1) + X_OFFSET, jnp.maximum(wx0, wx1) + X_OFFSET
        iz0, iz1 = jnp.minimum(wz0, wz1) + Z_OFFSET, jnp.maximum(wz0, wz1) + Z_OFFSET
        # Static-size slice via precomputed mask or direct indexing
        # Use direct static-shape slice using Python ints since is_red is static Python bool!
        return None

    # Since p_idx is a Python int (0 or 1), we can slice exact static shapes cleanly!
    def _canon_slice_density(cx0: int, cx1: int, cy0: int, cy1: int, cz0: int, cz1: int) -> jnp.ndarray:
        if is_red:
            wx0, wx1 = -cx1, -cx0
            wz0, wz1 = -cz1, -cz0
        else:
            wx0, wx1 = cx0, cx1
            wz0, wz1 = cz0, cz1
        sub = state.grid[
            wx0 + X_OFFSET : wx1 + X_OFFSET + 1,
            cy0 + Y_OFFSET : cy1 + Y_OFFSET + 1,
            wz0 + Z_OFFSET : wz1 + Z_OFFSET + 1,
        ]
        return jnp.mean(is_breakable_vox(sub).astype(jnp.float32))

    # 8 bridge lateral zones (left/right x 4 longitudinal bands) = 8 floats
    lat_feats = []
    for za, zb in ((-20, -11), (-10, -1), (0, 10), (11, 20)):
        lat_feats.append(_canon_slice_density(-6, -1, 88, 98, za, zb))
        lat_feats.append(_canon_slice_density(1, 6, 88, 98, za, zb))

    # Own goal hippo ring (9 cells: 3x3 front/sides around own goal z in [-32..-24], x in [-4..4]) = 9 floats
    own_hippo = []
    for xa, xb in ((-4, -2), (-1, 1), (2, 4)):
        for za, zb in ((-26, -24), (-28, -27), (-32, -29)):
            own_hippo.append(_canon_slice_density(xa, xb, 92, 96, za, zb))

    # Opp goal hippo ring (9 cells: 3x3 front/sides around opp goal z in [24..32], x in [-4..4]) = 9 floats
    opp_hippo = []
    for xa, xb in ((-4, -2), (-1, 1), (2, 4)):
        for za, zb in ((24, 26), (27, 28), (29, 32)):
            opp_hippo.append(_canon_slice_density(xa, xb, 92, 96, za, zb))

    # Skybridge overhead occupancy above bridge (4 bands) + above islands (4 zones) = 8 floats
    sky_feats = [
        _canon_slice_density(-3, 3, 94, 98, -20, -11),
        _canon_slice_density(-3, 3, 94, 98, -10, -1),
        _canon_slice_density(-3, 3, 94, 98, 0, 10),
        _canon_slice_density(-3, 3, 94, 98, 11, 20),
        _canon_slice_density(-4, 4, 95, 98, -28, -21),
        _canon_slice_density(-4, 4, 95, 98, 21, 28),
        _canon_slice_density(-1, 1, 92, 94, -26, -21),
        _canon_slice_density(-1, 1, 92, 94, 21, 26),
    ]

    summary_vec = jnp.array(lat_feats + own_hippo + opp_hippo + sky_feats, dtype=jnp.float32)  # 8+9+9+8 = 34 floats

    obs = jnp.concatenate([self_vec, opp_vec, match_vec, local_vox, bridge_profile, summary_vec], axis=0)
    return obs


def get_obs(state: BridgeState) -> jnp.ndarray:
    """Return canonicalized observations float32[2, OBS_DIM] for [Blue, Red]."""
    o0 = _build_single_obs(state, 0)
    o1 = _build_single_obs(state, 1)
    return jnp.stack([o0, o1], axis=0)
