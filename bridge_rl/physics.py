"""Exact Minecraft 1.8.9 physics, AABB collision, crouch edge-clinging, and 3D DDA raycasting in JAX."""

import jax
import jax.numpy as jnp

from bridge_rl.constants import (
    NX, NY, NZ, X_OFFSET, Y_OFFSET, Z_OFFSET,
    X_MIN, X_MAX, Z_MIN, Z_MAX,
    VOX_AIR, VOX_BRIDGE_BLUE, VOX_CLAY_RED, VOX_GOAL_BLUE, VOX_GOAL_RED,
    PLAYER_HALF_WIDTH, PLAYER_HEIGHT, EYE_HEIGHT_STAND, EYE_HEIGHT_SNEAK,
    SNEAK_INPUT_MULT, MOVE_INPUT_SCALE, MOMENTUM_THRESHOLD,
    GROUND_MULT, AIR_DRAG_XZ, GROUND_ACCEL_FACTOR, BASE_LAND_MOVEMENT, AIR_MOVEMENT,
    SPRINT_MULT, JUMP_VEL_Y, SPRINT_JUMP_BOOST, GRAVITY, DRAG_Y,
    HITBOX_BORDER, DEG2RAD,
)


def is_solid_vox(v: jnp.ndarray) -> jnp.ndarray:
    """True for solid blocks (island, bridge, clay, cage); False for air and goal triggers."""
    return (v != VOX_AIR) & (v != VOX_GOAL_BLUE) & (v != VOX_GOAL_RED)


def is_breakable_vox(v: jnp.ndarray) -> jnp.ndarray:
    """True only for central bridge blocks and player-placed terracotta."""
    return (v >= VOX_BRIDGE_BLUE) & (v <= VOX_CLAY_RED)


def get_voxel(grid: jnp.ndarray, bx: jnp.ndarray, by: jnp.ndarray, bz: jnp.ndarray) -> jnp.ndarray:
    """Bounds-safe voxel lookup returning VOX_AIR outside grid bounds."""
    ix = bx + X_OFFSET
    iy = by + Y_OFFSET
    iz = bz + Z_OFFSET
    in_bounds = (
        (ix >= 0) & (ix < NX)
        & (iy >= 0) & (iy < NY)
        & (iz >= 0) & (iz < NZ)
    )
    ix_c = jnp.clip(ix, 0, NX - 1)
    iy_c = jnp.clip(iy, 0, NY - 1)
    iz_c = jnp.clip(iz, 0, NZ - 1)
    return jnp.where(in_bounds, grid[ix_c, iy_c, iz_c], jnp.uint8(VOX_AIR))


def look_dir_from_yaw_pitch(yaw_deg: jnp.ndarray, pitch_deg: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Minecraft 1.8.9 unit look vector: yaw=0 -> +Z, yaw=90 -> -X, pitch=+90 -> -Y."""
    yr = yaw_deg * DEG2RAD
    pr = pitch_deg * DEG2RAD
    cp = jnp.cos(pr)
    dx = -jnp.sin(yr) * cp
    dy = -jnp.sin(pr)
    dz = jnp.cos(yr) * cp
    return dx, dy, dz


def has_ground_support(grid: jnp.ndarray, x: jnp.ndarray, y: jnp.ndarray, z: jnp.ndarray) -> jnp.ndarray:
    """Return True if player footprint at (x, y, z) overlaps any solid block directly beneath feet."""
    eps = 1e-4
    by = jnp.floor(y - 1e-3).astype(jnp.int32)
    bx0 = jnp.floor(x - PLAYER_HALF_WIDTH + eps).astype(jnp.int32)
    bx1 = jnp.floor(x + PLAYER_HALF_WIDTH - eps).astype(jnp.int32)
    bz0 = jnp.floor(z - PLAYER_HALF_WIDTH + eps).astype(jnp.int32)
    bz1 = jnp.floor(z + PLAYER_HALF_WIDTH - eps).astype(jnp.int32)

    s00 = is_solid_vox(get_voxel(grid, bx0, by, bz0))
    s01 = is_solid_vox(get_voxel(grid, bx0, by, bz1))
    s10 = is_solid_vox(get_voxel(grid, bx1, by, bz0))
    s11 = is_solid_vox(get_voxel(grid, bx1, by, bz1))
    return s00 | s01 | s10 | s11


def _bisect_safe_fraction(check_fn) -> jnp.ndarray:
    """7-step branchless bisection finding largest t in [0, 1] where check_fn(t) is True."""
    def body(_, carry):
        lo, hi = carry
        mid = 0.5 * (lo + hi)
        ok = check_fn(mid)
        lo = jnp.where(ok, mid, lo)
        hi = jnp.where(ok, hi, mid)
        return lo, hi

    lo, _ = jax.lax.fori_loop(0, 7, body, (jnp.float32(0.0), jnp.float32(1.0)))
    return lo


def apply_crouch_edge_cling(
    grid: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    z: jnp.ndarray,
    dx: jnp.ndarray,
    dz: jnp.ndarray,
    active: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact 1.8.9 crouch edge-clinging: clamp X then Z so sneaking player cannot step off ledge.

    Returns (dx_clamped, dz_clamped, clamped_x, clamped_z).
    """
    # Step 1: check & clamp X at current Z
    ok_x = has_ground_support(grid, x + dx, y, z)
    t_x = _bisect_safe_fraction(lambda t: has_ground_support(grid, x + t * dx, y, z))
    clamped_x = active & (~ok_x)
    dx_new = jnp.where(clamped_x, t_x * dx, dx)

    # Step 2: check & clamp Z at x + dx_new
    x_mid = x + dx_new
    ok_z = has_ground_support(grid, x_mid, y, z + dz)
    t_z = _bisect_safe_fraction(lambda t: has_ground_support(grid, x_mid, y, z + t * dz))
    clamped_z = active & (~ok_z)
    dz_new = jnp.where(clamped_z, t_z * dz, dz)

    return dx_new, dz_new, clamped_x, clamped_z


def resolve_aabb_move(
    grid: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    z: jnp.ndarray,
    dx: jnp.ndarray,
    dy: jnp.ndarray,
    dz: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Axis-separated AABB collision resolution in exact 1.8.9 order: Y -> X -> Z.

    Sweeps multiple voxel layers per axis to prevent tunneling even at terminal velocity.
    Returns (x_new, y_new, z_new, on_ground, hit_y, hit_x, hit_z, hit_ceil).
    """
    eps = 1e-4

    # ---------------- Y AXIS ----------------
    bx0 = jnp.floor(x - PLAYER_HALF_WIDTH + eps).astype(jnp.int32)
    bx1 = jnp.floor(x + PLAYER_HALF_WIDTH - eps).astype(jnp.int32)
    bz0 = jnp.floor(z - PLAYER_HALF_WIDTH + eps).astype(jnp.int32)
    bz1 = jnp.floor(z + PLAYER_HALF_WIDTH - eps).astype(jnp.int32)

    def fp_solid(by):
        return (
            is_solid_vox(get_voxel(grid, bx0, by, bz0))
            | is_solid_vox(get_voxel(grid, bx0, by, bz1))
            | is_solid_vox(get_voxel(grid, bx1, by, bz0))
            | is_solid_vox(get_voxel(grid, bx1, by, bz1))
        )

    # Falling / resting (dy <= 0): sweep up to 4 blocks down
    y_target = y + dy
    by_down0 = jnp.floor(y - eps).astype(jnp.int32)
    k_down = jnp.arange(4, dtype=jnp.int32)
    bys_down = by_down0 - k_down
    solids_down = jax.vmap(fp_solid)(bys_down)
    block_tops = bys_down.astype(jnp.float32) + 1.0
    valid_down = solids_down & (y >= block_tops - 2e-3) & (y_target <= block_tops + 1e-4)
    hit_down = (dy <= 0.0) & jnp.any(valid_down)
    best_floor = jnp.max(jnp.where(valid_down, block_tops, -1e9))

    # Rising (dy > 0): sweep up to 3 blocks up
    head_y = y + PLAYER_HEIGHT
    head_target = y_target + PLAYER_HEIGHT
    by_up0 = jnp.floor(head_y).astype(jnp.int32)
    k_up = jnp.arange(3, dtype=jnp.int32)
    bys_up = by_up0 + k_up
    solids_up = jax.vmap(fp_solid)(bys_up)
    block_bots = bys_up.astype(jnp.float32)
    valid_up = solids_up & (head_y <= block_bots + 2e-3) & (head_target > block_bots)
    hit_up = (dy > 0.0) & jnp.any(valid_up)
    best_ceil = jnp.min(jnp.where(valid_up, block_bots - PLAYER_HEIGHT, 1e9))

    y_new = jnp.where(hit_down, best_floor, jnp.where(hit_up, best_ceil, y_target))
    on_ground = hit_down
    hit_y = hit_down | hit_up

    # Vertical block layers overlapping [y_new + eps, y_new + 1.8 - eps] (at most 3 layers)
    by_l0 = jnp.floor(y_new + eps).astype(jnp.int32)
    by_l1 = jnp.floor(y_new + 0.9).astype(jnp.int32)
    by_l2 = jnp.floor(y_new + PLAYER_HEIGHT - eps).astype(jnp.int32)

    # ---------------- X AXIS ----------------
    def col_x_solid(bx):
        def layer(by):
            return (
                is_solid_vox(get_voxel(grid, bx, by, bz0))
                | is_solid_vox(get_voxel(grid, bx, by, bz1))
            )
        return layer(by_l0) | layer(by_l1) | layer(by_l2)

    x_target = x + dx
    # Moving +X
    bx_pos0 = jnp.floor(x + PLAYER_HALF_WIDTH).astype(jnp.int32)
    bxs_pos = bx_pos0 + jnp.arange(3, dtype=jnp.int32)
    sol_xp = jax.vmap(col_x_solid)(bxs_pos)
    wall_xp = bxs_pos.astype(jnp.float32)
    val_xp = sol_xp & (x + PLAYER_HALF_WIDTH <= wall_xp + 2e-3) & (x_target + PLAYER_HALF_WIDTH > wall_xp)
    hit_xp = (dx > 0.0) & jnp.any(val_xp)
    clamp_xp = jnp.min(jnp.where(val_xp, wall_xp - PLAYER_HALF_WIDTH - eps, 1e9))

    # Moving -X
    bx_neg0 = jnp.floor(x - PLAYER_HALF_WIDTH - eps).astype(jnp.int32)
    bxs_neg = bx_neg0 - jnp.arange(3, dtype=jnp.int32)
    sol_xn = jax.vmap(col_x_solid)(bxs_neg)
    wall_xn = bxs_neg.astype(jnp.float32) + 1.0
    val_xn = sol_xn & (x - PLAYER_HALF_WIDTH >= wall_xn - 2e-3) & (x_target - PLAYER_HALF_WIDTH < wall_xn)
    hit_xn = (dx < 0.0) & jnp.any(val_xn)
    clamp_xn = jnp.max(jnp.where(val_xn, wall_xn + PLAYER_HALF_WIDTH + eps, -1e9))

    x_new = jnp.where(hit_xp, clamp_xp, jnp.where(hit_xn, clamp_xn, x_target))
    # Arena outer X boundary
    x_min_bound = float(X_MIN) + PLAYER_HALF_WIDTH + 0.01
    x_max_bound = float(X_MAX) + 1.0 - PLAYER_HALF_WIDTH - 0.01
    hit_x_bound = (x_new < x_min_bound) | (x_new > x_max_bound)
    x_new = jnp.clip(x_new, x_min_bound, x_max_bound)
    hit_x = hit_xp | hit_xn | hit_x_bound

    # ---------------- Z AXIS ----------------
    bx0_n = jnp.floor(x_new - PLAYER_HALF_WIDTH + eps).astype(jnp.int32)
    bx1_n = jnp.floor(x_new + PLAYER_HALF_WIDTH - eps).astype(jnp.int32)

    def col_z_solid(bz):
        def layer(by):
            return (
                is_solid_vox(get_voxel(grid, bx0_n, by, bz))
                | is_solid_vox(get_voxel(grid, bx1_n, by, bz))
            )
        return layer(by_l0) | layer(by_l1) | layer(by_l2)

    z_target = z + dz
    # Moving +Z
    bz_pos0 = jnp.floor(z + PLAYER_HALF_WIDTH).astype(jnp.int32)
    bzs_pos = bz_pos0 + jnp.arange(3, dtype=jnp.int32)
    sol_zp = jax.vmap(col_z_solid)(bzs_pos)
    wall_zp = bzs_pos.astype(jnp.float32)
    val_zp = sol_zp & (z + PLAYER_HALF_WIDTH <= wall_zp + 2e-3) & (z_target + PLAYER_HALF_WIDTH > wall_zp)
    hit_zp = (dz > 0.0) & jnp.any(val_zp)
    clamp_zp = jnp.min(jnp.where(val_zp, wall_zp - PLAYER_HALF_WIDTH - eps, 1e9))

    # Moving -Z
    bz_neg0 = jnp.floor(z - PLAYER_HALF_WIDTH - eps).astype(jnp.int32)
    bzs_neg = bz_neg0 - jnp.arange(3, dtype=jnp.int32)
    sol_zn = jax.vmap(col_z_solid)(bzs_neg)
    wall_zn = bzs_neg.astype(jnp.float32) + 1.0
    val_zn = sol_zn & (z - PLAYER_HALF_WIDTH >= wall_zn - 2e-3) & (z_target - PLAYER_HALF_WIDTH < wall_zn)
    hit_zn = (dz < 0.0) & jnp.any(val_zn)
    clamp_zn = jnp.max(jnp.where(val_zn, wall_zn + PLAYER_HALF_WIDTH + eps, -1e9))

    z_new = jnp.where(hit_zp, clamp_zp, jnp.where(hit_zn, clamp_zn, z_target))
    z_min_bound = float(Z_MIN) + PLAYER_HALF_WIDTH + 0.01
    z_max_bound = float(Z_MAX) + 1.0 - PLAYER_HALF_WIDTH - 0.01
    hit_z_bound = (z_new < z_min_bound) | (z_new > z_max_bound)
    z_new = jnp.clip(z_new, z_min_bound, z_max_bound)
    hit_z = hit_zp | hit_zn | hit_z_bound

    return x_new, y_new, z_new, on_ground, hit_y, hit_x, hit_z, hit_up


def step_player_movement(
    grid: jnp.ndarray,
    x: jnp.ndarray,
    y: jnp.ndarray,
    z: jnp.ndarray,
    vx: jnp.ndarray,
    vy: jnp.ndarray,
    vz: jnp.ndarray,
    yaw_deg: jnp.ndarray,
    on_ground: jnp.ndarray,
    sprinting: jnp.ndarray,
    sneaking: jnp.ndarray,
    using_item: jnp.ndarray,
    move_forward: jnp.ndarray,
    move_strafe: jnp.ndarray,
    jump: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact Minecraft 1.8.9 single-tick movement:
    momentum snap -> input scaling -> jump -> updateMotionXZ -> crouch edge-cling ->
    axis-separated AABB moveEntity (Y, X, Z) -> gravity & drag.

    Returns (x_new, y_new, z_new, vx_new, vy_new, vz_new, on_ground_new, collided_horiz).
    """
    # 0. Negligible momentum snap (< 0.005)
    vx = jnp.where(jnp.abs(vx) < MOMENTUM_THRESHOLD, jnp.float32(0.0), vx)
    vy = jnp.where(jnp.abs(vy) < MOMENTUM_THRESHOLD, jnp.float32(0.0), vy)
    vz = jnp.where(jnp.abs(vz) < MOMENTUM_THRESHOLD, jnp.float32(0.0), vz)

    # 1. Input scaling
    mf = move_forward.astype(jnp.float32)
    ms = move_strafe.astype(jnp.float32)
    slow_mult = jnp.where(sneaking | using_item, SNEAK_INPUT_MULT, 1.0)
    mf = mf * slow_mult * MOVE_INPUT_SCALE
    ms = ms * slow_mult * MOVE_INPUT_SCALE

    # 2. Jump impulse (before moveEntityWithHeading)
    yr = yaw_deg * DEG2RAD
    sin_y = jnp.sin(yr)
    cos_y = jnp.cos(yr)
    do_jump = jump & on_ground
    vy = jnp.where(do_jump, jnp.float32(JUMP_VEL_Y), vy)
    do_sprint_jump = do_jump & sprinting
    vx = jnp.where(do_sprint_jump, vx - sin_y * SPRINT_JUMP_BOOST, vx)
    vz = jnp.where(do_sprint_jump, vz + cos_y * SPRINT_JUMP_BOOST, vz)

    # 3. updateMotionXZ (moveFlying) with exact 1.8.9 clamp(dist >= 1.0) branch!
    land_factor = BASE_LAND_MOVEMENT * jnp.where(sprinting, SPRINT_MULT, 1.0)
    air_factor = AIR_MOVEMENT * jnp.where(sprinting, SPRINT_MULT, 1.0)
    friction = jnp.where(on_ground, land_factor * GROUND_ACCEL_FACTOR, air_factor)

    dist = jnp.sqrt(ms * ms + mf * mf)
    active_input = dist >= 1e-4
    denom = jnp.maximum(dist, 1.0)
    scale = jnp.where(active_input, friction / denom, 0.0)
    ms_s = ms * scale
    mf_s = mf * scale

    vx = vx + (ms_s * cos_y - mf_s * sin_y)
    vz = vz + (mf_s * cos_y + ms_s * sin_y)

    # Record pre-move ground drag multiplier (exact 1.8.9 order: f4 computed before moveEntity)
    drag_xz = jnp.where(on_ground, jnp.float32(GROUND_MULT), jnp.float32(AIR_DRAG_XZ))

    # 4. Crouch edge-clinging before moveEntity
    dx, dy, dz = vx, vy, vz
    dx, dz, cling_x, cling_z = apply_crouch_edge_cling(
        grid, x, y, z, dx, dz, on_ground & sneaking
    )
    vx = jnp.where(cling_x, jnp.float32(0.0), vx)
    vz = jnp.where(cling_z, jnp.float32(0.0), vz)

    # 5. Axis-separated AABB collision (Y -> X -> Z)
    x_new, y_new, z_new, on_ground_new, hit_y, hit_x, hit_z, _ = resolve_aabb_move(
        grid, x, y, z, dx, dy, dz
    )
    vx = jnp.where(hit_x, jnp.float32(0.0), vx)
    vy = jnp.where(hit_y, jnp.float32(0.0), vy)
    vz = jnp.where(hit_z, jnp.float32(0.0), vz)
    collided_horiz = hit_x | hit_z

    # 6. Gravity and drag
    vy = (vy - GRAVITY) * DRAG_Y
    vx = vx * drag_xz
    vz = vz * drag_xz

    return x_new, y_new, z_new, vx, vy, vz, on_ground_new, collided_horiz


def raycast_voxels(
    grid: jnp.ndarray,
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    oz: jnp.ndarray,
    dx: jnp.ndarray,
    dy: jnp.ndarray,
    dz: jnp.ndarray,
    max_dist: float,
    max_steps: int = 16,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Exact 3D Amanatides-Woo DDA voxel raycast.

    Returns:
        hit: bool
        hit_dist: float32 (max_dist if no hit)
        hit_xyz: int32[3] (solid block coordinate hit)
        place_xyz: int32[3] (adjacent empty block coordinate on entry face)
    """
    bx0 = jnp.floor(ox).astype(jnp.int32)
    by0 = jnp.floor(oy).astype(jnp.int32)
    bz0 = jnp.floor(oz).astype(jnp.int32)

    step_x = jnp.where(dx >= 0.0, 1, -1).astype(jnp.int32)
    step_y = jnp.where(dy >= 0.0, 1, -1).astype(jnp.int32)
    step_z = jnp.where(dz >= 0.0, 1, -1).astype(jnp.int32)

    eps = 1e-8
    inv_x = jnp.where(jnp.abs(dx) > eps, 1.0 / jnp.where(jnp.abs(dx) > eps, dx, 1.0), 1e9)
    inv_y = jnp.where(jnp.abs(dy) > eps, 1.0 / jnp.where(jnp.abs(dy) > eps, dy, 1.0), 1e9)
    inv_z = jnp.where(jnp.abs(dz) > eps, 1.0 / jnp.where(jnp.abs(dz) > eps, dz, 1.0), 1e9)

    t_delta_x = jnp.abs(inv_x)
    t_delta_y = jnp.abs(inv_y)
    t_delta_z = jnp.abs(inv_z)

    next_bx = bx0.astype(jnp.float32) + jnp.where(dx >= 0.0, 1.0, 0.0)
    next_by = by0.astype(jnp.float32) + jnp.where(dy >= 0.0, 1.0, 0.0)
    next_bz = bz0.astype(jnp.float32) + jnp.where(dz >= 0.0, 1.0, 0.0)

    t_max_x = jnp.where(jnp.abs(dx) > eps, (next_bx - ox) * inv_x, 1e9)
    t_max_y = jnp.where(jnp.abs(dy) > eps, (next_by - oy) * inv_y, 1e9)
    t_max_z = jnp.where(jnp.abs(dz) > eps, (next_bz - oz) * inv_z, 1e9)

    init_carry = (
        bx0, by0, bz0,
        t_max_x, t_max_y, t_max_z,
        jnp.bool_(False),
        jnp.float32(max_dist),
        bx0, by0, bz0,
        bx0, by0, bz0,
    )

    def body(_, carry):
        (
            bx, by, bz,
            tmx, tmy, tmz,
            hit, hit_d,
            hx, hy, hz,
            px, py, pz,
        ) = carry

        # Advance along smallest t_max axis
        choose_x = (tmx <= tmy) & (tmx <= tmz)
        choose_y = (~choose_x) & (tmy <= tmz)
        choose_z = (~choose_x) & (~choose_y)

        t_curr = jnp.where(choose_x, tmx, jnp.where(choose_y, tmy, tmz))
        nbx = bx + jnp.where(choose_x, step_x, 0)
        nby = by + jnp.where(choose_y, step_y, 0)
        nbz = bz + jnp.where(choose_z, step_z, 0)

        ntmx = jnp.where(choose_x, tmx + t_delta_x, tmx)
        ntmy = jnp.where(choose_y, tmy + t_delta_y, tmy)
        ntmz = jnp.where(choose_z, tmz + t_delta_z, tmz)

        in_range = t_curr <= max_dist
        solid = is_solid_vox(get_voxel(grid, nbx, nby, nbz))
        new_hit = (~hit) & in_range & solid

        hit_out = hit | new_hit
        hit_d_out = jnp.where(new_hit, t_curr, hit_d)
        hx_out = jnp.where(new_hit, nbx, hx)
        hy_out = jnp.where(new_hit, nby, hy)
        hz_out = jnp.where(new_hit, nbz, hz)
        px_out = jnp.where(new_hit, bx, px)
        py_out = jnp.where(new_hit, by, py)
        pz_out = jnp.where(new_hit, bz, pz)

        # Keep marching only if not hit yet
        bx_out = jnp.where(hit_out, bx, nbx)
        by_out = jnp.where(hit_out, by, nby)
        bz_out = jnp.where(hit_out, bz, nbz)
        tmx_out = jnp.where(hit_out, tmx, ntmx)
        tmy_out = jnp.where(hit_out, tmy, ntmy)
        tmz_out = jnp.where(hit_out, tmz, ntmz)

        return (
            bx_out, by_out, bz_out,
            tmx_out, tmy_out, tmz_out,
            hit_out, hit_d_out,
            hx_out, hy_out, hz_out,
            px_out, py_out, pz_out,
        )

    out = jax.lax.fori_loop(0, max_steps, body, init_carry)
    hit, hit_d = out[6], out[7]
    hit_xyz = jnp.array([out[8], out[9], out[10]], dtype=jnp.int32)
    place_xyz = jnp.array([out[11], out[12], out[13]], dtype=jnp.int32)
    return hit, hit_d, hit_xyz, place_xyz


def ray_aabb_intersect(
    ox: jnp.ndarray,
    oy: jnp.ndarray,
    oz: jnp.ndarray,
    dx: jnp.ndarray,
    dy: jnp.ndarray,
    dz: jnp.ndarray,
    tx: jnp.ndarray,
    ty: jnp.ndarray,
    tz: jnp.ndarray,
    border: float = HITBOX_BORDER,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Ray-AABB intersection against target player at (tx, ty, tz) plus exact eye-to-AABB distance.

    Returns:
        ray_hits: bool (whether look ray intersects expanded target AABB at t >= 0)
        t_hit: float32 (ray entry distance along ray)
        nearest_dist: float32 (exact Euclidean distance from eye to nearest point on 0.6x1.8x0.6 AABB)
    """
    hw = PLAYER_HALF_WIDTH
    # Exact nearest point distance on unexpanded 0.6 x 1.8 x 0.6 AABB (for 3.0-block reach check)
    cx = jnp.clip(ox, tx - hw, tx + hw)
    cy = jnp.clip(oy, ty, ty + PLAYER_HEIGHT)
    cz = jnp.clip(oz, tz - hw, tz + hw)
    nearest_dist = jnp.sqrt((ox - cx) ** 2 + (oy - cy) ** 2 + (oz - cz) ** 2)

    # Expanded AABB slab test for ray aiming
    min_x, max_x = tx - hw - border, tx + hw + border
    min_y, max_y = ty - border, ty + PLAYER_HEIGHT + border
    min_z, max_z = tz - hw - border, tz + hw + border

    eps = 1e-8
    inv_x = jnp.where(jnp.abs(dx) > eps, 1.0 / jnp.where(jnp.abs(dx) > eps, dx, 1.0), 1e9)
    inv_y = jnp.where(jnp.abs(dy) > eps, 1.0 / jnp.where(jnp.abs(dy) > eps, dy, 1.0), 1e9)
    inv_z = jnp.where(jnp.abs(dz) > eps, 1.0 / jnp.where(jnp.abs(dz) > eps, dz, 1.0), 1e9)

    t1x, t2x = (min_x - ox) * inv_x, (max_x - ox) * inv_x
    t1y, t2y = (min_y - oy) * inv_y, (max_y - oy) * inv_y
    t1z, t2z = (min_z - oz) * inv_z, (max_z - oz) * inv_z

    tmin = jnp.maximum(jnp.maximum(jnp.minimum(t1x, t2x), jnp.minimum(t1y, t2y)), jnp.minimum(t1z, t2z))
    tmax = jnp.minimum(jnp.minimum(jnp.maximum(t1x, t2x), jnp.maximum(t1y, t2y)), jnp.maximum(t1z, t2z))

    ray_hits = (tmax >= jnp.maximum(tmin, 0.0))
    t_hit = jnp.maximum(tmin, 0.0)
    return ray_hits, t_hit, nearest_dist


def aabb_intersects_block(
    px: jnp.ndarray,
    py: jnp.ndarray,
    pz: jnp.ndarray,
    bx: jnp.ndarray,
    by: jnp.ndarray,
    bz: jnp.ndarray,
) -> jnp.ndarray:
    """True if player's 0.6 x 1.8 x 0.6 AABB overlaps unit block [bx,bx+1]x[by,by+1]x[bz,bz+1]."""
    eps = 1e-4
    fx, fy, fz = bx.astype(jnp.float32), by.astype(jnp.float32), bz.astype(jnp.float32)
    ox = (px + PLAYER_HALF_WIDTH > fx + eps) & (px - PLAYER_HALF_WIDTH < fx + 1.0 - eps)
    oy = (py + PLAYER_HEIGHT > fy + eps) & (py < fy + 1.0 - eps)
    oz = (pz + PLAYER_HALF_WIDTH > fz + eps) & (pz - PLAYER_HALF_WIDTH < fz + 1.0 - eps)
    return ox & oy & oz
