"""GPU-vectorized JAX Hypixel 1.8.9 The Bridge (1v1 Duels) & Stage-1 Curriculum Environment."""

from typing import NamedTuple
import jax
import jax.numpy as jnp

from bridge_rl.constants import (
    NX, NY, NZ, X_OFFSET, Y_OFFSET, Z_OFFSET,
    BUILD_X_MIN, BUILD_X_MAX, BUILD_Y_MIN, BUILD_Y_MAX, BUILD_Z_MIN, BUILD_Z_MAX,
    VOX_AIR, VOX_ISLAND, VOX_CLAY_BLUE, VOX_CLAY_RED, VOX_GOAL_RED, VOX_CAGE,
    BLUE_GOAL_X, BLUE_GOAL_Z, RED_GOAL_X, RED_GOAL_Z, GOAL_TRIGGER_Y_MAX,
    BLUE_CAGE_SPAWN, RED_CAGE_SPAWN, BLUE_RESPAWN, RED_RESPAWN,
    VOID_KILL_Y, GOALS_TO_WIN, MAX_MATCH_TICKS,
    MAX_HP, ABSORPTION_HP, ABSORPTION_COOLDOWN_TICKS,
    ARMOR_DAMAGE_MULT, SWORD_RAW_DAMAGE, PICKAXE_RAW_DAMAGE, FIST_RAW_DAMAGE, CRIT_MULT,
    BOW_MAX_CHARGE_TICKS, BOW_MIN_RELEASE_TICKS, ARROW_COOLDOWN_TICKS, MAX_ARROWS_HELD,
    MAX_ACTIVE_ARROWS, PICKAXE_MINE_PER_TICK, OTHER_MINE_PER_TICK,
    INIT_BLOCKS, INIT_GAPPLES, GAPPLE_EAT_TICKS,
    SLOT_SWORD, SLOT_BLOCKS, SLOT_PICKAXE, SLOT_BOW, SLOT_GAPPLE,
    EYE_HEIGHT_STAND, EYE_HEIGHT_SNEAK,
    ATTACK_REACH, BLOCK_REACH, HURT_TIME_TICKS,
    KB_BASE_XZ, KB_BASE_Y, KB_SPRINT_XZ, KB_SPRINT_Y, ATTACKER_SPRINT_SLOWDOWN,
    ARROW_GRAVITY, ARROW_DRAG, ARROW_MAX_SPEED, ARROW_KB_XZ, ARROW_KB_Y,
    MAX_CLICKS_PER_SEC, DYAW_BINS, DPITCH_BINS, DEG2RAD,
)
from bridge_rl.map_builder import build_base_arena, build_solo_curriculum_arena
from bridge_rl.physics import (
    get_voxel, is_solid_vox, is_breakable_vox,
    look_dir_from_yaw_pitch, has_ground_support,
    step_player_movement, raycast_voxels, ray_aabb_intersect, aabb_intersects_block,
)

# Precompute immutable static arena templates as JAX arrays (reused across all envs)
_BASE_GRID_NP, _CAGE_MASK_NP, _PROTECTED_NP = build_base_arena()
_SOLO_GRID_NP, _SOLO_PROTECTED_NP = build_solo_curriculum_arena()

DYAW_BINS_JNP = jnp.asarray(DYAW_BINS, dtype=jnp.float32)
DPITCH_BINS_JNP = jnp.asarray(DPITCH_BINS, dtype=jnp.float32)


class PlayerState(NamedTuple):
    """Per-player state (batched over 2 players with leading axis [2])."""
    x: jnp.ndarray                 # float32[2]
    y: jnp.ndarray                 # float32[2]
    z: jnp.ndarray                 # float32[2]
    vx: jnp.ndarray                # float32[2]
    vy: jnp.ndarray                # float32[2]
    vz: jnp.ndarray                # float32[2]
    yaw: jnp.ndarray               # float32[2] degrees in [-180, 180)
    pitch: jnp.ndarray             # float32[2] degrees in [-90, 90]
    on_ground: jnp.ndarray         # bool[2]
    sprinting: jnp.ndarray         # bool[2]
    sneaking: jnp.ndarray          # bool[2]
    prev_forward: jnp.ndarray      # int32[2] for authentic 1.8.9 W-tap sprint reset
    prev_sprint_btn: jnp.ndarray   # bool[2]
    prev_sneak: jnp.ndarray        # bool[2] for sneak-toggle cadence telemetry
    hp: jnp.ndarray                # float32[2]
    absorption: jnp.ndarray        # float32[2]
    absorption_cd: jnp.ndarray     # int32[2]
    hurt_time: jnp.ndarray         # int32[2]
    slot: jnp.ndarray              # int32[2]
    blocks: jnp.ndarray            # int32[2]
    gapples: jnp.ndarray           # int32[2]
    arrows: jnp.ndarray            # int32[2]
    arrow_cd: jnp.ndarray          # int32[2]
    bow_charge: jnp.ndarray        # int32[2]
    eat_ticks: jnp.ndarray         # int32[2]
    mine_xyz: jnp.ndarray          # int32[2, 3]
    mine_progress: jnp.ndarray     # float32[2]
    lmb_hist: jnp.ndarray          # uint32[2] 20-bit click history window (12-14 CPS ceiling)
    rmb_hist: jnp.ndarray          # uint32[2] 20-bit click history window
    # Telemetry / tracking fields
    last_hit_tick: jnp.ndarray     # int32[2] tick when player last landed a melee hit
    last_kill_tick: jnp.ndarray    # int32[2] tick when player last killed opponent
    last_void_place_tick: jnp.ndarray  # int32[2]
    clutch_active: jnp.ndarray     # bool[2] currently falling over void
    clutch_placed: jnp.ndarray     # bool[2] placed block during current fall
    was_above_y94: jnp.ndarray     # bool[2] bridged >=2 blocks above y=92 this life/round


class ArrowState(NamedTuple):
    """Fixed-size buffer of active arrows in flight [MAX_ACTIVE_ARROWS]."""
    active: jnp.ndarray            # bool[4]
    owner: jnp.ndarray             # int32[4] 0=Blue, 1=Red
    x: jnp.ndarray                 # float32[4]
    y: jnp.ndarray                 # float32[4]
    z: jnp.ndarray                 # float32[4]
    vx: jnp.ndarray                # float32[4]
    vy: jnp.ndarray                # float32[4]
    vz: jnp.ndarray                # float32[4]
    full_charge: jnp.ndarray       # bool[4]


class BridgeState(NamedTuple):
    """Complete Markov state of one Hypixel 1.8.9 The Bridge 1v1 match (or solo drill)."""
    grid: jnp.ndarray              # uint8[NX, NY, NZ] (persistent across goals!)
    protected: jnp.ndarray         # bool[NX, NY, NZ]
    players: PlayerState
    arrows: ArrowState
    scores: jnp.ndarray            # int32[2]
    tick: jnp.ndarray              # int32 scalar
    cage_timer: jnp.ndarray        # int32 scalar (>0 means cages closed)
    done: jnp.ndarray              # bool scalar
    winner: jnp.ndarray            # int32 scalar (-1 none/draw, 0 Blue, 1 Red)
    drill_mode: jnp.ndarray        # int32 scalar (-1 = full 1v1 Bridge, 0..3 = Stage 1 solo drills)
    gap_len: jnp.ndarray           # int32 scalar (progressive void gap length: 3, 6, 12, or 20 blocks)
    max_ticks: jnp.ndarray         # int32 scalar
    cage_ticks_cfg: jnp.ndarray    # int32 scalar
    best_z_prog: jnp.ndarray       # float32[2] max forward z reached this round (for shaping)


class StepMetrics(NamedTuple):
    """Per-tick event signals for logging emergent Hypixel Bridge mechanics [2]."""
    goal_scored: jnp.ndarray          # bool[2]
    bypass_goal: jnp.ndarray          # bool[2]
    melee_hit: jnp.ndarray            # bool[2]
    sprint_melee_hit: jnp.ndarray     # bool[2]
    chained_melee_hit: jnp.ndarray    # bool[2]
    chained_wtap_hit: jnp.ndarray     # bool[2]
    void_kill: jnp.ndarray            # bool[2]
    melee_kill: jnp.ndarray           # bool[2]
    died: jnp.ndarray                 # bool[2]
    block_placed: jnp.ndarray         # bool[2]
    void_block_placed: jnp.ndarray    # bool[2]
    hippo_block_placed: jnp.ndarray   # bool[2]
    bridging_tick: jnp.ndarray        # bool[2]
    yaw_45_tick: jnp.ndarray          # bool[2]
    sneak_toggle: jnp.ndarray         # bool[2]
    clutch_attempt: jnp.ndarray       # bool[2]
    clutch_save: jnp.ndarray          # bool[2]
    side_wall_clutch_save: jnp.ndarray  # bool[2] clutch save on y=82..92 bridge pillar
    block_stop: jnp.ndarray           # bool[2] block placed <=2.5b in front of approaching opponent
    staircase_bypass_goal: jnp.ndarray  # bool[2] goal scored after bridging >=2b above y=92
    pickaxe_break: jnp.ndarray        # bool[2]
    arrow_fired: jnp.ndarray          # bool[2]
    arrow_hit: jnp.ndarray            # bool[2]
    gapple_eaten: jnp.ndarray         # bool[2]
    gapple_effective: jnp.ndarray     # bool[2]
    delta_progress: jnp.ndarray       # float32[2] forward progress toward opp goal


def _popcount20(mask: jnp.ndarray) -> jnp.ndarray:
    """Exact bit-count of lower 20 bits of uint32 array."""
    x = mask & jnp.uint32(0xFFFFF)
    x = x - ((x >> jnp.uint32(1)) & jnp.uint32(0x55555555))
    x = (x & jnp.uint32(0x33333333)) + ((x >> jnp.uint32(2)) & jnp.uint32(0x33333333))
    x = (x + (x >> jnp.uint32(4))) & jnp.uint32(0x0F0F0F0F)
    return ((x * jnp.uint32(0x01010101)) >> jnp.uint32(24)).astype(jnp.int32)


def _wrap_yaw(yaw: jnp.ndarray) -> jnp.ndarray:
    """Wrap yaw into [-180, 180)."""
    return ((yaw + 180.0) % 360.0) - 180.0


def _fresh_players(
    blue_spawn: tuple[float, float, float, float, float],
    red_spawn: tuple[float, float, float, float, float],
) -> PlayerState:
    return PlayerState(
        x=jnp.array([blue_spawn[0], red_spawn[0]], dtype=jnp.float32),
        y=jnp.array([blue_spawn[1], red_spawn[1]], dtype=jnp.float32),
        z=jnp.array([blue_spawn[2], red_spawn[2]], dtype=jnp.float32),
        vx=jnp.zeros(2, dtype=jnp.float32),
        vy=jnp.zeros(2, dtype=jnp.float32),
        vz=jnp.zeros(2, dtype=jnp.float32),
        yaw=jnp.array([blue_spawn[3], red_spawn[3]], dtype=jnp.float32),
        pitch=jnp.array([blue_spawn[4], red_spawn[4]], dtype=jnp.float32),
        on_ground=jnp.ones(2, dtype=jnp.bool_),
        sprinting=jnp.zeros(2, dtype=jnp.bool_),
        sneaking=jnp.zeros(2, dtype=jnp.bool_),
        prev_forward=jnp.zeros(2, dtype=jnp.int32),
        prev_sprint_btn=jnp.zeros(2, dtype=jnp.bool_),
        prev_sneak=jnp.zeros(2, dtype=jnp.bool_),
        hp=jnp.full(2, MAX_HP, dtype=jnp.float32),
        absorption=jnp.zeros(2, dtype=jnp.float32),
        absorption_cd=jnp.zeros(2, dtype=jnp.int32),
        hurt_time=jnp.zeros(2, dtype=jnp.int32),
        slot=jnp.zeros(2, dtype=jnp.int32),
        blocks=jnp.full(2, INIT_BLOCKS, dtype=jnp.int32),
        gapples=jnp.full(2, INIT_GAPPLES, dtype=jnp.int32),
        arrows=jnp.full(2, MAX_ARROWS_HELD, dtype=jnp.int32),
        arrow_cd=jnp.zeros(2, dtype=jnp.int32),
        bow_charge=jnp.zeros(2, dtype=jnp.int32),
        eat_ticks=jnp.zeros(2, dtype=jnp.int32),
        mine_xyz=jnp.zeros((2, 3), dtype=jnp.int32),
        mine_progress=jnp.zeros(2, dtype=jnp.float32),
        lmb_hist=jnp.zeros(2, dtype=jnp.uint32),
        rmb_hist=jnp.zeros(2, dtype=jnp.uint32),
        last_hit_tick=jnp.full(2, -1000, dtype=jnp.int32),
        last_kill_tick=jnp.full(2, -1000, dtype=jnp.int32),
        last_void_place_tick=jnp.full(2, -1000, dtype=jnp.int32),
        clutch_active=jnp.zeros(2, dtype=jnp.bool_),
        clutch_placed=jnp.zeros(2, dtype=jnp.bool_),
        was_above_y94=jnp.zeros(2, dtype=jnp.bool_),
    )


def _empty_arrows() -> ArrowState:
    return ArrowState(
        active=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.bool_),
        owner=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.int32),
        x=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.float32),
        y=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.float32),
        z=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.float32),
        vx=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.float32),
        vy=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.float32),
        vz=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.float32),
        full_charge=jnp.zeros(MAX_ACTIVE_ARROWS, dtype=jnp.bool_),
    )


def reset_match(
    cage_ticks: int = 15,
    max_ticks: int = MAX_MATCH_TICKS,
) -> BridgeState:
    """Initialize a fresh standardized 5-goal Hypixel The Bridge 1v1 match."""
    base_grid = jnp.asarray(_BASE_GRID_NP, dtype=jnp.uint8)
    cage_mask = jnp.asarray(_CAGE_MASK_NP, dtype=jnp.bool_)
    protected = jnp.asarray(_PROTECTED_NP, dtype=jnp.bool_)

    grid = jnp.where((cage_ticks > 0) & cage_mask, jnp.uint8(VOX_CAGE), base_grid)
    players = _fresh_players(BLUE_CAGE_SPAWN, RED_CAGE_SPAWN)
    if cage_ticks == 0:
        players = _fresh_players(BLUE_RESPAWN, RED_RESPAWN)

    return BridgeState(
        grid=grid,
        protected=protected,
        players=players,
        arrows=_empty_arrows(),
        scores=jnp.zeros(2, dtype=jnp.int32),
        tick=jnp.int32(0),
        cage_timer=jnp.int32(cage_ticks),
        done=jnp.bool_(False),
        winner=jnp.int32(-1),
        drill_mode=jnp.int32(-1),
        gap_len=jnp.int32(20),
        max_ticks=jnp.int32(max_ticks),
        cage_ticks_cfg=jnp.int32(cage_ticks),
        best_z_prog=jnp.array([-25.5, -25.5], dtype=jnp.float32),
    )


def reset_solo_drill(rng: jax.Array, drill_type: jnp.ndarray, gap_len: jnp.ndarray = jnp.int32(20)) -> BridgeState:
    """Initialize one Stage-1 solo motor/bridging/clutch/pickaxe/bow curriculum drill.

    drill_type:
      0 = Fast progressive void speed-bridging (gap_len in {3, 6, 12, 20}: start z=-21 -> land z=-20+gap_len)
      1 = Random lateral edge knockback -> mid-air void block-clutch off bridge pillar
      2 = Efficiency II pickaxe wall-break through Red terracotta hippo wall -> score
      3 = Moving target bow & bridge combat drill
    """
    k1, k2, k3 = jax.random.split(rng, 3)
    gap_len = jnp.asarray(gap_len, dtype=jnp.int32)

    base_grid = jnp.asarray(_BASE_GRID_NP, dtype=jnp.uint8)
    base_prot = jnp.asarray(_PROTECTED_NP, dtype=jnp.bool_)

    # Build Drill 0 progressive gap arena dynamically so gap_len in {3, 6, 12, 20} needs zero recompilation!
    xs = jnp.arange(NX, dtype=jnp.int32) - X_OFFSET
    ys = jnp.arange(NY, dtype=jnp.int32) - Y_OFFSET
    zs = jnp.arange(NZ, dtype=jnp.int32) - Z_OFFSET
    X3, Y3, Z3 = jnp.meshgrid(xs, ys, zs, indexing="ij")

    z_land = -20 + gap_len
    start_plat = (X3 >= -3) & (X3 <= 3) & (Y3 >= 82) & (Y3 <= 91) & (Z3 >= -26) & (Z3 <= -21)
    land_plat = (X3 >= -4) & (X3 <= 4) & (Y3 >= 82) & (Y3 <= 91) & (Z3 >= z_land) & (Z3 <= z_land + 10)
    goal_hollow = (X3 >= -1) & (X3 <= 1) & (Y3 >= 89) & (Y3 <= 91) & (Z3 >= z_land + 3) & (Z3 <= z_land + 5)
    goal_trig = (X3 >= -1) & (X3 <= 1) & (Y3 == 89) & (Z3 >= z_land + 3) & (Z3 <= z_land + 5)
    solo_grid = jnp.where(
        goal_trig, jnp.uint8(VOX_GOAL_RED),
        jnp.where(goal_hollow, jnp.uint8(VOX_AIR), jnp.where(start_plat | land_plat, jnp.uint8(VOX_ISLAND), jnp.uint8(VOX_AIR))),
    )
    solo_prot = (X3 >= -1) & (X3 <= 1) & (Y3 >= 82) & (Y3 <= 105) & (Z3 >= z_land + 3) & (Z3 <= z_land + 5)

    # Drill 1 (Overhead Bypass / Staircase): 2-high terracotta barricade across mid z=0..1 + active bot at mid
    mid_barricade = (X3 >= -1) & (X3 <= 1) & (Y3 >= 92) & (Y3 <= 94) & (Z3 >= 0) & (Z3 <= 1)
    drill1_grid = jnp.where(mid_barricade & (base_grid == VOX_AIR), jnp.uint8(VOX_CLAY_RED), base_grid)

    # Drill 3 (Gap-Clear & Wall-Break): 50% 2-thick hippo wall at z=25..26, 50% mined 5-block bridge gap z=-2..2
    k4, k5, k6, k7 = jax.random.split(k3, 4)
    d3_is_gap = jax.random.bernoulli(k7)
    wall_mask = (X3 >= -3) & (X3 <= 3) & (Y3 >= 92) & (Y3 <= 95) & (Z3 >= 25) & (Z3 <= 26)
    gap5_mask = (X3 == 0) & (Y3 >= 82) & (Y3 <= 91) & (Z3 >= -2) & (Z3 <= 2)
    drill3_wall = jnp.where(wall_mask & (base_grid == VOX_AIR), jnp.uint8(VOX_CLAY_RED), base_grid)
    drill3_gap = jnp.where(gap5_mask, jnp.uint8(VOX_AIR), base_grid)
    drill3_grid = jnp.where(d3_is_gap, drill3_gap, drill3_wall)

    is_d0 = (drill_type == 0)
    is_d1 = (drill_type == 1)
    is_d2 = (drill_type == 2)
    is_d3 = (drill_type == 3)

    grid = jnp.where(is_d0, solo_grid, jnp.where(is_d1, drill1_grid, jnp.where(is_d3, drill3_grid, base_grid)))
    protected = jnp.where(is_d0, solo_prot, base_prot)

    # Drill 2 (Block-Stop & Void-Clutch): 50% lateral edge knockback (side-wall clutch), 50% rushing bot (block-stop)
    d2_is_clutch = jax.random.bernoulli(k7)
    z_d2 = jax.random.uniform(k1, (), minval=-10.0, maxval=10.0)
    side_d2 = jnp.where(jax.random.bernoulli(k2), 1.0, -1.0)
    kb_vx_d2 = side_d2 * jax.random.uniform(k4, (), minval=0.28, maxval=0.45)

    # Initial poses per drill
    d0_yaw = jax.random.uniform(k5, (), minval=-180.0, maxval=180.0)
    d0_pitch = jax.random.uniform(k6, (), minval=20.0, maxval=84.0)
    d2_base_yaw = jnp.where(side_d2 > 0, 90.0, -90.0)
    d2_clutch_yaw = d2_base_yaw + jax.random.uniform(k5, (), minval=-35.0, maxval=35.0)
    d2_clutch_pitch = jax.random.uniform(k6, (), minval=15.0, maxval=62.0)

    is_d2_clutch = is_d2 & d2_is_clutch
    is_d2_stop = is_d2 & (~d2_is_clutch)

    bx = jnp.where(is_d2_clutch, 0.5 + side_d2 * 0.45, 0.5)
    by = jnp.where(is_d2_clutch, 92.2, 92.0)
    bz = jnp.where(
        is_d0, -20.8,
        jnp.where(
            is_d1, -14.0,
            jnp.where(
                is_d2_clutch, z_d2,
                jnp.where(is_d2_stop, -6.0, jnp.where(d3_is_gap, -4.5, 21.5)),
            ),
        ),
    )
    bvx = jnp.where(is_d2_clutch, kb_vx_d2, 0.0)
    bvy = jnp.where(is_d2_clutch, 0.25, 0.0)
    byaw = jnp.where(is_d0, d0_yaw, jnp.where(is_d2_clutch, d2_clutch_yaw, 0.0))
    bpitch = jnp.where(is_d0, d0_pitch, jnp.where(is_d2_clutch, d2_clutch_pitch, 0.0))
    bslot = jnp.where(is_d0 | is_d1 | is_d2 | (is_d3 & d3_is_gap), SLOT_BLOCKS, SLOT_PICKAXE)

    # Red bot position: active at mid in Drill 1 (z=4.5) and Drill 2 block-stop (z=2.0), far/inactive otherwise
    rz = jnp.where(is_d1, 4.5, jnp.where(is_d2_stop, 2.0, 32.5))
    ry = jnp.where(is_d1 | is_d2_stop, 92.0, 98.0)

    players = _fresh_players(
        (0.5, 92.0, -21.5, 0.0, 0.0),
        (0.5, 92.0, 6.0, 180.0, 0.0),
    )
    players = players._replace(
        x=jnp.array([bx, 0.5], dtype=jnp.float32),
        y=jnp.array([by, ry], dtype=jnp.float32),
        z=jnp.array([bz, rz], dtype=jnp.float32),
        vx=jnp.array([bvx, 0.0], dtype=jnp.float32),
        vy=jnp.array([bvy, 0.0], dtype=jnp.float32),
        yaw=jnp.array([byaw, 180.0], dtype=jnp.float32),
        pitch=jnp.array([bpitch, 0.0], dtype=jnp.float32),
        on_ground=jnp.array([~is_d2_clutch, True], dtype=jnp.bool_),
        slot=jnp.array([bslot, SLOT_SWORD], dtype=jnp.int32),
        clutch_active=jnp.array([is_d2_clutch, False], dtype=jnp.bool_),
        was_above_y94=jnp.zeros(2, dtype=jnp.bool_),
    )

    return BridgeState(
        grid=grid,
        protected=protected,
        players=players,
        arrows=_empty_arrows(),
        scores=jnp.zeros(2, dtype=jnp.int32),
        tick=jnp.int32(0),
        cage_timer=jnp.int32(0),
        done=jnp.bool_(False),
        winner=jnp.int32(-1),
        drill_mode=drill_type.astype(jnp.int32),
        gap_len=gap_len,
        max_ticks=jnp.int32(400),
        cage_ticks_cfg=jnp.int32(0),
        best_z_prog=jnp.array([bz, -rz], dtype=jnp.float32),
    )


def _respawn_single_player(players: PlayerState, p_idx: int, do_respawn: jnp.ndarray) -> PlayerState:
    """0-tick instant respawn of player p_idx on their team respawn pad with full kit."""
    sp = BLUE_RESPAWN if p_idx == 0 else RED_RESPAWN
    mask = jnp.array([p_idx == 0, p_idx == 1], dtype=jnp.bool_) & do_respawn
    return players._replace(
        x=jnp.where(mask, sp[0], players.x),
        y=jnp.where(mask, sp[1], players.y),
        z=jnp.where(mask, sp[2], players.z),
        vx=jnp.where(mask, 0.0, players.vx),
        vy=jnp.where(mask, 0.0, players.vy),
        vz=jnp.where(mask, 0.0, players.vz),
        yaw=jnp.where(mask, sp[3], players.yaw),
        pitch=jnp.where(mask, sp[4], players.pitch),
        on_ground=jnp.where(mask, False, players.on_ground),
        sprinting=jnp.where(mask, False, players.sprinting),
        sneaking=jnp.where(mask, False, players.sneaking),
        hp=jnp.where(mask, MAX_HP, players.hp),
        absorption=jnp.where(mask, 0.0, players.absorption),
        absorption_cd=jnp.where(mask, 0, players.absorption_cd),
        hurt_time=jnp.where(mask, 0, players.hurt_time),
        blocks=jnp.where(mask, INIT_BLOCKS, players.blocks),
        gapples=jnp.where(mask, INIT_GAPPLES, players.gapples),
        arrows=jnp.where(mask, MAX_ARROWS_HELD, players.arrows),
        arrow_cd=jnp.where(mask, 0, players.arrow_cd),
        bow_charge=jnp.where(mask, 0, players.bow_charge),
        eat_ticks=jnp.where(mask, 0, players.eat_ticks),
        mine_progress=jnp.where(mask, 0.0, players.mine_progress),
        clutch_active=jnp.where(mask, False, players.clutch_active),
        clutch_placed=jnp.where(mask, False, players.clutch_placed),
        was_above_y94=jnp.where(mask, False, players.was_above_y94),
    )


def step_env(
    state: BridgeState,
    actions: jnp.ndarray,
    uncapped_mask: jnp.ndarray | None = None,
    override_aim: jnp.ndarray | None = None,
    cps_cap_p0: jnp.ndarray | None = None,
) -> tuple[BridgeState, StepMetrics]:
    """Advance Hypixel 1.8.9 The Bridge environment by exactly one 50ms (20 TPS) tick.

    Args:
        state: Current BridgeState.
        actions: int32[2, 10] multi-discrete actions for [Blue, Red]:
            0: forward  {0:none, 1:W(+1), 2:S(-1)}
            1: strafe   {0:none, 1:A(+1), 2:D(-1)}
            2: sprint   {0, 1}
            3: sneak    {0, 1}
            4: jump     {0, 1}
            5: slot     {0:Sword, 1:Blocks, 2:Pickaxe, 3:Bow, 4:Gapple}
            6: lmb      {0, 1}
            7: rmb      {0, 1}
            8: dyaw_idx [0..10]
            9: dpitch_idx [0..8]
        uncapped_mask: optional bool[2] (True ONLY for Uncapped Killaura-Bot: bypasses
            human turn-rate cap & 12-14 CPS ceiling). Defaults to [False, False].
        override_aim: optional float32[2, 2] absolute (yaw, pitch) in degrees used
            when uncapped_mask[p] is True.
    """
    if uncapped_mask is None:
        uncapped_mask = jnp.zeros(2, dtype=jnp.bool_)
    if override_aim is None:
        override_aim = jnp.zeros((2, 2), dtype=jnp.float32)

    p = state.players
    grid = state.grid
    tick_now = state.tick + 1

    # ------------------------------------------------------------------
    # 1. Cage countdown & opening (blocks persist!)
    # ------------------------------------------------------------------
    cage_mask = jnp.asarray(_CAGE_MASK_NP, dtype=jnp.bool_)
    new_cage_timer = jnp.maximum(state.cage_timer - 1, 0)
    cage_just_opened = (state.cage_timer == 1) & (new_cage_timer == 0)
    grid = jnp.where(cage_just_opened & cage_mask, jnp.uint8(VOX_AIR), grid)

    # ------------------------------------------------------------------
    # 2. Decode actions & apply peak-human aim + 12-14 CPS jitter-click limits
    # ------------------------------------------------------------------
    fwd_raw = actions[:, 0]
    move_fwd = jnp.where(fwd_raw == 1, 1, jnp.where(fwd_raw == 2, -1, 0))
    str_raw = actions[:, 1]
    move_str = jnp.where(str_raw == 1, 1, jnp.where(str_raw == 2, -1, 0))
    sprint_btn = actions[:, 2] == 1
    sneak_btn = actions[:, 3] == 1
    jump_btn = actions[:, 4] == 1
    slot_new = jnp.clip(actions[:, 5], 0, 4)
    lmb_req = actions[:, 6] == 1
    rmb_req = actions[:, 7] == 1

    # Aim update: peak-human bounded deltas vs uncapped 360-deg aim lock
    dyaw = DYAW_BINS_JNP[jnp.clip(actions[:, 8], 0, len(DYAW_BINS_JNP) - 1)]
    dpitch = DPITCH_BINS_JNP[jnp.clip(actions[:, 9], 0, len(DPITCH_BINS_JNP) - 1)]
    human_yaw = _wrap_yaw(p.yaw + dyaw)
    human_pitch = jnp.clip(p.pitch + dpitch, -90.0, 90.0)
    yaw = jnp.where(uncapped_mask, _wrap_yaw(override_aim[:, 0]), human_yaw)
    pitch = jnp.where(uncapped_mask, jnp.clip(override_aim[:, 1], -90.0, 90.0), human_pitch)

    # 12-14 CPS jitter-click ceiling (default 13 CPS; configurable for Player 0 during Phase Boundary Sweep)
    cps_limits = jnp.array(
        [MAX_CLICKS_PER_SEC if cps_cap_p0 is None else cps_cap_p0, MAX_CLICKS_PER_SEC],
        dtype=jnp.int32,
    )
    lmb_count = _popcount20(p.lmb_hist)
    rmb_count = _popcount20(p.rmb_hist)
    lmb_prev2 = ((p.lmb_hist & jnp.uint32(3)) == jnp.uint32(3))
    rmb_prev2 = ((p.rmb_hist & jnp.uint32(3)) == jnp.uint32(3))

    lmb_click_ok = uncapped_mask | ((lmb_count < cps_limits) & (~lmb_prev2))
    rmb_click_ok = uncapped_mask | ((rmb_count < cps_limits) & (~rmb_prev2))

    # Holding LMB to mine blocks or holding RMB to draw bow / eat gapple is continuous (not click-gated)
    lmb_attack_allowed = lmb_req & lmb_click_ok
    rmb_place_allowed = rmb_req & (slot_new == SLOT_BLOCKS) & rmb_click_ok

    # Update 20-bit click history windows
    lmb_counted = lmb_attack_allowed & (slot_new != SLOT_PICKAXE)
    rmb_counted = rmb_place_allowed
    lmb_hist = ((p.lmb_hist << jnp.uint32(1)) | lmb_counted.astype(jnp.uint32)) & jnp.uint32(0xFFFFF)
    rmb_hist = ((p.rmb_hist << jnp.uint32(1)) | rmb_counted.astype(jnp.uint32)) & jnp.uint32(0xFFFFF)

    # ------------------------------------------------------------------
    # 3. Item usage state (Bow draw / Gapple eat) & cooldowns
    # ------------------------------------------------------------------
    slot_changed = slot_new != p.slot
    hurt_time = jnp.maximum(p.hurt_time - 1, 0)
    absorption_cd = jnp.maximum(p.absorption_cd - 1, 0)

    # Arrow regeneration (3.5s = 70 ticks)
    arrow_cd_dec = jnp.where(p.arrows == 0, jnp.maximum(p.arrow_cd - 1, 0), 0)
    arrow_regened = (p.arrows == 0) & (arrow_cd_dec == 0)
    arrows_held = jnp.where(arrow_regened, jnp.int32(MAX_ARROWS_HELD), p.arrows)
    arrow_cd = arrow_cd_dec

    # Bow charge & release
    drawing_bow = (slot_new == SLOT_BOW) & rmb_req & (arrows_held > 0) & (~slot_changed)
    bow_charge_prev = jnp.where(slot_changed, 0, p.bow_charge)
    bow_released = (slot_new == SLOT_BOW) & (~rmb_req) & (bow_charge_prev >= BOW_MIN_RELEASE_TICKS) & (arrows_held > 0) & (~slot_changed)
    bow_charge = jnp.where(drawing_bow, jnp.minimum(bow_charge_prev + 1, BOW_MAX_CHARGE_TICKS), 0)

    # Golden apple eating (32 ticks -> instant 20 HP + 4 absorption with 60s cd)
    eating_gapple = (slot_new == SLOT_GAPPLE) & rmb_req & (p.gapples > 0) & (~slot_changed)
    eat_ticks_next = jnp.where(eating_gapple, p.eat_ticks + 1, 0)
    gapple_eaten = eat_ticks_next >= GAPPLE_EAT_TICKS
    gapple_effective = gapple_eaten & (p.hp <= 14.0)
    hp = jnp.where(gapple_eaten, jnp.float32(MAX_HP), p.hp)
    grant_abs = gapple_eaten & (absorption_cd == 0)
    absorption = jnp.where(grant_abs, jnp.float32(ABSORPTION_HP), p.absorption)
    absorption_cd = jnp.where(grant_abs, jnp.int32(ABSORPTION_COOLDOWN_TICKS), absorption_cd)
    gapples = jnp.where(gapple_eaten, p.gapples - 1, p.gapples)
    eat_ticks = jnp.where(gapple_eaten, 0, eat_ticks_next)

    using_item = drawing_bow | (eating_gapple & (~gapple_eaten))

    # ------------------------------------------------------------------
    # 4. Authentic 1.8.9 Sprint State Machine (enforces genuine W-tap / sprint-reset)
    # ------------------------------------------------------------------
    # After a sprint-hit clears p.sprinting=False, holding W+sprint does NOT re-enable
    # sprint automatically: player must either release/re-press W (W-tap) or toggle sprint!
    # Uncapped Killaura continuously re-sprints (zero handicaps).
    can_sprint_cond = (move_fwd == 1) & (~sneak_btn) & (~using_item)
    fwd_rising = (move_fwd == 1) & (p.prev_forward != 1)
    sprint_rising = sprint_btn & (~p.prev_sprint_btn)
    want_start_sprint = sprint_btn & (fwd_rising | sprint_rising | uncapped_mask)
    sprinting = can_sprint_cond & (p.sprinting | want_start_sprint)

    # ------------------------------------------------------------------
    # 5. Exact 1.8.9 Movement & Axis-Separated AABB Collision for Both Players
    # ------------------------------------------------------------------
    def _move_one(i):
        return step_player_movement(
            grid,
            p.x[i], p.y[i], p.z[i],
            p.vx[i], p.vy[i], p.vz[i],
            yaw[i], p.on_ground[i], sprinting[i], sneak_btn[i], using_item[i],
            move_fwd[i], move_str[i], jump_btn[i],
        )

    m0 = _move_one(0)
    m1 = _move_one(1)
    x = jnp.array([m0[0], m1[0]], dtype=jnp.float32)
    y = jnp.array([m0[1], m1[1]], dtype=jnp.float32)
    z = jnp.array([m0[2], m1[2]], dtype=jnp.float32)
    vx = jnp.array([m0[3], m1[3]], dtype=jnp.float32)
    vy = jnp.array([m0[4], m1[4]], dtype=jnp.float32)
    vz = jnp.array([m0[5], m1[5]], dtype=jnp.float32)
    on_ground = jnp.array([m0[6], m1[6]], dtype=jnp.bool_)
    collided_horiz = jnp.array([m0[7], m1[7]], dtype=jnp.bool_)

    # Colliding horizontally cancels sprint in 1.8.9
    sprinting = sprinting & (~collided_horiz)

    # Eye positions and look vectors
    eye_h = jnp.where(sneak_btn, EYE_HEIGHT_SNEAK, EYE_HEIGHT_STAND)
    eye_y = y + eye_h
    ldx, ldy, ldz = look_dir_from_yaw_pitch(yaw, pitch)

    # ------------------------------------------------------------------
    # 6. Block Raycasts, Block Placement (RMB), and Efficiency II Mining (LMB)
    # ------------------------------------------------------------------
    # Raycast for both players up to 4.5-block reach
    hit0, dist0, hxyz0, pxyz0 = raycast_voxels(grid, x[0], eye_y[0], z[0], ldx[0], ldy[0], ldz[0], BLOCK_REACH, 16)
    hit1, dist1, hxyz1, pxyz1 = raycast_voxels(grid, x[1], eye_y[1], z[1], ldx[1], ldy[1], ldz[1], BLOCK_REACH, 16)

    ray_hit = jnp.array([hit0, hit1], dtype=jnp.bool_)
    ray_dist = jnp.array([dist0, dist1], dtype=jnp.float32)
    hit_xyz = jnp.stack([hxyz0, hxyz1], axis=0)      # int32[2, 3]
    place_xyz = jnp.stack([pxyz0, pxyz1], axis=0)    # int32[2, 3]

    # Sequential block placement (Blue then Red) so placements cannot conflict
    blocks_held = p.blocks
    block_placed = jnp.zeros(2, dtype=jnp.bool_)
    void_block_placed = jnp.zeros(2, dtype=jnp.bool_)
    hippo_block_placed = jnp.zeros(2, dtype=jnp.bool_)
    block_stop = jnp.zeros(2, dtype=jnp.bool_)

    for i in (0, 1):
        px_i, py_i, pz_i = place_xyz[i, 0], place_xyz[i, 1], place_xyz[i, 2]
        in_build = (
            (px_i >= BUILD_X_MIN) & (px_i <= BUILD_X_MAX)
            & (py_i >= BUILD_Y_MIN) & (py_i <= BUILD_Y_MAX)
            & (pz_i >= BUILD_Z_MIN) & (pz_i <= BUILD_Z_MAX)
        )
        ix_c = jnp.clip(px_i + X_OFFSET, 0, NX - 1)
        iy_c = jnp.clip(py_i + Y_OFFSET, 0, NY - 1)
        iz_c = jnp.clip(pz_i + Z_OFFSET, 0, NZ - 1)
        target_air = get_voxel(grid, px_i, py_i, pz_i) == VOX_AIR
        not_prot = ~state.protected[ix_c, iy_c, iz_c]
        no_p0 = ~aabb_intersects_block(x[0], y[0], z[0], px_i, py_i, pz_i)
        no_p1 = ~aabb_intersects_block(x[1], y[1], z[1], px_i, py_i, pz_i)
        can_place = (
            rmb_place_allowed[i]
            & ray_hit[i]
            & (blocks_held[i] > 0)
            & (state.cage_timer == 0)
            & in_build & target_air & not_prot & no_p0 & no_p1
        )
        clay_vox = jnp.uint8(VOX_CLAY_BLUE if i == 0 else VOX_CLAY_RED)
        grid = grid.at[ix_c, iy_c, iz_c].set(jnp.where(can_place, clay_vox, grid[ix_c, iy_c, iz_c]))
        blocks_held = blocks_held.at[i].set(jnp.where(can_place, blocks_held[i] - 1, blocks_held[i]))
        block_placed = block_placed.at[i].set(can_place)

        # Check if placed over void (bridging / clutching)
        below_air = ~is_solid_vox(get_voxel(grid, px_i, py_i - 1, pz_i))
        in_bridge_span = (pz_i >= -20) & (pz_i <= 20)
        is_void_pl = can_place & (below_air | (in_bridge_span & (px_i != 0)))
        void_block_placed = void_block_placed.at[i].set(is_void_pl)

        # Check if placed in own hippo/defense zone (own island entrance/goal surround)
        on_own_island = (pz_i <= -21) if i == 0 else (pz_i >= 21)
        in_hippo_zone = on_own_island & (jnp.abs(px_i) <= 5) & (py_i >= 92) & (py_i <= 96)
        hippo_block_placed = hippo_block_placed.at[i].set(can_place & in_hippo_zone)

        # Block-stop: block placed <=2.5 blocks in front of an approaching opponent to break their sprint
        opp_i = 1 - i
        pb_dx = (px_i.astype(jnp.float32) + 0.5) - x[opp_i]
        pb_dy = (py_i.astype(jnp.float32) + 0.5) - (y[opp_i] + 0.8)
        pb_dz = (pz_i.astype(jnp.float32) + 0.5) - z[opp_i]
        pb_dist = jnp.sqrt(pb_dx * pb_dx + pb_dy * pb_dy + pb_dz * pb_dz)
        # Opponent approaching player i: dot(opp_vel, self - opp) > 0.02
        opp_to_self_x = x[i] - x[opp_i]
        opp_to_self_z = z[i] - z[opp_i]
        opp_closing = (vx[opp_i] * opp_to_self_x + vz[opp_i] * opp_to_self_z) > 0.05
        is_block_stop = can_place & (pb_dist <= 2.5) & (py_i >= 92) & (opp_closing | (pb_dist <= 1.8))
        block_stop = block_stop.at[i].set(is_block_stop)

    # ------------------------------------------------------------------
    # 7. Exact 1.8.9 Melee Combat (3.0-block reach, LOS, 10-tick hurt-time, sprint-reset KB, 1.5x crit)
    # ------------------------------------------------------------------
    melee_hit = jnp.zeros(2, dtype=jnp.bool_)
    sprint_melee_hit = jnp.zeros(2, dtype=jnp.bool_)
    chained_melee_hit = jnp.zeros(2, dtype=jnp.bool_)
    chained_wtap_hit = jnp.zeros(2, dtype=jnp.bool_)
    last_hit_tick = p.last_hit_tick

    for att in (0, 1):
        tgt = 1 - att
        ray_ok, t_aabb, nearest_d = ray_aabb_intersect(
            x[att], eye_y[att], z[att],
            ldx[att], ldy[att], ldz[att],
            x[tgt], y[tgt], z[tgt],
        )
        # Line-of-sight: no solid block strictly closer than the target AABB hit
        los_ok = (~ray_hit[att]) | (ray_dist[att] >= t_aabb - 0.05)
        in_reach = (nearest_d <= ATTACK_REACH) & ray_ok & los_ok
        can_hit = (
            lmb_attack_allowed[att]
            & in_reach
            & (hurt_time[tgt] == 0)
            & (state.cage_timer == 0)
            & (state.drill_mode != 0) & (state.drill_mode != 3)
        )

        # Damage calculation (Iron sword 7.0, Pickaxe 5.0, other 1.0; 1.5x falling crit; 20% leather armor DR)
        raw_dmg = jnp.where(
            slot_new[att] == SLOT_SWORD, SWORD_RAW_DAMAGE,
            jnp.where(slot_new[att] == SLOT_PICKAXE, PICKAXE_RAW_DAMAGE, FIST_RAW_DAMAGE),
        )
        is_crit = (vy[att] < 0.0) & (~on_ground[att])
        dmg = raw_dmg * jnp.where(is_crit, CRIT_MULT, 1.0) * ARMOR_DAMAGE_MULT

        # Apply damage to absorption first, then HP
        abs_take = jnp.minimum(absorption[tgt], dmg)
        rem_dmg = dmg - abs_take
        absorption = absorption.at[tgt].set(jnp.where(can_hit, absorption[tgt] - abs_take, absorption[tgt]))
        hp = hp.at[tgt].set(jnp.where(can_hit, hp[tgt] - rem_dmg, hp[tgt]))
        hurt_time = hurt_time.at[tgt].set(jnp.where(can_hit, jnp.int32(HURT_TIME_TICKS), hurt_time[tgt]))

        # Exact 1.8.9 Sprint-Reset Knockback
        kx = x[tgt] - x[att]
        kz = z[tgt] - z[att]
        knorm = jnp.sqrt(kx * kx + kz * kz)
        ayr = yaw[att] * DEG2RAD
        afx, afz = -jnp.sin(ayr), jnp.cos(ayr)
        nx = jnp.where(knorm > 1e-4, kx / jnp.maximum(knorm, 1e-4), afx)
        nz = jnp.where(knorm > 1e-4, kz / jnp.maximum(knorm, 1e-4), afz)

        base_vx = vx[tgt] * 0.5 + nx * KB_BASE_XZ
        base_vz = vz[tgt] * 0.5 + nz * KB_BASE_XZ
        base_vy = jnp.minimum(vy[tgt] * 0.5 + KB_BASE_Y, KB_BASE_Y)

        was_sprinting = sprinting[att]
        kb_vx = base_vx + jnp.where(was_sprinting, afx * KB_SPRINT_XZ, 0.0)
        kb_vz = base_vz + jnp.where(was_sprinting, afz * KB_SPRINT_XZ, 0.0)
        kb_vy = base_vy + jnp.where(was_sprinting, KB_SPRINT_Y, 0.0)

        vx = vx.at[tgt].set(jnp.where(can_hit, kb_vx, vx[tgt]))
        vy = vy.at[tgt].set(jnp.where(can_hit, kb_vy, vy[tgt]))
        vz = vz.at[tgt].set(jnp.where(can_hit, kb_vz, vz[tgt]))

        # Attacker slowdown (0.6x) & immediate sprint clear on sprint-hit
        sprint_hit = can_hit & was_sprinting
        vx = vx.at[att].set(jnp.where(sprint_hit, vx[att] * ATTACKER_SPRINT_SLOWDOWN, vx[att]))
        vz = vz.at[att].set(jnp.where(sprint_hit, vz[att] * ATTACKER_SPRINT_SLOWDOWN, vz[att]))
        sprinting = sprinting.at[att].set(jnp.where(sprint_hit, False, sprinting[att]))

        # W-tap / sprint-reset metric tracking
        is_chained = can_hit & ((tick_now - last_hit_tick[att]) <= 35)
        melee_hit = melee_hit.at[att].set(can_hit)
        sprint_melee_hit = sprint_melee_hit.at[att].set(sprint_hit)
        chained_melee_hit = chained_melee_hit.at[att].set(is_chained)
        chained_wtap_hit = chained_wtap_hit.at[att].set(is_chained & was_sprinting)
        last_hit_tick = last_hit_tick.at[att].set(jnp.where(can_hit, tick_now, last_hit_tick[att]))

    # ------------------------------------------------------------------
    # 8. Block Mining (Efficiency II Diamond Pickaxe ~5 ticks for terracotta/bridge)
    # ------------------------------------------------------------------
    mine_xyz = p.mine_xyz
    mine_progress = p.mine_progress
    pickaxe_break = jnp.zeros(2, dtype=jnp.bool_)

    for i in (0, 1):
        hx, hy, hz = hit_xyz[i, 0], hit_xyz[i, 1], hit_xyz[i, 2]
        vox_hit = get_voxel(grid, hx, hy, hz)
        # Mining activates when holding LMB on a breakable block and NOT landing a melee hit
        mining = lmb_req[i] & (~melee_hit[i]) & ray_hit[i] & is_breakable_vox(vox_hit) & (state.cage_timer == 0)
        same_block = (
            (hx == mine_xyz[i, 0]) & (hy == mine_xyz[i, 1]) & (hz == mine_xyz[i, 2])
        )
        rate = jnp.where(slot_new[i] == SLOT_PICKAXE, PICKAXE_MINE_PER_TICK, OTHER_MINE_PER_TICK)
        prog_next = jnp.where(mining, jnp.where(same_block, mine_progress[i], 0.0) + rate, 0.0)
        broke = mining & (prog_next >= 1.0)

        ix_c = jnp.clip(hx + X_OFFSET, 0, NX - 1)
        iy_c = jnp.clip(hy + Y_OFFSET, 0, NY - 1)
        iz_c = jnp.clip(hz + Z_OFFSET, 0, NZ - 1)
        grid = grid.at[ix_c, iy_c, iz_c].set(jnp.where(broke, jnp.uint8(VOX_AIR), grid[ix_c, iy_c, iz_c]))

        mine_xyz = mine_xyz.at[i].set(jnp.where(mining, hit_xyz[i], mine_xyz[i]))
        mine_progress = mine_progress.at[i].set(jnp.where(broke, 0.0, prog_next))
        pickaxe_break = pickaxe_break.at[i].set(broke & (slot_new[i] == SLOT_PICKAXE))

    # ------------------------------------------------------------------
    # 9. Bow Projectile Spawning & Flight Physics
    # ------------------------------------------------------------------
    arrows = state.arrows
    arrow_fired = bow_released & (state.cage_timer == 0)
    arrow_hit = jnp.zeros(2, dtype=jnp.bool_)

    for i in (0, 1):
        # Find an inactive slot in the 4-arrow buffer
        free_idx = jnp.argmin(arrows.active.astype(jnp.int32))
        has_free = ~arrows.active[free_idx]
        do_fire = arrow_fired[i] & has_free

        f = bow_charge_prev[i].astype(jnp.float32) / float(BOW_MAX_CHARGE_TICKS)
        vel_scale = jnp.minimum((f * f + 2.0 * f) / 3.0, 1.0)
        spd = vel_scale * ARROW_MAX_SPEED

        arrows = arrows._replace(
            active=arrows.active.at[free_idx].set(jnp.where(do_fire, True, arrows.active[free_idx])),
            owner=arrows.owner.at[free_idx].set(jnp.where(do_fire, jnp.int32(i), arrows.owner[free_idx])),
            x=arrows.x.at[free_idx].set(jnp.where(do_fire, x[i] + ldx[i] * 0.4, arrows.x[free_idx])),
            y=arrows.y.at[free_idx].set(jnp.where(do_fire, eye_y[i] + ldy[i] * 0.4, arrows.y[free_idx])),
            z=arrows.z.at[free_idx].set(jnp.where(do_fire, z[i] + ldz[i] * 0.4, arrows.z[free_idx])),
            vx=arrows.vx.at[free_idx].set(jnp.where(do_fire, ldx[i] * spd, arrows.vx[free_idx])),
            vy=arrows.vy.at[free_idx].set(jnp.where(do_fire, ldy[i] * spd, arrows.vy[free_idx])),
            vz=arrows.vz.at[free_idx].set(jnp.where(do_fire, ldz[i] * spd, arrows.vz[free_idx])),
            full_charge=arrows.full_charge.at[free_idx].set(jnp.where(do_fire, vel_scale >= 0.99, arrows.full_charge[free_idx])),
        )
        arrows_held = arrows_held.at[i].set(jnp.where(do_fire, 0, arrows_held[i]))
        arrow_cd = arrow_cd.at[i].set(jnp.where(do_fire, jnp.int32(ARROW_COOLDOWN_TICKS), arrow_cd[i]))

    # Step active arrows (fixed 4-slot loop)
    for k in range(MAX_ACTIVE_ARROWS):
        act = arrows.active[k]
        own = arrows.owner[k]
        tgt = 1 - own
        ax, ay, az = arrows.x[k], arrows.y[k], arrows.z[k]
        avx, avy, avz = arrows.vx[k], arrows.vy[k], arrows.vz[k]
        seg_len = jnp.sqrt(avx * avx + avy * avy + avz * avz)
        inv_l = 1.0 / jnp.maximum(seg_len, 1e-6)
        adx, ady, adz = avx * inv_l, avy * inv_l, avz * inv_l

        # Check voxel collision along 1-tick segment
        v_hit, v_dist, _, _ = raycast_voxels(grid, ax, ay, az, adx, ady, adz, seg_len, 6)

        # Check opponent AABB collision along 1-tick segment
        p_hit, p_t, _ = ray_aabb_intersect(
            ax, ay, az, adx, ady, adz,
            x[tgt], y[tgt], z[tgt],
            border=0.15,
        )
        hit_player = act & p_hit & (p_t <= seg_len) & ((~v_hit) | (p_t <= v_dist))
        hit_valid = hit_player & (hurt_time[tgt] == 0)

        # Arrow damage & knockback
        raw_admg = jnp.ceil(seg_len * 2.0) + jnp.where(arrows.full_charge[k], 2.0, 0.0)
        admg = raw_admg * ARMOR_DAMAGE_MULT
        a_abs = jnp.minimum(absorption[tgt], admg)
        a_rem = admg - a_abs
        absorption = absorption.at[tgt].set(jnp.where(hit_valid, absorption[tgt] - a_abs, absorption[tgt]))
        hp = hp.at[tgt].set(jnp.where(hit_valid, hp[tgt] - a_rem, hp[tgt]))
        hurt_time = hurt_time.at[tgt].set(jnp.where(hit_valid, jnp.int32(HURT_TIME_TICKS), hurt_time[tgt]))

        hnorm = jnp.sqrt(avx * avx + avz * avz)
        ahx = jnp.where(hnorm > 1e-4, avx / jnp.maximum(hnorm, 1e-4), 0.0)
        ahz = jnp.where(hnorm > 1e-4, avz / jnp.maximum(hnorm, 1e-4), 0.0)
        vx = vx.at[tgt].set(jnp.where(hit_valid, vx[tgt] + ahx * ARROW_KB_XZ, vx[tgt]))
        vy = vy.at[tgt].set(jnp.where(hit_valid, vy[tgt] + ARROW_KB_Y, vy[tgt]))
        vz = vz.at[tgt].set(jnp.where(hit_valid, vz[tgt] + ahz * ARROW_KB_XZ, vz[tgt]))

        arrow_hit = arrow_hit.at[own].set(arrow_hit[own] | hit_valid)

        # Advance arrow position & apply gravity/drag
        nx_a = ax + avx
        ny_a = ay + avy
        nz_a = az + avz
        out_of_bounds = (nx_a < -16.0) | (nx_a > 17.0) | (ny_a < VOID_KILL_Y) | (ny_a > 110.0) | (nz_a < -38.0) | (nz_a > 39.0)
        still_active = act & (~v_hit) & (~hit_player) & (~out_of_bounds)

        arrows = arrows._replace(
            active=arrows.active.at[k].set(still_active),
            x=arrows.x.at[k].set(nx_a),
            y=arrows.y.at[k].set(ny_a),
            z=arrows.z.at[k].set(nz_a),
            vx=arrows.vx.at[k].set(avx * ARROW_DRAG),
            vy=arrows.vy.at[k].set(avy * ARROW_DRAG - ARROW_GRAVITY),
            vz=arrows.vz.at[k].set(avz * ARROW_DRAG),
        )

    # ------------------------------------------------------------------
    # 10. Emergent Tech Telemetry (Bridging 45-deg, Sneak Cadence, Mid-Air Clutch)
    # ------------------------------------------------------------------
    last_void_place_tick = jnp.where(void_block_placed, tick_now, p.last_void_place_tick)
    bridging_tick = (tick_now - last_void_place_tick) <= 12
    # Distance to nearest 45-deg diagonal (45, 135, -45, -135)
    yaw_mod90 = jnp.abs(yaw) % 90.0
    yaw_45_tick = bridging_tick & (jnp.abs(yaw_mod90 - 45.0) <= 15.0)
    sneak_toggle = bridging_tick & (sneak_btn != p.prev_sneak)

    # Mid-air void block-clutch detection
    below_feet_solid = jnp.array([
        has_ground_support(grid, x[0], y[0], z[0]) | has_ground_support(grid, x[0], y[0] - 1.0, z[0]),
        has_ground_support(grid, x[1], y[1], z[1]) | has_ground_support(grid, x[1], y[1] - 1.0, z[1]),
    ], dtype=jnp.bool_)
    over_void_falling = (~on_ground) & (~below_feet_solid) & (y < 91.5) & (y > VOID_KILL_Y) & (vy < -0.05)
    clutch_attempt = (~p.clutch_active) & over_void_falling
    clutch_active = (p.clutch_active | over_void_falling) & (~on_ground)
    clutch_placed = (p.clutch_placed | (p.clutch_active & block_placed)) & (p.clutch_active | over_void_falling)
    clutch_save = p.clutch_active & p.clutch_placed & on_ground & (y >= 82.0)
    # Side-wall clutch save: saved onto the y=82..92 bridge pillar (below main surface or lateral side-wall)
    side_wall_clutch_save = clutch_save & ((y < 92.2) | (jnp.abs(x - 0.5) >= 0.85))
    clutch_placed = jnp.where(on_ground, False, clutch_placed)
    # Track whether player bridged >= 2 blocks above main bridge y=92 (y >= 94.0) during this life/round
    was_above_y94 = p.was_above_y94 | ((y >= 94.0) & (on_ground | block_placed) & (state.cage_timer == 0))

    # ------------------------------------------------------------------
    # 11. Deaths & 0-Tick Instant Respawns (Melee/Bow or Void y < 74)
    # ------------------------------------------------------------------
    void_died = y < VOID_KILL_Y
    hp_died = hp <= 0.0
    died = (void_died | hp_died) & (state.cage_timer == 0)

    # Attribute kills to opponent
    opp_died = jnp.array([died[1], died[0]], dtype=jnp.bool_)
    opp_void = jnp.array([void_died[1], void_died[0]], dtype=jnp.bool_)
    void_kill = opp_died & opp_void
    melee_kill = opp_died & (~opp_void)
    last_kill_tick = jnp.where(opp_died, tick_now, p.last_kill_tick)

    # Pack updated player state before respawn / goal resets
    players = PlayerState(
        x=x, y=y, z=z, vx=vx, vy=vy, vz=vz,
        yaw=yaw, pitch=pitch,
        on_ground=on_ground, sprinting=sprinting, sneaking=sneak_btn,
        prev_forward=move_fwd, prev_sprint_btn=sprint_btn, prev_sneak=sneak_btn,
        hp=hp, absorption=absorption, absorption_cd=absorption_cd, hurt_time=hurt_time,
        slot=slot_new, blocks=blocks_held, gapples=gapples,
        arrows=arrows_held, arrow_cd=arrow_cd, bow_charge=bow_charge, eat_ticks=eat_ticks,
        mine_xyz=mine_xyz, mine_progress=mine_progress,
        lmb_hist=lmb_hist, rmb_hist=rmb_hist,
        last_hit_tick=last_hit_tick, last_kill_tick=last_kill_tick,
        last_void_place_tick=last_void_place_tick,
        clutch_active=clutch_active, clutch_placed=clutch_placed,
        was_above_y94=was_above_y94,
    )

    # ------------------------------------------------------------------
    # 12. Goal Detection (3x3 Recessed Opponent Goal Pit)
    # ------------------------------------------------------------------
    # In solo drill 0, Red goal sits at z_land + [3, 5] where z_land = -20 + gap_len; in full arena, z in [29, 31]
    d0_z_land = -20.0 + state.gap_len.astype(jnp.float32)
    red_gz_min = jnp.where(state.drill_mode == 0, d0_z_land + 3.0, float(RED_GOAL_Z[0]))
    red_gz_max = jnp.where(state.drill_mode == 0, d0_z_land + 6.0, float(RED_GOAL_Z[1] + 1))

    # In solo drill 0, reaching solid landing island (z >= z_land + 0.5 at y >= 91.5) ALSO counts as gap completion!
    d0_landed = (state.drill_mode == 0) & (~died[0]) & on_ground[0] & (z[0] >= d0_z_land + 0.3) & (y[0] >= 91.5)

    blue_scored = (
        (state.cage_timer == 0) & (~died[0])
        & (
            d0_landed
            | (
                (x[0] >= float(RED_GOAL_X[0])) & (x[0] <= float(RED_GOAL_X[1] + 1))
                & (z[0] >= red_gz_min) & (z[0] <= red_gz_max)
                & (y[0] <= GOAL_TRIGGER_Y_MAX)
            )
        )
    )
    red_scored = (
        (state.cage_timer == 0) & (~died[1]) & (state.drill_mode < 0)
        & (x[1] >= float(BLUE_GOAL_X[0])) & (x[1] <= float(BLUE_GOAL_X[1] + 1))
        & (z[1] >= float(BLUE_GOAL_Z[0])) & (z[1] <= float(BLUE_GOAL_Z[1] + 1))
        & (y[1] <= GOAL_TRIGGER_Y_MAX)
    )
    # Simultaneous goal tiebreak: Blue if deeper / first
    red_scored = red_scored & (~blue_scored)
    goal_scored = jnp.array([blue_scored, red_scored], dtype=jnp.bool_)
    any_goal = blue_scored | red_scored

    # Non-combat bypass goal: scored without killing opponent recently (80 ticks) and without recent melee trade (30 ticks)
    bypass_goal = goal_scored & ((tick_now - last_kill_tick) > 80) & ((tick_now - last_hit_tick) > 30)
    # Staircase / overhead bypass goal: scored after bridging >=2 blocks above y=92 (y >= 94.0)
    staircase_bypass_goal = goal_scored & was_above_y94

    # Forward progress shaping signal (canonical +Z toward opponent goal)
    canon_z = jnp.array([z[0], 1.0 - z[1]], dtype=jnp.float32)
    delta_progress = jnp.maximum(canon_z - state.best_z_prog, 0.0)
    delta_progress = jnp.where(died | (state.cage_timer > 0), 0.0, delta_progress)
    new_best_z = jnp.maximum(state.best_z_prog, canon_z)

    # Instant 0-tick respawn on death (if no goal scored this tick; also respawn target dummy in Drill 3)
    players = _respawn_single_player(players, 0, died[0] & (~any_goal) & (state.drill_mode < 0))
    players = _respawn_single_player(players, 1, died[1] & (~any_goal) & ((state.drill_mode < 0) | (state.drill_mode == 3)))
    # Reset best_z on death
    new_best_z = jnp.where(died, jnp.float32(-25.5), new_best_z)

    # Update scores & handle post-goal cage reset (BLOCKS PERSIST!)
    scores = state.scores + goal_scored.astype(jnp.int32)
    match_won = (scores[0] >= GOALS_TO_WIN) | (scores[1] >= GOALS_TO_WIN)
    time_up = tick_now >= state.max_ticks

    # Solo drill termination conditions
    solo_done = (state.drill_mode >= 0) & (
        blue_scored
        | died[0]
        | ((state.drill_mode == 2) & (clutch_save[0] | block_stop[0]))
        | time_up
    )
    done = jnp.where(state.drill_mode >= 0, solo_done, match_won | time_up)

    winner = jnp.where(
        done,
        jnp.where(scores[0] > scores[1], jnp.int32(0), jnp.where(scores[1] > scores[0], jnp.int32(1), jnp.int32(-1))),
        jnp.int32(-1),
    )

    # Post-goal round reset (only when goal scored & match continues in 1v1 mode)
    do_round_reset = any_goal & (~done) & (state.drill_mode < 0)
    cage_reset_grid = jnp.where((state.cage_ticks_cfg > 0) & cage_mask, jnp.uint8(VOX_CAGE), grid)
    grid = jnp.where(do_round_reset, cage_reset_grid, grid)
    new_cage_timer = jnp.where(do_round_reset, state.cage_ticks_cfg, new_cage_timer)
    arrows = jax.tree.map(lambda a, b: jnp.where(do_round_reset, a, b), _empty_arrows(), arrows)
    cage_players = _fresh_players(BLUE_CAGE_SPAWN, RED_CAGE_SPAWN)
    resp_players = _fresh_players(BLUE_RESPAWN, RED_RESPAWN)
    reset_players = jax.tree.map(lambda a, b: jnp.where(state.cage_ticks_cfg > 0, a, b), cage_players, resp_players)
    players = jax.tree.map(lambda a, b: jnp.where(do_round_reset, a, b), reset_players, players)
    new_best_z = jnp.where(do_round_reset, jnp.array([-25.5, -25.5], dtype=jnp.float32), new_best_z)

    next_state = BridgeState(
        grid=grid,
        protected=state.protected,
        players=players,
        arrows=arrows,
        scores=scores,
        tick=tick_now,
        cage_timer=new_cage_timer,
        done=done,
        winner=winner,
        drill_mode=state.drill_mode,
        gap_len=state.gap_len,
        max_ticks=state.max_ticks,
        cage_ticks_cfg=state.cage_ticks_cfg,
        best_z_prog=new_best_z,
    )

    metrics = StepMetrics(
        goal_scored=goal_scored,
        bypass_goal=bypass_goal,
        melee_hit=melee_hit,
        sprint_melee_hit=sprint_melee_hit,
        chained_melee_hit=chained_melee_hit,
        chained_wtap_hit=chained_wtap_hit,
        void_kill=void_kill,
        melee_kill=melee_kill,
        died=died,
        block_placed=block_placed,
        void_block_placed=void_block_placed,
        hippo_block_placed=hippo_block_placed,
        bridging_tick=bridging_tick,
        yaw_45_tick=yaw_45_tick,
        sneak_toggle=sneak_toggle,
        clutch_attempt=clutch_attempt,
        clutch_save=clutch_save,
        side_wall_clutch_save=side_wall_clutch_save,
        block_stop=block_stop,
        staircase_bypass_goal=staircase_bypass_goal,
        pickaxe_break=pickaxe_break,
        arrow_fired=arrow_fired,
        arrow_hit=arrow_hit,
        gapple_eaten=gapple_eaten,
        gapple_effective=gapple_effective,
        delta_progress=delta_progress,
    )
    return next_state, metrics
