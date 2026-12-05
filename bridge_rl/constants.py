"""Exact Minecraft 1.8.9 physics, Hypixel The Bridge rules, and arena constants."""

import math
import numpy as np

# ---------------------------------------------------------------------------
# Standardized Hypixel The Bridge Arena Dimensions (Section 2)
# ---------------------------------------------------------------------------
# World integer block coordinates:
#   X in [-14, 14]  -> NX = 29  (central bridge at bx = 0, x in [0.0, 1.0])
#   Y in [80, 105]  -> NY = 26  (bridge pillar by in [82, 91], surface y = 92.0)
#   Z in [-36, 36]  -> NZ = 73  (bridge bz in [-20, 20]; Blue island [-36, -21], Red [21, 36])
X_MIN, X_MAX = -14, 14
Y_MIN, Y_MAX = 80, 105
Z_MIN, Z_MAX = -36, 36

NX = X_MAX - X_MIN + 1  # 29
NY = Y_MAX - Y_MIN + 1  # 26
NZ = Z_MAX - Z_MIN + 1  # 73

X_OFFSET = -X_MIN  # 14
Y_OFFSET = -Y_MIN  # 80
Z_OFFSET = -Z_MIN  # 36

# Official Hypixel build limits
BUILD_X_MIN, BUILD_X_MAX = -14, 14
BUILD_Y_MIN, BUILD_Y_MAX = 82, 98  # by=92..98 = 7 blocks above y=92 bridge surface (top y=99.0)
BUILD_Z_MIN, BUILD_Z_MAX = -36, 36

BRIDGE_SURFACE_Y = 92.0
BRIDGE_PILLAR_Y_MIN = 82
BRIDGE_PILLAR_Y_MAX = 91  # top surface of block 91 is y=92.0
BRIDGE_Z_MIN, BRIDGE_Z_MAX = -20, 20
VOID_KILL_Y = 74.0

# Exact mirror symmetry center: x' = 1.0 - x, z' = 1.0 - z
MIRROR_CENTER = 1.0

# Voxel IDs (uint8)
VOX_AIR = 0
VOX_ISLAND = 1        # Indestructible base island geometry
VOX_BRIDGE_BLUE = 2   # Breakable central bridge (Blue half, z in [-20, -1])
VOX_BRIDGE_WHITE = 3  # Breakable center block (z = 0)
VOX_BRIDGE_RED = 4    # Breakable central bridge (Red half, z in [1, 20])
VOX_CLAY_BLUE = 5     # Breakable player-placed Blue terracotta (persists across goals)
VOX_CLAY_RED = 6      # Breakable player-placed Red terracotta (persists across goals)
VOX_GOAL_BLUE = 7     # Non-solid Blue 3x3 goal trigger (Red scores here)
VOX_GOAL_RED = 8      # Non-solid Red 3x3 goal trigger (Blue scores here)
VOX_CAGE = 9          # Temporary spawn-cage barrier during round countdown

# Team Goal Pit bounds (3x3 centered on island floor at x in [-1, 1], z in [-31,-29] / [29,31])
BLUE_GOAL_X = (-1, 1)
BLUE_GOAL_Z = (-31, -29)
RED_GOAL_X = (-1, 1)
RED_GOAL_Z = (29, 31)
GOAL_TRIGGER_Y_MAX = 91.0  # feet <= 91.0 inside 3x3 recessed pit triggers goal

# Spawn positions (inside elevated cage at y = 100.0; respawn pad at y = 96.0)
# Mirror symmetric: z_red = 1.0 - z_blue
BLUE_CAGE_SPAWN = (0.5, 100.0, -25.5, 0.0, 0.0)     # x, y, z, yaw(deg), pitch(deg)
RED_CAGE_SPAWN = (0.5, 100.0, 26.5, 180.0, 0.0)
BLUE_RESPAWN = (0.5, 96.0, -25.5, 0.0, 0.0)
RED_RESPAWN = (0.5, 96.0, 26.5, 180.0, 0.0)

# ---------------------------------------------------------------------------
# Standardized Hypixel The Bridge Rules & Kit (Section 3)
# ---------------------------------------------------------------------------
TPS = 20
GOALS_TO_WIN = 5
MAX_MATCH_TICKS = 18000       # 15 minutes at 20 TPS
EVAL_CAGE_TICKS = 100         # 5.0 seconds official countdown
TRAIN_CAGE_TICKS = 15         # Shortened cage countdown during RL training

MAX_HP = 20.0
ABSORPTION_HP = 4.0
ABSORPTION_COOLDOWN_TICKS = 1200  # 60 seconds

ARMOR_DAMAGE_MULT = 0.80      # 5 leather armor points = 20% damage reduction
SWORD_RAW_DAMAGE = 7.0        # 6.0 iron sword + 1.0 fist -> 5.6 after armor, 8.4 crit
PICKAXE_RAW_DAMAGE = 5.0
FIST_RAW_DAMAGE = 1.0
CRIT_MULT = 1.5

BOW_MAX_CHARGE_TICKS = 20     # 1.0s full draw
BOW_MIN_RELEASE_TICKS = 3
ARROW_COOLDOWN_TICKS = 70     # 3.5s arrow regeneration
MAX_ARROWS_HELD = 1
MAX_ACTIVE_ARROWS = 4         # Fixed JAX buffer for arrows in flight

PICKAXE_MINE_PER_TICK = 0.22  # Efficiency II diamond pickaxe breaks terracotta in 5 ticks
OTHER_MINE_PER_TICK = 0.03    # ~34 ticks without pickaxe

INIT_BLOCKS = 128             # 2 stacks of 64 terracotta
INIT_GAPPLES = 8
GAPPLE_EAT_TICKS = 32         # 1.6s eating duration

# Hotbar slots
SLOT_SWORD = 0
SLOT_BLOCKS = 1
SLOT_PICKAXE = 2
SLOT_BOW = 3
SLOT_GAPPLE = 4
NUM_SLOTS = 5

# ---------------------------------------------------------------------------
# Exact Minecraft 1.8.9 Physics Constants (Section 4)
# ---------------------------------------------------------------------------
PLAYER_HALF_WIDTH = 0.3       # 0.6 x 1.8 x 0.6 AABB
PLAYER_HEIGHT = 1.8
EYE_HEIGHT_STAND = 1.62
EYE_HEIGHT_SNEAK = 1.54

SNEAK_INPUT_MULT = 0.3
MOVE_INPUT_SCALE = 0.98
MOMENTUM_THRESHOLD = 0.005    # 1.8.9 negligible velocity snap

BLOCK_SLIPPERINESS = 0.6
AIR_DRAG_XZ = 0.91
GROUND_MULT = AIR_DRAG_XZ * BLOCK_SLIPPERINESS  # 0.546
GROUND_ACCEL_NUM = 0.16277136
GROUND_ACCEL_FACTOR = GROUND_ACCEL_NUM / (GROUND_MULT ** 3)  # ~1.00000015
BASE_LAND_MOVEMENT = 0.1
AIR_MOVEMENT = 0.02
SPRINT_MULT = 1.3

JUMP_VEL_Y = 0.42
SPRINT_JUMP_BOOST = 0.2

GRAVITY = 0.08
DRAG_Y = 0.98

ATTACK_REACH = 3.0
BLOCK_REACH = 4.5
HITBOX_BORDER = 0.1           # 1.8.9 getCollisionBorderSize() for ray-AABB aim
HURT_TIME_TICKS = 10

KB_BASE_XZ = 0.4
KB_BASE_Y = 0.4
KB_SPRINT_XZ = 0.5
KB_SPRINT_Y = 0.1
ATTACKER_SPRINT_SLOWDOWN = 0.6

ARROW_GRAVITY = 0.05
ARROW_DRAG = 0.99
ARROW_MAX_SPEED = 3.0
ARROW_KB_XZ = 0.6
ARROW_KB_Y = 0.1

# ---------------------------------------------------------------------------
# Peak-Human Physical Constraints & Multi-Discrete Action Space (Section 5)
# ---------------------------------------------------------------------------
# 12-14 CPS jitter-click ceiling: max 13 clicks per 20-tick (1.0s) sliding window
MAX_CLICKS_PER_SEC = 13

# Fine-to-fast discrete delta-yaw (max 40 deg/tick within 35-45 deg/tick limit)
DYAW_BINS = np.array(
    [-40.0, -20.0, -10.0, -4.0, -1.5, 0.0, 1.5, 4.0, 10.0, 20.0, 40.0],
    dtype=np.float32,
)
# Fine-to-fast discrete delta-pitch (max 24 deg/tick within 25 deg/tick limit)
DPITCH_BINS = np.array(
    [-24.0, -12.0, -5.0, -1.5, 0.0, 1.5, 5.0, 12.0, 24.0],
    dtype=np.float32,
)

# Multi-discrete action dimensions:
# [forward(3), strafe(3), sprint(2), sneak(2), jump(2), slot(5), lmb(2), rmb(2), dyaw(11), dpitch(9)]
ACTION_DIMS = (3, 3, 2, 2, 2, NUM_SLOTS, 2, 2, len(DYAW_BINS), len(DPITCH_BINS))
TOTAL_ACTION_LOGITS = sum(ACTION_DIMS)  # 41

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi
