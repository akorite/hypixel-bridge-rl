"""Standardized Hypixel The Bridge (Urban/Fortress) 3D voxel arena builder."""

import numpy as np
from bridge_rl.constants import (
    NX, NY, NZ, X_OFFSET, Y_OFFSET, Z_OFFSET,
    BRIDGE_PILLAR_Y_MIN, BRIDGE_PILLAR_Y_MAX, BRIDGE_Z_MIN, BRIDGE_Z_MAX,
    BLUE_GOAL_X, BLUE_GOAL_Z, RED_GOAL_X, RED_GOAL_Z,
    VOX_AIR, VOX_ISLAND, VOX_BRIDGE_BLUE, VOX_BRIDGE_WHITE, VOX_BRIDGE_RED,
    VOX_GOAL_BLUE, VOX_GOAL_RED, VOX_CAGE,
)


def _set_box(grid: np.ndarray, x0: int, x1: int, y0: int, y1: int, z0: int, z1: int, val: int) -> None:
    """Fill inclusive world-coordinate box [x0..x1] x [y0..y1] x [z0..z1]."""
    grid[
        x0 + X_OFFSET : x1 + X_OFFSET + 1,
        y0 + Y_OFFSET : y1 + Y_OFFSET + 1,
        z0 + Z_OFFSET : z1 + Z_OFFSET + 1,
    ] = val


def build_base_arena() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the mirror-symmetric Hypixel Urban/Fortress 1v1 arena.

    Returns:
        base_grid: uint8[NX, NY, NZ] with cage barriers OPEN (air).
        cage_mask: bool[NX, NY, NZ] True where temporary spawn-cage barriers sit.
        protected_mask: bool[NX, NY, NZ] True where players CANNOT place blocks.
    """
    grid = np.full((NX, NY, NZ), VOX_AIR, dtype=np.uint8)
    cage_mask = np.zeros((NX, NY, NZ), dtype=bool)
    protected = np.zeros((NX, NY, NZ), dtype=bool)

    # 1. Central 1-wide Bridge: x=0, z in [-20, 20], y in [82, 91] (top walkable y=92.0)
    _set_box(grid, 0, 0, BRIDGE_PILLAR_Y_MIN, BRIDGE_PILLAR_Y_MAX, -20, -1, VOX_BRIDGE_BLUE)
    _set_box(grid, 0, 0, BRIDGE_PILLAR_Y_MIN, BRIDGE_PILLAR_Y_MAX, 0, 0, VOX_BRIDGE_WHITE)
    _set_box(grid, 0, 0, BRIDGE_PILLAR_Y_MIN, BRIDGE_PILLAR_Y_MAX, 1, 20, VOX_BRIDGE_RED)

    # 2. Mirror-symmetric Base Islands: Blue z in [-36, -21], Red z in [21, 36]
    for sign, goal_vox in ((-1, VOX_GOAL_BLUE), (1, VOX_GOAL_RED)):
        def z_rng(a: int, b: int) -> tuple[int, int]:
            za, zb = sign * a, sign * b
            return (min(za, zb), max(za, zb))

        # Main island platform: x in [-7, 7], z in [21, 36], y in [85, 91] (walkable y=92.0)
        z0, z1 = z_rng(21, 36)
        _set_box(grid, -7, 7, 85, 91, z0, z1, VOX_ISLAND)

        # Island decorative side walls enclosing the goal room (Urban/Fortress style):
        # Left/right walls at x = -6 and x = +6 along z in [26, 35], height y=92..97
        wz0, wz1 = z_rng(26, 35)
        _set_box(grid, -6, -6, 92, 97, wz0, wz1, VOX_ISLAND)
        _set_box(grid, 6, 6, 92, 97, wz0, wz1, VOX_ISLAND)

        # Back wall at z = 35, x in [-6, 6], y = 92..97
        bz0, bz1 = z_rng(35, 35)
        _set_box(grid, -6, 6, 92, 97, bz0, bz1, VOX_ISLAND)

        # Front archway frame at z = 26: pillars at x in [-5, -4] and [4, 5], y=92..97,
        # leaving the central drop chute x in [-3, 3] open from cage (y=100) straight down to
        # the island floor (y=92.0) while preserving side roof decks at y=97!
        fz0, fz1 = z_rng(26, 26)
        _set_box(grid, -5, -4, 92, 96, fz0, fz1, VOX_ISLAND)
        _set_box(grid, 4, 5, 92, 96, fz0, fz1, VOX_ISLAND)
        _set_box(grid, -6, -3, 97, 97, fz0, fz1, VOX_ISLAND)
        _set_box(grid, 3, 6, 97, 97, fz0, fz1, VOX_ISLAND)

        # Partial side roof decks at y=97 over x in [-6, -3] and [3, 6], z in [27, 35]
        # Leaves open central skylight (x in [-2, 2], z in [27, 34]) so attackers can bridge
        # overhead and drop straight into the 3x3 goal pit!
        rz0, rz1 = z_rng(27, 35)
        _set_box(grid, -6, -3, 97, 97, rz0, rz1, VOX_ISLAND)
        _set_box(grid, 3, 6, 97, 97, rz0, rz1, VOX_ISLAND)
        # Back roof strip behind goal pit (z in [33, 35])
        brz0, brz1 = z_rng(33, 35)
        _set_box(grid, -2, 2, 97, 97, brz0, brz1, VOX_ISLAND)

        # Recessed 3x3 Goal Pit: x in [-1, 1], z in [29, 31], hollowed y=89..91
        gz0, gz1 = z_rng(29, 31)
        _set_box(grid, -1, 1, 89, 91, gz0, gz1, VOX_AIR)
        _set_box(grid, -1, 1, 89, 89, gz0, gz1, goal_vox)

        # Protected zone 1: 3x3 goal pit and vertical column above it (cannot build inside/over pit)
        _set_box(protected, -1, 1, 82, 105, gz0, gz1, 1)

        # Elevated Spawn Cage centered at x=0, z=26 (standing feet y=100.0 -> floor at y=99)
        # Cage box: floor y=99, walls y=100..102 at x in [-1, 1], z in [25, 27]
        cz0, cz1 = z_rng(25, 27)
        _set_box(cage_mask, -1, 1, 99, 99, cz0, cz1, 1)       # cage floor
        _set_box(cage_mask, -2, -2, 100, 102, cz0, cz1, 1)     # left cage wall
        _set_box(cage_mask, 2, 2, 100, 102, cz0, cz1, 1)       # right cage wall
        cz_front = sign * 24
        cz_back = sign * 28
        _set_box(cage_mask, -1, 1, 100, 102, cz_front, cz_front, 1)
        _set_box(cage_mask, -1, 1, 100, 102, cz_back, cz_back, 1)

        # Protected zone 2: spawn cage & immediate respawn drop volume (prevents spawn-trapping)
        pz0, pz1 = z_rng(24, 28)
        _set_box(protected, -2, 2, 95, 105, pz0, pz1, 1)

        # Protected zone 3: outer back island perimeter beyond goal room
        oz0, oz1 = z_rng(34, 36)
        _set_box(protected, -7, 7, 82, 105, oz0, oz1, 1)

    return grid, cage_mask, protected


def build_solo_curriculum_arena() -> tuple[np.ndarray, np.ndarray]:
    """Build Stage 1 solo motor/bridging/clutch/pickaxe/bow training arena.

    Features:
    - Start platform at Blue island (z in [-26, -21], x in [-4, 4], y=85..91)
    - Open 24-block void gap from z = -20 to z = +3 (no bridge!) for pure void speed-bridging
      and mid-air void block-clutching off side/start walls!
    - Target Red island platform at z in [4, 24] with goal pit at z in [10, 12], plus optional
      2-block terracotta wall at z = 5 (for Efficiency II pickaxe wall-break drills) and a
      side clutch wall along x = 0 at y = 82..91 on z in [-20, -16] for wall-run/clutch drills.
    """
    grid = np.full((NX, NY, NZ), VOX_AIR, dtype=np.uint8)
    protected = np.zeros((NX, NY, NZ), dtype=bool)

    # Start platform (z in [-26, -21], x in [-3, 3], top y=92.0)
    _set_box(grid, -3, 3, 82, 91, -26, -21, VOX_ISLAND)

    # Target landing island across a 20-block void gap (z in [0, 10], x in [-4, 4], top y=92.0)
    # Gap spans z = -20 to z = -1 (exactly 20 blocks wide!)
    _set_box(grid, -4, 4, 82, 91, 0, 10, VOX_ISLAND)
    _set_box(grid, -1, 1, 89, 91, 5, 7, VOX_AIR)
    _set_box(grid, -1, 1, 89, 89, 5, 7, VOX_GOAL_RED)
    _set_box(protected, -1, 1, 82, 105, 5, 7, 1)

    return grid, protected


def verify_arena_symmetry(grid: np.ndarray, protected: np.ndarray) -> bool:
    """Check exact mirror symmetry under (bx, bz) -> (-bx, -bz)."""
    g_flip = grid[::-1, :, ::-1].copy()
    # Swap team-colored voxel labels when flipping
    swap = g_flip.copy()
    swap[g_flip == VOX_BRIDGE_BLUE] = VOX_BRIDGE_RED
    swap[g_flip == VOX_BRIDGE_RED] = VOX_BRIDGE_BLUE
    swap[g_flip == VOX_GOAL_BLUE] = VOX_GOAL_RED
    swap[g_flip == VOX_GOAL_RED] = VOX_GOAL_BLUE
    grid_sym = bool(np.array_equal(grid, swap))
    prot_sym = bool(np.array_equal(protected, protected[::-1, :, ::-1]))
    return grid_sym and prot_sym
