"""Zero-Server Local Playable Hypixel 1.8.9 The Bridge Arena (Human vs. 512-GRU Champion RL Bot).

Wraps bridge_rl/env.py directly at 20 TPS with Pygame mouse-look + dual-view HUD (first-person
3D wireframe/voxel projection + top-down tactical map + HP/Hotbar/Score/CPS) so you can 1v1 the
champion immediately without running a Java Minecraft server!

Controls:
  W/A/S/D     Move            | Mouse       Look (click window to grab, ESC to release)
  Space       Jump            | Left Shift  Sneak (safe edge-bridging!)
  Left Ctrl   Sprint          | 1-5         Hotbar (1:Sword, 2:Clay, 3:Pickaxe, 4:Bow, 5:Gapple)
  LMB         Attack / Mine   | RMB         Place Block / Draw Bow / Eat Gapple
  R           Restart Match   | Q           Quit

Install & Run:
  pip install pygame numpy jax
  PYTHONPATH=. python play_vs_bot/play_local_arena.py
"""

import argparse
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import pygame
except ImportError:
    print("Pygame is required for play_local_arena.py. Install it with: pip install pygame")
    sys.exit(1)

import jax
import jax.numpy as jnp

from bridge_rl.constants import (
    NX, NY, NZ, X_OFFSET, Y_OFFSET, Z_OFFSET,
    VOX_AIR, VOX_ISLAND, VOX_BRIDGE_BLUE, VOX_BRIDGE_WHITE, VOX_BRIDGE_RED,
    VOX_CLAY_BLUE, VOX_CLAY_RED, VOX_GOAL_BLUE, VOX_GOAL_RED, VOX_CAGE,
    DYAW_BINS, DPITCH_BINS, EVAL_CAGE_TICKS, EYE_HEIGHT_STAND, EYE_HEIGHT_SNEAK,
    DEG2RAD, ARROW_COOLDOWN_TICKS,
)
from bridge_rl.env import reset_match, step_env, _popcount20
from bridge_rl.obs import get_obs
from play_vs_bot.serve_policy import BridgePolicyNumPy

VOX_RGB = {
    VOX_ISLAND: (115, 120, 132),
    VOX_BRIDGE_BLUE: (46, 115, 230),
    VOX_BRIDGE_WHITE: (224, 229, 240),
    VOX_BRIDGE_RED: (224, 62, 62),
    VOX_CLAY_BLUE: (72, 158, 250),
    VOX_CLAY_RED: (250, 92, 92),
    VOX_GOAL_BLUE: (13, 217, 242),
    VOX_GOAL_RED: (255, 166, 13),
    VOX_CAGE: (180, 220, 255),
}
SLOT_LABELS = ["1:Sword", "2:Clay", "3:Pick", "4:Bow", "5:Gapple"]


def quantize_delta(val: float, bins: tuple[float, ...]) -> int:
    return int(np.argmin(np.abs(np.asarray(bins) - val)))


def project_3d(wx, wy, wz, cx, cy, cz, yaw_deg, pitch_deg, W, H, fov=420.0):
    """Simple fast pinhole camera projection from player eye (cx, cy, cz)."""
    yr, pr = yaw_deg * DEG2RAD, pitch_deg * DEG2RAD
    # Forward = (-sin y cos p, -sin p, cos y cos p); Right = (-cos y, 0, -sin y)
    dx, dy, dz = wx - cx, wy - cy, wz - cz
    # Rotate by -yaw around Y
    sy, cy_ = math.sin(yr), math.cos(yr)
    rx = -dx * cy_ - dz * sy
    rz = -dx * sy + dz * cy_
    # Rotate by pitch around X
    sp, cp = math.sin(pr), math.cos(pr)
    ry = dy * cp + rz * sp
    depth = -dy * sp + rz * cp
    if depth <= 0.25:
        return None
    u = W * 0.5 + (rx / depth) * fov
    v = H * 0.5 - (ry / depth) * fov
    return u, v, depth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="exports/best_policy_weights.npz")
    parser.add_argument("--cage-ticks", type=int, default=40, help="Spawn cage ticks (40=2s, 100=official 5s)")
    args = parser.parse_args()

    print("Loading pure-NumPy 512-GRU Champion policy & compiling 1-tick JAX env step...")
    bot_policy = BridgePolicyNumPy(args.weights, reset_hidden_on_cage_open=True)
    step_jit = jax.jit(step_env)
    obs_jit = jax.jit(get_obs)

    state = reset_match(cage_ticks=args.cage_ticks, max_ticks=6000)
    # Warmup JIT once
    _ = obs_jit(state)
    _ = step_jit(state, jnp.zeros((2, 10), dtype=jnp.int32).at[:, 8].set(5).at[:, 9].set(4))

    pygame.init()
    W, H = 1200, 720
    FP_W, FP_H = 820, 560
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Hypixel 1.8.9 The Bridge — YOU (Blue) vs. 512-GRU Champion RL (Red)")
    font = pygame.font.SysFont("monospace", 16, bold=True)
    font_sm = pygame.font.SysFont("monospace", 13)
    clock = pygame.time.Clock()

    mouse_grabbed = False
    human_slot = 0
    accum_dx, accum_dy = 0.0, 0.0
    running = True

    while running:
        t_tick = time.perf_counter()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_q:
                    running = False
                elif ev.key == pygame.K_ESCAPE:
                    mouse_grabbed = False
                    pygame.event.set_grab(False)
                    pygame.mouse.set_visible(True)
                elif ev.key == pygame.K_r:
                    state = reset_match(cage_ticks=args.cage_ticks, max_ticks=6000)
                    bot_policy.reset()
                elif pygame.K_1 <= ev.key <= pygame.K_5:
                    human_slot = ev.key - pygame.K_1
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                if not mouse_grabbed:
                    mouse_grabbed = True
                    pygame.event.set_grab(True)
                    pygame.mouse.set_visible(False)
            elif ev.type == pygame.MOUSEMOTION and mouse_grabbed:
                accum_dx += ev.rel[0] * 0.25
                accum_dy += ev.rel[1] * 0.22

        keys = pygame.key.get_pressed()
        m_btns = pygame.mouse.get_pressed()

        fwd = 1 if keys[pygame.K_w] else (2 if keys[pygame.K_s] else 0)
        strafe = 1 if keys[pygame.K_a] else (2 if keys[pygame.K_d] else 0)
        sprint = 1 if keys[pygame.K_LCTRL] else 0
        sneak = 1 if keys[pygame.K_LSHIFT] else 0
        jump = 1 if keys[pygame.K_SPACE] else 0
        lmb = 1 if m_btns[0] else 0
        rmb = 1 if m_btns[2] else 0
        dy_idx = quantize_delta(accum_dx, DYAW_BINS)
        dp_idx = quantize_delta(accum_dy, DPITCH_BINS)
        accum_dx, accum_dy = 0.0, 0.0

        a_human = np.array([fwd, strafe, sprint, sneak, jump, human_slot, lmb, rmb, dy_idx, dp_idx], dtype=np.int32)

        # Bot (Red, Player 1) acts via exact pure-NumPy 512-GRU with automatic cage-open reset!
        obs_both = np.asarray(obs_jit(state))
        a_bot, _ = bot_policy.act_from_obs(obs_both[1], cage_timer=int(state.cage_timer))

        if not bool(state.done):
            actions = jnp.asarray(np.stack([a_human, a_bot], axis=0), dtype=jnp.int32)
            state, _ = step_jit(state, actions)

        # ---- Render ----
        screen.fill((16, 20, 28))
        grid = np.asarray(state.grid)
        p = state.players
        hx, hy, hz = float(p.x[0]), float(p.y[0]), float(p.z[0])
        hyaw, hpitch = float(p.yaw[0]), float(p.pitch[0])
        heye = hy + (EYE_HEIGHT_SNEAK if bool(p.sneaking[0]) else EYE_HEIGHT_STAND)
        bx, by, bz = float(p.x[1]), float(p.y[1]), float(p.z[1])

        # 1. First-person 3D voxel view (left 820x560)
        fp_surf = pygame.Surface((FP_W, FP_H))
        fp_surf.fill((27, 33, 48))
        ix0, ix1 = max(0, int(hx) + X_OFFSET - 14), min(NX, int(hx) + X_OFFSET + 15)
        iy0, iy1 = max(0, int(hy) + Y_OFFSET - 8), min(NY, int(hy) + Y_OFFSET + 10)
        iz0, iz1 = max(0, int(hz) + Z_OFFSET - 22), min(NZ, int(hz) + Z_OFFSET + 23)
        sub = grid[ix0:ix1, iy0:iy1, iz0:iz1]
        pts = np.argwhere(sub != VOX_AIR)
        draw_list = []
        for dx_i, dy_i, dz_i in pts:
            wx = dx_i + ix0 - X_OFFSET + 0.5
            wy = dy_i + iy0 - Y_OFFSET + 0.5
            wz = dz_i + iz0 - Z_OFFSET + 0.5
            pr = project_3d(wx, wy, wz, hx, heye, hz, hyaw, hpitch, FP_W, FP_H)
            if pr is not None and -40 <= pr[0] <= FP_W + 40 and -40 <= pr[1] <= FP_H + 40:
                draw_list.append((pr[2], pr[0], pr[1], VOX_RGB.get(int(sub[dx_i, dy_i, dz_i]), (160, 160, 160)), 0))
        # Opponent entity marker
        pr_op = project_3d(bx, by + 0.9, bz, hx, heye, hz, hyaw, hpitch, FP_W, FP_H)
        if pr_op is not None:
            draw_list.append((pr_op[2], pr_op[0], pr_op[1], (255, 60, 90), 1))
        draw_list.sort(key=lambda t: -t[0])
        for depth, u, v, col, kind in draw_list:
            sz = max(3, int(360.0 / max(depth, 0.5)))
            if kind == 1:
                pygame.draw.rect(fp_surf, col, (int(u - sz * 0.35), int(v - sz * 0.9), max(6, int(sz * 0.7)), max(12, int(sz * 1.8))))
                pygame.draw.rect(fp_surf, (255, 255, 255), (int(u - sz * 0.35), int(v - sz * 0.9), max(6, int(sz * 0.7)), max(12, int(sz * 1.8))), 2)
            else:
                shade = max(0.35, min(1.0, 1.15 - depth * 0.025))
                scol = (int(col[0] * shade), int(col[1] * shade), int(col[2] * shade))
                pygame.draw.rect(fp_surf, scol, (int(u - sz * 0.5), int(v - sz * 0.5), sz, sz))
        # Crosshair
        pygame.draw.line(fp_surf, (255, 255, 255), (FP_W // 2 - 9, FP_H // 2), (FP_W // 2 + 9, FP_H // 2), 2)
        pygame.draw.line(fp_surf, (255, 255, 255), (FP_W // 2, FP_H // 2 - 9), (FP_W // 2, FP_H // 2 + 9), 2)
        screen.blit(fp_surf, (10, 10))

        # 2. Top-Down Persistent Arena Map (right 350x560)
        map_x, map_y, map_w, map_h = 840, 10, 350, 560
        pygame.draw.rect(screen, (22, 28, 40), (map_x, map_y, map_w, map_h))
        cw, ch = map_w / NX, map_h / NZ
        for iy in range(2, 20):
            layer = grid[:, iy, :]
            nz_pts = np.argwhere((layer != VOX_AIR) & (layer != VOX_CAGE))
            for ix, iz in nz_pts:
                col = VOX_RGB.get(int(layer[ix, iz]), (120, 120, 120))
                pygame.draw.rect(screen, col, (int(map_x + ix * cw), int(map_y + (NZ - 1 - iz) * ch), max(2, int(cw + 1)), max(2, int(ch + 1))))
        pygame.draw.circle(screen, (56, 189, 248), (int(map_x + (hx + X_OFFSET) * cw), int(map_y + (NZ - 1 - (hz + Z_OFFSET)) * ch)), 6)
        pygame.draw.circle(screen, (244, 63, 94), (int(map_x + (bx + X_OFFSET) * cw), int(map_y + (NZ - 1 - (bz + Z_OFFSET)) * ch)), 6)

        # 3. Bottom HUD
        s0, s1 = int(state.scores[0]), int(state.scores[1])
        ct = int(state.cage_timer)
        banner = f"YOU (BLUE) {s0}  -  {s1} CHAMPION RL (RED)   |   t={int(state.tick)/20:.1f}s"
        if ct > 0:
            banner += f"   |   CAGE: {ct/20:.1f}s"
        if bool(state.done):
            banner += f"   |   {'YOU WIN!' if int(state.winner)==0 else 'CHAMPION BOT WINS!'} (Press R)"
        screen.blit(font.render(banner, True, (250, 204, 21) if ct > 0 else (240, 244, 255)), (16, 582))

        hp_str = f"YOUR HP: {float(p.hp[0]):4.1f}/20 (+{float(p.absorption[0]):.0f})  Clay:{int(p.blocks[0])}  Gap:{int(p.gapples[0])}  Arrow:{'READY' if int(p.arrows[0])>0 else f'{int(p.arrow_cd[0])/20:.1f}s'}"
        bot_str = f"BOT  HP: {float(p.hp[1]):4.1f}/20 (+{float(p.absorption[1]):.0f})  y={by:.1f}  z={bz:.1f}  |  {'MOUSE GRABBED (ESC release)' if mouse_grabbed else 'CLICK VIEW FOR MOUSE-LOOK'}"
        screen.blit(font_sm.render(hp_str, True, (56, 189, 248)), (16, 610))
        screen.blit(font_sm.render(bot_str, True, (244, 63, 94)), (16, 632))

        for i, lbl in enumerate(SLOT_LABELS):
            rx = 16 + i * 115
            active = (human_slot == i)
            pygame.draw.rect(screen, (2, 132, 199) if active else (30, 41, 59), (rx, 660, 108, 36))
            pygame.draw.rect(screen, (250, 204, 21) if active else (71, 85, 105), (rx, 660, 108, 36), 2)
            screen.blit(font_sm.render(lbl, True, (255, 255, 255)), (rx + 12, 670))

        pygame.display.flip()
        clock.tick(20)  # Exact 20 TPS!

    pygame.quit()


if __name__ == "__main__":
    main()
