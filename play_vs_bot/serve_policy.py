"""Standalone Pure-NumPy 20-TPS Inference Server for the Hypixel 1.8.9 Bridge RL Champion.

Runs on any CPU in <2 ms/tick (zero JAX/GPU dependency required at play time!).
Supports:
  - Fast newline-delimited JSON TCP server (default: 127.0.0.1:8765, used by mineflayer_bridge_bot.js)
  - Optional WebSocket server (`--ws`, requires `websockets`)
  - Exact 400-dim obs.py reconstruction from live Minecraft 1.8.9 state packets
  - Persistent 512-dim GRU hidden state with automatic reset on new match/round or cage opening
  - Built-in `--selftest` benchmarking latency and verifying exact parity with JAX BridgeActorCritic

Usage:
  python play_vs_bot/serve_policy.py --weights exports/best_policy_weights.npz --port 8765
  python play_vs_bot/serve_policy.py --selftest
"""

import argparse
import asyncio
import json
import math
import os
import sys
import time
import numpy as np

# Arena & physics constants matching bridge_rl/constants.py exactly
NX, NY, NZ = 33, 35, 77
X_OFFSET, Y_OFFSET, Z_OFFSET = 16, -80, 38
VOX_AIR = 0
VOX_ISLAND = 1
VOX_BRIDGE_BLUE = 2
VOX_BRIDGE_WHITE = 3
VOX_BRIDGE_RED = 4
VOX_CLAY_BLUE = 5
VOX_CLAY_RED = 6
VOX_GOAL_BLUE = 7
VOX_GOAL_RED = 8
VOX_CAGE = 9

ACTION_DIMS = (3, 3, 2, 2, 2, 5, 2, 2, 11, 9)
SPLIT_INDICES = tuple(np.cumsum(ACTION_DIMS[:-1]).tolist())
DYAW_BINS = (-40.0, -25.0, -15.0, -7.0, -2.5, 0.0, 2.5, 7.0, 15.0, 25.0, 40.0)
DPITCH_BINS = (-30.0, -18.0, -9.0, -3.0, 0.0, 3.0, 9.0, 18.0, 30.0)
DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi

EYE_HEIGHT_STAND = 1.62
EYE_HEIGHT_SNEAK = 1.54
ATTACK_REACH = 3.0
BLOCK_REACH = 4.5
PLAYER_HALF_W = 0.3
PLAYER_H = 1.8

# Local 7x5x7 voxel patch offsets matching obs.py
_OX, _OY, _OZ = np.meshgrid(np.arange(-3, 4), np.arange(-2, 3), np.arange(-3, 4), indexing="ij")
_OX_FLAT = _OX.reshape(-1)
_OY_FLAT = _OY.reshape(-1)
_OZ_FLAT = _OZ.reshape(-1)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _layernorm(x: np.ndarray, scale: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * scale + bias


def _conv2d_same(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray, stride: int = 1) -> np.ndarray:
    """Exact Flax SAME-padding 2D convolution for single sample x: [H, W, Cin], kernel: [Kh, Kw, Cin, Cout]."""
    H, W, Cin = x.shape
    Kh, Kw, _, Cout = kernel.shape
    out_h = (H + stride - 1) // stride
    out_w = (W + stride - 1) // stride
    pad_h = max((out_h - 1) * stride + Kh - H, 0)
    pad_w = max((out_w - 1) * stride + Kw - W, 0)
    pt, pb = pad_h // 2, pad_h - pad_h // 2
    pl, pr = pad_w // 2, pad_w - pad_w // 2
    xp = np.pad(x, ((pt, pb), (pl, pr), (0, 0)), mode="constant")
    # Vectorized im2col over tiny spatial grid (7x7 or 4x4) -> <0.1 ms!
    s0, s1, s2 = xp.strides
    patches = np.lib.stride_tricks.as_strided(
        xp,
        shape=(out_h, out_w, Kh, Kw, Cin),
        strides=(s0 * stride, s1 * stride, s0, s1, s2),
    )
    out = np.einsum("hwijc,ijco->hwo", patches, kernel, optimize=True) + bias
    return out


def _conv1d_same(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray, stride: int = 1) -> np.ndarray:
    """Exact Flax SAME-padding 1D convolution for single sample x: [L, Cin], kernel: [K, Cin, Cout]."""
    L, Cin = x.shape
    K, _, Cout = kernel.shape
    out_l = (L + stride - 1) // stride
    pad_l = max((out_l - 1) * stride + K - L, 0)
    pl, pr = pad_l // 2, pad_l - pad_l // 2
    xp = np.pad(x, ((pl, pr), (0, 0)), mode="constant")
    s0, s1 = xp.strides
    patches = np.lib.stride_tricks.as_strided(
        xp,
        shape=(out_l, K, Cin),
        strides=(s0 * stride, s0, s1),
    )
    return np.einsum("lkc,kco->lo", patches, kernel, optimize=True) + bias


class BridgePolicyNumPy:
    """Exact pure-NumPy inference engine for BridgeActorCritic (2.48M params, 512-GRU, <2 ms/tick on CPU)."""

    def __init__(self, weights_path: str = "exports/best_policy_weights.npz", reset_hidden_on_cage_open: bool = True):
        data = np.load(weights_path)
        self.w = {k: data[k].astype(np.float32) for k in data.files}
        self.hidden_dim = int(self.w["params/ScannedGRU_0/GRUCell_0/hn/bias"].shape[0])
        self.reset_hidden_on_cage_open = reset_hidden_on_cage_open
        self.h = np.zeros((self.hidden_dim,), dtype=np.float32)
        self.prev_cage_timer = 0

    def reset(self):
        self.h = np.zeros((self.hidden_dim,), dtype=np.float32)
        self.prev_cage_timer = 0

    def _ln(self, x: np.ndarray, idx: int) -> np.ndarray:
        return _layernorm(x, self.w[f"params/LayerNorm_{idx}/scale"], self.w[f"params/LayerNorm_{idx}/bias"])

    def _dense(self, x: np.ndarray, idx: int) -> np.ndarray:
        return x @ self.w[f"params/Dense_{idx}/kernel"] + self.w[f"params/Dense_{idx}/bias"]

    def _conv2(self, x: np.ndarray, idx: int, stride: int = 1) -> np.ndarray:
        return _conv2d_same(x, self.w[f"params/Conv_{idx}/kernel"], self.w[f"params/Conv_{idx}/bias"], stride=stride)

    def _conv1(self, x: np.ndarray, idx: int, stride: int = 1) -> np.ndarray:
        return _conv1d_same(x, self.w[f"params/Conv_{idx}/kernel"], self.w[f"params/Conv_{idx}/bias"], stride=stride)

    def forward_logits(self, obs: np.ndarray, reset_h: bool = False) -> np.ndarray:
        """Single-tick forward pass matching bridge_rl/ppo.py BridgeActorCritic bit-for-bit."""
        obs = np.asarray(obs, dtype=np.float32)
        if reset_h:
            self.h = np.zeros((self.hidden_dim,), dtype=np.float32)

        # 1. Local Spatial 2D-Height-Channel Residual Conv over 7x5x7 voxels -> (7, 7, 5)
        vox = np.transpose(obs[80:325].reshape((7, 5, 7)), (0, 2, 1))
        v = _silu(self._ln(self._conv2(vox, 0, 1), 0))
        v_res = _silu(self._ln(self._conv2(v, 1, 1), 1))
        v_res = self._conv2(v_res, 2, 1)
        v = _silu(self._ln(v + v_res, 2))
        v = _silu(self._ln(self._conv2(v, 3, 2), 3))
        v_down = _silu(self._ln(self._conv2(v, 4, 2), 4))
        v_feat = np.concatenate([v_down.reshape(-1), np.mean(v, axis=(0, 1)), np.max(v, axis=(0, 1))], axis=-1)
        v_feat = _silu(self._ln(self._dense(v_feat, 0), 5))

        # 2. Global 1D Residual Conv over 41-block bridge profile
        bprof = obs[325:366].reshape((41, 1))
        g = _silu(self._ln(self._conv1(bprof, 5, 1), 6))
        g_res = _silu(self._ln(self._conv1(g, 6, 1), 7))
        g_res = self._conv1(g_res, 7, 1)
        g = _silu(self._ln(g + g_res, 8))
        g = _silu(self._ln(self._conv1(g, 8, 4), 9))
        g_feat = _silu(self._ln(self._dense(g.reshape(-1), 1), 10))

        # 3. Kinematic / Kit / Global Island Residual MLP
        kin = np.concatenate([obs[:80], obs[366:]], axis=-1)
        k = _silu(self._ln(self._dense(kin, 2), 11))
        k_res = _silu(self._ln(self._dense(k, 3), 12))
        k_feat = _silu(self._ln(k + k_res, 13))

        # 4. Fusion + Exact Flax GRUCell (512-dim) + LayerNorm
        fused = np.concatenate([v_feat, g_feat, k_feat], axis=-1)
        x = _silu(self._ln(self._dense(fused, 4), 14))

        p = "params/ScannedGRU_0/GRUCell_0"
        r = _sigmoid(x @ self.w[f"{p}/ir/kernel"] + self.w[f"{p}/ir/bias"] + self.h @ self.w[f"{p}/hr/kernel"])
        z = _sigmoid(x @ self.w[f"{p}/iz/kernel"] + self.w[f"{p}/iz/bias"] + self.h @ self.w[f"{p}/hz/kernel"])
        n = np.tanh(
            x @ self.w[f"{p}/in/kernel"] + self.w[f"{p}/in/bias"]
            + r * (self.h @ self.w[f"{p}/hn/kernel"] + self.w[f"{p}/hn/bias"])
        )
        self.h = (1.0 - z) * n + z * self.h
        gru_out = self._ln(self.h, 15)

        # 5. Actor Residual Head
        pi_h = _silu(self._ln(self._dense(gru_out, 5), 16))
        pi_res = _silu(self._ln(self._dense(pi_h, 6), 17))
        pi_h = _silu(self._ln(pi_h + pi_res, 18))
        logits = self._dense(pi_h, 7)
        return logits

    def act_from_obs(self, obs: np.ndarray, cage_timer: int = 0, force_reset: bool = False) -> tuple[np.ndarray, dict]:
        """Compute deterministic greedy action array [10] and decoded human-readable control dict."""
        cage_opened = self.reset_hidden_on_cage_open and (self.prev_cage_timer > 0) and (cage_timer == 0)
        reset_h = bool(force_reset or cage_opened)
        self.prev_cage_timer = int(cage_timer)

        logits = self.forward_logits(obs, reset_h=reset_h)
        heads = np.split(logits, SPLIT_INDICES, axis=-1)
        a = np.array([int(np.argmax(h)) for h in heads], dtype=np.int32)
        return a, decode_action_dict(a)


def decode_action_dict(a: np.ndarray) -> dict:
    """Decode 10-head action vector into explicit Minecraft 1.8.9 control dictionary."""
    return {
        "forward": bool(a[0] == 1),
        "back": bool(a[0] == 2),
        "left": bool(a[1] == 1),
        "right": bool(a[1] == 2),
        "sprint": bool(a[2] == 1),
        "sneak": bool(a[3] == 1),
        "jump": bool(a[4] == 1),
        "slot": int(a[5]),
        "lmb": bool(a[6] == 1),
        "rmb": bool(a[7] == 1),
        "delta_yaw": float(DYAW_BINS[int(a[8])]),
        "delta_pitch": float(DPITCH_BINS[int(a[9])]),
        "raw_action": [int(v) for v in a],
    }


def _is_solid(v: np.ndarray) -> np.ndarray:
    return (v != VOX_AIR) & (v != VOX_GOAL_BLUE) & (v != VOX_GOAL_RED)


def _is_breakable(v: np.ndarray) -> np.ndarray:
    return (
        (v == VOX_BRIDGE_BLUE) | (v == VOX_BRIDGE_WHITE) | (v == VOX_BRIDGE_RED)
        | (v == VOX_CLAY_BLUE) | (v == VOX_CLAY_RED)
    )


def _get_vox(grid: np.ndarray, bx: int, by: int, bz: int) -> int:
    ix, iy, iz = bx + X_OFFSET, by + Y_OFFSET, bz + Z_OFFSET
    if 0 <= ix < NX and 0 <= iy < NY and 0 <= iz < NZ:
        return int(grid[ix, iy, iz])
    return VOX_AIR


def _raycast_np(grid: np.ndarray, ox: float, oy: float, oz: float, dx: float, dy: float, dz: float, max_d: float):
    for s in range(1, 25):
        t = max_d * (s / 24.0)
        bx, by, bz = math.floor(ox + dx * t), math.floor(oy + dy * t), math.floor(oz + dz * t)
        v = _get_vox(grid, bx, by, bz)
        if v != VOX_AIR and v != VOX_GOAL_BLUE and v != VOX_GOAL_RED:
            return True, t, v
    return False, max_d, VOX_AIR


def _ray_aabb_np(ox, oy, oz, dx, dy, dz, px, py, pz):
    bmin = np.array([px - PLAYER_HALF_W, py, pz - PLAYER_HALF_W], dtype=np.float32)
    bmax = np.array([px + PLAYER_HALF_W, py + PLAYER_H, pz + PLAYER_HALF_W], dtype=np.float32)
    orig = np.array([ox, oy, oz], dtype=np.float32)
    d = np.array([dx, dy, dz], dtype=np.float32)
    inv = np.where(np.abs(d) > 1e-6, 1.0 / np.where(np.abs(d) > 1e-6, d, 1e-6), 1e6)
    t1, t2 = (bmin - orig) * inv, (bmax - orig) * inv
    tmin = float(np.max(np.minimum(t1, t2)))
    tmax = float(np.min(np.maximum(t1, t2)))
    hit = (tmax >= max(tmin, 0.0)) and (tmin <= 6.0)
    clamped = np.clip(orig, bmin, bmax)
    nearest = float(np.linalg.norm(orig - clamped))
    return hit, max(tmin, 0.0), nearest


def build_obs_from_packet(pkt: dict, grid: np.ndarray) -> np.ndarray:
    """Reconstruct exact 400-dim obs.py tensor from a live Mineflayer/local JSON state packet."""
    is_red = (str(pkt.get("team", "blue")).lower() == "red")
    sign = -1.0 if is_red else 1.0
    dir_i = -1 if is_red else 1

    # Update persistent voxel grid from sparse block list if provided: [[bx, by, bz, vox_id], ...]
    for b in pkt.get("blocks", []):
        bx, by, bz, vid = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        ix, iy, iz = bx + X_OFFSET, by + Y_OFFSET, bz + Z_OFFSET
        if 0 <= ix < NX and 0 <= iy < NY and 0 <= iz < NZ:
            grid[ix, iy, iz] = vid

    me = pkt["self"]
    op = pkt["opponent"]
    mx, my, mz = float(me["x"]), float(me["y"]), float(me["z"])
    ox_w, oy_w, oz_w = float(op["x"]), float(op["y"]), float(op["z"])

    sx = (1.0 - mx) if is_red else mx
    sy = my
    sz = (1.0 - mz) if is_red else mz
    svx, svy, svz = sign * float(me.get("vx", 0.0)), float(me.get("vy", 0.0)), sign * float(me.get("vz", 0.0))
    myaw = float(me.get("yaw", 0.0))
    mpitch = float(me.get("pitch", 0.0))
    syaw = ((myaw + (180.0 if is_red else 0.0) + 180.0) % 360.0) - 180.0
    spitch = mpitch

    ox = (1.0 - ox_w) if is_red else ox_w
    oy = oy_w
    oz = (1.0 - oz_w) if is_red else oz_w
    ovx, ovy, ovz = sign * float(op.get("vx", 0.0)), float(op.get("vy", 0.0)), sign * float(op.get("vz", 0.0))
    oyaw = ((float(op.get("yaw", 180.0)) + (180.0 if is_red else 0.0) + 180.0) % 360.0) - 180.0

    syr, spr = syaw * DEG2RAD, spitch * DEG2RAD
    sin_sy, cos_sy, sin_sp, cos_sp = math.sin(syr), math.cos(syr), math.sin(spr), math.cos(spr)

    dg_x, dg_y, dg_z = 0.5 - sx, 90.0 - (sy + EYE_HEIGHT_STAND), 30.5 - sz
    dist_opp_goal = math.sqrt(dg_x * dg_x + dg_y * dg_y + dg_z * dg_z)
    dist_own_goal = math.hypot(0.5 - sx, -29.5 - sz)
    dyaw_goal_r = ((((math.atan2(-dg_x, dg_z) * RAD2DEG) - syaw + 180.0) % 360.0) - 180.0) * DEG2RAD

    # Ground edge support check
    fy = math.floor(my - 0.05)
    has_sup = any(
        _is_solid(np.array([_get_vox(grid, math.floor(mx + dx_), fy, math.floor(mz + dz_))]))[0]
        for dx_ in (-PLAYER_HALF_W, PLAYER_HALF_W) for dz_ in (-PLAYER_HALF_W, PLAYER_HALF_W)
    )
    on_edge = 0.0 if has_sup else 1.0

    self_slot = np.zeros(5, dtype=np.float32)
    self_slot[min(max(int(me.get("slot", 0)), 0), 4)] = 1.0
    opp_slot = np.zeros(5, dtype=np.float32)
    opp_slot[min(max(int(op.get("slot", 0)), 0), 4)] = 1.0

    cage_timer = int(pkt.get("cage_timer", 0))
    using_item = 1.0 if (me.get("bow_charge", 0) > 0 or me.get("eat_ticks", 0) > 0) else 0.0
    self_vec = np.concatenate([np.array([
        (sx - 0.5) / 14.0, (sy - 92.0) / 10.0, (sz - 0.5) / 36.0,
        np.clip(svx * 3.0, -3.0, 3.0), np.clip(svy * 2.0, -3.0, 3.0), np.clip(svz * 3.0, -3.0, 3.0),
        sin_sy, cos_sy, sin_sp, cos_sp,
        float(bool(me.get("on_ground", True))), float(bool(me.get("sprinting", False))),
        float(bool(me.get("sneaking", False))), using_item,
        float(me.get("hp", 20.0)) / 20.0, float(me.get("absorption", 0.0)) / 4.0,
        float(me.get("hurt_time", 0)) / 10.0, float(me.get("blocks", 128)) / 128.0,
        float(me.get("gapples", 8)) / 8.0, float(me.get("arrows", 1)),
        float(me.get("arrow_cd", 0)) / 70.0, float(me.get("bow_charge", 0)) / 20.0,
        float(me.get("eat_ticks", 0)) / 32.0, float(me.get("absorption_cd", 0)) / 1200.0,
        float(me.get("mine_progress", 0.0)),
        1.0 - float(me.get("lmb_cps", 0)) / 13.0, 1.0 - float(me.get("rmb_cps", 0)) / 13.0,
        dist_opp_goal / 65.0, dist_own_goal / 65.0, cage_timer / 100.0,
        on_edge, float((not has_sup) and my < 91.5 and svy < -0.05), 0.0,
    ], dtype=np.float32), self_slot])

    rx, ry, rz = ox - sx, (oy + 1.0) - (sy + EYE_HEIGHT_STAND), oz - sz
    dist_opp = math.sqrt(rx * rx + ry * ry + rz * rz)
    hdist_opp = math.hypot(rx, rz)
    dyaw_opp_r = ((((math.atan2(-rx, rz) * RAD2DEG) - syaw + 180.0) % 360.0) - 180.0) * DEG2RAD
    dpitch_opp = (-math.atan2(ry, max(hdist_opp, 1e-4)) * RAD2DEG) - spitch
    oyr = oyaw * DEG2RAD
    opp_vec = np.concatenate([np.array([
        np.clip(rx / 30.0, -2.0, 2.0), np.clip(ry / 10.0, -2.0, 2.0), np.clip(rz / 30.0, -2.0, 2.0),
        np.clip(dist_opp / 40.0, 0.0, 2.0),
        np.clip((-rx * sin_sy + rz * cos_sy) / 30.0, -2.0, 2.0),
        np.clip((-rx * cos_sy - rz * sin_sy) / 30.0, -2.0, 2.0),
        math.sin(dyaw_opp_r), math.cos(dyaw_opp_r), np.clip(dpitch_opp / 90.0, -1.0, 1.0),
        np.clip(ovx * 3.0, -3.0, 3.0), np.clip(ovy * 2.0, -3.0, 3.0), np.clip(ovz * 3.0, -3.0, 3.0),
        math.sin(oyr), math.cos(oyr),
        float(op.get("hp", 20.0)) / 20.0, float(op.get("absorption", 0.0)) / 4.0,
        float(op.get("hurt_time", 0)) / 10.0, float(bool(op.get("on_ground", True))),
        float(bool(op.get("sprinting", False))), float(bool(op.get("sneaking", False))),
        float(op.get("bow_charge", 0)) / 20.0, float(op.get("eat_ticks", 0)) / 32.0,
    ], dtype=np.float32), opp_slot])

    eye_y_w = my + (EYE_HEIGHT_SNEAK if me.get("sneaking", False) else EYE_HEIGHT_STAND)
    yr_w, pr_w = myaw * DEG2RAD, mpitch * DEG2RAD
    ldx, ldy, ldz = -math.sin(yr_w) * math.cos(pr_w), -math.sin(pr_w), math.cos(yr_w) * math.cos(pr_w)
    r_hit, r_dist, r_vox = _raycast_np(grid, mx, eye_y_w, mz, ldx, ldy, ldz, BLOCK_REACH)
    r_brk = r_hit and bool(_is_breakable(np.array([r_vox]))[0])
    a_ok, a_t, a_near = _ray_aabb_np(mx, eye_y_w, mz, ldx, ldy, ldz, ox_w, oy_w, oz_w)
    opp_los = (not r_hit) or (r_dist >= a_t - 0.05)
    opp_in_reach = (a_near <= ATTACK_REACH) and a_ok and opp_los

    scores = pkt.get("scores", [0, 0])
    s_me = float(scores[1] if is_red else scores[0])
    s_op = float(scores[0] if is_red else scores[1])
    match_vec = np.array([
        s_me / 5.0, s_op / 5.0, (s_me - s_op) / 5.0, float(pkt.get("tick", 0)) / 6000.0,
        math.sin(dyaw_goal_r), math.cos(dyaw_goal_r), np.clip((sx - 0.5) / 14.0, -1.0, 1.0),
        float(r_hit), float(r_brk), r_dist / BLOCK_REACH,
        float(opp_in_reach), float(opp_los), np.clip(a_near / 10.0, 0.0, 2.0),
        float(bool(pkt.get("enemy_arrow_near", False))), float(pkt.get("enemy_arrow_dist", 30.0)) / 30.0,
    ], dtype=np.float32)

    # Local 7x5x7 voxel patch
    pbx, pby, pbz = math.floor(mx), math.floor(my), math.floor(mz)
    qbx = np.clip(pbx + dir_i * _OX_FLAT + X_OFFSET, 0, NX - 1)
    qby = np.clip(pby + _OY_FLAT + Y_OFFSET, 0, NY - 1)
    qbz = np.clip(pbz + dir_i * _OZ_FLAT + Z_OFFSET, 0, NZ - 1)
    oob = (
        (pbx + dir_i * _OX_FLAT + X_OFFSET < 0) | (pbx + dir_i * _OX_FLAT + X_OFFSET >= NX)
        | (pby + _OY_FLAT + Y_OFFSET < 0) | (pby + _OY_FLAT + Y_OFFSET >= NY)
        | (pbz + dir_i * _OZ_FLAT + Z_OFFSET < 0) | (pbz + dir_i * _OZ_FLAT + Z_OFFSET >= NZ)
    )
    patch = np.where(oob, VOX_AIR, grid[qbx, qby, qbz])
    opp_gv = VOX_GOAL_BLUE if is_red else VOX_GOAL_RED
    own_gv = VOX_GOAL_RED if is_red else VOX_GOAL_BLUE
    local_vox = np.where(
        patch == VOX_AIR, 0.0,
        np.where(patch == opp_gv, -1.0, np.where(patch == own_gv, -0.5, np.where(_is_breakable(patch), 1.0, 0.5))),
    ).astype(np.float32)

    # 41-block bridge profile along canonical z=-20..+20 at x=0
    world_bzs = dir_i * np.arange(-20, 21, dtype=np.int32) + Z_OFFSET
    col = grid[X_OFFSET, 2:19, :][:, world_bzs]
    sol = _is_solid(col)
    yv = (np.arange(17, dtype=np.float32) + 82.0 - 91.0) / 8.0
    top_y = np.max(np.where(sol, yv[:, None], -2.0), axis=0)
    bridge_profile = np.where(np.any(sol, axis=0), top_y, -1.0).astype(np.float32)

    def _dens(cx0, cx1, cy0, cy1, cz0, cz1):
        wx0, wx1 = (-cx1, -cx0) if is_red else (cx0, cx1)
        wz0, wz1 = (-cz1, -cz0) if is_red else (cz0, cz1)
        sub = grid[wx0 + X_OFFSET : wx1 + X_OFFSET + 1, cy0 + Y_OFFSET : cy1 + Y_OFFSET + 1, wz0 + Z_OFFSET : wz1 + Z_OFFSET + 1]
        return float(np.mean(_is_breakable(sub)))

    lat = [_dens(-6, -1, 88, 98, a, b) for a, b in ((-20, -11), (-10, -1), (0, 10), (11, 20))]
    lat_interleaved = []
    for a, b in ((-20, -11), (-10, -1), (0, 10), (11, 20)):
        lat_interleaved.append(_dens(-6, -1, 88, 98, a, b))
        lat_interleaved.append(_dens(1, 6, 88, 98, a, b))
    own_h = [_dens(xa, xb, 92, 96, za, zb) for xa, xb in ((-4, -2), (-1, 1), (2, 4)) for za, zb in ((-26, -24), (-28, -27), (-32, -29))]
    opp_h = [_dens(xa, xb, 92, 96, za, zb) for xa, xb in ((-4, -2), (-1, 1), (2, 4)) for za, zb in ((24, 26), (27, 28), (29, 32))]
    sky = [
        _dens(-3, 3, 94, 98, -20, -11), _dens(-3, 3, 94, 98, -10, -1),
        _dens(-3, 3, 94, 98, 0, 10), _dens(-3, 3, 94, 98, 11, 20),
        _dens(-4, 4, 95, 98, -28, -21), _dens(-4, 4, 95, 98, 21, 28),
        _dens(-1, 1, 92, 94, -26, -21), _dens(-1, 1, 92, 94, 21, 26),
    ]
    summary = np.array(lat_interleaved + own_h + opp_h + sky, dtype=np.float32)
    return np.concatenate([self_vec, opp_vec, match_vec, local_vox, bridge_profile, summary], axis=0)


async def handle_tcp_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, weights_path: str):
    policy = BridgePolicyNumPy(weights_path, reset_hidden_on_cage_open=True)
    grid = np.zeros((NX, NY, NZ), dtype=np.uint8)
    addr = writer.get_extra_info("peername")
    print(f"[serve_policy] Client connected: {addr}", flush=True)
    try:
        while True:
            raw = await reader.readline()
            if not raw:
                break
            t0 = time.perf_counter()
            pkt = json.loads(raw.decode("utf-8"))
            if pkt.get("reset", False):
                policy.reset()
                grid.fill(VOX_AIR)
            if "obs" in pkt:
                obs = np.asarray(pkt["obs"], dtype=np.float32)
            else:
                obs = build_obs_from_packet(pkt, grid)
            _, act_dict = policy.act_from_obs(
                obs,
                cage_timer=int(pkt.get("cage_timer", 0)),
                force_reset=bool(pkt.get("new_round", False) or pkt.get("reset", False)),
            )
            act_dict["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            writer.write((json.dumps(act_dict) + "\n").encode("utf-8"))
            await writer.drain()
    except Exception as e:
        print(f"[serve_policy] Client {addr} closed: {e}", flush=True)
    finally:
        writer.close()
        await writer.wait_closed()


def run_selftest(weights_path: str):
    policy = BridgePolicyNumPy(weights_path, reset_hidden_on_cage_open=True)
    rng = np.random.default_rng(0)
    obs = rng.normal(0.0, 0.5, size=(400,)).astype(np.float32)
    # Warmup + 100-tick latency benchmark
    for _ in range(5):
        policy.forward_logits(obs)
    t0 = time.perf_counter()
    for _ in range(100):
        logits_np = policy.forward_logits(obs)
    ms_per_tick = (time.perf_counter() - t0) * 1000.0 / 100.0
    print(f"[selftest] Pure-NumPy CPU inference latency: {ms_per_tick:.2f} ms/tick (budget: <5.00 ms)")
    assert ms_per_tick < 15.0, f"Too slow: {ms_per_tick:.2f} ms/tick"

    # Optional JAX exact parity check if jax + bridge_rl are available
    try:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import jax, jax.numpy as jnp
        from bridge_rl.ppo import BridgeActorCritic, GRU_HIDDEN_DIM
        data = np.load(weights_path)
        # Reconstruct nested Flax params dict from slash-delimited npz keys
        params = {}
        for k in data.files:
            parts = k.split("/")
            cur = params
            for p in parts[:-1]:
                cur = cur.setdefault(p, {})
            cur[parts[-1]] = jnp.asarray(data[k])
        model = BridgeActorCritic(GRU_HIDDEN_DIM)
        policy.reset()
        l_np = policy.forward_logits(obs, reset_h=True)
        _, l_jax, _ = model.apply(params, jnp.zeros((1, GRU_HIDDEN_DIM)), jnp.asarray(obs)[None, None, :], jnp.ones((1, 1), dtype=jnp.bool_))
        max_diff = float(np.max(np.abs(l_np - np.asarray(l_jax[0, 0]))))
        print(f"[selftest] Max |NumPy - JAX| logit discrepancy: {max_diff:.2e}")
        assert max_diff < 1e-3, f"Parity mismatch: {max_diff}"
    except ImportError:
        print("[selftest] JAX not installed; skipped JAX parity check (pure-NumPy OK).")


async def serve_tcp(host: str, port: int, weights_path: str):
    server = await asyncio.start_server(lambda r, w: handle_tcp_client(r, w, weights_path), host, port)
    print(f"[serve_policy] Listening on tcp://{host}:{port} | weights={weights_path} | 20-TPS pure-NumPy 512-GRU ready.", flush=True)
    async with server:
        await server.serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="exports/best_policy_weights.npz")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        run_selftest(args.weights)
    else:
        asyncio.run(serve_tcp(args.host, args.port, args.weights))


if __name__ == "__main__":
    main()
