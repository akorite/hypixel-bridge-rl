"""Pure-JAX Recurrent (GRU) PPO, Self-Play League, Behavior Cloning, and Emergent-Tech Evaluator."""

from typing import NamedTuple, Sequence
import functools
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

from bridge_rl.constants import (
    ACTION_DIMS, TOTAL_ACTION_LOGITS, GOALS_TO_WIN, MAX_MATCH_TICKS,
    SLOT_BLOCKS,
)
from bridge_rl.env import BridgeState, StepMetrics, reset_match, reset_solo_drill, step_env
from bridge_rl.obs import get_obs, OBS_DIM
from bridge_rl.bots import (
    killaura_bot_action, sweat_bot_action, hybrid_cheat_bot_action,
    drill3_target_bot_action, ninja_speed_bridge_action,
)

# Cumulative split indices for the 10 multi-discrete action heads
_SPLIT_INDICES = tuple(np.cumsum(ACTION_DIMS[:-1]).tolist())
GRU_HIDDEN_DIM = 512


class ScannedGRU(nn.Module):
    """GRU cell with episode-done hidden-state reset scanned over time [T, B, D]."""
    hidden_dim: int = GRU_HIDDEN_DIM

    @nn.compact
    def __call__(self, carry: jnp.ndarray, inputs: tuple[jnp.ndarray, jnp.ndarray]):
        # carry: [B, H], inputs: (x: [T, B, D], resets: [T, B] bool)
        x_seq, resets_seq = inputs
        gru_cell = nn.GRUCell(features=self.hidden_dim)

        def step_fn(cell, h, inp):
            x, rst = inp
            h = jnp.where(rst[:, None], jnp.zeros_like(h), h)
            h_new, y = cell(h, x)
            return h_new, y

        scan = nn.scan(
            step_fn,
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=0,
            out_axes=0,
        )
        return scan(gru_cell, carry, (x_seq, resets_seq))


class BridgeActorCritic(nn.Module):
    """A100-Scale Spatial-Recurrent Actor-Critic for Hypixel 1.8.9 The Bridge:
    - Residual 3D Conv encoder over local persistent (7x5x7) egocentric voxel grid
    - Residual 1D Conv encoder over global persistent (41,) bridge centerline profile
    - Residual MLP encoder over self/opponent kinematics, kit, cooldowns & global island/hippo summaries
    - 512-dim GRU with LayerNorm
    - Separate Actor & Critic Residual Heads for 10-head factorized multi-discrete actions
    """
    hidden_dim: int = GRU_HIDDEN_DIM

    @nn.compact
    def __call__(self, h: jnp.ndarray, obs: jnp.ndarray, dones: jnp.ndarray):
        """Forward pass over sequence [T, B, OBS_DIM] and resets [T, B].

        Returns:
            h_new: [B, H]
            logits: [T, B, TOTAL_ACTION_LOGITS]
            values: [T, B]
        """
        T_len, B_len, _ = obs.shape
        ortho_h = nn.initializers.orthogonal(np.sqrt(2.0))
        ortho_pi = nn.initializers.orthogonal(0.01)
        ortho_v = nn.initializers.orthogonal(1.0)
        zeros = nn.initializers.constant(0.0)

        flat_obs = obs.reshape((T_len * B_len, OBS_DIM))

        # 1. Local Spatial 2D-Height-Channel Residual Conv Encoder over egocentric 7x5x7 persistent voxel grid (obs[80:325])
        # Treating the 5 vertical Minecraft height slices (dy in [-2..+2]) as input channels preserves exact height semantics
        # while running 5-10x faster on A100 Tensor Cores than 3D cuDNN convolutions!
        vox_3d = flat_obs[:, 80:325].reshape((T_len * B_len, 7, 5, 7))
        vox = jnp.transpose(vox_3d, (0, 1, 3, 2))  # (N, dx=7, dz=7, dy_ch=5)
        v = nn.silu(nn.LayerNorm()(nn.Conv(32, kernel_size=(3, 3), padding="SAME")(vox)))
        v_res = nn.silu(nn.LayerNorm()(nn.Conv(32, kernel_size=(3, 3), padding="SAME")(v)))
        v_res = nn.Conv(32, kernel_size=(3, 3), padding="SAME")(v_res)
        v = nn.silu(nn.LayerNorm()(v + v_res))
        v = nn.silu(nn.LayerNorm()(nn.Conv(48, kernel_size=(3, 3), strides=(2, 2), padding="SAME")(v)))  # (N, 4, 4, 48)
        v_down = nn.silu(nn.LayerNorm()(nn.Conv(48, kernel_size=(2, 2), strides=(2, 2), padding="SAME")(v)))  # (N, 2, 2, 48)
        v_mean = jnp.mean(v, axis=(1, 2))
        v_max = jnp.max(v, axis=(1, 2))
        v_feat = jnp.concatenate([v_down.reshape((T_len * B_len, -1)), v_mean, v_max], axis=-1)
        v_feat = nn.silu(nn.LayerNorm()(nn.Dense(160, kernel_init=ortho_h, bias_init=zeros)(v_feat)))

        # 2. Global 1D Residual Conv Encoder over persistent bridge height profile (obs[325:366], len 41)
        bprof = flat_obs[:, 325:366].reshape((T_len * B_len, 41, 1))
        g = nn.silu(nn.LayerNorm()(nn.Conv(24, kernel_size=(5,), padding="SAME")(bprof)))
        g_res = nn.silu(nn.LayerNorm()(nn.Conv(24, kernel_size=(5,), padding="SAME")(g)))
        g_res = nn.Conv(24, kernel_size=(5,), padding="SAME")(g_res)
        g = nn.silu(nn.LayerNorm()(g + g_res))
        g = nn.silu(nn.LayerNorm()(nn.Conv(32, kernel_size=(5,), strides=(4,), padding="SAME")(g)))
        g_feat = nn.silu(nn.LayerNorm()(nn.Dense(96, kernel_init=ortho_h, bias_init=zeros)(g.reshape((T_len * B_len, -1)))))

        # 3. Kinematic / Kit / Match / Global Island Residual Encoder (80 + 34 = 114 dims)
        kin_in = jnp.concatenate([flat_obs[:, :80], flat_obs[:, 366:]], axis=-1)
        k = nn.silu(nn.LayerNorm()(nn.Dense(256, kernel_init=ortho_h, bias_init=zeros)(kin_in)))
        k_res = nn.silu(nn.LayerNorm()(nn.Dense(256, kernel_init=ortho_h, bias_init=zeros)(k)))
        k_feat = nn.silu(nn.LayerNorm()(k + k_res))

        # 4. Fusion -> 512-dim GRU with LayerNorm
        fused = jnp.concatenate([v_feat, g_feat, k_feat], axis=-1)  # 512 dims
        x = nn.silu(nn.LayerNorm()(nn.Dense(self.hidden_dim, kernel_init=ortho_h, bias_init=zeros)(fused)))
        x = x.reshape((T_len, B_len, self.hidden_dim))

        h_new, gru_out = ScannedGRU(self.hidden_dim)(h, (x, dones))
        gru_out = nn.LayerNorm()(gru_out)

        # 5. Separate Actor Residual Head
        pi_h = nn.silu(nn.LayerNorm()(nn.Dense(256, kernel_init=ortho_h, bias_init=zeros)(gru_out)))
        pi_res = nn.silu(nn.LayerNorm()(nn.Dense(256, kernel_init=ortho_h, bias_init=zeros)(pi_h)))
        pi_h = nn.silu(nn.LayerNorm()(pi_h + pi_res))
        logits = nn.Dense(TOTAL_ACTION_LOGITS, kernel_init=ortho_pi, bias_init=zeros)(pi_h)

        # 6. Separate Critic Residual Head
        v_h = nn.silu(nn.LayerNorm()(nn.Dense(256, kernel_init=ortho_h, bias_init=zeros)(gru_out)))
        v_res = nn.silu(nn.LayerNorm()(nn.Dense(256, kernel_init=ortho_h, bias_init=zeros)(v_h)))
        v_h = nn.silu(nn.LayerNorm()(v_h + v_res))
        values = nn.Dense(1, kernel_init=ortho_v, bias_init=zeros)(v_h)[..., 0]
        return h_new, logits, values


def split_logits(logits: jnp.ndarray) -> list[jnp.ndarray]:
    """Split [..., 41] flat logits into 10 per-head logit tensors."""
    return jnp.split(logits, _SPLIT_INDICES, axis=-1)


def sample_actions_and_logp(rng: jax.Array, logits: jnp.ndarray):
    """Sample multi-discrete actions int32[..., 10] and return (actions, log_prob, entropy)."""
    heads = split_logits(logits)
    keys = jax.random.split(rng, len(heads))
    acts = []
    total_lp = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
    total_ent = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
    for k, h_log in zip(keys, heads):
        log_p = jax.nn.log_softmax(h_log, axis=-1)
        p = jnp.exp(log_p)
        a = jax.random.categorical(k, h_log, axis=-1).astype(jnp.int32)
        lp = jnp.take_along_axis(log_p, a[..., None], axis=-1)[..., 0]
        ent = -jnp.sum(p * log_p, axis=-1)
        acts.append(a)
        total_lp = total_lp + lp
        total_ent = total_ent + ent
    return jnp.stack(acts, axis=-1), total_lp, total_ent


def greedy_actions(logits: jnp.ndarray) -> jnp.ndarray:
    """Deterministic argmax actions int32[..., 10]."""
    heads = split_logits(logits)
    return jnp.stack([jnp.argmax(h, axis=-1).astype(jnp.int32) for h in heads], axis=-1)


def logp_and_entropy(logits: jnp.ndarray, actions: jnp.ndarray):
    """Evaluate log_prob and entropy of given actions int32[..., 10]."""
    heads = split_logits(logits)
    total_lp = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
    total_ent = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
    for i, h_log in enumerate(heads):
        log_p = jax.nn.log_softmax(h_log, axis=-1)
        p = jnp.exp(log_p)
        a = actions[..., i]
        lp = jnp.take_along_axis(log_p, a[..., None], axis=-1)[..., 0]
        ent = -jnp.sum(p * log_p, axis=-1)
        total_lp = total_lp + lp
        total_ent = total_ent + ent
    return total_lp, total_ent


def kl_between_logits(logits: jnp.ndarray, ref_logits: jnp.ndarray) -> jnp.ndarray:
    """Factorized KL(pi || pi_ref) summed across all 10 multi-discrete action heads."""
    heads = split_logits(logits)
    ref_heads = split_logits(ref_logits)
    total_kl = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
    for h_log, r_log in zip(heads, ref_heads):
        log_p = jax.nn.log_softmax(h_log, axis=-1)
        log_q = jax.nn.log_softmax(r_log, axis=-1)
        p = jnp.exp(log_p)
        total_kl = total_kl + jnp.sum(p * (log_p - log_q), axis=-1)
    return total_kl


def init_policy(rng: jax.Array, lr: float = 3e-4, total_updates: int = 1000, max_grad_norm: float = 0.5):
    """Initialize BridgeActorCritic params and Adam + cosine-decay schedule optimizer state."""
    model = BridgeActorCritic(GRU_HIDDEN_DIM)
    h0 = jnp.zeros((1, GRU_HIDDEN_DIM), dtype=jnp.float32)
    obs0 = jnp.zeros((1, 1, OBS_DIM), dtype=jnp.float32)
    d0 = jnp.zeros((1, 1), dtype=jnp.bool_)
    params = model.init(rng, h0, obs0, d0)

    schedule = optax.cosine_decay_schedule(
        init_value=lr,
        decay_steps=max(total_updates, 1),
        alpha=0.1,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(learning_rate=schedule, eps=1e-5),
    )
    opt_state = tx.init(params)
    return model, params, tx, opt_state


class Transition(NamedTuple):
    obs: jnp.ndarray        # [T, B, OBS_DIM]
    done: jnp.ndarray       # [T, B] bool (reset flag BEFORE this step)
    action: jnp.ndarray     # [T, B, 10]
    log_prob: jnp.ndarray   # [T, B]
    value: jnp.ndarray      # [T, B]
    reward: jnp.ndarray     # [T, B]
    next_done: jnp.ndarray  # [T, B] bool (terminal AFTER this step)


def compute_gae(
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    next_dones: jnp.ndarray,
    last_val: jnp.ndarray,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
):
    """Vectorized Generalized Advantage Estimation over [T, B]."""
    def body(carry, inp):
        gae, next_v = carry
        rew, val, ndone = inp
        mask = 1.0 - ndone.astype(jnp.float32)
        delta = rew + gamma * next_v * mask - val
        gae = delta + gamma * gae_lambda * mask * gae
        return (gae, val), gae

    _, adv = jax.lax.scan(
        body,
        (jnp.zeros_like(last_val), last_val),
        (rewards, values, next_dones),
        reverse=True,
    )
    targets = adv + values
    return adv, targets


def make_ppo_update_fn(
    model: BridgeActorCritic,
    tx: optax.GradientTransformation,
    num_minibatches: int = 8,
    update_epochs: int = 4,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0012,
    use_bc_kl: bool = False,
):
    """Build JIT-compiled recurrent PPO update function operating on [T, B] rollouts,
    with optional annealed KL penalty to a frozen BC reference policy (Arm C).
    """

    @jax.jit
    def update_step(
        params,
        opt_state,
        h_init: jnp.ndarray,
        traj: Transition,
        last_val: jnp.ndarray,
        rng: jax.Array,
        bc_params=None,
        bc_kl_coef: jnp.ndarray = jnp.float32(0.0),
    ):
        adv, targets = compute_gae(traj.reward, traj.value, traj.next_done, last_val)
        B = traj.obs.shape[1]
        mb_size = B // num_minibatches

        def epoch_fn(carry, _):
            p, o, key = carry
            key, k_perm = jax.random.split(key)
            perm = jax.random.permutation(k_perm, B)

            def mb_fn(mb_carry, mb_idx):
                p_, o_ = mb_carry
                idx = jax.lax.dynamic_slice(perm, (mb_idx * mb_size,), (mb_size,))
                mb_h = h_init[idx]
                mb_obs = traj.obs[:, idx]
                mb_done = traj.done[:, idx]
                mb_act = traj.action[:, idx]
                mb_old_lp = traj.log_prob[:, idx]
                mb_old_v = traj.value[:, idx]
                mb_adv = adv[:, idx]
                mb_tgt = targets[:, idx]
                mb_adv_norm = (mb_adv - jnp.mean(mb_adv)) / (jnp.std(mb_adv) + 1e-8)

                if use_bc_kl:
                    _, bc_logits, _ = model.apply(bc_params, mb_h, mb_obs, mb_done)
                    bc_logits = jax.lax.stop_gradient(bc_logits)
                else:
                    bc_logits = None

                def loss_fn(par):
                    _, logits, vals = model.apply(par, mb_h, mb_obs, mb_done)
                    new_lp, ent = logp_and_entropy(logits, mb_act)
                    log_ratio = new_lp - mb_old_lp
                    ratio = jnp.exp(jnp.clip(log_ratio, -10.0, 10.0))

                    pg1 = -mb_adv_norm * ratio
                    pg2 = -mb_adv_norm * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

                    v_clip = mb_old_v + jnp.clip(vals - mb_old_v, -clip_eps, clip_eps)
                    vf_loss = 0.5 * jnp.mean(jnp.maximum((vals - mb_tgt) ** 2, (v_clip - mb_tgt) ** 2))
                    ent_loss = jnp.mean(ent)

                    bc_kl = jnp.mean(kl_between_logits(logits, bc_logits)) if use_bc_kl else jnp.float32(0.0)
                    total_loss = pg_loss + vf_coef * vf_loss - ent_coef * ent_loss + bc_kl_coef * bc_kl
                    approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
                    return total_loss, (pg_loss, vf_loss, ent_loss, approx_kl)

                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(p_)
                updates, o_next = tx.update(grads, o_, p_)
                p_next = optax.apply_updates(p_, updates)
                return (p_next, o_next), aux

            (p_new, o_new), mb_aux = jax.lax.scan(mb_fn, (p, o), jnp.arange(num_minibatches))
            return (p_new, o_new, key), jax.tree.map(jnp.mean, mb_aux)

        (params_new, opt_new, _), ep_aux = jax.lax.scan(
            epoch_fn, (params, opt_state, rng), None, length=update_epochs
        )
        pg_l, vf_l, ent_l, kl = jax.tree.map(jnp.mean, ep_aux)
        return params_new, opt_new, {"pg_loss": pg_l, "vf_loss": vf_l, "entropy": ent_l, "kl": kl}

    return update_step


def compute_stage1_reward(state: BridgeState, next_state: BridgeState, m: StepMetrics) -> jnp.ndarray:
    """Task-level Stage 1 progressive curriculum reward for Player 0 (zero angle hacks)."""
    d = state.drill_mode
    # Drill 0: Progressive Speed-Bridge (3 -> 6 -> 12 -> 20 blocks), rewarding completion + horizontal b/s
    gap_f = state.gap_len.astype(jnp.float32)
    sec_elapsed = jnp.maximum(next_state.tick.astype(jnp.float32) / 20.0, 0.4)
    bps_achieved = jnp.minimum(gap_f / sec_elapsed, 5.0)
    r0 = (
        0.35 * m.delta_progress[0]
        + 0.25 * m.void_block_placed[0].astype(jnp.float32)
        + (8.0 + 2.5 * bps_achieved) * m.goal_scored[0].astype(jnp.float32)
        - 2.0 * m.died[0].astype(jnp.float32)
        - 0.005
    )
    # Drill 1: Overhead Bypass / Staircase Drill (blocked mid + active opponent; reward quick goal via staircase/side-bridge!)
    elev_bonus = jnp.where(next_state.players.y[0] >= 94.0, 0.02, 0.0)
    r1 = (
        0.20 * m.delta_progress[0]
        + 0.12 * m.block_placed[0].astype(jnp.float32)
        + elev_bonus
        + 6.0 * m.goal_scored[0].astype(jnp.float32)
        + 3.0 * m.staircase_bypass_goal[0].astype(jnp.float32)
        - 2.0 * m.died[0].astype(jnp.float32)
        - 0.005
    )
    # Drill 2: Block-Stop & Side-Wall Void-Clutch Drill
    r2 = (
        0.5 * m.block_placed[0].astype(jnp.float32)
        + 6.0 * m.side_wall_clutch_save[0].astype(jnp.float32)
        + 4.0 * m.clutch_save[0].astype(jnp.float32)
        + 5.0 * m.block_stop[0].astype(jnp.float32)
        - 2.0 * m.died[0].astype(jnp.float32)
    )
    # Drill 3: Gap-Clear (5-block mined bridge gap) & Wall-Break (2-thick terracotta hippo) -> score
    r3 = (
        0.85 * m.pickaxe_break[0].astype(jnp.float32)
        + 0.30 * m.void_block_placed[0].astype(jnp.float32)
        + 0.22 * m.delta_progress[0]
        + 6.0 * m.goal_scored[0].astype(jnp.float32)
        - 1.8 * m.died[0].astype(jnp.float32)
        - 0.004
    )
    return jnp.where(d == 0, r0, jnp.where(d == 1, r1, jnp.where(d == 2, r2, r3)))


def compute_stage2_reward(
    next_state: BridgeState,
    m: StepMetrics,
    p_idx: int,
    shaping_weight: jnp.ndarray,
    sparse_only: bool = False,
) -> jnp.ndarray:
    """Full 5-goal Hypixel The Bridge reward (sparse goal/win + annealed dense shaping)."""
    opp = 1 - p_idx
    sparse = (
        1.0 * m.goal_scored[p_idx].astype(jnp.float32)
        - 1.0 * m.goal_scored[opp].astype(jnp.float32)
        + 2.0 * (next_state.done & (next_state.winner == p_idx)).astype(jnp.float32)
        - 2.0 * (next_state.done & (next_state.winner == opp)).astype(jnp.float32)
    )
    if sparse_only:
        return sparse

    dense = (
        0.08 * m.delta_progress[p_idx]
        + 0.45 * m.void_kill[p_idx].astype(jnp.float32)
        + 0.25 * m.melee_kill[p_idx].astype(jnp.float32)
        + 0.12 * m.melee_hit[p_idx].astype(jnp.float32)
        + 0.15 * m.sprint_melee_hit[p_idx].astype(jnp.float32)
        + 0.25 * m.arrow_hit[p_idx].astype(jnp.float32)
        + 0.30 * m.clutch_save[p_idx].astype(jnp.float32)
        + 0.06 * m.hippo_block_placed[p_idx].astype(jnp.float32)
        + 0.08 * m.pickaxe_break[p_idx].astype(jnp.float32)
        + 0.10 * m.gapple_effective[p_idx].astype(jnp.float32)
        - 0.25 * m.died[p_idx].astype(jnp.float32)
    )
    return sparse + shaping_weight * dense


def make_evaluator(
    model: BridgeActorCritic,
    num_matches: int = 64,
    eval_max_ticks: int = 6000,
    eval_cage_ticks: int = 20,
    reset_hidden_on_cage_open: bool = True,
):
    """Build JIT-compiled deterministic evaluator vs Uncapped Killaura-Bot, Scripted Sweat-Bot,
    and 20-block Solo Void Bridging Benchmark.
    """

    @functools.partial(jax.jit, static_argnums=(1,))
    def eval_vs_bot(params, bot_kind: str, rng: jax.Array):
        """Evaluate deterministic policy (Player 0) vs bot (Player 1) over num_matches 5-goal matches."""
        states = jax.vmap(lambda _: reset_match(cage_ticks=eval_cage_ticks, max_ticks=eval_max_ticks))(
            jnp.arange(num_matches)
        )
        # Apply symmetric in-cage opening jitter (within the 3x3 spawn cage) so each of the
        # N evaluation matches tests a distinct deterministic trajectory & combat exchange!
        k_x, k_z, k_y = jax.random.split(rng, 3)
        jx = jax.random.uniform(k_x, (num_matches, 2), minval=-0.45, maxval=0.45)
        jz = jax.random.uniform(k_z, (num_matches, 2), minval=-0.45, maxval=0.45)
        jyaw = jax.random.uniform(k_y, (num_matches, 2), minval=-10.0, maxval=10.0)
        states = states._replace(
            players=states.players._replace(
                x=states.players.x + jx,
                z=states.players.z + jz,
                yaw=((states.players.yaw + jyaw + 180.0) % 360.0) - 180.0,
            )
        )
        h0 = jnp.zeros((num_matches, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d0 = jnp.ones((num_matches,), dtype=jnp.bool_)

        # Aggregate emergent tech counters across all matches (per match arrays [num_matches])
        init_acc = {
            "goals": jnp.zeros(num_matches, dtype=jnp.float32),
            "bypass_goals": jnp.zeros(num_matches, dtype=jnp.float32),
            "melee_hits": jnp.zeros(num_matches, dtype=jnp.float32),
            "chained_hits": jnp.zeros(num_matches, dtype=jnp.float32),
            "chained_wtap": jnp.zeros(num_matches, dtype=jnp.float32),
            "void_blocks": jnp.zeros(num_matches, dtype=jnp.float32),
            "hippo_blocks": jnp.zeros(num_matches, dtype=jnp.float32),
            "bridging_ticks": jnp.zeros(num_matches, dtype=jnp.float32),
            "yaw45_ticks": jnp.zeros(num_matches, dtype=jnp.float32),
            "sneak_toggles": jnp.zeros(num_matches, dtype=jnp.float32),
            "clutch_att": jnp.zeros(num_matches, dtype=jnp.float32),
            "clutch_save": jnp.zeros(num_matches, dtype=jnp.float32),
            "side_wall_clutch_saves": jnp.zeros(num_matches, dtype=jnp.float32),
            "block_stops": jnp.zeros(num_matches, dtype=jnp.float32),
            "staircase_bypass_goals": jnp.zeros(num_matches, dtype=jnp.float32),
            "pickaxe_breaks": jnp.zeros(num_matches, dtype=jnp.float32),
            "arrows_fired": jnp.zeros(num_matches, dtype=jnp.float32),
            "arrow_hits": jnp.zeros(num_matches, dtype=jnp.float32),
            "gapples_eaten": jnp.zeros(num_matches, dtype=jnp.float32),
            "gapples_eff": jnp.zeros(num_matches, dtype=jnp.float32),
            "void_kills": jnp.zeros(num_matches, dtype=jnp.float32),
            "total_blocks": jnp.zeros(num_matches, dtype=jnp.float32),
        }

        def step_batch(carry, _):
            st, h, d_prev, acc = carry
            obs_both = jax.vmap(get_obs)(st)  # [B, 2, OBS_DIM]
            obs0 = obs_both[:, 0, :]          # [B, OBS_DIM]

            h_next, logits, _ = model.apply(params, h, obs0[None, :, :], d_prev[None, :])
            a0 = greedy_actions(logits[0])    # [B, 10]

            if bot_kind == "killaura":
                a1, unc1, aim1 = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
            elif bot_kind == "hybrid":
                a1, unc1, aim1 = jax.vmap(lambda s: hybrid_cheat_bot_action(s, 1))(st)
            else:
                a1, unc1, aim1 = jax.vmap(lambda s: sweat_bot_action(s, 1))(st)

            actions = jnp.stack([a0, a1], axis=1)  # [B, 2, 10]
            unc = jnp.stack([jnp.zeros(num_matches, dtype=jnp.bool_), unc1], axis=1)
            aim = jnp.stack([jnp.zeros((num_matches, 2), dtype=jnp.float32), aim1], axis=1)

            st_next, m = jax.vmap(step_env)(st, actions, unc, aim)
            active = (~st.done).astype(jnp.float32)

            acc_next = {
                "goals": acc["goals"] + active * m.goal_scored[:, 0],
                "bypass_goals": acc["bypass_goals"] + active * m.bypass_goal[:, 0],
                "melee_hits": acc["melee_hits"] + active * m.melee_hit[:, 0],
                "chained_hits": acc["chained_hits"] + active * m.chained_melee_hit[:, 0],
                "chained_wtap": acc["chained_wtap"] + active * m.chained_wtap_hit[:, 0],
                "void_blocks": acc["void_blocks"] + active * m.void_block_placed[:, 0],
                "hippo_blocks": acc["hippo_blocks"] + active * m.hippo_block_placed[:, 0],
                "bridging_ticks": acc["bridging_ticks"] + active * m.bridging_tick[:, 0],
                "yaw45_ticks": acc["yaw45_ticks"] + active * m.yaw_45_tick[:, 0],
                "sneak_toggles": acc["sneak_toggles"] + active * m.sneak_toggle[:, 0],
                "clutch_att": acc["clutch_att"] + active * m.clutch_attempt[:, 0],
                "clutch_save": acc["clutch_save"] + active * m.clutch_save[:, 0],
                "side_wall_clutch_saves": acc["side_wall_clutch_saves"] + active * m.side_wall_clutch_save[:, 0],
                "block_stops": acc["block_stops"] + active * m.block_stop[:, 0],
                "staircase_bypass_goals": acc["staircase_bypass_goals"] + active * m.staircase_bypass_goal[:, 0],
                "pickaxe_breaks": acc["pickaxe_breaks"] + active * m.pickaxe_break[:, 0],
                "arrows_fired": acc["arrows_fired"] + active * m.arrow_fired[:, 0],
                "arrow_hits": acc["arrow_hits"] + active * m.arrow_hit[:, 0],
                "gapples_eaten": acc["gapples_eaten"] + active * m.gapple_eaten[:, 0],
                "gapples_eff": acc["gapples_eff"] + active * m.gapple_effective[:, 0],
                "void_kills": acc["void_kills"] + active * m.void_kill[:, 0],
                "total_blocks": acc["total_blocks"] + active * m.block_placed[:, 0],
            }

            st_out = jax.tree.map(lambda a, b: jnp.where(st.done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), st, st_next)
            h_out = jnp.where(st.done[:, None], h, h_next)
            cage_opened = (st.cage_timer > 0) & (st_next.cage_timer == 0)
            d_next = cage_opened if reset_hidden_on_cage_open else jnp.zeros(num_matches, dtype=jnp.bool_)
            return (st_out, h_out, d_next, acc_next), None

        (st_fin, _, _, acc_fin), _ = jax.lax.scan(
            step_batch, (states, h0, d0, init_acc), None, length=eval_max_ticks
        )
        return st_fin.scores, st_fin.winner, st_fin.done, acc_fin

    @jax.jit
    def eval_void_bridging(params, gap_len: jnp.ndarray = jnp.int32(20)):
        """Run 64 deterministic void gap crossings of length gap_len (default 20 blocks) to measure
        exact crossing rate, bridging speed (blocks/sec, zero free-fall drift), 45-deg yaw alignment,
        and sneak-uncrouch oscillation cadence.
        """
        n_b = 64
        keys = jax.random.split(jax.random.PRNGKey(999), n_b)
        gap_arr = jnp.full(n_b, gap_len, dtype=jnp.int32)
        states = jax.vmap(lambda k, g: reset_solo_drill(k, jnp.int32(0), g))(keys, gap_arr)
        # Standardize eval starting pose near edge z=-20.8 facing +Z with tiny symmetric x/yaw jitter
        kx, ky = jax.random.split(jax.random.PRNGKey(1001), 2)
        jx = jax.random.uniform(kx, (n_b,), minval=-0.12, maxval=0.12)
        jy = jax.random.uniform(ky, (n_b,), minval=-8.0, maxval=8.0)
        p0 = states.players._replace(
            x=states.players.x.at[:, 0].set(0.5 + jx),
            z=states.players.z.at[:, 0].set(-20.8),
            yaw=states.players.yaw.at[:, 0].set(jy),
            pitch=states.players.pitch.at[:, 0].set(0.0),
            slot=states.players.slot.at[:, 0].set(SLOT_BLOCKS),
        )
        states = states._replace(players=p0)
        h0 = jnp.zeros((n_b, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d0 = jnp.ones((n_b,), dtype=jnp.bool_)
        z_land_f = -20.0 + gap_len.astype(jnp.float32)

        def step_batch(carry, _):
            st, h, d_prev, cross_tick, fell, v_blocks, b_ticks, y45_ticks, s_togs = carry
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            h_next, logits, _ = model.apply(params, h, obs0[None, :, :], d_prev[None, :])
            a0 = greedy_actions(logits[0])
            a1 = jnp.zeros_like(a0)
            a1 = a1.at[:, 8].set(5).at[:, 9].set(4)
            actions = jnp.stack([a0, a1], axis=1)
            st_next, m = jax.vmap(step_env)(st, actions)

            active = (cross_tick < 0) & (~fell)
            z0 = st_next.players.z[:, 0]
            y0 = st_next.players.y[:, 0]
            og0 = st_next.players.on_ground[:, 0]
            # Count crossing ONLY when safely on/above landing platform height (zero free-fall drift!)
            just_crossed = active & (z0 >= z_land_f + 0.1) & (y0 >= 91.5) & og0
            cross_tick = jnp.where(just_crossed, st_next.tick, cross_tick)
            fell = fell | (active & (y0 < 88.0))

            af = active.astype(jnp.float32)
            v_blocks = v_blocks + af * m.void_block_placed[:, 0]
            b_ticks = b_ticks + af * m.bridging_tick[:, 0]
            y45_ticks = y45_ticks + af * m.yaw_45_tick[:, 0]
            s_togs = s_togs + af * m.sneak_toggle[:, 0]
            return (st_next, h_next, jnp.zeros(n_b, dtype=jnp.bool_), cross_tick, fell, v_blocks, b_ticks, y45_ticks, s_togs), None

        init = (
            states, h0, d0,
            jnp.full(n_b, -1, dtype=jnp.int32),
            jnp.zeros(n_b, dtype=jnp.bool_),
            jnp.zeros(n_b, dtype=jnp.float32),
            jnp.zeros(n_b, dtype=jnp.float32),
            jnp.zeros(n_b, dtype=jnp.float32),
            jnp.zeros(n_b, dtype=jnp.float32),
        )
        (st_e, _, _, c_tick, fell, vb, bt, y45, stog), _ = jax.lax.scan(step_batch, init, None, length=360)
        return c_tick, fell, st_e.players.z[:, 0], vb, bt, y45, stog

    return eval_vs_bot, eval_void_bridging


def summarize_eval_arrays(scores, winners, acc, bridge_out, gap_len: float = 20.0) -> dict:
    """Convert raw GPU eval arrays into clean scalar metrics and per-match arrays."""
    scores_np = np.asarray(scores)
    winners_np = np.asarray(winners)
    wins = (winners_np == 0).astype(np.float64)
    goal_diff = (scores_np[:, 0] - scores_np[:, 1]).astype(np.float64)

    a = {k: np.asarray(v, dtype=np.float64) for k, v in acc.items()}

    # Audited solo void gap bridging speed: ONLY count genuine edge-to-edge crossings (zero free-fall drift!)
    c_tick, fell, end_z, vb, bt, y45, stog = [np.asarray(x) for x in bridge_out]
    min_blocks = max(gap_len - 2.0, 1.0)
    crossed = (c_tick > 0) & (~fell) & (vb >= min_blocks)
    if np.any(crossed):
        solo_bridge_bps = float(np.mean((gap_len + 0.8) / (c_tick[crossed] / 20.0)))
    else:
        solo_bridge_bps = 0.0
    solo_cross_rate = float(np.mean(crossed))

    # Match-level bridging & emergent tech metrics
    tot_bt = float(np.sum(a["bridging_ticks"]) + np.sum(bt))
    tot_y45 = float(np.sum(a["yaw45_ticks"]) + np.sum(y45))
    tot_stog = float(np.sum(a["sneak_toggles"]) + np.sum(stog))

    match_vb_bps = float(np.sum(a["void_blocks"]) / max(np.sum(a["bridging_ticks"]) / 20.0, 1e-3))
    yaw_45_ratio = float(tot_y45 / max(tot_bt, 1.0))
    sneak_cadence_hz = float(tot_stog / max(tot_bt / 20.0, 1e-3))

    wtap_ratio = float(np.sum(a["chained_wtap"]) / max(np.sum(a["chained_hits"]), 1.0))
    clutch_rate = float(np.sum(a["clutch_save"]) / max(np.sum(a["clutch_att"]), 1.0))
    hippo_per_match = float(np.mean(a["hippo_blocks"]))
    pickaxe_per_match = float(np.mean(a["pickaxe_breaks"]))
    bow_hit_rate = float(np.sum(a["arrow_hits"]) / max(np.sum(a["arrows_fired"]), 1.0))
    gapple_eff = float(np.sum(a["gapples_eff"]) / max(np.sum(a["gapples_eaten"]), 1.0))
    bypass_rate = float(np.sum(a["bypass_goals"]) / max(np.sum(a["goals"]), 1.0))
    staircase_bypass_rate = float(np.sum(a["staircase_bypass_goals"]) / max(np.sum(a["goals"]), 1.0))
    block_stop_per_match = float(np.mean(a["block_stops"]))
    block_stop_rate = float(np.sum(a["block_stops"]) / max(np.sum(a["total_blocks"]), 1.0))
    side_wall_clutch_saves = float(np.mean(a["side_wall_clutch_saves"]))

    return {
        "win_rate": float(np.mean(wins)),
        "goal_diff": float(np.mean(goal_diff)),
        "solo_bridge_bps": solo_bridge_bps,
        "solo_cross_rate": solo_cross_rate,
        "match_bridge_bps": match_vb_bps,
        "yaw_45_ratio": yaw_45_ratio,
        "sneak_cadence_hz": sneak_cadence_hz,
        "wtap_ratio": wtap_ratio,
        "clutch_save_rate": clutch_rate,
        "side_wall_clutch_saves": side_wall_clutch_saves,
        "block_stop_rate": block_stop_rate,
        "block_stops_per_match": block_stop_per_match,
        "staircase_bypass_rate": staircase_bypass_rate,
        "hippo_blocks_per_match": hippo_per_match,
        "pickaxe_breaks_per_match": pickaxe_per_match,
        "bow_hit_rate": bow_hit_rate,
        "gapple_efficiency": gapple_eff,
        "bypass_goal_rate": bypass_rate,
        "void_kills_per_match": float(np.mean(a["void_kills"])),
        "per_match_wins": wins.tolist(),
        "per_match_goal_diff": goal_diff.tolist(),
    }


def make_policy_vs_policy_eval(
    model: BridgeActorCritic,
    num_matches: int = 64,
    eval_max_ticks: int = 3600,
    eval_cage_ticks: int = 15,
    reset_hidden_on_cage_open: bool = True,
):
    """Build JIT-compiled deterministic policy-vs-policy & bot-vs-bot evaluators for Bradley-Terry Elo."""

    @jax.jit
    def eval_pvp(params_blue, params_red, rng: jax.Array):
        states = jax.vmap(lambda _: reset_match(cage_ticks=eval_cage_ticks, max_ticks=eval_max_ticks))(jnp.arange(num_matches))
        kx, kz, ky = jax.random.split(rng, 3)
        states = states._replace(players=states.players._replace(
            x=states.players.x + jax.random.uniform(kx, (num_matches, 2), minval=-0.45, maxval=0.45),
            z=states.players.z + jax.random.uniform(kz, (num_matches, 2), minval=-0.45, maxval=0.45),
            yaw=((states.players.yaw + jax.random.uniform(ky, (num_matches, 2), minval=-10.0, maxval=10.0) + 180.0) % 360.0) - 180.0,
        ))
        hb0 = jnp.zeros((num_matches, GRU_HIDDEN_DIM), dtype=jnp.float32)
        hr0 = jnp.zeros((num_matches, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d0 = jnp.ones((num_matches,), dtype=jnp.bool_)

        def step_fn(carry, _):
            st, hb, hr, dp = carry
            obs_both = jax.vmap(get_obs)(st)
            hb_n, log0, _ = model.apply(params_blue, hb, obs_both[:, 0, :][None, :, :], dp[None, :])
            hr_n, log1, _ = model.apply(params_red, hr, obs_both[:, 1, :][None, :, :], dp[None, :])
            a0 = greedy_actions(log0[0])
            a1 = greedy_actions(log1[0])
            st_n, _ = jax.vmap(step_env)(st, jnp.stack([a0, a1], axis=1))
            st_o = jax.tree.map(lambda a, b: jnp.where(st.done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), st, st_n)
            cage_opened = (st.cage_timer > 0) & (st_n.cage_timer == 0)
            d_next = cage_opened if reset_hidden_on_cage_open else jnp.zeros(num_matches, dtype=jnp.bool_)
            return (st_o, jnp.where(st.done[:, None], hb, hb_n), jnp.where(st.done[:, None], hr, hr_n), d_next), None

        (st_f, _, _, _), _ = jax.lax.scan(step_fn, (states, hb0, hr0, d0), None, length=eval_max_ticks)
        return st_f.winner

    @functools.partial(jax.jit, static_argnums=(0, 1))
    def eval_bvb(bot0: str, bot1: str, rng: jax.Array):
        states = jax.vmap(lambda _: reset_match(cage_ticks=eval_cage_ticks, max_ticks=eval_max_ticks))(jnp.arange(num_matches))
        kx, kz, ky = jax.random.split(rng, 3)
        states = states._replace(players=states.players._replace(
            x=states.players.x + jax.random.uniform(kx, (num_matches, 2), minval=-0.45, maxval=0.45),
            z=states.players.z + jax.random.uniform(kz, (num_matches, 2), minval=-0.45, maxval=0.45),
            yaw=((states.players.yaw + jax.random.uniform(ky, (num_matches, 2), minval=-10.0, maxval=10.0) + 180.0) % 360.0) - 180.0,
        ))
        fn_map = {"killaura": killaura_bot_action, "sweat": sweat_bot_action, "hybrid": hybrid_cheat_bot_action}
        f0, f1 = fn_map[bot0], fn_map[bot1]

        def step_fn(st, _):
            a0, u0, aim0 = jax.vmap(lambda s: f0(s, 0))(st)
            a1, u1, aim1 = jax.vmap(lambda s: f1(s, 1))(st)
            st_n, _ = jax.vmap(step_env)(st, jnp.stack([a0, a1], 1), jnp.stack([u0, u1], 1), jnp.stack([aim0, aim1], 1))
            st_o = jax.tree.map(lambda a, b: jnp.where(st.done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), st, st_n)
            return st_o, None

        st_f, _ = jax.lax.scan(step_fn, states, None, length=eval_max_ticks)
        return st_f.winner

    return eval_pvp, eval_bvb


def make_phase_boundary_evaluator(
    model: BridgeActorCritic,
    num_matches: int = 200,
    eval_max_ticks: int = 4400,
    eval_cage_ticks: int = 100,
):
    """Bonus Scientific Sweep: evaluate champion under exact reaction latency (0..4 ticks = 0..200 ms)
    and exact click-speed cap (6, 8, 10, 12, 14 CPS) against Uncapped Killaura-Bot or Hybrid-Cheat-Bot.
    """

    @functools.partial(jax.jit, static_argnums=(1,))
    def eval_motor_cell(params, bot_kind: str, latency_ticks: jnp.ndarray, cps_cap: jnp.ndarray, rng: jax.Array):
        states = jax.vmap(lambda _: reset_match(cage_ticks=eval_cage_ticks, max_ticks=eval_max_ticks))(jnp.arange(num_matches))
        kx, kz, ky = jax.random.split(rng, 3)
        states = states._replace(players=states.players._replace(
            x=states.players.x + jax.random.uniform(kx, (num_matches, 2), minval=-0.45, maxval=0.45),
            z=states.players.z + jax.random.uniform(kz, (num_matches, 2), minval=-0.45, maxval=0.45),
            yaw=((states.players.yaw + jax.random.uniform(ky, (num_matches, 2), minval=-10.0, maxval=10.0) + 180.0) % 360.0) - 180.0,
        ))
        h0 = jnp.zeros((num_matches, GRU_HIDDEN_DIM), dtype=jnp.float32)
        d0 = jnp.ones((num_matches,), dtype=jnp.bool_)
        # FIFO action delay queue of length 5 (slot 0 = newest action, slot L = action delayed by L ticks)
        idle_act = jnp.zeros((num_matches, 10), dtype=jnp.int32).at[:, 8].set(5).at[:, 9].set(4)
        q0 = jnp.broadcast_to(idle_act[:, None, :], (num_matches, 5, 10)).copy()
        cps_vec = jnp.full(num_matches, cps_cap, dtype=jnp.int32)

        def step_fn(carry, _):
            st, h, dp, q = carry
            obs0 = jax.vmap(get_obs)(st)[:, 0, :]
            h_n, logits, _ = model.apply(params, h, obs0[None, :, :], dp[None, :])
            a0_now = greedy_actions(logits[0])
            # Shift FIFO queue: q_new[:, 0] = a0_now, q_new[:, 1:] = q[:, :-1]
            q_new = jnp.concatenate([a0_now[:, None, :], q[:, :-1, :]], axis=1)
            a0_exec = q_new[:, latency_ticks, :]

            if bot_kind == "killaura":
                a1, unc1, aim1 = jax.vmap(lambda s: killaura_bot_action(s, 1))(st)
            else:
                a1, unc1, aim1 = jax.vmap(lambda s: hybrid_cheat_bot_action(s, 1))(st)

            actions = jnp.stack([a0_exec, a1], axis=1)
            unc = jnp.stack([jnp.zeros(num_matches, dtype=jnp.bool_), unc1], axis=1)
            aim = jnp.stack([jnp.zeros((num_matches, 2), dtype=jnp.float32), aim1], axis=1)
            st_n, _ = jax.vmap(step_env)(st, actions, unc, aim, cps_vec)
            st_o = jax.tree.map(lambda a, b: jnp.where(st.done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), st, st_n)
            return (st_o, jnp.where(st.done[:, None], h, h_n), jnp.zeros(num_matches, dtype=jnp.bool_), q_new), None

        (st_f, _, _, _), _ = jax.lax.scan(step_fn, (states, h0, d0, q0), None, length=eval_max_ticks)
        return st_f.scores, st_f.winner

    return eval_motor_cell

