/**
 * Live Minecraft 1.8.9 Mineflayer Bridge RL Bot Client
 *
 * Connects to a local Minecraft 1.8.8/1.8.9 server (e.g., Paper/Spigot/LAN on localhost:25565),
 * aligns any pasted Hypixel Urban/Fortress schematic via ORIGIN_X/Y/Z, streams the 29x26x73
 * arena blocks + player kinematics every 50 ms (20 TPS) to play_vs_bot/serve_policy.py, and
 * executes exact peak-human movement, look, hotbar, melee, block-place, pickaxe dig, bow, and gapple.
 *
 * Environment / CLI config:
 *   MC_HOST=127.0.0.1  MC_PORT=25565  BOT_USER=BridgeRLBot  BOT_TEAM=blue
 *   ORIGIN_X=0  ORIGIN_Y=0  ORIGIN_Z=0   (offset so world (ORIGIN_X, ORIGIN_Y+92, ORIGIN_Z) = bridge center (0, 92, 0))
 *   POLICY_HOST=127.0.0.1  POLICY_PORT=8765
 */

const net = require("net");
const mineflayer = require("mineflayer");
const { Vec3 } = require("vec3");

// ---- Arena Schematic Alignment Config ----
const MC_HOST = process.env.MC_HOST || "127.0.0.1";
const MC_PORT = parseInt(process.env.MC_PORT || "25565", 10);
const BOT_USER = process.env.BOT_USER || "BridgeRLBot";
const BOT_TEAM = (process.env.BOT_TEAM || "blue").toLowerCase(); // "blue" (-Z -> +Z) or "red" (+Z -> -Z)
const ORIGIN_X = parseInt(process.env.ORIGIN_X || "0", 10);
const ORIGIN_Y = parseInt(process.env.ORIGIN_Y || "0", 10);
const ORIGIN_Z = parseInt(process.env.ORIGIN_Z || "0", 10);
const POLICY_HOST = process.env.POLICY_HOST || "127.0.0.1";
const POLICY_PORT = parseInt(process.env.POLICY_PORT || "8765", 10);

// Voxel IDs matching bridge_rl/constants.py
const VOX_AIR = 0, VOX_ISLAND = 1, VOX_BRIDGE_WHITE = 3, VOX_CLAY_BLUE = 5, VOX_CLAY_RED = 6, VOX_GOAL_BLUE = 7, VOX_GOAL_RED = 8, VOX_CAGE = 9;

function classifyBlock(block) {
  if (!block || block.name === "air" || block.name === "cave_air") return VOX_AIR;
  const n = block.name;
  if (n.includes("portal")) return VOX_GOAL_RED;
  if (n.includes("glass")) return VOX_CAGE;
  if (n.includes("stained_hardened_clay") || n.includes("terracotta") || n.includes("hardened_clay")) {
    if (block.metadata === 11 || block.metadata === 3) return VOX_CLAY_BLUE;
    if (block.metadata === 14) return VOX_CLAY_RED;
    return VOX_BRIDGE_WHITE;
  }
  return VOX_ISLAND;
}

// Convert Mineflayer radians (yaw=0 -> -Z north, +yaw CCW) <-> Minecraft 1.8.9 degrees (yaw=0 -> +Z south)
function mfYawToMcDeg(mfYaw) {
  let deg = ((-mfYaw * 180) / Math.PI + 180) % 360;
  if (deg >= 180) deg -= 360;
  if (deg < -180) deg += 360;
  return deg;
}
function mcDegToMfYaw(mcDeg) {
  return ((180 - mcDeg) * Math.PI) / 180;
}

const bot = mineflayer.createBot({
  host: MC_HOST,
  port: MC_PORT,
  username: BOT_USER,
  version: "1.8.9",
});

// Persistent TCP connection to serve_policy.py
const sock = new net.Socket();
let sockBuffer = "";
let pendingResolve = null;

sock.connect(POLICY_PORT, POLICY_HOST, () => {
  console.log(`[Mineflayer] Connected to policy server tcp://${POLICY_HOST}:${POLICY_PORT}`);
});
sock.on("data", (chunk) => {
  sockBuffer += chunk.toString("utf-8");
  let idx;
  while ((idx = sockBuffer.indexOf("\n")) !== -1) {
    const line = sockBuffer.slice(0, idx).trim();
    sockBuffer = sockBuffer.slice(idx + 1);
    if (line && pendingResolve) {
      const fn = pendingResolve;
      pendingResolve = null;
      fn(JSON.parse(line));
    }
  }
});
sock.on("error", (err) => console.error("[Mineflayer] Policy socket error:", err.message));

function queryPolicy(pkt) {
  return new Promise((resolve) => {
    pendingResolve = resolve;
    sock.write(JSON.stringify(pkt) + "\n");
  });
}

let tickCount = 0;
let fullSyncDone = false;
let bowActive = false;
let eatActive = false;
let lastCageState = false;
let busyTick = false;

function sampleArenaBlocks(fullScan) {
  const out = [];
  const p = bot.entity.position;
  // On first tick scan full 29x26x73 arena window; on subsequent 50ms ticks refresh local 11x9x11 window around bot + bridge centerline
  const xMin = fullScan ? -14 : Math.max(-14, Math.floor(p.x - ORIGIN_X) - 5);
  const xMax = fullScan ? 14 : Math.min(14, Math.floor(p.x - ORIGIN_X) + 5);
  const yMin = fullScan ? 80 : Math.max(80, Math.floor(p.y - ORIGIN_Y) - 4);
  const yMax = fullScan ? 105 : Math.min(105, Math.floor(p.y - ORIGIN_Y) + 4);
  const zMin = fullScan ? -36 : Math.max(-36, Math.floor(p.z - ORIGIN_Z) - 5);
  const zMax = fullScan ? 36 : Math.min(36, Math.floor(p.z - ORIGIN_Z) + 5);

  for (let bx = xMin; bx <= xMax; bx++) {
    for (let by = yMin; by <= yMax; by++) {
      for (let bz = zMin; bz <= zMax; bz++) {
        const blk = bot.blockAt(new Vec3(bx + ORIGIN_X, by + ORIGIN_Y, bz + ORIGIN_Z));
        const vid = classifyBlock(blk);
        if (!fullScan || vid !== VOX_AIR) out.push([bx, by, bz, vid]);
      }
    }
  }
  return out;
}

function findNearestOpponent() {
  let best = null, bestD = 1e9;
  for (const name of Object.keys(bot.players)) {
    if (name === bot.username) continue;
    const e = bot.players[name]?.entity;
    if (!e) continue;
    const d = e.position.distanceTo(bot.entity.position);
    if (d < bestD) { bestD = d; best = e; }
  }
  return best;
}

bot.once("spawn", () => {
  console.log(`[Mineflayer] Spawned as ${BOT_USER} (team=${BOT_TEAM}) on ${MC_HOST}:${MC_PORT} | origin=(${ORIGIN_X},${ORIGIN_Y},${ORIGIN_Z})`);

  setInterval(async () => {
    if (busyTick || !bot.entity) return;
    busyTick = true;
    try {
      tickCount += 1;
      const pos = bot.entity.position;
      const vel = bot.entity.velocity;
      const opp = findNearestOpponent();

      // Detect glass spawn cage (y >= 99) -> triggers reset_hidden_on_cage_open automatically!
      const inCage = (pos.y - ORIGIN_Y) >= 98.5;
      const newRound = lastCageState && !inCage;
      lastCageState = inCage;

      const mcYaw = mfYawToMcDeg(bot.entity.yaw);
      const mcPitch = (-bot.entity.pitch * 180) / Math.PI;

      const blocks = sampleArenaBlocks(!fullSyncDone || tickCount % 40 === 0);
      fullSyncDone = true;

      const pkt = {
        team: BOT_TEAM,
        tick: tickCount,
        cage_timer: inCage ? 20 : 0,
        new_round: newRound,
        scores: [0, 0],
        self: {
          x: pos.x - ORIGIN_X, y: pos.y - ORIGIN_Y, z: pos.z - ORIGIN_Z,
          vx: vel.x, vy: vel.y, vz: vel.z,
          yaw: mcYaw, pitch: mcPitch,
          on_ground: bot.entity.onGround,
          sprinting: bot.getControlState("sprint"),
          sneaking: bot.getControlState("sneak"),
          hp: bot.health || 20.0, absorption: 0.0,
          slot: bot.quickBarSlot || 0,
          blocks: 128, gapples: 8, arrows: 1,
        },
        opponent: opp ? {
          x: opp.position.x - ORIGIN_X, y: opp.position.y - ORIGIN_Y, z: opp.position.z - ORIGIN_Z,
          vx: opp.velocity.x, vy: opp.velocity.y, vz: opp.velocity.z,
          yaw: mfYawToMcDeg(opp.yaw), hp: 20.0, on_ground: opp.onGround,
        } : { x: 0.5, y: 92.0, z: BOT_TEAM === "blue" ? 30.5 : -29.5, vx: 0, vy: 0, vz: 0, yaw: 180, hp: 20.0, on_ground: true },
        blocks,
      };

      const act = await queryPolicy(pkt);

      // 1. Movement controls
      bot.setControlState("forward", !!act.forward);
      bot.setControlState("back", !!act.back);
      bot.setControlState("left", !!act.left);
      bot.setControlState("right", !!act.right);
      bot.setControlState("sprint", !!act.sprint);
      bot.setControlState("sneak", !!act.sneak);
      bot.setControlState("jump", !!act.jump);

      // 2. Smooth human-capped look delta
      const nextMcYaw = mcYaw + act.delta_yaw;
      const nextMcPitch = Math.max(-90, Math.min(90, mcPitch + act.delta_pitch));
      await bot.look(mcDegToMfYaw(nextMcYaw), (-nextMcPitch * Math.PI) / 180, true);

      // 3. Hotbar slot (0:Sword, 1:Clay, 2:Pickaxe, 3:Bow, 4:Gapple)
      if (bot.quickBarSlot !== act.slot) bot.setQuickBarSlot(act.slot);

      // 4. LMB: Melee attack or Efficiency II Pickaxe mining
      if (act.lmb) {
        if (act.slot === 2) {
          const targetBlk = bot.blockAtCursor(4.5);
          if (targetBlk && !bot.targetDigBlock) bot.dig(targetBlk, true).catch(() => {});
        } else if (opp && opp.position.distanceTo(pos) <= 3.1) {
          bot.attack(opp);
        }
      } else if (bot.targetDigBlock) {
        bot.stopDigging();
      }

      // 5. RMB: Block placement, Bow draw/release, or Golden Apple eating
      if (act.rmb) {
        if (act.slot === 1) {
          const targetBlk = bot.blockAtCursor(4.5);
          if (targetBlk) {
            const faceVec = new Vec3(0, 1, 0);
            bot.placeBlock(targetBlk, faceVec).catch(() => {});
          }
        } else if (act.slot === 3 && !bowActive) {
          bot.activateItem();
          bowActive = true;
        } else if (act.slot === 4 && !eatActive) {
          bot.activateItem();
          eatActive = true;
        }
      } else {
        if (bowActive) { bot.deactivateItem(); bowActive = false; }
        if (eatActive) { bot.deactivateItem(); eatActive = false; }
      }
    } catch (err) {
      // Keep 20-TPS loop resilient across transient chunk/packet errors
    } finally {
      busyTick = false;
    }
  }, 50);
});
