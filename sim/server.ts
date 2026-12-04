/**
 * JSON-lines simulator server for cr-agent.
 *
 * Runs N independent battles of the third-party simulator in vendor/sim (used unmodified).
 * The "player" side is always the agent. The "enemy" side is either the
 * built-in bot or an external policy (self-play) that sends enemy_actions.
 *
 * Protocol (one JSON object per line on stdin, one reply per line on stdout):
 *   {"cmd":"init", "n":8, "player_deck":"default"|[...], "enemy_deck":"default"|"random"|[...],
 *    "enemy":"bot"|"policy", "teacher":false, "shaping":0.5}
 *   {"cmd":"reset", "seeds":[1,2,...]}
 *   {"cmd":"step", "actions":[0, 17, ...], "enemy_actions":[...]?}
 *   {"cmd":"close"}
 * Replies carry base64 payloads: obs (Float32 N x OBS_DIM), mask (Uint8 N x N_ACTIONS),
 * plus rewards, dones, infos. With enemy:"policy" they also carry enemy_obs/enemy_mask
 * (from the enemy's mirrored point of view). With teacher:true they carry "teacher":
 * the action the built-in bot would take if it were playing the player side.
 *
 * Action encoding: 0 = wait, else 1 + slot*576 + row*18 + col, tile centre = (col+.5, row+.5).
 */
import * as readline from "node:readline";
import { ARENA_HEIGHT, ARENA_WIDTH, type Side } from "../vendor/sim/src/game/arena.ts";
import {
  checkDeploy,
  createBattle,
  deployCard,
  type BattleState,
  type Entity,
  type SideState,
} from "../vendor/sim/src/game/battle.ts";
import { botThink, createBot, tickBot, type BotState } from "../vendor/sim/src/game/bot.ts";
import { CARDS, DEFAULT_DECK, getCard, type CardId } from "../vendor/sim/src/game/cards.ts";
import { tick } from "../vendor/sim/src/game/sim.ts";

// ---------------------------------------------------------------- constants
const COLS = ARENA_WIDTH; // 18
const ROWS = ARENA_HEIGHT; // 32
const TILES = COLS * ROWS; // 576
const SLOTS = 4;
const N_ACTIONS = 1 + SLOTS * TILES; // 2305
const MAX_ENTITIES = 64;
const ENT_FEATS = 6; // type, side(0 mine/1 enemy), x/18, y/32, hp frac, valid
const GLOBAL_FEATS = 15; // elixir/10, time/300, overtime, mult/3, 6 tower hp, 5 hand ids
const OBS_DIM = MAX_ENTITIES * ENT_FEATS + GLOBAL_FEATS; // 399
const DT = 1 / 30;
const TICKS_PER_STEP = 15; // 0.5 s
const TOWER_HP_TOTAL = 1400 * 2 + 2600;

/** Vocabulary: 0 = pad, 1..34 = cards (CARDS key order), 35 princess tower, 36 king tower. */
const CARD_IDS = Object.keys(CARDS) as CardId[];
const CARD_INDEX = new Map<CardId, number>(CARD_IDS.map((id, i) => [id, i + 1]));
const PRINCESS_ID = CARD_IDS.length + 1;
const KING_ID = CARD_IDS.length + 2;

// ---------------------------------------------------------------- helpers
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled<T>(arr: readonly T[], rng: () => number): T[] {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

const opp = (s: Side): Side => (s === "player" ? "enemy" : "player");
const side = (st: BattleState, s: Side): SideState => (s === "player" ? st.player : st.enemy);

/** Tower HP fractions [left princess, right princess, king] for a side (0 = destroyed). */
function towerHp(st: BattleState, s: Side): number[] {
  const out = [0, 0, 0];
  for (const e of st.entities) {
    if (e.side !== s) continue;
    if (e.kind === "princess-tower") out[e.x < ARENA_WIDTH / 2 ? 0 : 1] = Math.max(0, e.hp) / e.maxHp;
    else if (e.kind === "king-tower") out[2] = Math.max(0, e.hp) / e.maxHp;
  }
  return out;
}
const towerHpAbs = (st: BattleState, s: Side): number => {
  const f = towerHp(st, s);
  return f[0] * 1400 + f[1] * 1400 + f[2] * 2600;
};

/** Mirror a y coordinate into `pov`'s frame (the pov side always sits at the bottom). */
const povY = (y: number, pov: Side): number => (pov === "player" ? y : ARENA_HEIGHT - y);

// ---------------------------------------------------------------- observation
function encodeObs(st: BattleState, pov: Side, out: Float32Array, off: number): void {
  out.fill(0, off, off + OBS_DIM);
  // Towers first so they are never truncated, then everything else.
  const ents = [...st.entities].sort((a, b) => Number(b.cardId === null) - Number(a.cardId === null));
  const n = Math.min(MAX_ENTITIES, ents.length);
  for (let i = 0; i < n; i++) {
    const e = ents[i];
    const o = off + i * ENT_FEATS;
    out[o] = e.kind === "princess-tower" ? PRINCESS_ID : e.kind === "king-tower" ? KING_ID : CARD_INDEX.get(e.cardId!)!;
    out[o + 1] = e.side === pov ? 0 : 1;
    out[o + 2] = e.x / COLS;
    out[o + 3] = povY(e.y, pov) / ROWS;
    out[o + 4] = Math.max(0, e.hp) / e.maxHp;
    out[o + 5] = 1;
  }
  const g = off + MAX_ENTITIES * ENT_FEATS;
  const me = side(st, pov);
  out[g] = me.elixir.amount / 10;
  out[g + 1] = st.time / 300;
  out[g + 2] = st.overtime ? 1 : 0;
  out[g + 3] = (st.overtime ? (st.time >= 240 ? 3 : 2) : st.time >= 120 ? 2 : 1) / 3;
  const mine = towerHp(st, pov);
  const theirs = towerHp(st, opp(pov));
  for (let k = 0; k < 3; k++) {
    out[g + 4 + k] = mine[k];
    out[g + 7 + k] = theirs[k];
  }
  for (let k = 0; k < SLOTS; k++) out[g + 10 + k] = CARD_INDEX.get(me.hand.cards[k])!;
  out[g + 14] = CARD_INDEX.get(me.hand.queue[0])!;
}

// ---------------------------------------------------------------- masks
/** Tile-validity grids depend only on card kind + which enemy towers stand; cache them. */
const gridCache = new Map<string, Uint8Array>();

function tileGrid(st: BattleState, s: Side, cardId: CardId): Uint8Array {
  const isSpell = getCard(cardId).kind === "spell";
  const towers = st.entities
    .filter((e) => e.side === opp(s) && e.cardId === null)
    .map((e) => `${e.kind[0]}${e.x}`)
    .sort()
    .join(",");
  const key = `${s}|${isSpell}|${towers}`;
  let grid = gridCache.get(key);
  if (grid) return grid;
  // Cache miss: ask the sim's own checkDeploy for every tile, in the side's real frame.
  grid = new Uint8Array(TILES);
  for (let row = 0; row < ROWS; row++) {
    for (let col = 0; col < COLS; col++) {
      const r = checkDeploy(st, s, cardId, col + 0.5, row + 0.5);
      grid[row * COLS + col] = r === "ok" || r === "no-elixir" ? 1 : 0;
    }
  }
  gridCache.set(key, grid);
  return grid;
}

/** Legal-action mask in `pov`'s frame (rows mirrored for the enemy). */
function encodeMask(st: BattleState, pov: Side, out: Uint8Array, off: number): void {
  out.fill(0, off, off + N_ACTIONS);
  out[off] = 1; // wait is always legal
  if (st.result) return;
  const me = side(st, pov);
  for (let slot = 0; slot < SLOTS; slot++) {
    const cardId = me.hand.cards[slot];
    if (getCard(cardId).cost > me.elixir.amount) continue;
    const grid = tileGrid(st, pov, cardId);
    const base = off + 1 + slot * TILES;
    for (let row = 0; row < ROWS; row++) {
      const realRow = pov === "player" ? row : ROWS - 1 - row;
      for (let col = 0; col < COLS; col++) out[base + row * COLS + col] = grid[realRow * COLS + col];
    }
  }
}

// ---------------------------------------------------------------- actions
interface Decoded {
  slot: number;
  col: number;
  row: number;
}
function decode(a: number): Decoded | null {
  if (a <= 0) return null;
  const k = a - 1;
  const slot = Math.floor(k / TILES);
  const t = k % TILES;
  return { slot, row: Math.floor(t / COLS), col: t % COLS };
}
const encode = (slot: number, col: number, row: number): number => 1 + slot * TILES + row * COLS + col;

/** Apply a pov-frame action for side s. Returns true if a card was played. */
function applyAction(st: BattleState, s: Side, a: number): boolean {
  const d = decode(a);
  if (!d || d.slot >= SLOTS) return false;
  const cardId = side(st, s).hand.cards[d.slot];
  const row = s === "player" ? d.row : ROWS - 1 - d.row;
  return deployCard(st, s, cardId, d.col + 0.5, row + 0.5);
}

// ---------------------------------------------------------------- teacher (mirrored built-in bot)
const SPAWN_FIRST_OFFSET: Record<number, [number, number]> = { 1: [0, 0], 2: [-0.7, 0], 3: [0, -0.6] };

/**
 * What would the built-in bot do if it were the player? The bot is hard-wired to the
 * "enemy" side, so we hand it a y-flipped deep copy with the sides swapped, let it act
 * on the copy, and read back the card + position. The real battle is untouched.
 */
function teacherAction(st: BattleState, bot: BotState): number {
  if (st.result) return 0;
  const flip = (e: Entity): Entity => ({ ...e, side: opp(e.side), y: ARENA_HEIGHT - e.y });
  const cloneSide = (s: SideState): SideState => ({ ...s, stats: { ...s.stats } });
  const mirror: BattleState = {
    ...st,
    entities: st.entities.map(flip),
    player: cloneSide(st.enemy),
    enemy: cloneSide(st.player),
    events: [],
    effects: [],
    projectiles: [],
    buffZones: [],
  };
  const firstNewId = mirror.nextEntityId;
  const handBefore = [...mirror.enemy.hand.cards];
  botThink(mirror, bot);
  const handAfter = mirror.enemy.hand.cards;
  const slot = handBefore.findIndex((c, i) => c !== handAfter[i]);
  if (slot < 0) return 0;
  const cardId = handBefore[slot];
  let x: number;
  let y: number;
  const spell = mirror.events.find((e) => e.type === "spell" && e.cardId === cardId);
  const spawned = mirror.entities.find((e) => e.id >= firstNewId);
  if (spell && spell.type === "spell") {
    x = spell.x;
    y = spell.y;
  } else if (spawned) {
    const card = getCard(cardId);
    const off = card.kind === "troop" ? (SPAWN_FIRST_OFFSET[card.count] ?? [0, 0]) : [0, 0];
    x = spawned.x - off[0];
    y = spawned.y - off[1];
  } else return 0;
  // Back to the player's frame, snap to the nearest legal tile for that slot.
  const realY = ARENA_HEIGHT - y;
  const grid = tileGrid(st, "player", cardId);
  let best = -1;
  let bestD = Infinity;
  for (let t = 0; t < TILES; t++) {
    if (!grid[t]) continue;
    const dx = (t % COLS) + 0.5 - x;
    const dy = Math.floor(t / COLS) + 0.5 - realY;
    const d = dx * dx + dy * dy;
    if (d < bestD) {
      bestD = d;
      best = t;
    }
  }
  if (best < 0) return 0;
  return encode(slot, best % COLS, Math.floor(best / COLS));
}

// ---------------------------------------------------------------- env
interface Config {
  n: number;
  playerDeck: "default" | CardId[];
  enemyDeck: "default" | "random" | CardId[];
  enemy: "bot" | "policy";
  teacher: boolean;
  shaping: number;
}

interface Env {
  seed: number;
  st: BattleState;
  bot: BotState;
  teacherBot: BotState;
  lastDiff: number; // (enemy damage taken - my damage taken) / total, for shaping
  steps: number;
  playerCards: number; // cards the agent played this game
}

function newEnv(cfg: Config, seed: number): Env {
  const rng = mulberry32(seed * 2654435761);
  const pDeck = shuffled(cfg.playerDeck === "default" ? DEFAULT_DECK : cfg.playerDeck, rng);
  const eBase =
    cfg.enemyDeck === "default"
      ? DEFAULT_DECK
      : cfg.enemyDeck === "random"
        ? shuffled(CARD_IDS, rng).slice(0, 8)
        : cfg.enemyDeck;
  const eDeck = shuffled(eBase, rng);
  return {
    seed,
    st: createBattle(pDeck, eDeck),
    bot: createBot(seed),
    teacherBot: createBot(seed ^ 0x5bd1e995),
    lastDiff: 0,
    steps: 0,
    playerCards: 0,
  };
}

const damageDiff = (st: BattleState): number =>
  (TOWER_HP_TOTAL - towerHpAbs(st, "enemy") - (TOWER_HP_TOTAL - towerHpAbs(st, "player"))) / TOWER_HP_TOTAL;

let cfg: Config | null = null;
let envs: Env[] = [];
let nextSeeds: number[] = [];

function b64(arr: Float32Array | Uint8Array): string {
  return Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength).toString("base64");
}

function observe(extra: Record<string, unknown> = {}): Record<string, unknown> {
  const c = cfg!;
  const obs = new Float32Array(c.n * OBS_DIM);
  const mask = new Uint8Array(c.n * N_ACTIONS);
  envs.forEach((e, i) => {
    encodeObs(e.st, "player", obs, i * OBS_DIM);
    encodeMask(e.st, "player", mask, i * N_ACTIONS);
  });
  const out: Record<string, unknown> = { ok: true, obs: b64(obs), mask: b64(mask), ...extra };
  if (c.enemy === "policy") {
    const eobs = new Float32Array(c.n * OBS_DIM);
    const emask = new Uint8Array(c.n * N_ACTIONS);
    envs.forEach((e, i) => {
      encodeObs(e.st, "enemy", eobs, i * OBS_DIM);
      encodeMask(e.st, "enemy", emask, i * N_ACTIONS);
    });
    out.enemy_obs = b64(eobs);
    out.enemy_mask = b64(emask);
  }
  if (c.teacher) out.teacher = envs.map((e) => teacherAction(e.st, e.teacherBot));
  return out;
}

function handle(msg: any): Record<string, unknown> {
  switch (msg.cmd) {
    case "init": {
      cfg = {
        n: msg.n ?? 1,
        playerDeck: msg.player_deck ?? "default",
        enemyDeck: msg.enemy_deck ?? "default",
        enemy: msg.enemy ?? "bot",
        teacher: !!msg.teacher,
        shaping: msg.shaping ?? 0.5,
      };
      envs = [];
      return {
        ok: true,
        obs_dim: OBS_DIM,
        n_actions: N_ACTIONS,
        max_entities: MAX_ENTITIES,
        ent_feats: ENT_FEATS,
        global_feats: GLOBAL_FEATS,
        vocab: CARD_IDS.length + 3,
        card_ids: CARD_IDS,
        card_meta: Object.fromEntries(CARD_IDS.map((id) => [id, { cost: CARDS[id].cost, kind: CARDS[id].kind, name: CARDS[id].name }])),
        default_deck: DEFAULT_DECK,
      };
    }
    case "reset": {
      const c = cfg!;
      const seeds: number[] = msg.seeds ?? Array.from({ length: c.n }, (_, i) => i);
      envs = seeds.map((s) => newEnv(c, s));
      nextSeeds = seeds.map((s) => s + c.n * 100003);
      return observe();
    }
    case "step": {
      const c = cfg!;
      const actions: number[] = msg.actions;
      const enemyActions: number[] | undefined = msg.enemy_actions;
      const rewards: number[] = [];
      const dones: boolean[] = [];
      const infos: (Record<string, unknown> | null)[] = [];
      const played: boolean[] = [];
      envs.forEach((e, i) => {
        const ok = applyAction(e.st, "player", actions[i] ?? 0);
        if (ok) e.playerCards++;
        played.push(ok);
        if (c.enemy === "policy" && enemyActions) applyAction(e.st, "enemy", enemyActions[i] ?? 0);
        for (let t = 0; t < TICKS_PER_STEP && !e.st.result; t++) {
          if (c.enemy === "bot") tickBot(e.st, e.bot, DT);
          tick(e.st, DT);
        }
        e.st.events.length = 0; // headless: nobody drains render events
        e.steps++;
        const diff = damageDiff(e.st);
        let r = c.shaping * (diff - e.lastDiff);
        e.lastDiff = diff;
        if (e.st.result) {
          const w = e.st.result.winner;
          r += w === "player" ? 1 : w === "enemy" ? -1 : 0;
          dones.push(true);
          infos.push({
            winner: w,
            crowns: [e.st.result.playerCrowns, e.st.result.enemyCrowns],
            steps: e.steps,
            time: e.st.time,
            seed: e.seed,
            cards_played: e.playerCards,
          });
          const s = nextSeeds[i];
          nextSeeds[i] = s + c.n * 100003;
          envs[i] = newEnv(c, s);
        } else {
          dones.push(false);
          infos.push(null);
        }
        rewards.push(r);
      });
      return observe({ rewards, dones, infos, played });
    }
    case "close":
      process.exit(0);
    default:
      return { ok: false, error: `unknown cmd ${msg.cmd}` };
  }
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let reply: Record<string, unknown>;
  try {
    reply = handle(JSON.parse(line));
  } catch (err) {
    reply = { ok: false, error: String((err as Error)?.stack ?? err) };
  }
  process.stdout.write(JSON.stringify(reply) + "\n");
});
