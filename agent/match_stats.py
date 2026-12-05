"""Per-match statistics and trigger events, computed offline from live/recorder.py recordings.

    python -m agent.match_stats                      # all of data/phone -> runs/match_stats.jsonl
    python -m agent.match_stats --summary            # + mean per stat for wins / losses / unknown

events(arrays, info) walks the step stream (obs, actions, tapped, t) and returns a time-ordered
list of {"t": battle seconds, "type": ..., **details}; match_stats(arrays, info) turns that into
~40 named numbers (documented one line each in STAT_DOCS).

What the recording can and cannot tell us (it stores only what the agent perceived):
  * Enemy units are positions from their crimson level badges: no troop type, no HP, no identity
    across frames. "Crossings", "pushes" and unit counts are episodes of "some badge on our half",
    so a swarm counts as many units and a missed badge splits an episode. Approximate.
  * Our own troops are never perceived (no side-0 units are recorded), so nothing about our units'
    fights, survival or damage can be measured; only where and when we dropped cards.
  * Tower HP is read from the width of the princess-tower health bars and is noisy (+-0.05
    flicker, occasional 1 s misreads). It is smoothed (rolling median, then running minimum since
    towers never heal), so damage < DMG_MIN is invisible and a long misread counts as damage.
    King towers are never read (always 1.0): king damage / activation is not measurable.
  * Elixir is the purple fraction of the bar, rounded to 0.1. In the real matches the agent spends
    at ~8 and the reading almost never reaches 10, so leak stats are usually 0; near_full_s (>= 8)
    is the more informative proxy.
  * Double elixir / overtime come from the agent's own battle clock (obs flags at 120 s / 180 s),
    not from the game screen, so they are only as right as the clock start.
  * The card played is read from the observed hand, which live/play.py aliases for cards the policy
    never trained with (goblin-hut -> tombstone, minions -> baby-dragon); the alias is undone when
    the match's deck (info["deck"]) says so.
  * Only tapped plays are real plays; action > 0 without a tap is a play the policy wanted but the
    tap was skipped (min interval, reserve guard, elixir re-check).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from live.obs_builder import CARD_IDS, CARD_META, COLS, ENT_FEATS, MAX_ENTITIES, ROWS, TILES

ROOT = Path(__file__).resolve().parent.parent
G = MAX_ENTITIES * ENT_FEATS                       # first global feature
EL, TIME, OT, MULT, TOW, HAND = G, G + 1, G + 2, G + 3, G + 4, G + 10   # towers: my L,R,K, enemy L,R,K
N_UNIT_TYPES = len(CARD_IDS)                       # entity type > this = princess / king tower
TOWER_NAMES = ("left", "right", "king")

# live/play.py shows the policy a stand-in for cards it never trained with; undone via info["deck"]
REVERSE_ALIAS = {"tombstone": ("goblin-hut", 4, "building"), "baby-dragon": ("minions", 3, "troop")}

RIVER_Y = 16.5          # enemy unit with y > this (tiles) is on our half (same rule as live/play.py)
FULL_ELIXIR = 10.0      # leak = elixir reading at this level
NEAR_FULL = 8.0
PUSH_UNITS = 3          # big push = this many enemy units on our half
CROSS_ON, CROSS_OFF = 0.3, 1.5    # s an enemy must stay / be gone for an incursion to start / end
REACT_WINDOW = 10.0     # s after a crossing in which our first play counts as the reaction
COUNTER_WINDOW = 5.0    # s after a push cleared in which a forward troop play is a counter-push
IDLE_GAP = 10.0         # s without a tapped play
DMG_MIN = 0.05          # smallest tower HP drop reported (bar reading noise is ~0.03)
SMOOTH_S = 1.5          # rolling-median window for tower HP
MAX_DT = 1.0            # cap per-step duration (recording gaps are not time spent in a state)


# ------------------------------------------------------------------ helpers
def zone(row: int) -> str:
    """Tile row -> 'offensive' (enemy half), 'bridge' (river and just behind it) or 'defensive'."""
    if row <= 14:
        return "offensive"
    return "bridge" if row <= 19 else "defensive"


def decode_action(a: int) -> tuple[int, int, int] | None:
    """Action id -> (hand slot, row, col); None for wait."""
    if a <= 0:
        return None
    s, tile = divmod(a - 1, TILES)
    return s, tile // COLS, tile % COLS


def card_info(card_idx: int, deck: list[str] | None) -> tuple[str, int, str]:
    """Observed hand id -> (card name, elixir cost, kind), undoing live/play.py's aliases."""
    if not 1 <= card_idx <= N_UNIT_TYPES:
        return "unknown", 0, "unknown"
    name = CARD_IDS[card_idx - 1]
    if deck and name in REVERSE_ALIAS and name not in deck and REVERSE_ALIAS[name][0] in deck:
        return REVERSE_ALIAS[name]
    meta = CARD_META[name]
    return name, int(meta["cost"]), meta["kind"]


def _durations(t: np.ndarray) -> np.ndarray:
    """Seconds each step stands for (to the next step), capped at MAX_DT."""
    if len(t) < 2:
        return np.zeros(len(t))
    dt = np.diff(t, append=t[-1] + np.median(np.diff(t)))
    return np.clip(dt, 0.0, MAX_DT)


def _episodes(cond: np.ndarray, t: np.ndarray, on_after: float, off_after: float) -> list[tuple[int, int, bool]]:
    """Hysteresis: (start, end, closed) index episodes where cond held >= on_after s, ending once it
    has been false for >= off_after s (end = first false index). closed=False if still on at the end."""
    eps, on, cand, off_cand, start = [], False, None, None, 0
    for i, c in enumerate(cond):
        if not on:
            if c:
                cand = i if cand is None else cand
                if t[i] - t[cand] >= on_after:
                    on, start, off_cand = True, cand, None
            else:
                cand = None
        if on:
            if c:
                off_cand = None
            else:
                off_cand = i if off_cand is None else off_cand
                if t[i] - t[off_cand] >= off_after:
                    eps.append((start, off_cand, True))
                    on, cand = False, None
    if on:
        eps.append((start, len(cond) - 1, False))
    return eps


def _enemy_on_our_half(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per step: number of perceived enemy units on our half, and their mean x (nan if none)."""
    ent = obs[:, :G].reshape(len(obs), MAX_ENTITIES, ENT_FEATS)
    unit = (ent[..., 5] > 0) & (ent[..., 1] == 1) & (ent[..., 0] >= 1) & (ent[..., 0] <= N_UNIT_TYPES)
    ours = unit & (ent[..., 3] * ROWS > RIVER_Y)
    n = ours.sum(1)
    with np.errstate(invalid="ignore"):
        mx = np.where(n > 0, (ent[..., 2] * COLS * ours).sum(1) / np.maximum(n, 1), np.nan)
    return n, mx


def _tower_hp(obs: np.ndarray, t: np.ndarray) -> np.ndarray:
    """[T, 6] smoothed, non-increasing tower HP (rolling median over SMOOTH_S, then running min)."""
    raw = obs[:, TOW:TOW + 6].astype(np.float64)
    if len(t) < 3:
        return np.minimum.accumulate(raw, axis=0)
    w = int(max(1, round(SMOOTH_S / max(float(np.median(np.diff(t))), 1e-3))))
    w = min(w, len(raw))
    pad = np.concatenate([np.repeat(raw[:1], w - 1, 0), raw])
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, w, axis=0), axis=-1)
    return np.minimum.accumulate(np.minimum(med, 1.0), axis=0)


# ------------------------------------------------------------------ events
def events(arrays: dict, info: dict | None = None) -> list[dict]:
    """Trigger events of one match, sorted by battle time. See the module docstring for caveats."""
    info = info or {}
    obs, act, tap, t = arrays["obs"], np.asarray(arrays["actions"]), np.asarray(arrays["tapped"], bool), np.asarray(arrays["t"], np.float64)
    if len(obs) == 0:
        return []
    deck = info.get("deck")
    el = np.round(obs[:, EL] * 10, 1)
    ev: list[dict] = []
    r = lambda x: round(float(x), 2)

    # plays (tapped only) -------------------------------------------------
    plays = []
    for i in np.flatnonzero(tap & (act > 0)):
        s, row, col = decode_action(int(act[i]))
        name, cost, kind = card_info(int(round(obs[i, HAND + s])), deck)
        p = {"t": r(t[i]), "type": "play", "card": name, "cost": cost, "kind": kind, "slot": s, "row": row, "col": col,
             "side": "left" if col < COLS // 2 else "right", "zone": zone(row), "elixir_before": float(el[i]),
             "mult": int(round(obs[i, MULT] * 3)), "i": int(i)}
        plays.append(p)
        ev.append(p)
        if len(plays) == 1:
            ev.append({"t": p["t"], "type": "first_play", "card": name, "delay": r(t[i] - t[0])})
        if kind == "spell":
            ev.append({"t": p["t"], "type": "spell_cast", "card": name, "row": row, "col": col, "zone": p["zone"]})
        elif kind == "building":
            ev.append({"t": p["t"], "type": "building_placed", "card": name, "row": row, "col": col, "zone": p["zone"]})
    play_t = np.array([p["t"] for p in plays])

    # plays the policy chose but that were not tapped (one event per contiguous run)
    skipped = (act > 0) & ~tap
    for s0, s1, closed in _episodes(skipped, t, 0.0, 0.0):
        ev.append({"t": r(t[s0]), "type": "play_skipped", "steps": int(skipped[s0:s1 + (not closed)].sum())})

    # elixir leak ---------------------------------------------------------
    for s0, s1, closed in _episodes(el >= FULL_ELIXIR - 0.05, t, 0.0, 0.3):
        ev.append({"t": r(t[s0]), "type": "elixir_full"})
        ev.append({"t": r(t[s1]), "type": "elixir_leak_end", "duration": r(t[s1] - t[s0]), "closed": closed})

    # game phase ----------------------------------------------------------
    mult = np.round(obs[:, MULT] * 3).astype(int)
    for m, name in ((2, "double_elixir"), (3, "triple_elixir")):
        hit = np.flatnonzero(mult >= m)
        if len(hit):
            ev.append({"t": r(t[hit[0]]), "type": name})
    hit = np.flatnonzero(obs[:, OT] > 0.5)
    if len(hit):
        ev.append({"t": r(t[hit[0]]), "type": "overtime"})

    # towers (smoothed) -----------------------------------------------------
    hp = _tower_hp(obs, t)
    tower_dmg_t = []      # times of our tower damage, for push defence
    for k in range(6):
        side, name = ("my" if k < 3 else "enemy"), TOWER_NAMES[k % 3]
        level, dead = hp[0, k], hp[0, k] <= 0
        for i in range(1, len(hp)):
            v = hp[i, k]
            if dead:
                break
            if level - v >= DMG_MIN or (v <= 0 < level):
                ev.append({"t": r(t[i]), "type": f"{'our' if side == 'my' else 'enemy'}_tower_damaged", "tower": name,
                           "hp_before": r(level), "hp_after": r(v)})
                if side == "my":
                    tower_dmg_t.append(float(t[i]))
                level = v
            if v <= 0:
                ev.append({"t": r(t[i]), "type": f"{'our' if side == 'my' else 'enemy'}_tower_destroyed", "tower": name})
                dead = True

    # enemy incursions --------------------------------------------------------
    n_en, mx = _enemy_on_our_half(obs)
    crossings = _episodes(n_en >= 1, t, CROSS_ON, CROSS_OFF)
    for j, (s0, s1, closed) in enumerate(crossings):
        tc = float(t[s0])
        x = float(mx[s0]) if not math.isnan(mx[s0]) else COLS / 2
        ev.append({"t": r(tc), "type": "enemy_crossed", "lane": "left" if x < COLS / 2 else "right", "x": r(x),
                   "units": int(n_en[s0]), "duration": r(t[s1] - tc)})
        # reaction = our first play within REACT_WINDOW, and before the next crossing claims it
        until = min(tc + REACT_WINDOW, float(t[crossings[j + 1][0]]) if j + 1 < len(crossings) else math.inf)
        nxt = np.flatnonzero((play_t > tc) & (play_t <= until))
        if len(nxt):
            p = plays[nxt[0]]
            ev.append({"t": p["t"], "type": "reaction", "delay": r(p["t"] - tc), "card": p["card"], "zone": p["zone"],
                       "crossed_t": r(tc)})

    push_end = -1.0
    for s0, s1, closed in _episodes(n_en >= PUSH_UNITS, t, 0.5, CROSS_OFF):
        # the push lasts until our half is clear of enemies (not just below PUSH_UNITS)
        clear = np.flatnonzero(n_en[s1:] == 0)
        e = s1 + int(clear[0]) if len(clear) else len(t) - 1
        cleared = bool(len(clear))
        ts, te = float(t[s0]), float(t[e])
        if ts <= push_end:
            continue  # a re-surge inside the same push
        push_end = te if cleared else float("inf")
        peak = int(n_en[s0:e + 1].max())
        defended = not any(ts <= d <= te + SMOOTH_S + 0.5 for d in tower_dmg_t)
        ev.append({"t": r(ts), "type": "big_push", "units": int(n_en[s0])})
        if cleared:
            ev.append({"t": r(te), "type": "push_cleared", "duration": r(te - ts), "peak_units": peak, "defended": defended})
            cp = [p for p in plays if te < p["t"] <= te + COUNTER_WINDOW and p["kind"] == "troop" and p["zone"] != "defensive"]
            if cp:
                ev.append({"t": cp[0]["t"], "type": "counter_push", "card": cp[0]["card"], "zone": cp[0]["zone"],
                           "delay": r(cp[0]["t"] - te)})

    # idle gaps ---------------------------------------------------------------
    marks = np.concatenate([[t[0]], play_t, [t[-1]]])
    for a, b in zip(marks[:-1], marks[1:]):
        if b - a > IDLE_GAP:
            ev.append({"t": r(a), "type": "idle_gap", "duration": r(b - a)})

    ev.sort(key=lambda e: e["t"])
    return ev


# ------------------------------------------------------------------ stats
STAT_DOCS = {
    "win": "1 win, 0 loss, 0.5 draw, nan unknown (from the result screen, info['result'])",
    "crowns_my": "our crowns read from the result screen (nan if not read)",
    "crowns_enemy": "enemy crowns read from the result screen (nan if not read)",
    "duration_s": "battle seconds covered by the recording (last t - first t)",
    "decisions": "policy decisions recorded (steps)",
    "taps": "cards actually played (tapped plays)",
    "cards_per_min": "tapped plays per minute of battle",
    "avg_elixir_at_play": "mean elixir reading at the moment of a tapped play",
    "avg_cost_played": "mean elixir cost of the cards played",
    "elixir_leak_s": "seconds with the elixir reading at 10 (leaking)",
    "near_full_s": "seconds with elixir >= 8 (leak risk; the reader rarely shows a full 10)",
    "time_to_first_play_s": "seconds from the first recorded step to our first tapped play",
    "crossings": "enemy incursions onto our half (badge episodes, >= 0.3 s)",
    "crossings_unanswered": f"incursions with no play of ours within {REACT_WINDOW:g} s (or before the next one)",
    "reaction_mean_s": "mean delay from an enemy crossing to our next play (answered ones only)",
    "reaction_median_s": "median delay from an enemy crossing to our next play",
    "pct_defensive": "share of plays deep on our side (rows 20-31)",
    "pct_bridge": "share of plays at the river / bridge (rows 15-19)",
    "pct_offensive": "share of plays on the enemy half (rows 0-14, mostly spells)",
    "left_share": "share of plays in the left lane (col < 9)",
    "troops_played": "troop cards played",
    "spells_cast": "spell cards played",
    "buildings_placed": "building cards played",
    "distinct_cards": "number of different cards played",
    "top_card_share": "share of plays taken by the most-played card",
    "max_enemy_our_half": "most enemy units seen on our half at once",
    "mean_enemy_our_half": "time-averaged enemy units on our half",
    "enemy_presence_share": "share of battle time with >= 1 enemy unit on our half",
    "big_pushes": f"episodes with >= {PUSH_UNITS} enemy units on our half (>= 0.5 s)",
    "pushes_defended": "big pushes cleared with no damage to our towers",
    "counter_pushes": f"troop plays at bridge / enemy half within {COUNTER_WINDOW:g} s after a push cleared",
    "our_tower_hp_lost": "sum over our 3 towers of HP fraction lost (smoothed; king never read)",
    "enemy_tower_hp_dealt": "sum over enemy 3 towers of HP fraction lost (smoothed; king never read)",
    "towers_destroyed": "enemy towers destroyed (as perceived)",
    "towers_lost": "our towers destroyed (as perceived)",
    "double_elixir_plays": "plays made at 2x or 3x elixir (agent clock >= 120 s)",
    "overtime_reached": "1 if the agent clock passed 180 s (overtime), else 0",
    "idle_gaps_10s": f"stretches of > {IDLE_GAP:g} s without a tapped play",
    "untapped_decisions": "steps where the policy chose a card but the tap was skipped",
}
RESULT_VALUE = {"win": 1.0, "loss": 0.0, "draw": 0.5}


def _num(x) -> float:
    return float("nan") if x is None else float(x)


def match_stats(arrays: dict, info: dict | None = None, evs: list[dict] | None = None) -> dict:
    """STAT_DOCS-named numbers for one match (nan where undefined, e.g. no plays)."""
    info = info or {}
    evs = events(arrays, info) if evs is None else evs
    obs, act, tap, t = arrays["obs"], np.asarray(arrays["actions"]), np.asarray(arrays["tapped"], bool), np.asarray(arrays["t"], np.float64)
    dt = _durations(t)
    el = np.round(obs[:, EL] * 10, 1) if len(obs) else np.zeros(0)
    by = lambda k: [e for e in evs if e["type"] == k]
    plays, react = by("play"), [e["delay"] for e in by("reaction")]
    n = len(plays)
    dur = float(t[-1] - t[0]) if len(t) else 0.0
    share = lambda f: sum(map(f, plays)) / n if n else float("nan")
    cards = Counter(p["card"] for p in plays)
    n_en, _ = _enemy_on_our_half(obs) if len(obs) else (np.zeros(0), None)
    hp = _tower_hp(obs, t) if len(obs) else np.ones((1, 6))
    lost = np.clip(hp[0] - hp[-1], 0, None)
    pushes = by("big_push")
    first = by("first_play")
    nan = float("nan")
    s = {
        "win": RESULT_VALUE.get(info.get("result"), nan),
        "crowns_my": _num(info.get("crowns_my")),
        "crowns_enemy": _num(info.get("crowns_enemy")),
        "duration_s": dur,
        "decisions": float(len(t)),
        "taps": float(n),
        "cards_per_min": n / dur * 60 if dur > 0 else nan,
        "avg_elixir_at_play": float(np.mean([p["elixir_before"] for p in plays])) if n else nan,
        "avg_cost_played": float(np.mean([p["cost"] for p in plays])) if n else nan,
        "elixir_leak_s": float(dt[el >= FULL_ELIXIR - 0.05].sum()),
        "near_full_s": float(dt[el >= NEAR_FULL - 0.05].sum()),
        "time_to_first_play_s": first[0]["delay"] if first else nan,
        "crossings": float(len(by("enemy_crossed"))),
        "crossings_unanswered": float(len(by("enemy_crossed")) - len(react)),
        "reaction_mean_s": float(np.mean(react)) if react else nan,
        "reaction_median_s": float(np.median(react)) if react else nan,
        "pct_defensive": share(lambda p: p["zone"] == "defensive"),
        "pct_bridge": share(lambda p: p["zone"] == "bridge"),
        "pct_offensive": share(lambda p: p["zone"] == "offensive"),
        "left_share": share(lambda p: p["side"] == "left"),
        "troops_played": float(sum(p["kind"] == "troop" for p in plays)),
        "spells_cast": float(len(by("spell_cast"))),
        "buildings_placed": float(len(by("building_placed"))),
        "distinct_cards": float(len(cards)),
        "top_card_share": max(cards.values()) / n if n else nan,
        "max_enemy_our_half": float(n_en.max()) if len(n_en) else 0.0,
        "mean_enemy_our_half": float((n_en * dt).sum() / dt.sum()) if dt.sum() > 0 else nan,
        "enemy_presence_share": float(dt[n_en >= 1].sum() / dt.sum()) if dt.sum() > 0 else nan,
        "big_pushes": float(len(pushes)),
        "pushes_defended": float(sum(e["defended"] for e in by("push_cleared"))),
        "counter_pushes": float(len(by("counter_push"))),
        "our_tower_hp_lost": float(lost[:3].sum()),
        "enemy_tower_hp_dealt": float(lost[3:].sum()),
        "towers_destroyed": float(len(by("enemy_tower_destroyed"))),
        "towers_lost": float(len(by("our_tower_destroyed"))),
        "double_elixir_plays": float(sum(p["mult"] >= 2 for p in plays)),
        "overtime_reached": float(bool(by("overtime"))),
        "idle_gaps_10s": float(len(by("idle_gap"))),
        "untapped_decisions": float(((act > 0) & ~tap).sum()),
    }
    assert list(s) == list(STAT_DOCS)
    return s


def card_plays(evs: list[dict]) -> dict[str, int]:
    """Per-card count of tapped plays (kept out of the stat list to hold it at ~40)."""
    return dict(Counter(e["card"] for e in evs if e["type"] == "play"))


# ------------------------------------------------------------------ CLI
SUSPECT_MIN_S, SUSPECT_MAX_S = 30.0, 400.0


def suspect(stats: dict) -> str | None:
    """Reason a recording does not look like one whole match (clock not reset, aborted early)."""
    if stats["duration_s"] < SUSPECT_MIN_S:
        return f"short ({stats['duration_s']:.0f} s)"
    if stats["duration_s"] > SUSPECT_MAX_S:
        return f"too long ({stats['duration_s']:.0f} s): battle clock never reset"
    return None


def _clean(x):
    return None if isinstance(x, float) and math.isnan(x) else (round(x, 4) if isinstance(x, float) else x)


def run(data: Path, out: Path | None) -> list[dict]:
    """Stats rows for every loadable match under data/<serial>/*.npz; written as JSONL to out."""
    from live.recorder import load_match  # cv2 import kept out of module import

    rows = []
    for f in sorted(Path(data).glob("*/*.npz")):
        try:
            arr, info = load_match(f)
            evs = events(arr, info)
            st = match_stats(arr, info, evs)
        except Exception as e:  # noqa: BLE001 - a broken file must not stop the batch
            print(f"skip {f}: {type(e).__name__}: {e}")
            continue
        rows.append({"serial": info.get("serial", f.parent.name), "file": str(f.relative_to(data)), "result": info.get("result"),
                     "suspect": suspect(st), "n_events": len(evs), "card_plays": card_plays(evs),
                     **{k: _clean(v) for k, v in st.items()}})
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def summary(rows: list[dict]) -> str:
    """Mean of every stat for wins / losses / draws / unknown (suspect recordings left out)."""
    ok = [r for r in rows if not r["suspect"]]
    groups = {g: [r for r in ok if (r["result"] or "unknown") == g] for g in ("win", "loss", "draw", "unknown")}
    groups = {g: v for g, v in groups.items() if v}
    lines = [f"{len(rows)} matches loaded, {len(rows) - len(ok)} suspect left out: "
             + ", ".join(f"{g} {len(v)}" for g, v in groups.items())]
    head = f"{'stat':24s}" + "".join(f"{g:>10s}" for g in groups)
    lines += [head, "-" * len(head)]
    for k in STAT_DOCS:
        cells = []
        for v in groups.values():
            xs = [r[k] for r in v if r[k] is not None]
            cells.append(f"{np.mean(xs):10.2f}" if xs else f"{'-':>10s}")
        lines.append(f"{k:24s}" + "".join(cells))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "phone")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "match_stats.jsonl")
    ap.add_argument("--summary", action="store_true", help="print mean per stat for wins vs losses vs unknown")
    a = ap.parse_args()
    rows = run(a.data, a.out)
    print(f"{len(rows)} matches -> {a.out}")
    for r in rows:
        if r["suspect"]:
            print(f"  suspect {r['file']}: {r['suspect']}")
    if a.summary:
        print(summary(rows))


if __name__ == "__main__":
    main()
