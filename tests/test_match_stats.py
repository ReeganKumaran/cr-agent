"""Per-match events and stats (agent/match_stats.py) on a synthetic recording and the real ones."""
from pathlib import Path

import numpy as np
import pytest

from agent.match_stats import STAT_DOCS, card_info, events, match_stats, run, summary
from live.obs_builder import COLS, TILES, build_obs

ROOT = Path(__file__).resolve().parent.parent
DECK = ["knight", "archers", "giant", "fireball", "musketeer", "mini-pekka", "baby-dragon", "arrows"]
HAND = ["knight", "archers", "fireball", "giant"]
DT = 0.1


def act(slot: int, row: int, col: int) -> int:
    return 1 + slot * TILES + row * COLS + col


# t -> (action, tapped)
PLAYS = {50: (act(0, 24, 3), True),      # 5.0 s knight, defensive left
         215: (act(1, 18, 14), True),    # 21.5 s archers, bridge right: reaction 1.5 s to the 20 s crossing
         270: (act(3, 17, 4), True),     # 27.0 s giant, bridge: counter-push 2 s after the push cleared
         300: (act(1, 20, 9), False),    # 30.0 s policy wanted archers, tap skipped
         330: (act(2, 6, 14), True)}     # 33.0 s fireball on the enemy half


def synthetic(n: int = 400) -> tuple[dict, dict]:
    """40 s at 10 Hz: elixir 10 for 10-13 s, 3 enemy units on our half 20-25 s (left lane),
    our left tower 1.0 -> 0.6 at 30 s, enemy right tower destroyed at 35 s."""
    obs, acts, taps, ts = [], [], [], []
    for i in range(n):
        t = i * DT
        on_ours = 200 <= i < 250
        units = [{"card": "knight", "side": "enemy", "x": 3.0 + k, "y": 20.0 if on_ours else 8.0, "hp": 1.0} for k in range(3)]
        p = {"elixir": 10.0 if 100 <= i < 130 else 5.0, "hand": HAND, "next_card": "musketeer", "time": t,
             "towers": {"my": [0.6 if i >= 300 else 1.0, 1.0, 1.0], "enemy": [1.0, 0.0 if i >= 350 else 1.0, 1.0]},
             "units": units}
        obs.append(build_obs(p))
        a, tap = PLAYS.get(i, (0, False))
        acts.append(a), taps.append(tap), ts.append(t)
    arrays = {"obs": np.stack(obs), "actions": np.array(acts, np.int16), "tapped": np.array(taps), "t": np.array(ts, np.float32)}
    return arrays, {"result": "win", "crowns_my": 1, "crowns_enemy": 0, "deck": DECK}


def one(evs, kind):
    hits = [e for e in evs if e["type"] == kind]
    assert len(hits) == 1, (kind, hits)
    return hits[0]


def test_synthetic_events():
    arr, info = synthetic()
    evs = events(arr, info)
    assert [e["t"] for e in evs] == sorted(e["t"] for e in evs)
    plays = [e for e in evs if e["type"] == "play"]
    assert [(p["card"], p["zone"], p["side"]) for p in plays] == [
        ("knight", "defensive", "left"), ("archers", "bridge", "right"), ("giant", "bridge", "left"), ("fireball", "offensive", "right")]
    assert plays[0]["t"] == pytest.approx(5.0) and plays[0]["cost"] == 3 and plays[0]["elixir_before"] == 5.0
    assert one(evs, "first_play")["delay"] == pytest.approx(5.0)
    assert one(evs, "spell_cast")["card"] == "fireball"
    assert one(evs, "elixir_full")["t"] == pytest.approx(10.0)
    assert one(evs, "elixir_leak_end")["duration"] == pytest.approx(3.0, abs=0.11)
    cross = one(evs, "enemy_crossed")
    assert cross["t"] == pytest.approx(20.0) and cross["lane"] == "left" and cross["units"] == 3
    react = one(evs, "reaction")
    assert react["delay"] == pytest.approx(1.5) and react["card"] == "archers"
    assert one(evs, "big_push")["t"] == pytest.approx(20.0)
    cleared = one(evs, "push_cleared")
    assert cleared["t"] == pytest.approx(25.0) and cleared["peak_units"] == 3 and cleared["defended"]
    cp = one(evs, "counter_push")
    assert cp["card"] == "giant" and cp["delay"] == pytest.approx(2.0)
    dmg = one(evs, "our_tower_damaged")
    assert dmg["tower"] == "left" and 30.0 <= dmg["t"] <= 31.5 and dmg["hp_after"] == pytest.approx(0.6)
    assert 35.0 <= one(evs, "enemy_tower_destroyed")["t"] <= 36.5 and one(evs, "enemy_tower_destroyed")["tower"] == "right"
    assert one(evs, "play_skipped")["t"] == pytest.approx(30.0)
    assert one(evs, "idle_gap")["duration"] == pytest.approx(16.5)
    assert not [e for e in evs if e["type"] in ("our_tower_destroyed", "double_elixir", "overtime", "building_placed")]


def test_synthetic_stats():
    arr, info = synthetic()
    s = match_stats(arr, info)
    assert list(s) == list(STAT_DOCS) and 30 <= len(s) <= 40
    assert s["win"] == 1.0 and s["crowns_my"] == 1 and s["taps"] == 4 and s["decisions"] == 400
    assert s["time_to_first_play_s"] == pytest.approx(5.0)
    assert s["elixir_leak_s"] == pytest.approx(3.0, abs=0.11)
    assert s["avg_elixir_at_play"] == pytest.approx(5.0) and s["avg_cost_played"] == pytest.approx(3.75)
    assert s["crossings"] == 1 and s["crossings_unanswered"] == 0 and s["reaction_mean_s"] == pytest.approx(1.5)
    assert (s["pct_defensive"], s["pct_bridge"], s["pct_offensive"], s["left_share"]) == (0.25, 0.5, 0.25, 0.5)
    assert s["spells_cast"] == 1 and s["troops_played"] == 3 and s["buildings_placed"] == 0
    assert s["big_pushes"] == 1 and s["pushes_defended"] == 1 and s["counter_pushes"] == 1
    assert s["max_enemy_our_half"] == 3 and s["enemy_presence_share"] == pytest.approx(0.125, abs=0.01)
    assert s["our_tower_hp_lost"] == pytest.approx(0.4) and s["enemy_tower_hp_dealt"] == pytest.approx(1.0)
    assert s["towers_destroyed"] == 1 and s["towers_lost"] == 0
    assert s["untapped_decisions"] == 1 and s["idle_gaps_10s"] == 1 and s["overtime_reached"] == 0


def test_alias_undone_from_deck():
    from live.obs_builder import CARD_INDEX
    assert card_info(CARD_INDEX["tombstone"], ["goblin-hut", "knight"]) == ("goblin-hut", 4, "building")
    assert card_info(CARD_INDEX["tombstone"], ["tombstone", "knight"]) == ("tombstone", 3, "building")
    assert card_info(CARD_INDEX["baby-dragon"], ["minions"])[0] == "minions"


PHONE = ROOT / "data" / "phone"


@pytest.mark.skipif(not any(PHONE.glob("*/*.npz")), reason="no recorded phone matches")
def test_real_recordings_smoke(tmp_path):
    out = tmp_path / "stats.jsonl"
    rows = run(PHONE, out)
    assert rows and len(out.read_text().splitlines()) == len(rows)
    for r in rows:
        assert all(k in r for k in STAT_DOCS) and r["taps"] == sum(r["card_plays"].values())
        assert r["duration_s"] >= 0 and (r["pct_defensive"] is None or 0 <= r["pct_defensive"] <= 1)
    assert "win" in summary(rows).splitlines()[1] or "unknown" in summary(rows).splitlines()[1]
