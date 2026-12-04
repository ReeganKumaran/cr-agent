"""Phone-match recorder, result-screen reader and the offline fine-tune (device-free)."""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from live.obs_builder import CARD_IDS, N_ACTIONS, OBS_DIM, build_mask, build_obs
from live.recorder import MatchRecorder, ResultWatcher, detect_result, load_match

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).parent / "fixtures"
EVID = ROOT / "training_evidence" / "images" / "dashboard_and_results"
DECK = ["knight", "archers", "giant", "fireball", "musketeer", "mini-pekka", "baby-dragon", "arrows"]


def fake_step(rng, t):
    """A plausible perceived state -> (obs, mask, legal action) built by the real obs builder."""
    hand = list(rng.choice(DECK, 4, replace=False))
    p = {"elixir": float(rng.uniform(0, 10)), "hand": hand, "next_card": [c for c in DECK if c not in hand][0], "time": t,
         "towers": {"my": [1.0, 1.0, 1.0], "enemy": [float(rng.uniform(0.3, 1)), 1.0, 1.0]},
         "units": [{"card": str(rng.choice(DECK[:3])), "side": "enemy", "x": float(rng.uniform(1, 17)), "y": float(rng.uniform(1, 30)), "hp": 1.0}]}
    obs = build_obs(p)
    mask = build_mask(obs)
    legal = np.flatnonzero(mask[1:]) + 1
    act = int(rng.choice(legal)) if len(legal) and rng.random() < 0.15 else 0
    return obs, mask, act


def record_match(root, serial, result, n=50, seed=0, crowns=(None, None)):
    rng = np.random.default_rng(seed)
    rec = MatchRecorder(serial, "checkpoints/ppo/final.pt", root=root)
    steps = []
    for i in range(n):
        obs, mask, act = fake_step(rng, i * 0.1)
        rec.step(obs, mask, act, tapped=act > 0 and i % 4 != 0, battle_t=i * 0.1, extra={"elixir": 5.0} if i == 3 else None)
        steps.append((obs, mask, act))
    return rec.end(result, *crowns), steps


# ------------------------------------------------------------------ recorder
def test_recorder_roundtrip(tmp_path):
    path, steps = record_match(tmp_path, "192.168.1.9:5555", "win", n=50, crowns=(3, 1))
    assert path is not None and path.exists() and path.with_suffix(".json").exists()
    assert path.parent.name == "192.168.1.9_5555"  # ':' is not safe in a folder name
    arr, info = load_match(path)
    assert arr["obs"].shape == (50, OBS_DIM) and arr["obs"].dtype == np.float32
    assert arr["mask"].shape == (50, N_ACTIONS) and arr["mask"].dtype == bool
    assert arr["actions"].shape == (50,) and arr["tapped"].shape == (50,) and arr["t"].shape == (50,)
    assert np.array_equal(arr["obs"], np.stack([s[0] for s in steps]))
    assert np.array_equal(arr["mask"], np.stack([s[1] for s in steps]))
    assert np.array_equal(arr["actions"], [s[2] for s in steps])
    assert info["serial"] == "192.168.1.9:5555" and info["result"] == "win"
    assert (info["crowns_my"], info["crowns_enemy"]) == (3, 1)
    assert info["n_steps"] == 50 and info["n_taps"] == int(arr["tapped"].sum())
    assert info["extra"] == [{"i": 3, "elixir": 5.0}]


def test_recorder_discards_short_and_resets(tmp_path):
    rec = MatchRecorder("abc", "x.pt", root=tmp_path)
    rng = np.random.default_rng(1)
    for i in range(19):
        rec.step(*fake_step(rng, i * 0.1), tapped=False, battle_t=i * 0.1)
    assert rec.active and rec.n_steps == 19
    assert rec.end("loss") is None and not rec.active
    assert rec.end("loss") is None  # ending twice is harmless
    assert not list(tmp_path.rglob("*.npz"))
    for i in range(25):
        rec.step(*fake_step(rng, i * 0.1), tapped=False, battle_t=i * 0.1)
    p1 = rec.end(None)
    for i in range(25):
        rec.step(*fake_step(rng, i * 0.1), tapped=False, battle_t=i * 0.1)
    p2 = rec.end("draw")
    assert p1 and p2 and p1 != p2  # same-second matches don't overwrite each other
    assert json.loads(p1.with_suffix(".json").read_text())["result"] is None
    with pytest.raises(ValueError):
        rec.end("victory")


# ------------------------------------------------------------------ result screen
RESULT_CASES = [
    (FIX / "result_win_3-1.png", ("win", 3, 1)),
    (FIX / "result_loss_0-3.png", ("loss", 0, 3)),
    (EVID / "phone_result_latest.png", ("win", 3, 1)),
    (EVID / "phone_result_tutorial_win_3-0.png", ("win", 3, 0)),
    (EVID / "phone_result_training_camp_loss_1-2.png", ("loss", 1, 2)),
]


@pytest.mark.parametrize("path,want", RESULT_CASES, ids=[p.name for p, _ in RESULT_CASES])
def test_detect_result(path, want):
    if not path.exists():
        pytest.skip(f"{path} missing")
    img = cv2.imread(str(path))
    for im in (img, cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)):  # resolution-independent
        r = detect_result(im)
        assert r is not None and (r["result"], r["crowns_my"], r["crowns_enemy"]) == want, r


def test_detect_result_rejects_non_result_screens():
    assert detect_result(np.full((2412, 1080, 3), 60, np.uint8)) is None
    for name in ("phone_live_agent_view_midbattle.jpg", "dashboard_live_view_midbattle.jpg"):
        if (EVID / name).exists():
            assert detect_result(cv2.imread(str(EVID / name))) is None, name
    battle = ROOT / "training_evidence" / "images" / "calibration" / "phone_battle.png"
    if battle.exists():
        assert detect_result(cv2.imread(str(battle))) is None


def test_result_watcher_needs_stable_reading():
    img = cv2.imread(str(FIX / "result_win_3-1.png"))
    blank = np.zeros_like(img)
    w = ResultWatcher(stable=3)
    assert [w.update(img) for _ in range(2)] == [None, None]
    assert w.update(img) == {"result": "win", "crowns_my": 3, "crowns_enemy": 1}
    assert w.update(img) is None  # fires once per result screen
    assert w.update(blank) is None


# ------------------------------------------------------------------ offline fine-tune
def _sim_available():
    from sim.env import TSX
    return TSX.exists() and shutil.which("node") is not None


@pytest.fixture
def phone_data(tmp_path):
    root = tmp_path / "phone"
    for k, res in enumerate(["win", "loss", "win", None]):
        record_match(root, f"dev{k % 2}", res, n=120, seed=10 + k)
    # a dry-run match (no taps) must be ignored too
    rec = MatchRecorder("dev9", "x.pt", root=root)
    rng = np.random.default_rng(99)
    for i in range(30):
        rec.step(*fake_step(rng, i * 0.1), tapped=False, battle_t=i * 0.1)
    rec.end("win")
    return root


def test_returns_discount():
    from agent.train_phone import match_returns
    g = match_returns(np.array([0.0, 0.1, 0.2]), 1.0, 0.9)
    assert np.allclose(g, [0.81, 0.9, 1.0], atol=1e-5)
    assert np.allclose(match_returns(np.array([5.0, 0.0, 0.0]), -1.0, 0.5), [-0.25, -0.5, -1.0])  # clock reset -> by index


def test_train_phone_dataset_and_finetune(phone_data):
    import torch
    from agent.common import CKPT, load_policy
    from agent.train_phone import finetune, load_dataset

    data, st = load_dataset(phone_data, gamma=0.999, keep_wait=0.1)
    assert (st["matches"], st["win"], st["loss"], st["unknown_result"], st["no_taps"]) == (3, 2, 1, 1, 1)
    assert st["rows_play"] == st["taps"] > 0 and st["rows"] == len(data["act"])
    signs = [set(np.sign(data["ret"][data["match"] == m])) for m in range(3)]
    assert sorted(signs, key=str) == [{-1.0}, {1.0}, {1.0}]  # one loss, two wins, one sign per match
    init = CKPT / "ppo" / "final.pt"
    if not init.exists():
        pytest.skip("no checkpoints/ppo/final.pt")
    pol, _ = load_policy(init, torch.device("cpu"))
    ref, _ = load_policy(init, torch.device("cpu"))
    before = [p.detach().clone() for p in pol.parameters()]
    hist = finetune(pol, ref, data, epochs=1, lr=1e-5, batch=64, log=lambda *_: None)
    assert np.isfinite(hist[0]["loss"]) and hist[0]["kl"] >= -1e-6
    assert any(not torch.equal(a, b) for a, b in zip(before, pol.parameters()))


def test_train_phone_main(phone_data, tmp_path, monkeypatch):
    import agent.common as common
    from agent.train_phone import main

    r = main(["--data", str(phone_data), "--dry-run"])
    assert r["stats"]["matches"] == 3
    if not (common.CKPT / "ppo" / "final.pt").exists():
        pytest.skip("no checkpoints/ppo/final.pt")
    monkeypatch.setattr(common, "METRICS", tmp_path / "metrics.jsonl")
    games = 4 if _sim_available() else 0
    out = tmp_path / "ckpt"
    r = main(["--data", str(phone_data), "--out", str(out), "--epochs", "1", "--eval-games", str(games), "--workers", "2"])
    assert (out / "candidate.pt").exists()
    assert (out / "final.pt").exists() == r["promoted"]
    if games == 0:
        assert not r["promoted"]  # no sim check -> never promoted
    row = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[-1])
    assert row["phase"] == "phone" and row["matches"] == 3


def test_result_animation_is_not_a_result():
    """Banners still sliding in, crowns not popped, no "Winner!" text: must not be read as a 0-0 draw."""
    import cv2
    from live.recorder import detect_result
    img = cv2.imread(str(Path(__file__).parent / "fixtures" / "result_animation_not_final.jpg"))
    assert detect_result(img) is None
