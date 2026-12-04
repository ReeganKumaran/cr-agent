# Clash of Royals (thanni lorry)

*cr-agent*: a small deep-learning agent that plays Clash Royale in real time on an Android phone or emulator.
The **policy is trained from random weights** in a headless simulator, first by imitating the
simulator's built-in bot, then with PPO and self-play. It has about 0.85 M parameters.
No pre-trained gameplay or policy weights are used anywhere.

> **Use only Training Camp or Friendly Battles, on a secondary account.** Automating the game
> can break Supercell's Terms of Service.

## Results

Measured on 1,000 fresh-seed games per row against the simulator's built-in bot (seeds never used in training). At 1,000 games a win rate is accurate to about ±1.6 points.

| Policy | Win rate, same deck as the bot | Win rate, bot gets a random deck |
|---|---|---|
| Random legal actions | 0% (0/200) | not measured |
| Model at random init | 0% (0/200) | not measured |
| Imitation of the built-in bot (epoch 4) | 46.7% | 61.7% |
| + PPO vs bot, then self-play (final, epoch 14) | **51.7%** | **66.9%** |
| PPO epoch 12 | 56.0% | 64.0% |

For reference, the built-in bot mirrored onto our side wins 44.5% (same deck, 200 games).
The per-epoch curve in `runs/metrics.jsonl` uses 200 fixed seeds per epoch, so single epochs swing by several points (PPO epochs ranged from 37% to 61.5%).

Speed: about 120 headless games per second on an Apple M5 with 8 Node workers; a PPO epoch takes about 80 seconds.

## Layout

| Path | What |
|---|---|
| `vendor/sim/` | Simulator: a third-party open-source Clash Royale clone, used **unmodified**. We did not write it and it is not included in this repo (see Quick start). |
| `sim/server.ts` | JSON-lines server running N parallel battles (run via `tsx`) |
| `sim/env.py` | Vectorized Python env (multi-process Node workers) |
| `agent/model.py` | Board-as-tokens transformer policy (d=128, 3 layers, 4 heads) |
| `agent/train_bc.py` | Imitation of the built-in bot (mirrored onto our side) |
| `agent/train_ppo.py` | PPO with action masking, KL toward the BC policy, then self-play |
| `live/` | ADB device, calibration, perception, live play |
| `dashboard/app.py` | Streamlit dashboard (`runs/metrics.jsonl`, `runs/live.jsonl`) |
| `tests/` | pytest: masks, determinism, teacher legality, live-mask == sim-mask |

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install torch numpy opencv-python pillow adbutils ultralytics streamlit pytest
npm install                                 # tsx for the sim server
npm run setup:sim -- <simulator-git-url>    # clone the third-party simulator into vendor/sim
.venv/bin/python -m pytest -q tests
.venv/bin/python -m sim.bench_random        # random policy vs bot (expect ~0% wins)
.venv/bin/python -m agent.train_bc          # 20k teacher games -> BC policy
.venv/bin/python -m agent.train_ppo         # PPO vs bot, then self-play
.venv/bin/streamlit run dashboard/app.py
```

## Simulator interface

- One step is 0.5 s, i.e. 15 ticks at 1/30 s.
- The player side is the agent. The enemy is the built-in bot, or a frozen past policy (self-play).
- **Observation** (399 floats):
  - 64 entity tokens, each `[type, side, x/18, y/32, hp fraction, valid]`. Towers come first.
  - Globals: elixir, time, overtime, elixir multiplier, 6 tower HP fractions, 4 hand cards, the next card.
  - The enemy's view is y-mirrored, so every policy sees itself at the bottom.
- **Actions** (2305): `0` = wait, else `1 + slot*576 + row*18 + col`. A tile's centre is `(col+.5, row+.5)`.
- **Legal mask**: from the sim's own `checkDeploy`, plus affordability. Grids are cached per tower state.
- **Reward**: +1 for a win, −1 for a loss, plus 0.5 × the change in tower-damage difference.
- Each deck is shuffled with a seed. The vendored sim deals the hand in deck order, so this adds variety. The same seeds always give identical games.
- **Teacher**: the bot is hard-wired to the enemy side. To get its move for our side, we run it on a y-flipped deep copy of the battle and read back the card and position. The real battle is never touched, and the vendor code is unchanged.

## Model

- Tokens: `[CLS, STATE, HAND×4, NEXT, UNIT×64]`.
- **Gate head** (5 outputs: wait + 4 slots): a wait logit, plus a pointer from CLS to the hand tokens.
- **Tile head** (18×32): 576 learned tile queries plus the chosen card. They cross-attend to the board tokens.
- **Value head**: reads a detached CLS.
- **Decoding** is split: play-vs-wait at temperature 0.1 (near-greedy), card and tile at 0.3. PPO scores actions under the same tempered distribution it samples from.

Ideas borrowed (MIT) from [hastylmao/Hasty-CR](https://github.com/hastylmao/Hasty-CR) `tools/league/model.py`:
board-as-tokens policy, card pointer + wait logit, 18×32 tile head, detached value head, and split
play/wait vs card decoding. No code or weights from it are used.

## Perception (real screen → same observation)

- **Elixir**: purple-pixel fraction along the calibrated bar.
- **Hand**: template matching against crops you capture once (`live/capture_templates.py`).
- **Next card**: inferred from your 8-card deck and the play cycle.
- **Enemy troops**: positions are read from the crimson level badge above each enemy troop (`detect_badges`, a colour rule, not a trained model). This gives positions only, not troop types, and our own troops are not seen.
- **No trained detector yet**: `live/train_yolo.py` can train an optional YOLOv8n screen detector on a Roboflow dataset (starting from Ultralytics' COCO weights, or from random weights with `--init scratch`). It has not been run, and no detector weights exist in this project. It would be a perception model (pixels → boxes) and would make no decisions.
- **Tower HP**: rough, from the width of the coloured health bar. A destroyed princess tower is detected when its roof colour disappears.

### On the phone so far

Four matches, all against the game's own trainers (tutorial and Training Camp):

| Match | What the agent could see | Result |
|---|---|---|
| Tutorial | elixir, hand, towers | Won 3–0 |
| Training Camp | elixir, hand, towers | Lost 1–2 (overtime) |
| Training Camp | elixir, hand, towers | Lost 0–3 |
| Training Camp | + enemy troop positions | Won 3–1 (overtime) |

In the 0–3 loss, 15 of its 17 plays were attacks at one bridge and none were defensive. With enemy positions visible, 9 of 29 plays were defensive. One match after the change is not proof.

Two later Training Camp matches, with the elixir-reserve guard described below: won 2–0 (guard switched on partway through) and lost 0–1.

### Elixir-reserve guard (a hand-written rule, not learned)

The policy copies the simulator bot's habit of answering every enemy on its side the moment it can afford a card. On the phone that left it with under 1 elixir after 22 of 29 plays, so it had nothing when a real push arrived. `live/play.py --reserve 3` (set in `config/launcher.json`, `0` turns it off) keeps 3 elixir back unless an enemy is near our towers, four or more enemies are on our side, or elixir is nearly full. In one full match with it on, plays that left under 1 elixir fell to 14 of 27 and time spent broke while enemies were visible fell from 98 s to 59 s, but it also attacked less (one Giant in the whole match, no damage to enemy towers) and lost that match 0–1. It is therefore **off by default**. The real fix is retraining.

Use the deck the agent trained with, so the sim matches the real game:
**Knight, Archers, Giant, Fireball, Musketeer, Mini P.E.K.K.A, Baby Dragon, Arrows.**

## Live play

```bash
.venv/bin/python -m live.device                 # adb check + capture latency
.venv/bin/python -m live.calibrate              # click 4 arena corners, 4 hand slots, elixir ends
.venv/bin/python -m live.capture_templates      # label hand-card crops once
.venv/bin/python -m live.preview                # perception overlay + FPS
.venv/bin/python -m live.play --ckpt checkpoints/ppo/final.pt --dry-run
.venv/bin/python -m live.play --ckpt checkpoints/ppo/final.pt          # taps for real
```
