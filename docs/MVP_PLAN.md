# Clash of Royals: where we are, and the plan from here

Team Thanni Lorry. Written 5 Dec 2026, from numbers measured that night.

## 1. Are we winning because of the account, or because of the model?

**Not the account.** Training Camp matches the trainer to your own level, and both test accounts are low level:

| Phone | Account | Our towers | Trainer's towers | Card levels |
|---|---|---|---|---|
| OnePlus | 114 trophies | King level 3, 1,624 HP princess towers | King level 3, 1,624 HP | ours 2–4, trainer's 2–4 |
| Samsung | 0 trophies | King level 1, 1,400 HP | King level 1, 1,400 HP | ours level 1, trainer's troops level **2** |

On the Samsung the trainer's troops are a level higher than ours, and we still win most matches.

**But "winning in Training Camp" is not the same as "good model".** The trainer AI is weak. The clean way to separate the two is a control experiment: the same phone, the same loop and the same deck, but random legal moves instead of the model.

We ran it on the Samsung that night (same deck, same trainer, recording off so these games never reach training):

| Who played | Training Camp result |
|---|---|
| Random legal moves | lost **2 of 2** (0–1, 0–1) |
| Our model, same two phones, same hours | won **20 of 25** (80%) |

**What this shows:** the trainer does beat a player with no plan, so the wins are not just a weak opponent. If random play were as good as our model (80%), it would lose 2 of 2 only about 4% of the time. Two matches is a small sample, so read this as strong support, not proof. More control matches would firm it up.

**Where the real evidence that the model learned comes from** is the simulator. There both sides have the same deck and card levels, and the opponent is the built-in bot:

| Policy | Win rate vs the bot (1,000 games) |
|---|---|
| Random legal moves | 0% |
| After imitation | 47% |
| After PPO | 52.1% |
| After fine-tuning on real phone matches | 54.0% (within noise of 52.1%) |

## 2. The odds

- **Result:** both phones together have won 18 of 22 Training Camp matches (82%).
- **Uncertainty:** the 95% confidence interval is 61%–93%, so the true win rate against these trainers is very likely above 60%.
- **What it does not say:** anything about real players. Training Camp trainers are much weaker than people.

## 3. Training progress right now

1. **Random weights → imitation:** the model copied the built-in bot over 20,000 simulator matches (0% → 47%).
2. **PPO:** reinforcement learning against the bot, then against older copies of itself (→ 52%).
3. **Real-match fine-tuning** (running live):
   - Every finished phone match is recorded: what the model saw, what it did, whether the tap was sent, and the result read from the final screen.
   - After every 2 new matches, the model is fine-tuned with advantage-weighted learning. Wins push it toward what it did, losses away from it, and a KL anchor stops a few games from wrecking it.
   - **Safety check:** a new model goes live only if it wins at least as often as the current one over 500 simulator games.
   - **So far:** 30 matches with a checked result, out of 44 recorded. That produced 11 fine-tunes: 7 promoted and 4 rejected by the safety check.
   - **Honest reading:** real-match training has not clearly improved the simulator score (+1.9 points on 1,000 games is within noise). It works mechanically, and with this little data it mostly polishes the model.

## 4. Does it carry over to a fresh account?

**Yes. The model is a file (`checkpoints/phone/final.pt`), not tied to any account.** It never sees trophies or card levels; it sees the board, the elixir and the hand.

What changes on another account:
- **Deck.** A card the model never trained with is shown to it as the closest card it knows, for example Goblin Hut as Tombstone. That works, but it is weaker than a trained card.
- **Card levels and opponents.** These change who wins, not what the model has learned.

## 5. PvP ("continue with PvP")

**We should not automate ladder or real PvP matches.** It is against Supercell's terms (bots in matches against real people), it can get the account banned, and it would put a bot against people who did not agree to it. Our rule from day one is Training Camp and Friendly Battles only, on secondary accounts.

**The useful version is Friendly Battles between our own two phones.**
- The OnePlus account and the Samsung account become friends, then challenge each other.
- Both sides are our model, so this is real self-play on real phones.
- It is a much harder opponent than the trainers, both results are training data, and nobody else is involved.

To build it, the watchdog needs four more button templates: Social tab, friend, Friendly Battle, Accept. That is about half a day of work.

## 6. 30–40 match stats with trigger events

`agent/match_stats.py` reads every recorded match and produces:

- **Trigger events**, each with a time and details: a card played, elixir full (leaking) and back below full, an enemy crossing the river, a big enemy push, a tower damaged or destroyed, double elixir, overtime, a counter-push, a spell, a building, and our reaction time after an enemy crossing.
- **Per-match stats**, about 35 of them: tempo, elixir leaked, reaction times, lane and zone split, spell and building use, pushes faced and defended, tower damage dealt and taken, and per-card use.

Run it with `python -m agent.match_stats --summary`. On the 43 usable recordings (25 wins, 6 losses, 12 with unknown result) it shows:

| Stat | Wins | Losses | What it suggests |
|---|---|---|---|
| Plays at the bridge | 72% | 36% | wins come from pressure at the bridge |
| Plays deep in defence | 18% | 52% | losses are spent defending |
| Time with an enemy on our half | 19% | 50% | losses face far more pressure |
| Left-lane share | 75% | 94% | the model is very one-sided; worth fixing |
| Decisions where the tap was skipped | 86 | 143 | in losses it wants to play more often than it can |
| Spells cast | 4.5 | 6.8 | more spells spent in losses |

Only 6 losses so far, so treat these as leads, not conclusions.

**What the stats can't see yet:**
- King tower HP is never read, so king damage isn't measured.
- Our own troops aren't seen at all.
- Enemy troops are positions from their level badges, with no troop types, so pushes and river crossings are approximate.
- Elixir almost never reaches a full 10, because the model spends early. "Time at 8 or more elixir" is the more useful number.

**How the stats drive strategy:**
1. **Find weaknesses.** Compare wins with losses. Example: if losses show more elixir leaked or slower reactions to river crossings, that is the next thing to train.
2. **Reward shaping in the simulator.** Add small rewards for the good triggers (defending a push without tower damage, counter-pushing) and penalties for the bad ones (leaking elixir), then retrain with PPO.
3. **Strategy gates.** A thin layer on top of the model can act on triggers: always defend when 3 or more enemies are on our half, never sit at 10 elixir for more than 2 s. Every gate is switchable and A/B-tested in the simulator first, like the reserve guard we tested and turned off.
4. **Dashboard.** Show the live triggers as they happen, and stats per match and per phone.

## 7. MVP plan, in order

| # | Step | Effort | Done when |
|---|---|---|---|
| 1 | Control experiment: random moves vs model, in Training Camp | done tonight | numbers in section 1 |
| 2 | Match stats + triggers from recordings | done tonight | the stats table above |
| 3 | Stats on the dashboard (per phone, live triggers) | 0.5 day | visible during the demo |
| 4 | Friendly Battle self-play between our two phones | 0.5–1 day | the watchdog runs phone-vs-phone matches by itself |
| 5 | Reward shaping from triggers, retrain in the simulator | 1 day | a 1,000-game simulator win rate above 52% that holds up |
| 6 | Troop detector, so the model knows which enemy troops it faces | 2–3 days | enemy types appear in the observation |
| 7 | Run the model on the phone itself (section 8) | 2–4 days | a phone plays with no laptop attached |

## 8. Running the model on the phone itself

**Measured tonight:**
- **Export:** the policy exports to ONNX as `mobile/policy.onnx`, with `python -m mobile.export_onnx`. It is **3.5 MB**.
- **Accuracy:** the exported model gives the same answers as PyTorch, within 0.000003 in probability.
- **Speed:** **2.9 ms per decision** with ONNX Runtime on the laptop CPU.
- **Phones:** both are arm64 with 8 cores (OnePlus SM7550 with 7.4 GB RAM, Samsung s5e8535 with 5.6 GB). We have not run it on a phone yet. A model this size typically runs in tens of milliseconds on mobile CPUs, which is well inside our 0.5 s decision interval.

**What a fully on-phone version needs**, all in one Android app:

| Part | Today (laptop) | On the phone |
|---|---|---|
| Screen capture | scrcpy over USB | MediaProjection API (the user taps "Start now" once) |
| Perception | Python + OpenCV | OpenCV for Android (same template matching and colour rules), or Kotlin ports of them |
| Model | PyTorch | ONNX Runtime Mobile (or ExecuTorch), the 3.5 MB file above |
| Taps | `adb shell input tap` | AccessibilityService `dispatchGesture` |
| Menus, watchdog | Python watchdog | the same state machine in Kotlin |
| Learning | laptop | stays on the laptop: the phone uploads match recordings, the laptop sends back a new model |

**Effort:** 2–4 days for one person who knows Android. **Risks:**
- MediaProjection asks for consent every session.
- Accessibility automation in a game is exactly what the game's terms forbid outside our Training Camp rule.
- Perception has to be ported and re-checked.

**Recommendation for the hackathon demo:** the fastest honest step is a small Android app that loads `policy.onnx` and shows its decision on the phone, while capture and taps stay on the laptop. That proves the model runs on mobile. The full no-laptop version is the first item on the roadmap.

## 9. Roadmap after the hackathon

1. **Phone-vs-phone self-play** through Friendly Battles, so the model trains against itself in the real game.
2. **Troop detector** trained on our own labelled frames, so the model knows enemy troop types and sees its own troops.
3. **Stats-driven training:** reward shaping, and a curriculum of harder trainers, then friendlies.
4. **On-device app:** capture, perception, model and taps all on the phone, with learning on a laptop or server.
5. **Bigger simulator runs:** longer PPO and self-play leagues, plus a wider card pool so any deck works.
