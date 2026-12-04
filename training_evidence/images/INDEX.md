# Image index

**Read this first.** The neural network was trained only on simulator game states, which are numbers (troop and tower positions, elixir, the cards in hand, tower health) from 20,000 simulated matches. It was **not trained on images**.

The images in this folder are what the agent reads on the real phone at play time (card recognition, screen calibration, enemy-troop badge detection, launcher buttons), plus screenshots of the dashboard and of match results. **None of them were used to train the model's weights.**

All files here are copies. The originals are untouched in `templates/`, `config/`, `deck_assets/` and the team's working folder. The phone screenshots are the team's own captures from their own phone (1080 x 2460 pixels).

| Subfolder | Files | What it holds |
|---|---|---|
| `hand_card_templates/` | 8 | One reference crop per card, used to recognise the 4 cards in hand |
| `ui_templates/` | 7 | Crops of buttons and labels the "Start match" launcher looks for |
| `calibration/` | 3 | The tile grid drawn on the real arena, the raw frame it was measured from, and the numbers |
| `perception_source_frames/` | 9 | Phone frames used to build and test the screen-reading code |
| `dashboard_and_results/` | 8 | Dashboard screenshots and match result screens |
| `training_charts/` | 5 | Charts drawn from the training logs and checkpoint files |

## hand_card_templates/

Crops of the card slots at the bottom of the team's own phone screen. At play time the agent compares each of the 4 hand slots against these crops (template matching) to know which cards it holds. Each crop shows the card art and the elixir cost drop at the bottom.

<img src="hand_card_templates/knight/phone_0.png" width="80" alt="Knight card crop"> <img src="hand_card_templates/archers/phone_1.png" width="80" alt="Archers card crop"> <img src="hand_card_templates/giant/phone_2.png" width="80" alt="Giant card crop"> <img src="hand_card_templates/minions/phone_3.png" width="80" alt="Minions card crop">

| Path | What it shows | What it is used for |
|---|---|---|
| `hand_card_templates/knight/phone_0.png` | Knight card, cost 3 (172 x 206 px) | Recognising Knight in a hand slot |
| `hand_card_templates/archers/phone_1.png` | Archers card, cost 3 (172 x 206 px) | Recognising Archers in a hand slot |
| `hand_card_templates/giant/phone_2.png` | Giant card, cost 5 (172 x 206 px) | Recognising Giant in a hand slot |
| `hand_card_templates/minions/phone_3.png` | Minions card, cost 3 (172 x 206 px) | Recognising Minions in a hand slot |
| `hand_card_templates/fireball/phone_0.png` | Fireball card, cost 4 (71 x 85 px) | Recognising Fireball in a hand slot |
| `hand_card_templates/mini-pekka/phone_2.png` | Mini P.E.K.K.A card, cost 4 (71 x 85 px) | Recognising Mini P.E.K.K.A in a hand slot |
| `hand_card_templates/arrows/phone_3.png` | Arrows card, cost 3 (71 x 85 px) | Recognising Arrows in a hand slot |
| `hand_card_templates/musketeer/phone_4.png` | Musketeer card, cost 4 (71 x 85 px) | Recognising Musketeer in a hand slot |

Notes: there is one crop per card. Four crops are 172 x 206 px and four are 71 x 85 px. The four large ones (Knight, Archers, Giant, Minions) are exact crops of `perception_source_frames/p6.png` (we checked with template matching: score 1.00, in hand-slot order). The four small ones are at a smaller scale and were not cropped from any frame in this folder.

## ui_templates/

Small crops of game menus. The "Start match" launcher looks for these on screen to know which screen the phone is showing and where to tap. It only ever opens a Training Camp match.

<img src="ui_templates/menu_training_camp.png" width="260" alt="Training Camp menu button"> <img src="ui_templates/training_confirm.png" width="360" alt="Training match confirmation text">

| Path | What it shows | What it is used for |
|---|---|---|
| `ui_templates/home_nav.png` | The word "Battle" from the bottom navigation bar, white on a blue-grey strip (160 x 50 px) | Recognising the home screen |
| `ui_templates/nav_battle_tab.png` | The crossed-swords icon (100 x 110 px) | Recognising the Battle tab in the bottom navigation bar |
| `ui_templates/menu_training_camp.png` | The blue "Training Camp" menu button with a target-and-sword icon (440 x 90 px) | Finding the Training Camp entry in the menu |
| `ui_templates/menu_training_camp_locked.png` | The same "Training Camp" button, greyed out (440 x 90 px) | Recognising the Training Camp entry when it is greyed out. No frame in this folder shows the greyed-out button |
| `ui_templates/training_confirm.png` | The text "Do you want to start a training match?" (700 x 70 px) | Recognising the confirmation dialog before a training match |
| `ui_templates/training_banner.png` | The text "Training Progress to unlock multiplayer battles" on a dark background (455 x 87 px) | A label the launcher recognises. The screen it was cropped from is not among the frames in this folder |
| `ui_templates/result_ok.png` | A blue "OK" button (260 x 115 px) | Recognising the result screen at the end of a match |

## calibration/

<img src="calibration/calibration.png" width="200" alt="Tile grid drawn on the real arena">

| Path | What it shows | What it is used for |
|---|---|---|
| `calibration/calibration.png` | A battle frame from the phone with a yellow tile grid drawn over the arena, red dots on the six tower centres and magenta boxes on the four hand slots | Checking by eye that the tile grid lines up with the real arena. The agent uses this mapping to turn a chosen tile into a screen tap |
| `calibration/phone_battle.png` | The same battle frame with nothing drawn on it: start of a match against an in-game trainer, enemy troops near the top left tower, one card in hand, elixir bar at 8 | The raw 1080 x 2460 frame the grid, the elixir-bar line and the tower health-bar positions were measured from |
| `calibration/calibration.json` | Numbers only: the four arena corners, the four hand-slot centres, the two ends of the elixir bar and the image size. Its own note says "Redmi 13 5G, auto-measured from the grass checkerboard (57.5 x 46.5 px tiles), river and battle UI" | The calibration the agent loads at play time. The corners span 1035 x 1488 px, which is 18 x 32 tiles of 57.5 x 46.5 px |

## perception_source_frames/

Phone frames the screen-reading code was built and tested on. These are inputs to hand-written image processing (colour thresholds and template matching), not training data for a neural network.

<img src="perception_source_frames/k0.png" width="200" alt="Mid-match frame with enemy troops and a destroyed tower"> <img src="perception_source_frames/overlay_test.png" width="300" alt="Detections drawn on the phone view, with the placement map">

<img src="perception_source_frames/badges_dbg.png" width="620" alt="Badge detector output on three frames">

| Path | What it shows | What it is used for |
|---|---|---|
| `perception_source_frames/p6.png` | Start of a match against an in-game trainer with a full hand: Knight, Archers, Giant, Minions. Elixir 10 | The frame the first 4 card templates were cropped from |
| `perception_source_frames/k0.png` | Mid-match frame, "Time left 1:36". A group of enemy troops with red level-3 badges near the right bridge. Our right tower is rubble. Hand: Minions, Knight, Arrows, Fireball | Building and testing enemy-troop detection (from the red level badges) and destroyed-tower detection |
| `perception_source_frames/n7.png` | A battle frame with no troops on the field, all six towers standing. Hand: Giant, Archers, Fireball, Knight | The "no detections" check: the detector should find nothing here |
| `perception_source_frames/badges_dbg.png` | Three frames side by side (`k0.png`, the calibration frame, `n7.png`) with the badge detector's output drawn on them. Left: yellow boxes on the five level-3 badges plus one on a red shape on top of a troop, and one cyan box at the river. Middle: yellow boxes on five of the seven level-1 badges we can see, two badges have no box. Right: no boxes | Debug picture of the badge detector. It shows what the detector finds and also what it misses |
| `perception_source_frames/overlay_test.png` | Left: the `k0.png` frame with the agent's overlay: green status text (elixir, towers, "enemy troops seen 6"), yellow circles on detections, red dots for troop positions, and a name and match score over each hand card. Right: a small map with red and blue tower outlines, the river row and red dots for the enemy troops | Test of the overlay and the placement map with enemy-troop detections |
| `perception_source_frames/h0.png` | The game's home screen: "Battle" button, bottom navigation bar, player name "Reegan", "No Clan" | The home screen the launcher's home templates come from. `home_nav.png` matches this frame closely (score 0.97). `nav_battle_tab.png` is a looser match (0.76), so it is not an exact crop of this frame |
| `perception_source_frames/h1.png` | The home screen with the menu open: Battle Log, Leaderboards, TV Royale, Training Camp, Tournaments, Inbox, Settings, Get Help, Supercell ID | Source for `menu_training_camp.png` (exact crop, score 1.00) |
| `perception_source_frames/h2.png` | The dialog "Do you want to start a training match? Note: You don't get rewards from the Training Camp." with No and OK buttons | Source for `training_confirm.png` (exact crop, score 1.00) |
| `perception_source_frames/ui_result.png` | A result screen: the trainer with 0 crowns, "Winner!" and 3 crowns for our side, a "Daily Battle Reward" chest and an OK button | Source for `result_ok.png` (exact crop, score 1.00). This file is byte-for-byte the same as `dashboard_and_results/phone_result_tutorial_win_3-0.png` |

## dashboard_and_results/

<img src="dashboard_and_results/dashboard_live_view_enemy_detection_v3.jpg" width="640" alt="Dashboard during a live match with enemy-troop detection">

<img src="dashboard_and_results/phone_result_latest.png" width="200" alt="Result screen: our side wins 3 crowns to 1">

| Path | What it shows | What it is used for |
|---|---|---|
| `dashboard_and_results/dashboard_live_view_midbattle.jpg` | The dashboard during a live match: phone view on the left, "Model decision: Wait" with a bar per option, a tile map titled "Where it would place Mini P.E.K.K.A", Start match and Stop agent buttons, status line "The agent (checkpoints/ppo/final.pt) is playing" | Shows the dashboard and which checkpoint is playing |
| `dashboard_and_results/dashboard_live_view_read_from_screen.jpg` | The dashboard scrolled down to the "Read from screen" table: hand, next card, tower health, battle clock, and "Units detected: 0 (no unit detector trained yet)". The top of the Training section is at the bottom edge and its values are partly cut off | Shows what the agent read from the screen in an earlier version, before enemy-troop detection was added. The Training tiles (latest 61.0%, best 61.5%, 20 epochs) match the 200-game rows of `runs/metrics.jsonl`. They are not the 1,000-game results, which are in `../EVIDENCE.md` |
| `dashboard_and_results/dashboard_live_view_streaming_v2.jpg` | The dashboard early in a match ("Time left 2:33"): "Model decision: Wait", hand Knight, Fireball, Minions, Arrows, and a larger tile map titled "Where it would place Minions" | A later dashboard layout with the larger placement map |
| `dashboard_and_results/dashboard_live_view_enemy_detection_v3.jpg` | The dashboard with a fourth tile, "Enemy troops seen: 6". The phone view has yellow circles on enemy badges and the map has red dots for enemy troops. In this capture one hand slot reads "unknown" | Shows enemy-troop detection feeding the dashboard. It also shows a card slot the template matcher did not recognise at that moment |
| `dashboard_and_results/phone_live_agent_view_midbattle.jpg` | A phone frame (394 x 900 px) with the agent's overlay: green status text, a name and match score over each hand card (fireball, archers, giant, arrows), and "wait p_wait 1.00, 7 ms, LIVE" at the bottom. The text says "units 0" | What the agent read from the screen during a match, before enemy-troop detection |
| `dashboard_and_results/phone_result_tutorial_win_3-0.png` | Result screen: the trainer 0 crowns, "Winner!" and 3 crowns for our side | Record of the tutorial match, won 3 to 0 |
| `dashboard_and_results/phone_result_training_camp_loss_1-2.png` | Result screen: "Winner!" over the trainer with 2 crowns, 1 crown for "Reegan", overtime clock visible | Record of a Training Camp match, lost 1 to 2 in overtime |
| `dashboard_and_results/phone_result_latest.png` | Result screen: the trainer 1 crown, "Winner!" and 3 crowns for "Reegan", overtime clock visible | Record of the latest Training Camp match, won 3 to 1 in overtime |

## training_charts/

Copies of the five charts in `../charts/`. They are drawn by `../build_evidence.py` from the training logs (`runs/metrics.jsonl`, `runs/final_eval.json`) and the checkpoint files. They are outputs of training, not inputs to it.

<img src="training_charts/02_win_rate_by_epoch.png" width="620" alt="Win rate vs the built-in bot by epoch">

<img src="training_charts/05_init_fingerprint.png" width="620" alt="Distance from the trained model to fresh random models, by seed">

| Path | What it shows | What it is used for |
|---|---|---|
| `training_charts/01_imitation_training.png` | Two panels for imitation epochs 1 to 5. Left: training loss falls from 2.80 to 0.60 and validation loss ends at 0.57. Right: validation accuracy against the teacher bot ends at 97.6% (wait or which card), 91.7% (tile within 1) and 77.7% (exact tile) | Shows the model learning to copy the teacher from random weights |
| `training_charts/02_win_rate_by_epoch.png` | Win rate against the simulator's built-in bot at every epoch: 0 wins in 200 at random init, then imitation epochs 1 to 5 and PPO epochs 1 to 14, with grey 95% bars. Dashed lines mark the 1,000-game results, 46.7% and 51.7% | The headline curve. Each point is only 200 games, so the dashed 1,000-game lines are the result to trust |
| `training_charts/03_ppo_kl_entropy.png` | Two panels for PPO epochs 1 to 14. Left: KL distance from the imitation model rises from 0 to a peak near 0.038 and ends at 0.030. Right: policy entropy stays between about 0.07 and 0.09 | Shows PPO moved the policy a small, bounded distance from the imitation model. Epoch 1 is exactly 0 because only the value head was trained in it |
| `training_charts/04_weights_changed.png` | Bars per part of the network. Left: change from random init to the imitation model, 10% to 34%, and 0% for the value head. Right: change from the imitation model to the final model, 0.1% to 0.9%, and 8.5% for the value head | Shows which weights each training stage moved. The random init is rebuilt from seed 0, not loaded from a saved file |
| `training_charts/05_init_fingerprint.png` | Six bars: L2 distance from the imitation model to a fresh random model built with seeds 0 to 5. Seed 0 is 17.2; the others are 156.4 to 159.1 | The most direct evidence that training started from our own random initialisation: seed 0 is the seed the training script sets |
