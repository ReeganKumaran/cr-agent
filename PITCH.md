# Clash of Royals: pitch script

Team Thanni Lorry. About 2½ minutes spoken, plus questions.
Lines in quotes are what you say. Lines in brackets are what you do.

## 1. Opening (15 seconds)

[Hold up the phone, or point at it on the desk. Do not touch it.]

"Hi, we are team Thanni Lorry. This phone is playing Clash Royale right now, and nobody is touching it. The player is a small neural network that we trained ourselves, starting from random numbers."

## 2. What we built (20 seconds)

"Our project is called Clash of Royals. It is an AI agent that watches the real game screen, decides which card to play and where, and taps the phone by itself. The model is tiny: 850 thousand parameters. It uses no pre-trained game-playing model."

## 3. How it works (70 seconds)

"It works in four steps.

One: practice. The real game is too slow to learn from, so the agent practises in an open-source Clash Royale simulator. We did not write that simulator. We wrote the bridge that runs about 120 matches every second on a laptop.

Two: the brain. The model reads the board as a list of tokens: one for every troop and tower, plus the cards in hand and the elixir. Then it answers two questions. Which card, or should I wait? And which of the 576 tiles?

Three: training. First it copies the simulator's built-in bot for 20,000 matches. That takes it from zero wins to about 47 percent. Then it plays against the bot and against older copies of itself, using reinforcement learning, and reaches about 52 percent.

Four: the real phone. A video stream shows us the phone screen. We read the elixir bar, the four cards and the tower health. We turn that into the same input the simulator gives. The model's answer goes back to the phone as two taps: the card, then the tile."

## 4. Demo (30 seconds)

[Show the dashboard at localhost:8501, "Live phone view".]

"This is our dashboard. On the left is the live phone screen. In the middle is what the model wants to do right now. On the right is a map of where it wants to place the card."

[Click **Start match**.]

"When I press Start match, it opens the game, starts a Training Camp match, and plays it."

## 5. Results (20 seconds)

"We tested against the simulator's bot over 1,000 matches, with the same deck on both sides. Random play wins 0 percent. After imitation it wins 47 percent. After reinforcement learning, 52 percent. When the bot gets a random deck, we win 67 percent. On the phone, going from a frame to a tap takes about a tenth of a second. In its first four matches on the real phone it won two and lost two. It lost to the Training Camp trainer while it could not see enemy troops. After we taught it to see them, it beat the same trainer 3 crowns to 1."

## 6. Honest limits (15 seconds)

"It sees where enemy troops are from their level badges, but not which troops they are, and it does not see its own troops. A trained detector is our next step. We only run it in Training Camp, on a test account."

## 7. Close (5 seconds)

"From random weights to a real phone, in one hackathon. Thank you."

## Likely questions

- **"Is any part pre-trained?"** "The game-playing model is not. It starts from random weights and learns only in the simulator."
- **"Did you write the simulator?"** "No. It is a third-party open-source clone, and we use it unmodified. Our work is the bridge, the model, the training, and everything on the phone side."
- **"Why is the gain from reinforcement learning small?"** "All the training fits in about an hour and a half on one laptop: 67 minutes of imitation and 18 minutes of reinforcement learning. That adds about 5 points over imitation. With more training time we expect more."
- **"How does it know where to tap?"** "We calibrate the screen once. The arena is 18 by 32 tiles, and each tile maps to a pixel on the phone."
- **"Is this allowed?"** "Automation can break the game's terms, so we only use Training Camp on a secondary account. It never plays ranked matches. The Start match button refuses to press Battle."
- **"How does it do on the real phone?"** "Two wins and two losses. It won the tutorial 3 to 0, then lost twice to the Training Camp trainer, 1 to 2 and 0 to 3, because it could not see enemy troops and never defended. We added enemy detection from the level badges, and the next match it won 3 to 1. Since then it has won one more, 2 to 0, and lost one, 0 to 1."
- **"What would you do next?"** "Train a real detector so it knows which troops it is facing, then train longer with self-play."

## Numbers to remember

| What | Number |
|---|---|
| Model size | 850 thousand parameters |
| Simulator speed | about 120 matches per second |
| Imitation data | 20,000 matches |
| Win rate, random play | 0% |
| Win rate, after imitation | 47% |
| Win rate, after reinforcement learning | 52% (67% against random decks) |
| Frame to tap on the phone | about 0.1 second |
