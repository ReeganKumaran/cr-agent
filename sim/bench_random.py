"""Stage 1 check: random masked policy vs the built-in bot."""
import argparse, time
import numpy as np
from sim.env import CREnv, random_masked_actions

ap = argparse.ArgumentParser()
ap.add_argument("--games", type=int, default=200)
ap.add_argument("--envs", type=int, default=50)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--enemy-deck", default="default")
a = ap.parse_args()

rng = np.random.default_rng(0)
with CREnv(a.envs, a.workers, enemy_deck=a.enemy_deck) as env:
    obs, mask = env.reset(seeds=range(a.envs))
    results, steps, t0 = [], 0, time.time()
    while len(results) < a.games:
        obs, mask, rew, done, infos = env.step(random_masked_actions(mask, rng))
        steps += a.envs
        results += [i for i in infos if i]
    dt = time.time() - t0
res = results[: a.games]
w = sum(r["winner"] == "player" for r in res); l = sum(r["winner"] == "enemy" for r in res)
print(f"games={len(res)} wall={dt:.1f}s games/sec={len(res)/dt:.1f} env-steps/sec={steps/dt:.0f}")
print(f"random policy vs bot: win={w} loss={l} draw={len(res)-w-l} win_rate={w/len(res):.1%}")
print(f"avg game length={np.mean([r['time'] for r in res]):.0f}s, avg cards played={np.mean([r['cards_played'] for r in res]):.1f}")
