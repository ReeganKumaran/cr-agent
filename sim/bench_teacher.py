import time, numpy as np
from sim.env import CREnv
for deck in ["default", "random"]:
    with CREnv(50, 8, teacher=True, enemy_deck=deck) as env:
        obs, mask = env.reset(seeds=range(50)); res = []; t0 = time.time()
        while len(res) < 200:
            obs, mask, r, d, inf = env.step(env.teacher); res += [i for i in inf if i]
        res = res[:200]; w = sum(x["winner"] == "player" for x in res); l = sum(x["winner"] == "enemy" for x in res)
        print(f"mirrored-bot teacher vs bot (enemy deck={deck}): win {w/2:.1f}% loss {l/2:.1f}% draw {(200-w-l)/2:.1f}%  ({200/(time.time()-t0):.0f} games/s)")
