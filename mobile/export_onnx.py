"""Export the policy for on-device inference (ONNX), and check it matches PyTorch.

    python -m mobile.export_onnx [--ckpt checkpoints/phone/final.pt] [--out mobile/policy.onnx]

The exported graph takes the same inputs the live loop builds (obs [1,399] float32, mask [1,2305]
bool) and returns everything a phone-side loop needs to pick a move without PyTorch:
  decision_logq [1,5]  log-probs of [wait, slot0..3] (split decoding at EVAL_TEMPS)
  tile_logits  [1,4,576] tempered, masked tile logits for each of the 4 hand slots
  value        [1]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from agent.common import EVAL_TEMPS, ROOT, load_policy
from agent.model import SLOTS, gate_logq


class Exportable(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.p = policy

    def forward(self, obs, mask):
        gate, value, ctx = self.p.forward(obs, mask)
        lq = gate_logq(gate, EVAL_TEMPS["wait_temp"], EVAL_TEMPS["card_temp"])
        b = obs.shape[0]
        tl = torch.stack([self.p.tile_logits(ctx, torch.full((b,), k, dtype=torch.long)) for k in range(SLOTS)], 1)
        return lq, tl / EVAL_TEMPS["tile_temp"], value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/phone/final.pt")
    ap.add_argument("--out", default="mobile/policy.onnx")
    a = ap.parse_args()
    ckpt = ROOT / a.ckpt if (ROOT / a.ckpt).exists() else ROOT / "checkpoints/ppo/final.pt"
    policy, _ = load_policy(ckpt, torch.device("cpu"))
    m = Exportable(policy.eval())
    obs = torch.zeros(1, 399)
    obs[0, 384] = 0.7  # some elixir
    obs[0, 384 + 10: 384 + 14] = torch.tensor([1.0, 2.0, 5.0, 30.0])
    mask = torch.zeros(1, 2305, dtype=torch.bool)
    mask[0, 0] = True
    mask[0, 1 + 17 * 18: 1 + 576] = True
    out = ROOT / a.out
    torch.onnx.export(m, (obs, mask), str(out), input_names=["obs", "mask"],
                      output_names=["decision_logq", "tile_logits", "value"], opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = [t.numpy() for t in m(obs, mask)]
    got = sess.run(None, {"obs": obs.numpy(), "mask": mask.numpy()})
    # compare what decides the move: decision probabilities, tile probabilities, value
    sm = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)
    err = max(float(np.abs(np.exp(ref[0]) - np.exp(got[0])).max()), float(np.abs(sm(ref[1]) - sm(got[1])).max()),
              float(np.abs(ref[2] - got[2]).max()))
    t0 = time.perf_counter()
    for _ in range(200):
        sess.run(None, {"obs": obs.numpy(), "mask": mask.numpy()})
    ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"exported {ckpt.relative_to(ROOT)} -> {out.relative_to(ROOT)} ({out.stat().st_size / 1e6:.2f} MB); "
          f"max prob/value difference onnx vs torch = {err:.2e}; onnxruntime CPU on this Mac: {ms:.2f} ms per decision")


if __name__ == "__main__":
    main()
