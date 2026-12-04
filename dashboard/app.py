"""Stage 6: training + live dashboard.

    .venv/bin/streamlit run dashboard/app.py
Reads runs/metrics.jsonl (training) and runs/live.jsonl (live play).
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "runs" / "metrics.jsonl"
LIVE = ROOT / "runs" / "live.jsonl"
PHASE_COLORS = {"bc": "#257de0", "ppo-bot": "#f47230", "ppo-selfplay": "#00b894"}  # validated categorical slots 1-3
PHASE_LABEL = {"bc": "Imitation (BC)", "ppo-bot": "PPO vs bot", "ppo-selfplay": "PPO self-play"}
TEACHER_WIN = 0.445  # mirrored built-in bot vs bot, same deck (measured in Stage 1)

st.set_page_config(page_title="cr-agent", layout="wide")


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text().splitlines():
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    return rows


rows = read_jsonl(METRICS)
live = read_jsonl(LIVE)

st.title("cr-agent: Clash Royale agent from random weights")
st.caption("Policy: 0.85M-param transformer, random init → imitation of the built-in bot → PPO. Eval = 200 fixed-seed games vs the built-in bot.")

if not rows:
    st.info("No training metrics yet: run `python -m agent.train_bc`.")
else:
    df = pd.DataFrame(rows)
    df = df[df["win_rate"].notna()].reset_index(drop=True)
    # one continuous x-axis across phases: Epoch 0 (random init) → final
    df["step"] = np.arange(len(df))
    df["phase_label"] = df["phase"].map(PHASE_LABEL)
    best = df.loc[df["win_rate"].idxmax()]
    last = df.iloc[-1]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Random init win rate", f"{df.iloc[0]['win_rate']:.0%}")
    c2.metric("Latest win rate", f"{last['win_rate']:.1%}", f"{(last['win_rate'] - df.iloc[0]['win_rate']) * 100:+.1f} pts vs random")
    c3.metric("Best win rate", f"{best['win_rate']:.1%}", f"epoch {int(best['step'])} ({PHASE_LABEL.get(best['phase'], best['phase'])})", delta_color="off")
    c4.metric("Epochs logged", f"{len(df)}")

    st.subheader("Win rate vs built-in bot, by epoch")
    sel = alt.selection_point(fields=["step"], nearest=True, on="mouseover", empty=False)
    base = alt.Chart(df).encode(
        x=alt.X("step:Q", title="Epoch (0 = random init, continuous across phases)", axis=alt.Axis(grid=False, tickMinStep=1)),
        y=alt.Y("win_rate:Q", title="Win rate", axis=alt.Axis(format="%", gridOpacity=0.3), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("phase_label:N", title="Phase",
                        scale=alt.Scale(domain=[PHASE_LABEL[k] for k in PHASE_COLORS], range=list(PHASE_COLORS.values()))),
    )
    line = base.mark_line(strokeWidth=2)
    pts = base.mark_point(size=70, filled=True).encode(
        opacity=alt.condition(sel, alt.value(1), alt.value(0.35)),
        tooltip=[alt.Tooltip("step:Q", title="Epoch"), alt.Tooltip("phase_label:N", title="Phase"),
                 alt.Tooltip("win_rate:Q", format=".1%", title="Win"), alt.Tooltip("draw_rate:Q", format=".1%", title="Draw"),
                 alt.Tooltip("crowns_for:Q", format=".2f", title="Crowns for"), alt.Tooltip("crowns_against:Q", format=".2f", title="Crowns against"),
                 alt.Tooltip("cards_per_game:Q", format=".1f", title="Cards / game")],
    ).add_params(sel)
    teacher = alt.Chart(pd.DataFrame({"y": [TEACHER_WIN]})).mark_rule(strokeDash=[4, 4], color="#888").encode(y="y:Q")
    teacher_lbl = alt.Chart(pd.DataFrame({"y": [TEACHER_WIN], "t": ["teacher (bot mirrored) 44.5%"]})).mark_text(
        align="left", dx=4, dy=-6, color="#888").encode(y="y:Q", x=alt.value(0), text="t:N")
    st.altair_chart((line + pts + teacher + teacher_lbl).properties(height=320), use_container_width=True)

    with st.expander("Losses and training stats"):
        cols = [c for c in ["step", "phase", "epoch", "loss", "val_loss", "val_gate_acc", "val_tile_acc", "val_tile_within1",
                            "kl_bc", "ent", "train_win_vs_bot", "train_win_vs_self", "win_rate", "draw_rate", "cards_per_game"] if c in df]
        st.dataframe(df[cols].style.format(precision=3), use_container_width=True, hide_index=True)

    st.subheader("Where the agent deploys (eval games)")
    opts = [f"{int(r.step)}: {PHASE_LABEL.get(r.phase, r.phase)} epoch {int(r.epoch)}" for r in df.itertuples()]
    pick = st.select_slider("Epoch", options=opts, value=opts[-1])
    r = df.iloc[opts.index(pick)]
    heat = np.array(r["heatmap"])
    hm = pd.DataFrame([(c, rr, int(heat[rr, c])) for rr in range(32) for c in range(18)], columns=["col", "row", "count"])
    hm["share"] = hm["count"] / max(1, hm["count"].sum())
    arena = alt.Chart(hm).mark_rect(stroke="#00000010", strokeWidth=0.5).encode(
        x=alt.X("col:O", title=None, axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("row:O", title=None, axis=alt.Axis(labels=False, ticks=False)),
        color=alt.condition("datum.count > 0", alt.Color("count:Q", title="Plays", scale=alt.Scale(scheme="blues")), alt.value("#eef3ea")),
        tooltip=[alt.Tooltip("col:O", title="Col"), alt.Tooltip("row:O", title="Row"), alt.Tooltip("count:Q", title="Plays"),
                 alt.Tooltip("share:Q", format=".1%", title="Share")],
    )
    # arena features: river (rows 15-16), bridges, towers
    river = pd.DataFrame([(c, rr) for rr in (15, 16) for c in range(18) if c not in (2, 3, 4, 13, 14, 15)], columns=["col", "row"])
    riv = alt.Chart(river).mark_rect(color="#7fb2e5", opacity=0.55).encode(x="col:O", y="row:O")
    towers = pd.DataFrame(
        [(c, rr, "enemy") for c0, r0 in ((2, 5), (13, 5)) for c in range(c0, c0 + 3) for rr in range(r0, r0 + 3)]
        + [(c, rr, "enemy") for c in range(7, 11) for rr in range(1, 5)]
        + [(c, rr, "mine") for c0, r0 in ((2, 24), (13, 24)) for c in range(c0, c0 + 3) for rr in range(r0, r0 + 3)]
        + [(c, rr, "mine") for c in range(7, 11) for rr in range(27, 31)],
        columns=["col", "row", "side"])
    tw = alt.Chart(towers).mark_rect(filled=False, strokeWidth=1.5).encode(
        x="col:O", y="row:O", stroke=alt.Stroke("side:N", title="Towers", scale=alt.Scale(domain=["mine", "enemy"], range=["#257de0", "#ec4647"])))
    left, right = st.columns([1, 1])
    left.altair_chart((arena + riv + tw).properties(width=300, height=533), use_container_width=False)
    right.markdown(
        f"**{int(heat.sum())} plays** in 200 eval games at this epoch.  \n"
        "Top = enemy side, bottom = my side; shaded band is the river (gaps are the bridges). "
        "Outlined squares are towers. Plays above the river are spells (or troops after a tower falls).")
    top = hm.sort_values("count", ascending=False).head(8)
    right.dataframe(top[["col", "row", "count", "share"]].style.format({"share": "{:.1%}"}), hide_index=True)

st.divider()
st.subheader("Live play")
if not live:
    st.info("No live data yet: run `python -m live.play --ckpt ... --dry-run`.")
else:
    ldf = pd.DataFrame(live[-2000:])
    ldf["total_ms"] = ldf["latency_ms"].apply(lambda d: d["total"])
    ldf["i"] = np.arange(len(ldf))
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Median latency", f"{ldf['total_ms'].median():.0f} ms")
    a2.metric("p95 latency", f"{ldf['total_ms'].quantile(0.95):.0f} ms")
    acts = ldf[(ldf["action"] > 0) & ldf["skip"].isna()]
    a3.metric("Actions (window)", f"{len(acts)}")
    a4.metric("Mode", "dry-run" if bool(ldf.iloc[-1]["dry_run"]) else "LIVE")
    lat = alt.Chart(ldf.tail(300)).mark_line(strokeWidth=2, color="#257de0").encode(
        x=alt.X("i:Q", title="Decision #", axis=alt.Axis(grid=False)),
        y=alt.Y("total_ms:Q", title="End-to-end latency (ms)", axis=alt.Axis(gridOpacity=0.3)),
        tooltip=[alt.Tooltip("i:Q", title="#"), alt.Tooltip("total_ms:Q", format=".0f", title="ms"), alt.Tooltip("card:N"), alt.Tooltip("elixir:Q")],
    ).properties(height=220)
    st.altair_chart(lat, use_container_width=True)
    br = pd.DataFrame([ldf["latency_ms"].apply(lambda d: d[k]).median() for k in ("capture", "perceive", "model", "act")],
                      index=["capture", "perceive", "model", "act"], columns=["median ms"])
    st.caption("Median latency by stage")
    st.dataframe(br.T.style.format("{:.0f}"), hide_index=True)
    st.caption("Last actions")
    show = acts.tail(15).iloc[::-1][["battle_t", "card", "tile", "p_play", "tile_conf", "elixir", "tapped", "total_ms"]]
    st.dataframe(show.style.format({"p_play": "{:.2f}", "tile_conf": "{:.2f}", "total_ms": "{:.0f}", "battle_t": "{:.1f}"}), hide_index=True, use_container_width=True)

if st.button("Refresh"):
    st.rerun()
