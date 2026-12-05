"""Stage 6: training + live dashboard.

    .venv/bin/streamlit run dashboard/app.py
Reads runs/metrics.jsonl (training) and runs/live.jsonl (live play).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "runs" / "metrics.jsonl"
LIVE = ROOT / "runs" / "live.jsonl"
LIVE_FRAME = ROOT / "runs" / "live_frame.jpg"
LIVE_STATE = ROOT / "runs" / "live_state.json"
LAUNCH_STATUS = ROOT / "runs" / "launcher_status.json"
LIVE_STOP = ROOT / "runs" / "live.stop"
try:
    CARD_NAMES = {k: v["name"] for k, v in json.loads((ROOT / "config" / "cards.json").read_text())["card_meta"].items()}
except Exception:
    CARD_NAMES = {}
PHASE_COLORS = {"bc": "#257de0", "ppo-bot": "#f47230", "ppo-selfplay": "#00b894"}  # validated categorical slots 1-3
PHASE_LABEL = {"bc": "Imitation (BC)", "ppo-bot": "PPO vs bot", "ppo-selfplay": "PPO self-play", "phone": "Fine-tune on real phone matches"}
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


def arena_overlay():
    """River band (gaps = bridges) and tower outlines, drawn over an 18x32 tile heatmap."""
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
    return riv, tw


def card_name(c):
    return CARD_NAMES.get(c, c) if c else "unknown"


DEV_RUNS = ROOT / "runs" / "devices"


def phone_dirs() -> dict[str, Path]:
    """Every agent that has published state: the single-phone default (runs/) plus one folder per
    phone started by `python -m live.fleet start` (runs/devices/<serial>/)."""
    out = {}
    def fresh(p: Path) -> bool:  # only list agents that published in the last minute
        try:
            return time.time() - json.loads(p.read_text()).get("ts", 0) < 60
        except Exception:
            return False
    try:
        names = json.loads((ROOT / "config" / "devices.json").read_text())
    except Exception:
        names = {}
    for d in sorted(DEV_RUNS.glob("*")) if DEV_RUNS.exists() else []:
        if fresh(d / "live_state.json"):
            out[f"{names.get(d.name, {}).get('name', d.name)} ({d.name})"] = d
    if fresh(LIVE_STATE):
        out["Main phone (runs/)"] = ROOT / "runs"
    return out


def connected_serials() -> set[str]:
    """Phones adb can talk to right now (state 'device'); cached for 3 s."""
    now = time.time()
    cache = st.session_state.setdefault("_adb_cache", {"t": 0.0, "s": set()})
    if now - cache["t"] > 3:
        try:
            out = subprocess.run(["adb", "devices"], capture_output=True, text=True, timeout=3).stdout
            cache["s"] = {ln.split()[0] for ln in out.splitlines()[1:] if ln.strip().endswith("device")}
        except Exception:
            pass
        cache["t"] = now
    return cache["s"]


@st.fragment(run_every=2.0)
def fleet_overview():
    """Every connected phone's live screen side by side. A phone shows only while adb sees it and
    its agent is publishing; unplug it and its tile disappears."""
    live = connected_serials()
    phones = []
    for label, d in phone_dirs().items():
        if d.parent != DEV_RUNS or d.name not in live:
            continue
        try:
            stt = json.loads((d / "live_state.json").read_text())
        except Exception:
            continue
        if time.time() - stt.get("ts", 0) <= 5 and stt.get("stream"):
            phones.append((label, d.name, stt))
    st.subheader(f"All phones, live ({len(phones)} connected)")
    if not phones:
        st.info("No phone is connected and playing right now. Plug one in (USB debugging allowed); the watchdog starts it.")
        return
    cols = st.columns(len(phones))
    for col, (label, serial, stt) in zip(cols, phones):
        with col:
            st.markdown(f"**{label}**")
            # the <img> keeps the same src while the agent runs, so Streamlit leaves it alone and the
            # browser keeps the MJPEG stream playing; only the text below refreshes
            st.markdown(f'<img src="{stt["stream"]}/phone?pid={stt.get("pid")}" style="width:100%;max-width:300px;'
                        f'aspect-ratio:9/19.5;object-fit:contain;background:#000;border-radius:8px" alt="{serial} live screen">',
                        unsafe_allow_html=True)
            lr = stt.get("last_result")
            last = f"{lr['result']} {lr.get('crowns_my')}-{lr.get('crowns_enemy')}" if lr else "none yet"
            move = f"{card_name(stt.get('card'))}" if stt.get("action") else "wait"
            st.caption(f"{stt.get('screen')} · {round(stt.get('battle_t') or 0)} s · elixir {stt.get('elixir', 0):.0f} · "
                       f"last move: {move} · last result: {last}")


@st.fragment(run_every=1.0)
def live_phone_view():
    st.subheader("Live phone view")
    dirs = phone_dirs()
    d = dirs.get(st.session_state.get("phone_pick")) or next(iter(dirs.values()), ROOT / "runs")
    LIVE_STATE, LIVE_FRAME, LIVE_STOP = d / "live_state.json", d / "live_frame.jpg", d / "live.stop"
    b1, b2, b3 = st.columns([1, 1, 4])
    if b1.button("Start match", type="primary", help="Opens Clash Royale on the phone, starts a training match and lets the agent play it"):
        (ROOT / "logs").mkdir(exist_ok=True)
        subprocess.Popen([sys.executable, "-u", "-m", "live.launcher"], cwd=ROOT, stdout=open(ROOT / "logs" / "launcher.log", "a"),
                         stderr=subprocess.STDOUT, start_new_session=True)
        st.toast("Starting a training match on the phone")
    if b2.button("Stop agent", help="Stops the agent; the game itself keeps running"):
        LIVE_STOP.touch()
        st.toast("Agent stopping")
    try:
        ls = json.loads(LAUNCH_STATUS.read_text())
        ago = time.time() - ls["ts"]
        line = f"Start match: {ls['msg']} ({ago:.0f} s ago)"
        (b3.error if ls["state"] == "error" else b3.success if ls["state"] == "in_battle" else b3.info)(line)
    except Exception:
        b3.caption("Start match only starts training matches. It never presses Battle once multiplayer is unlocked.")
    try:
        state = json.loads(LIVE_STATE.read_text())
        frame = LIVE_FRAME.read_bytes()
    except Exception:
        st.info("No live feed yet. Start one with `python -m live.play --ckpt checkpoints/bc/final.pt --dry-run --no-window --deck auto`.")
        return
    age = time.time() - state["ts"]
    if age > 3:
        st.warning(f"Live feed stopped {age:.0f} s ago; showing the last frame and decision.")
    tile = state.get("tile")
    decision = f"Play {card_name(state.get('card'))} at tile ({tile[0]}, {tile[1]})" if state.get("action") else "Wait"
    if state.get("action") and state.get("skip"):
        decision += f" (held: {state['skip']})"

    left, mid, right = st.columns([0.9, 1.2, 0.9])
    live_stream = state.get("stream") if age <= 3 else None  # the agent's own video stream, when it is running
    with left:
        if live_stream:
            # an <img> on an MJPEG stream: the browser keeps it playing, Streamlit never redraws it
            st.markdown(f'<img src="{live_stream}/phone?pid={state.get("pid")}" width="330" height="754" '
                        f'style="border-radius:8px;object-fit:contain;background:#000" alt="Live phone screen">', unsafe_allow_html=True)
        else:
            st.image(frame, width=330)
        st.caption("Phone screen with what the agent reads: hand, elixir, tower HP. Yellow rings mark enemy troops it has detected. The yellow box and arrow are its intended play.")
    with mid:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mode", state.get("mode", "?") + (" (paused)" if state.get("paused") else ""))
        m2.metric("Loop time", f"{state['latency_ms']['total']:.0f} ms")
        m3.metric("Elixir read", f"{state['elixir']:.1f}")
        m4.metric("Enemies seen", f"{state.get('units', 0)}" if state.get("in_battle") else "no battle",
                  help="Found by a colour rule on the enemy's level badges: positions only, not troop types")
        st.caption(f"Screen: {state.get('screen', 'unknown')}. Policy: {state.get('ckpt', '?')}")
        st.markdown(f"**Model decision:** {decision}")
        hand = state.get("hand", [None] * 4)
        probs = state.get("probs", [1, 0, 0, 0, 0])
        chosen = 0 if not state.get("action") else 1 + (state["action"] - 1) // 576
        opts = ["Wait"] + [f"Slot {i + 1}: {card_name(c)}" for i, c in enumerate(hand)]
        gdf = pd.DataFrame({"option": opts, "prob": probs, "order": range(5)})
        gdf["label"] = [f"{v:.0%}" + ("  (chosen)" if i == chosen else "") for i, v in enumerate(probs)]
        base = alt.Chart(gdf).encode(
            y=alt.Y("option:N", sort=alt.SortField("order"), title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("prob:Q", title="Decision probability", scale=alt.Scale(domain=[0, 1.45]), axis=alt.Axis(format="%", values=[0, .25, .5, .75, 1], gridOpacity=0.3)),
            tooltip=[alt.Tooltip("option:N", title="Option"), alt.Tooltip("prob:Q", format=".1%", title="Probability")])
        try:
            dark = st.context.theme.type == "dark"
        except Exception:
            dark = True
        bars = base.mark_bar(color="#338ced" if dark else "#257de0", height=16, cornerRadiusEnd=4)
        labels = base.mark_text(align="left", dx=6, color="#efefef" if dark else "#191919").encode(text="label:N")
        st.altair_chart((bars + labels).properties(height=190), use_container_width=True)
        st.caption("Play-or-wait is near-greedy (temperature 0.1), so these are usually close to 0% or 100%. A slot with an unrecognised card can never be chosen.")
        tw = state.get("towers", {})
        info = pd.DataFrame({
            "Read from screen": ["Hand", "Next card (inferred)", "My towers L / R / King", "Enemy towers L / R / King", "Troops seen", "Battle clock"],
            "Value": [", ".join(card_name(c) for c in hand), card_name(state.get("next_card")),
                      " / ".join(f"{v:.0%}" for v in tw.get("my", [])), " / ".join(f"{v:.0%}" for v in tw.get("enemy", [])),
                      f"{state.get('units', 0)}" + (" enemy troops (from level badges, type unknown)" if state.get("unit_source") == "badges"
                                                         else "" if state.get("unit_detector") else " (no unit detector trained yet)"),
                      f"{state.get('battle_t', 0):.0f} s"]})
        st.dataframe(info, hide_index=True, use_container_width=True)
    with right:
        tp = state.get("tile_probs")
        if tp is None:
            st.markdown("**Placement map**")
        else:
            st.markdown(f"**Where it would place {card_name(state.get('tile_card'))}**")
        if live_stream:
            st.markdown(f'<img src="{live_stream}/map?pid={state.get("pid")}" width="252" height="448" '
                        f'style="border-radius:6px" alt="Placement map">', unsafe_allow_html=True)
            if tp is not None and state.get("tile_best"):
                bc, br = state["tile_best"]
                st.caption(f"Darker blue = more likely tile, scaled to the best one: tile ({bc}, {br}) at {state.get('tile_max', 0):.0%}. "
                           "Top = enemy side. Red dots are enemy troops the agent sees. Blue outlines are my towers, red are the enemy's; the yellow box is the tile being played.")
            else:
                st.caption("Appears when the model has a card it wants to play. Red dots are enemy troops the agent sees. Top = enemy side.")
        elif tp is None:
            st.caption("No live feed, so there is no placement map.")
        else:
            tdf = pd.DataFrame([(i % 18, i // 18, v) for i, v in enumerate(tp)], columns=["col", "row", "prob"])
            heat = alt.Chart(tdf).mark_rect(stroke="#00000010", strokeWidth=0.5).encode(
                x=alt.X("col:O", title=None, axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y("row:O", title=None, axis=alt.Axis(labels=False, ticks=False)),
                color=alt.condition("datum.prob > 0.001", alt.Color("prob:Q", title="Tile probability", scale=alt.Scale(scheme="blues"), legend=alt.Legend(format=".0%")), alt.value("#eef3ea")),
                tooltip=[alt.Tooltip("col:O", title="Col"), alt.Tooltip("row:O", title="Row"), alt.Tooltip("prob:Q", format=".1%", title="Probability")])
            riv, twr = arena_overlay()
            st.altair_chart((heat + riv + twr).properties(width=250, height=444), use_container_width=False)
            st.caption("Last map before the feed stopped. Top = enemy side. Darker = more likely tile.")

rows = read_jsonl(METRICS)
live = read_jsonl(LIVE)

st.title("cr-agent: Clash Royale agent from random weights")
st.caption("Policy: 0.85M-param transformer, random init → imitation of the built-in bot → PPO. Eval = 200 fixed-seed games vs the built-in bot.")

fleet_overview()
if len(phone_dirs()) >= 1:
    st.selectbox("Phone to watch", list(phone_dirs()), key="phone_pick")
live_phone_view()
st.divider()
st.header("Training")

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
    riv, tw = arena_overlay()
    left, right = st.columns([1, 1])
    left.altair_chart((arena + riv + tw).properties(width=300, height=533), use_container_width=False)
    right.markdown(
        f"**{int(heat.sum())} plays** in 200 eval games at this epoch.  \n"
        "Top = enemy side, bottom = my side; shaded band is the river (gaps are the bridges). "
        "Outlined squares are towers. Plays above the river are spells (or troops after a tower falls).")
    top = hm.sort_values("count", ascending=False).head(8)
    right.dataframe(top[["col", "row", "count", "share"]].style.format({"share": "{:.1%}"}), hide_index=True)

st.divider()
st.subheader("Live play log")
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
