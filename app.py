import base64
import io
from PIL import Image
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from traffic_env import TrafficEnv, DIRS, DENSITY, decode, fixed_action, MAX_GREEN
from q_agent import QAgent, explain
from renderer import render
from train import train_best, evaluate

MODEL = Path(__file__).resolve().parent / "models" / "four_way.npz"
st.set_page_config(page_title="Smart Traffic Signal Control - RL", layout="wide")
ss = st.session_state


def new_sim():
    seed = int(np.random.randint(10 ** 9))
    ss.env = TrafficEnv(ss.density, 10 ** 9, seed)
    ss.fx = TrafficEnv(ss.density, 10 ** 9, seed)
    ss.steps, ss.info, ss.running = [], None, False


def add(d, n):
    for env in (ss.env, ss.fx):
        env.add_vehicle(d, n)


def advance():
    env = ss.env
    s, q, ph, gt, y = env.state(), env.q.copy(), env.phase, env.green_t, env.yellow
    a = ss.agent.act(s, explore=False)
    qk, qs = ss.agent.Q[s]
    txt = explain(q, ph, gt, y, a)
    if not y and gt >= MAX_GREEN:
        txt = f"Maximum green time ({MAX_GREEN} s) reached. " + txt
    action = "Clear" if y else "Switch" if a else "Keep"
    _, r, _, _, inf = env.step(a)
    ss.fx.step(fixed_action(ss.fx))
    ss.info = dict(q=q, ph=ph, gt=gt, y=y, action=action, qk=qk, qs=qs, r=r, txt=txt, **inf)
    if len(ss.steps) < 5000:
        ss.steps.append({"step": env.t, "queue_north": q[0], "queue_south": q[1],
                         "queue_east": q[2], "queue_west": q[3], "current_phase": DIRS[ph],
                         "elapsed_green_time": gt, "action": action.lower(),
                         "q_values": f"[{qk:.2f}, {qs:.2f}]", "reward": round(r, 2), "explanation": txt})


def qtable_df(ag, top=10):
    tot = ag.N.sum(1)
    lv = ["0", "1-2", "3-5", "6+"]
    gl = ["<4 s", "4-11 s", "12-34 s", "35 s", "Yellow"]
    rows = []
    for s in np.argsort(-tot)[:top]:
        if not tot[s]:
            break
        levels, g = decode(s)
        rows.append({"Current": lv[levels[0]], "Next": lv[levels[1]],
                     "Opposite": lv[levels[2]], "Last": lv[levels[3]], "Green time": gl[g],
                     "Visits": int(tot[s]), "Q(keep)": round(ag.Q[s, 0], 2),
                     "Q(switch)": round(ag.Q[s, 1], 2),
                     "Action": "Clear" if g == 4 else "Switch" if ag.act(s, False) else "Keep"})
    return pd.DataFrame(rows)


def csv_bytes(rows, cols=None):
    return pd.DataFrame(rows, columns=cols).to_csv(index=False).encode()


with st.sidebar:
    st.header("Settings")
    st.selectbox("Traffic density", list(DENSITY), index=1, key="density", on_change=new_sim)
    speed = st.slider("Simulation speed (steps/s)", 1, 10, 3)
    episodes = st.number_input("Training episodes", 50, 20000, 1000, 50)
    alpha = st.number_input("Learning rate (alpha)", 0.01, 1.0, 0.1, 0.05)
    gamma = st.number_input("Discount factor (gamma)", 0.0, 0.99, 0.9, 0.05)
    eps0 = st.number_input("Initial exploration rate (epsilon)", 0.0, 1.0, 1.0, 0.1)

if "agent" not in ss or ss.get("version") != 4:
    ss.agent, ss.train_rows, ss.eval_rows = QAgent(), [], []
    if MODEL.exists():
        ss.agent.load(MODEL)
    else:
        with st.spinner("Training the initial agent (best of 3)..."):
            ss.agent, ss.train_rows = train_best(0.1, 0.9, 1.0, 1000)
        MODEL.parent.mkdir(exist_ok=True)
        ss.agent.save(MODEL)
    ss.version = 4
    new_sim()

st.title("Smart Traffic Signal Control Using Reinforcement Learning")
st.caption("One green at a time · North → East → South → West · Cars turn left, go straight or turn right.")
t1, t2, t3 = st.tabs(["Simulation", "Explanation & Training", "Comparison & Results"])

with t1:
    b1, b2, b3 = st.columns(3)
    if b1.button("Pause" if ss.running else "Start", width="stretch"):
        ss.running = not ss.running
        st.rerun()
    if b2.button("Step once", width="stretch"):
        ss.running = False
        advance()
    if b3.button("Reset", width="stretch"):
        new_sim()
        st.rerun()
    st.markdown("**Manual traffic** - add (+) or remove (-) a waiting vehicle on both intersections")
    for d, col in enumerate(st.columns(4)):
        col.markdown(f"**{DIRS[d]}**")
        m, p = col.columns(2)
        m.button("−", key=f"m{d}", on_click=add, args=(d, -1), width="stretch")
        p.button("+", key=f"p{d}", on_click=add, args=(d, 1), width="stretch")

    @st.fragment(run_every=1 / speed if ss.running else None)
    def live():
        if ss.running:
            advance()
        # Send both frames with the update. Separate media requests can lag behind
        # the next fragment rerun and leave the browser with a missing frame.
        panels = []
        for env, name in ((ss.env, "RL Agent"), (ss.fx, "Fixed-time (15 s)")):
            buf = io.BytesIO()
            Image.fromarray(render(env, name)).save(buf, format="PNG", compress_level=1)
            png = base64.b64encode(buf.getvalue()).decode("ascii")
            signal = DIRS[env.phase] + (" yellow" if env.yellow else " green")
            last = env.vlog[-1] if env.vlog else None
            route = f"{last[1]} → {last[6]} ({last[5]})" if last else "None yet"
            panels.append(
                f'<div style="width:49%"><img alt="{name}" width="400" height="400" '
                f'style="display:block;width:100%;height:auto;aspect-ratio:1" '
                f'src="data:image/png;base64,{png}">'
                f'<small>{signal} · Last car: {route}</small></div>'
            )
        st.markdown('<div style="display:flex;gap:2%">' + "".join(panels) + '</div>',
                    unsafe_allow_html=True)
        i = ss.info
        if i:
            st.info(i["txt"])
            st.write(f"**Before step:** N={i['q'][0]}, S={i['q'][1]}, E={i['q'][2]}, W={i['q'][3]} | "
                     f"{DIRS[i['ph']]} {'yellow' if i['y'] else 'green'} | elapsed green: {i['gt']} s")
            # Lightweight bars avoid rebuilding an interactive chart on every tick.
            scale = max(abs(i["qk"]), abs(i["qs"]), 0.01)
            bars = []
            for label, value in (("Keep", i["qk"]), ("Switch", i["qs"])):
                width = 50 * abs(value) / scale
                left = 50 - width if value < 0 else 50
                bars.append(
                    f'<div style="display:flex;align-items:center;gap:1rem">'
                    f'<span style="width:8rem">{label} Q {value:.2f}</span>'
                    f'<div style="flex:1;background:#8882"><div style="background:#4796cf;'
                    f'height:10px;margin-left:{left}%;width:{width}%"></div></div></div>'
                )
            st.markdown("".join(bars), unsafe_allow_html=True)
            st.caption(f"Selected action: {i['action']} | Reward {i['r']:.2f} = waiting {i['wait']:.2f} "
                       f"+ vehicles passed bonus {i['bonus']:.2f} + switching penalty {i['switch']:.2f}")
        st.table(pd.DataFrame([{"Controller": n, **{k: round(v, 2) for k, v in e.metrics().items()}}
                               for n, e in (("RL Agent", ss.env), ("Fixed-time", ss.fx))]))

    live()

with t2:
    if st.button("Reset & train agent"):
        bar = st.progress(0.0)
        ss.agent, ss.train_rows = train_best(alpha, gamma, eps0, int(episodes), 3, bar.progress)
        ss.agent.save(MODEL)
        ss.eval_rows = []
        new_sim()
        st.rerun()
    if ss.train_rows:
        df = pd.DataFrame(ss.train_rows).set_index("episode")
        for col, key, label in zip(st.columns(3), ("total_reward", "avg_waiting_time", "avg_queue_length"),
                                   ("Episode reward", "Avg waiting time (s)", "Avg queue length")):
            col.subheader(label)
            col.line_chart(df[key].rolling(20, min_periods=1).mean())
    st.subheader("Q-table (most visited states)")
    st.caption("Queues are listed clockwise starting with the active approach.")
    st.dataframe(qtable_df(ss.agent), width="stretch")
    buf = io.BytesIO()
    np.savez(buf, Q=ss.agent.Q, N=ss.agent.N)
    st.download_button("Download Q-table", buf.getvalue(), "four_way.npz")
    up = st.file_uploader("Load a saved Q-table", type="npz")
    if up and ss.get("loaded") != up.file_id:
        try:
            ss.agent.load(up)
        except (ValueError, KeyError) as error:
            st.error(str(error))
        else:
            ss.loaded = up.file_id
            ss.train_rows, ss.eval_rows = [], []
            new_sim()
            st.rerun()

with t3:
    if st.button("Evaluate RL vs Fixed-time (20 runs per density)"):
        with st.spinner("Evaluating..."):
            ss.eval_rows = evaluate(ss.agent)
    if ss.eval_rows:
        ev = pd.DataFrame(ss.eval_rows)
        st.dataframe(ev, width="stretch")
        piv = ev.pivot(index="density", columns="controller", values="avg_waiting_time")
        piv["improvement_%"] = ((piv["Fixed-time"] - piv["RL"]) / piv["Fixed-time"] * 100).round(1)
        st.subheader("Average waiting time and improvement of the RL agent")
        st.bar_chart(piv[["Fixed-time", "RL"]])
        st.table(piv)
    st.subheader("Dataset export")
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("Episode records (CSV)", csv_bytes(ss.train_rows + ss.eval_rows), "episodes.csv")
    d2.download_button("Step records (CSV)", csv_bytes(ss.steps), "steps.csv")
    d3.download_button("Vehicle records (CSV)", csv_bytes(
        ss.env.vlog, ["vehicle_id", "arrival_direction", "arrival_time", "departure_time",
                      "waiting_time", "movement", "exit_direction"]), "vehicles.csv")
    d4.download_button("Evaluation results (CSV)", csv_bytes(ss.eval_rows), "evaluation.csv")
