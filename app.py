from pathlib import Path
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Adoption Feasibility", page_icon="🧭", layout="wide")
HERE = Path(__file__).parent
FIELDS = [  # model column, label, question
    ("TRUST", "Trust", "Do people believe the AI is reliable?"),
    ("PERCEIVED_USEFULNESS", "Usefulness", "Does it help them do better?"),
    ("PERCEIVED_EASE_OF_USE", "Ease of use", "Is it effortless to use?"),
    ("PERCEIVED_RISK", "Perceived risk", "How risky does it feel?"),
    ("FINANCIAL_LITERACY", "Financial literacy", "How well do they understand money?"),
    ("TECHNICAL_AWARENESS", "Technical awareness", "How familiar are they with the tech?"),
]
COLS = [f[0] for f in FIELDS]
GRID = np.linspace(1, 5, 41).round(1)


@st.cache_resource
def load():
    return joblib.load(HERE / "ai_adoption_model.pkl"), joblib.load(HERE / "scaler.pkl")


model, scaler = load()
AVERAGE = {c: round(float(m), 1) for c, m in zip(COLS, scaler.mean_)}
for col, value in AVERAGE.items():
    st.session_state.setdefault(col, value)


def set_values(values):
    st.session_state.update(values)


def scale(rows):
    return scaler.transform(pd.DataFrame(rows, columns=COLS))


x = [st.session_state[c] for c in COLS]
rows = [x] + [x[:i] + [g] + x[i + 1:] for i in range(len(x)) for g in GRID]
p = model.predict_proba(scale(rows))[:, 1]
now, curves = float(p[0]), p[1:].reshape(len(COLS), len(GRID))
feasible = model.predict(scale([x]))[0] == 1
tone = "#43e6a8" if feasible else "#ff6b57"

st.html(f"""
<div style="background:linear-gradient(135deg,#4636e8,#17164a 70%);border-radius:24px;padding:28px;
color:#fff;display:flex;flex-wrap:wrap;gap:24px;align-items:center;justify-content:space-between;font-family:sans-serif">
<div style="flex:1 1 260px"><div style="font-size:2.3rem;font-weight:800;line-height:1.1">Will people adopt your AI?</div>
<p style="color:#c9c6ff">Move the factors and see how your trained model responds.</p>
<div style="font-size:1.5rem;font-weight:700;color:{tone}">{"Adoption is feasible" if feasible else "Not feasible yet"}</div></div>
<svg viewBox="0 0 220 130" style="width:300px;max-width:100%">
<path d="M10 110A100 100 0 0 1 210 110" fill="none" stroke="#ffffff22" stroke-width="16" stroke-linecap="round"/>
<path d="M10 110A100 100 0 0 1 210 110" fill="none" stroke="{tone}" stroke-width="16" stroke-linecap="round"
pathLength="100" stroke-dasharray="{now * 100} 100"/>
<text x="110" y="110" text-anchor="middle" fill="#fff" font-size="38" font-weight="800">{now:.1%}</text></svg></div>
""")

st.subheader("Best single changes")
moves = []
for i, (col, label, _) in enumerate(FIELDS):
    best = curves[i].max()
    if best - now > 0.005:
        options = GRID[curves[i] >= best - 1e-9]
        moves.append((float(best), col, label, float(options[np.abs(options - x[i]).argmin()])))
moves.sort(reverse=True)
if moves:
    for box, (best, col, label, to) in zip(st.columns(3), moves[:3]):
        box.button(f"{label} to {to:.1f}, giving {best:.1%}", on_click=set_values,
                   args=({col: to},), use_container_width=True)
else:
    st.write("No single change raises the score from here.")

st.subheader("Six factors, scored 1 to 5")
st.button("Reset to dataset average", on_click=set_values, args=(AVERAGE,))
boxes = st.columns(2)
for i, (col, label, question) in enumerate(FIELDS):
    with boxes[i % 2].container(border=True):
        st.slider(label, 1.0, 5.0, step=0.1, key=col, help=question)
        data = pd.DataFrame({"score": GRID, "probability": curves[i]})
        base = alt.Chart(data).encode(
            x=alt.X("score", title=None, scale=alt.Scale(domain=[1, 5])),
            y=alt.Y("probability", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")))
        here = alt.Chart(data.iloc[[int(round((x[i] - 1) * 10))]]).mark_circle(size=130, color="#ff6b57", opacity=1)
        st.altair_chart(base.mark_line(color="#6c5cff", strokeWidth=3)
                        + here.encode(x="score", y="probability"), use_container_width=True)
