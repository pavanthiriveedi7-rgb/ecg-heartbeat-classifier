import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import time
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from src.config import CLASSES, FS
from src.data_loading import build_beat_table, extract_windows
from src.model import ECGResNet1D
from src.preprocessing import preprocess_window
from src.explainability import occlusion_importance

st.set_page_config(page_title="CardioScope // ECG Neural Lab", page_icon="🫀", layout="wide")

COLORS = {
    "Normal": "#2dd4bf",
    "Supraventricular": "#fbbf24",
    "Ventricular": "#fb7185",
    "Fusion": "#a78bfa",
    "Unknown": "#94a3b8",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp {
  background: radial-gradient(1200px 600px at 15% -10%, #0f3a4a55 0%, transparent 60%),
              radial-gradient(900px 500px at 100% 0%, #5b21b655 0%, transparent 55%),
              #070b14;
  color: #e2e8f0;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; max-width: 1500px; }
.hero {
  padding: 22px 28px; border-radius: 20px;
  background: linear-gradient(135deg, rgba(45,212,191,.12), rgba(167,139,250,.10));
  border: 1px solid rgba(148,163,184,.18);
  box-shadow: 0 20px 60px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.06);
  backdrop-filter: blur(14px);
}
.hero h1 { font-family:'JetBrains Mono',monospace; font-weight:800; margin:0; font-size:2rem;
  background: linear-gradient(90deg,#2dd4bf,#a78bfa,#fb7185); -webkit-background-clip:text; color:transparent; }
.hero p { margin:6px 0 0; color:#94a3b8; font-family:'JetBrains Mono',monospace; font-size:.85rem; }
.badge { display:inline-block; padding:3px 10px; margin-right:6px; border-radius:999px; font-size:.7rem;
  font-family:'JetBrains Mono',monospace; border:1px solid rgba(45,212,191,.5); color:#2dd4bf; background:rgba(45,212,191,.08); }
.kpi {
  padding:16px 18px; border-radius:16px; background:rgba(15,23,42,.65);
  border:1px solid rgba(148,163,184,.15); transform: perspective(700px) rotateX(3deg);
  box-shadow: 0 14px 30px rgba(0,0,0,.45), 0 0 0 1px rgba(45,212,191,.05);
  transition: transform .25s ease, box-shadow .25s ease;
}
.kpi:hover { transform: perspective(700px) rotateX(0deg) translateY(-4px); box-shadow: 0 22px 40px rgba(45,212,191,.18); }
.kpi .l { color:#94a3b8; font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; font-family:'JetBrains Mono',monospace; }
.kpi .v { font-size:2rem; font-weight:800; font-family:'JetBrains Mono',monospace; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background: rgba(15,23,42,.6); border-radius: 10px; padding: 8px 16px;
  border:1px solid rgba(148,163,184,.12); font-family:'JetBrains Mono',monospace; }
.stTabs [aria-selected="true"] { background: rgba(45,212,191,.15); border-color: rgba(45,212,191,.6); }
section[data-testid="stSidebar"] { background: rgba(8,12,22,.92); border-right:1px solid rgba(148,163,184,.12); }
.stButton>button { width:100%; border-radius:12px; font-family:'JetBrains Mono',monospace; font-weight:600;
  background: linear-gradient(90deg,#14b8a6,#8b5cf6); color:white; border:0; padding:.6rem 1rem;
  box-shadow: 0 10px 25px rgba(139,92,246,.35); }
.stButton>button:hover { filter:brightness(1.1); transform: translateY(-2px); }
.term { font-family:'JetBrains Mono',monospace; font-size:.8rem; background:#050810; border:1px solid #1e293b;
  border-radius:12px; padding:14px; color:#86efac; line-height:1.55; }
.term .dim { color:#64748b; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

HEART_HTML = """
<div id="c" style="width:100%;height:430px;border-radius:18px;overflow:hidden;
 background:radial-gradient(circle at 50% 40%,#0b1b2b,#050810);border:1px solid rgba(148,163,184,.15)"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const RATIO = __RATIO__, BPM = __BPM__;
const el = document.getElementById('c');
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(55, el.clientWidth/el.clientHeight, 0.1, 1000);
cam.position.z = 52;
const renderer = new THREE.WebGLRenderer({antialias:true, alpha:true});
renderer.setSize(el.clientWidth, el.clientHeight);
el.appendChild(renderer.domElement);
const N = 9000, pos = new Float32Array(N*3), col = new Float32Array(N*3);
const good = new THREE.Color('#2dd4bf'), bad = new THREE.Color('#fb7185');
for (let i=0;i<N;i++){
  const t = Math.random()*Math.PI*2, r = Math.pow(Math.random(),0.35);
  const x = 16*Math.pow(Math.sin(t),3)*r;
  const y = (13*Math.cos(t)-5*Math.cos(2*t)-2*Math.cos(3*t)-Math.cos(4*t))*r;
  const z = (Math.random()-0.5)*14*Math.sqrt(Math.max(0,1-r*r*0.9));
  pos.set([x,y,z], i*3);
  const c = Math.random() < RATIO*3 ? bad : good;
  col.set([c.r,c.g,c.b], i*3);
}
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.BufferAttribute(pos,3));
geo.setAttribute('color', new THREE.BufferAttribute(col,3));
const pts = new THREE.Points(geo, new THREE.PointsMaterial({size:0.38, vertexColors:true, transparent:true, opacity:.9}));
scene.add(pts);
const ring = new THREE.Mesh(new THREE.TorusGeometry(26,0.18,16,120),
  new THREE.MeshBasicMaterial({color:'#a78bfa', transparent:true, opacity:.55}));
ring.rotation.x = 1.2; scene.add(ring);
const grid = new THREE.GridHelper(120, 24, '#1e293b', '#0f172a'); grid.position.y=-24; scene.add(grid);
let mx=0; el.addEventListener('mousemove', e=>{ const b=el.getBoundingClientRect(); mx=((e.clientX-b.left)/b.width-.5)*2; });
function beat(t){ const p=(t*BPM/60)%1; return 1+0.12*Math.exp(-p*7)*Math.sin(p*Math.PI*2.2)+0.05*Math.exp(-Math.abs(p-0.35)*18); }
function loop(ms){ const t=ms/1000; const s=beat(t);
  pts.scale.set(s,s,s); pts.rotation.y = t*0.35 + mx*0.8; ring.rotation.z = t*0.4; ring.scale.set(s,s,s);
  renderer.render(scene,cam); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script>
"""

@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ECGResNet1D(num_classes=len(CLASSES))
    path = PROJECT_ROOT / "artifacts" / "best_model.pt"
    if not path.exists():
        return None, device
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model, device

@st.cache_data(show_spinner=False)
def run_analysis(record_id, max_beats, _model_ok=True):
    model, device = load_model()
    df, signal = build_beat_table(record_id)
    df = df.iloc[:max_beats].reset_index(drop=True)
    X = extract_windows(df, signal)
    Xp = np.stack([preprocess_window(w) for w in X])
    probs_all = []
    with torch.no_grad():
        for i in range(0, len(Xp), 256):
            batch = torch.from_numpy(Xp[i:i + 256]).float().unsqueeze(1).to(device)
            probs_all.append(torch.softmax(model(batch), dim=1).cpu().numpy())
    probs = np.concatenate(probs_all)
    df["prediction"] = [CLASSES[i] for i in probs.argmax(1)]
    df["confidence"] = probs.max(1)
    for j, c in enumerate(CLASSES):
        df[f"p_{c}"] = probs[:, j]
    return df, signal, Xp

def kpi(label, value, color="#e2e8f0"):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v" style="color:{color}">{value}</div></div>'

model, device = load_model()

st.markdown(
    '<div class="hero"><h1>CardioScope // ECG Neural Lab</h1>'
    '<p><span class="badge">1D ResNet + SE</span><span class="badge">MIT-BIH</span>'
    '<span class="badge">Patient-wise split</span><span class="badge">Research demo</span></p>'
    '<p>$ not a medical device &mdash; for education and research only</p></div>',
    unsafe_allow_html=True,
)
st.write("")

with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    record_id = st.selectbox("MIT-BIH record", ["100", "103", "114", "117", "123", "209", "215", "220", "223", "228", "234", "200", "207"], index=0)
    max_beats = st.slider("Max beats to analyze", 100, 2000, 600, 100)
    threshold = st.slider("Review threshold (confidence)", 0.50, 0.99, 0.80, 0.01)
    run = st.button("▶ RUN INFERENCE")
    st.markdown("---")
    st.caption(f"device: `{device}` | classes: `{len(CLASSES)}`")

if model is None:
    st.error("Trained model not found: artifacts/best_model.pt. Train in Colab and push it to GitHub with `git add -f`.")
    st.stop()

if run:
    st.session_state["record"] = (record_id, max_beats)

if "record" not in st.session_state:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        components.html(HEART_HTML.replace("__RATIO__", "0.05").replace("__BPM__", "72"), height=450)
    with c2:
        st.markdown(
            '<div class="term"><span class="dim"># boot sequence</span><br>'
            '&gt; model loaded: ECGResNet1D<br>&gt; classes: Normal | Supraventricular | Ventricular | Fusion | Unknown<br>'
            '&gt; waiting for input...<br><br><span class="dim"># choose a record in the sidebar, then press RUN INFERENCE</span></div>',
            unsafe_allow_html=True,
        )
    st.stop()

rec, mb = st.session_state["record"]
try:
    t0 = time.time()
    with st.spinner("Streaming record from PhysioNet and running neural inference..."):
        df, signal, Xp = run_analysis(rec, mb)
    latency = (time.time() - t0) * 1000
except Exception as e:
    st.error("Could not load this record. PhysioNet may be unavailable or rate-limiting the app.")
    st.exception(e)
    st.stop()

n = len(df)
abn = int((df.prediction != "Normal").sum())
review = int((df.confidence < threshold).sum())
ratio = abn / max(n, 1)

k = st.columns(5)
k[0].markdown(kpi("Beats", f"{n:,}"), unsafe_allow_html=True)
k[1].markdown(kpi("Normal", f"{n - abn:,}", COLORS["Normal"]), unsafe_allow_html=True)
k[2].markdown(kpi("Abnormal", f"{abn:,}", COLORS["Ventricular"]), unsafe_allow_html=True)
k[3].markdown(kpi("Needs review", f"{review:,}", COLORS["Supraventricular"]), unsafe_allow_html=True)
k[4].markdown(kpi("Mean conf.", f"{df.confidence.mean():.2f}", COLORS["Fusion"]), unsafe_allow_html=True)
st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["🫀 LIVE 3D", "🧊 LATENT SPACE", "🔬 BEAT INSPECTOR", "📟 CONSOLE"])

with tab1:
    a, b = st.columns([1.1, 1])
    with a:
        components.html(HEART_HTML.replace("__RATIO__", f"{ratio:.4f}").replace("__BPM__", "72"), height=450)
    with b:
        seg = signal[: FS * 8]
        fig = go.Figure(go.Scatter(y=seg, mode="lines", line=dict(color="#2dd4bf", width=1.6), fill="tozeroy", fillcolor="rgba(45,212,191,.07)"))
        peaks = df[df.center_sample < FS * 8]
        bad = peaks[peaks.prediction != "Normal"]
        fig.add_trace(go.Scatter(x=bad.center_sample, y=signal[bad.center_sample.values], mode="markers",
                                 marker=dict(size=11, color="#fb7185", line=dict(color="white", width=1)), name="abnormal"))
        fig.update_layout(template="plotly_dark", height=300, margin=dict(l=10, r=10, t=30, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", title="ECG stream (first 8 s)", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        counts = df.prediction.value_counts().reindex(CLASSES, fill_value=0)
        bar = go.Figure(go.Bar(x=counts.index, y=counts.values, marker_color=[COLORS[c] for c in counts.index]))
        bar.update_layout(template="plotly_dark", height=250, margin=dict(l=10, r=10, t=30, b=10),
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", title="Predicted class counts")
        st.plotly_chart(bar, use_container_width=True)

with tab2:
    st.caption("PCA projection of beat waveforms into 3D. Drag to rotate; each dot is one heartbeat.")
    if len(Xp) >= 5:
        emb = PCA(n_components=3, random_state=0).fit_transform(Xp)
        fig3 = go.Figure()
        for c in CLASSES:
            m = (df.prediction == c).values
            if m.any():
                fig3.add_trace(go.Scatter3d(x=emb[m, 0], y=emb[m, 1], z=emb[m, 2], mode="markers", name=c,
                    marker=dict(size=3.5, color=COLORS[c], opacity=.85),
                    text=[f"beat {i} | conf {cf:.2f}" for i, cf in zip(df.beat_index[m], df.confidence[m])], hoverinfo="text"))
        fig3.update_layout(template="plotly_dark", height=560, paper_bgcolor="rgba(0,0,0,0)",
                           margin=dict(l=0, r=0, t=10, b=0), scene=dict(bgcolor="rgba(5,8,16,1)"))
        st.plotly_chart(fig3, use_container_width=True)
        wf = Xp[:60]
        surf = go.Figure(go.Surface(z=wf, colorscale="Turbo", showscale=False))
        surf.update_layout(template="plotly_dark", height=460, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=30, b=0),
                           title="3D waterfall: 60 consecutive beats (time x beat x amplitude)",
                           scene=dict(xaxis_title="time", yaxis_title="beat", zaxis_title="amp"))
        st.plotly_chart(surf, use_container_width=True)
    else:
        st.info("Analyze at least 5 beats to show the latent space.")

with tab3:
    idx = st.slider("Beat index", 0, n - 1, int(df[df.prediction != "Normal"].index[0]) if abn else 0)
    row = df.iloc[idx]
    left, right = st.columns([1.3, 1])
    with left:
        x = torch.from_numpy(Xp[idx]).float().unsqueeze(0)
        imp = occlusion_importance(model, x, device)
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=Xp[idx], mode="lines", line=dict(color="#e2e8f0", width=2), name="ECG"))
        fig.add_trace(go.Bar(y=imp * (Xp[idx].max() - Xp[idx].min()) * 0.4 + Xp[idx].min(), marker_color="rgba(251,113,133,.35)", name="model focus"))
        fig.update_layout(template="plotly_dark", height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          title=f"Occlusion map | pred: {row.prediction} | label: {row.label}", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        pr = [row[f"p_{c}"] for c in CLASSES]
        radar = go.Figure(go.Scatterpolar(r=pr + [pr[0]], theta=CLASSES + [CLASSES[0]], fill="toself",
                                          line=dict(color=COLORS[row.prediction]), fillcolor="rgba(167,139,250,.25)"))
        radar.update_layout(template="plotly_dark", height=380, paper_bgcolor="rgba(0,0,0,0)",
                            polar=dict(bgcolor="rgba(5,8,16,1)", radialaxis=dict(range=[0, 1])), margin=dict(l=30, r=30, t=30, b=30), title="Class probabilities")
        st.plotly_chart(radar, use_container_width=True)
    if row.confidence < threshold:
        st.warning(f"Low confidence ({row.confidence:.2f}) — flagged for human review.")

with tab4:
    lines = [
        f"<span class='dim'>$</span> analyze --record {rec} --beats {n}",
        f"inference_time_ms={latency:.0f}  device={device}",
        f"normal={n - abn}  abnormal={abn}  review<{threshold:.2f}={review}",
    ]
    for c in CLASSES:
        lines.append(f"  {c:<17} {int((df.prediction == c).sum()):>6}")
    st.markdown('<div class="term">' + "<br>".join(lines) + "</div>", unsafe_allow_html=True)
    st.write("")
    show = df[["beat_index", "symbol", "label", "prediction", "confidence"]]
    st.dataframe(show, use_container_width=True, height=360)
    st.download_button("⬇ Download predictions CSV", show.to_csv(index=False).encode(), f"ecg_predictions_{rec}.csv", "text/csv")

st.caption("Research demonstration only. Not a medical device and not for clinical diagnosis.")
