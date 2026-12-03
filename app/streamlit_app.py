import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from src.config import CLASSES, FS, TEST_RECORDS
from src.data_loading import build_beat_table, extract_windows
from src.model import ECGResNet1D
from src.preprocessing import preprocess_window
from src.explainability import occlusion_importance

st.set_page_config(page_title="CardioScope | ECG Heartbeat Screening", page_icon="🫀", layout="wide")

COLORS = {"Normal": "#10b981", "Supraventricular": "#f59e0b", "Ventricular": "#ef4444",
          "Fusion": "#8b5cf6", "Unknown": "#64748b"}
PLAIN = {
    "Normal": "Regular heartbeat",
    "Supraventricular": "Early beat from the upper chambers",
    "Ventricular": "Early beat from the lower chambers",
    "Fusion": "Mixed normal + ventricular beat",
    "Unknown": "Unclear or noisy beat",
}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family:'Inter',sans-serif; }
.stApp { background: linear-gradient(180deg,#f8fafc 0%,#eef2ff 100%); color:#0f172a; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1280px; padding-top:1.5rem; }
section[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #e2e8f0; }
h1,h2,h3,h4 { color:#0f172a; letter-spacing:-.02em; }
.hero { padding:28px 32px; border-radius:24px; color:white;
  background: linear-gradient(120deg,#4f46e5 0%,#7c3aed 55%,#ec4899 120%);
  box-shadow:0 18px 40px rgba(79,70,229,.25); }
.hero h1 { color:white; margin:0; font-size:2.1rem; font-weight:800; }
.hero p { margin:6px 0 0; opacity:.92; font-size:1rem; }
.pill { display:inline-block; background:rgba(255,255,255,.18); padding:4px 12px; border-radius:999px;
  font-size:.75rem; font-weight:600; margin:10px 6px 0 0; }
.card { background:white; border:1px solid #e2e8f0; border-radius:18px; padding:18px 20px;
  box-shadow:0 6px 18px rgba(15,23,42,.05); }
.step { display:flex; gap:12px; align-items:flex-start; }
.num { min-width:34px; height:34px; border-radius:50%; background:#eef2ff; color:#4f46e5;
  display:flex; align-items:center; justify-content:center; font-weight:700; }
.kpi { background:white; border:1px solid #e2e8f0; border-radius:18px; padding:16px 18px;
  box-shadow:0 6px 18px rgba(15,23,42,.05); transition:all .2s ease; }
.kpi:hover { transform:translateY(-4px); box-shadow:0 16px 30px rgba(79,70,229,.15); }
.kpi .l { font-size:.75rem; color:#64748b; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }
.kpi .v { font-size:2rem; font-weight:800; line-height:1.2; }
.kpi .s { font-size:.78rem; color:#94a3b8; }
.verdict { border-radius:18px; padding:18px 22px; font-weight:600; border:1px solid; }
.v-ok { background:#ecfdf5; color:#065f46; border-color:#a7f3d0; }
.v-warn { background:#fffbeb; color:#92400e; border-color:#fde68a; }
.v-bad { background:#fef2f2; color:#991b1b; border-color:#fecaca; }
.legend { display:flex; align-items:center; gap:10px; padding:8px 0; border-bottom:1px solid #f1f5f9; font-size:.9rem; }
.dot { width:12px; height:12px; border-radius:50%; }
.stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:none; }
.stTabs [data-baseweb="tab"] { background:white; border:1px solid #e2e8f0; border-radius:12px; padding:8px 18px; font-weight:600; }
.stTabs [aria-selected="true"] { background:#4f46e5; color:white; border-color:#4f46e5; }
.stTabs [aria-selected="true"] p { color:white; }
.stButton>button { border-radius:12px; font-weight:700; padding:.65rem 1.2rem; border:0; color:white;
  background:linear-gradient(90deg,#4f46e5,#7c3aed); box-shadow:0 8px 20px rgba(79,70,229,.3); width:100%; }
.stButton>button:hover { filter:brightness(1.08); transform:translateY(-1px); color:white; }
.disclaimer { font-size:.8rem; color:#64748b; text-align:center; padding:16px 0; }
</style>
""", unsafe_allow_html=True)

HEART_HTML = """
<div id="c" style="width:100%;height:400px;border-radius:20px;overflow:hidden;border:1px solid #e2e8f0;
 background:radial-gradient(circle at 50% 35%,#ffffff 0%,#eef2ff 70%);box-shadow:0 6px 18px rgba(15,23,42,.05)"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const RATIO=__RATIO__, BPM=__BPM__;
const el=document.getElementById('c');
const scene=new THREE.Scene();
const cam=new THREE.PerspectiveCamera(55,el.clientWidth/el.clientHeight,0.1,1000); cam.position.z=50;
const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});
renderer.setSize(el.clientWidth,el.clientHeight); el.appendChild(renderer.domElement);
const N=8000,pos=new Float32Array(N*3),col=new Float32Array(N*3);
const good=new THREE.Color('#6366f1'), alt=new THREE.Color('#ec4899'), bad=new THREE.Color('#ef4444');
for(let i=0;i<N;i++){
  const t=Math.random()*Math.PI*2, r=Math.pow(Math.random(),0.35);
  const x=16*Math.pow(Math.sin(t),3)*r;
  const y=(13*Math.cos(t)-5*Math.cos(2*t)-2*Math.cos(3*t)-Math.cos(4*t))*r;
  const z=(Math.random()-0.5)*14*Math.sqrt(Math.max(0,1-r*r*0.9));
  pos.set([x,y,z],i*3);
  const c=Math.random()<RATIO*3?bad:(Math.random()<0.5?good:alt);
  col.set([c.r,c.g,c.b],i*3);
}
const geo=new THREE.BufferGeometry();
geo.setAttribute('position',new THREE.BufferAttribute(pos,3));
geo.setAttribute('color',new THREE.BufferAttribute(col,3));
const pts=new THREE.Points(geo,new THREE.PointsMaterial({size:0.42,vertexColors:true,transparent:true,opacity:.92}));
scene.add(pts);
const ring=new THREE.Mesh(new THREE.TorusGeometry(26,0.16,16,120),new THREE.MeshBasicMaterial({color:'#a5b4fc',transparent:true,opacity:.8}));
ring.rotation.x=1.25; scene.add(ring);
let mx=0; el.addEventListener('mousemove',e=>{const b=el.getBoundingClientRect(); mx=((e.clientX-b.left)/b.width-.5)*2;});
function beat(t){const p=(t*BPM/60)%1; return 1+0.12*Math.exp(-p*7)*Math.sin(p*Math.PI*2.2)+0.05*Math.exp(-Math.abs(p-0.35)*18);}
function loop(ms){const t=ms/1000,s=beat(t); pts.scale.set(s,s,s); pts.rotation.y=t*0.35+mx*0.8; ring.rotation.z=t*0.4; ring.scale.set(s,s,s);
  renderer.render(scene,cam); requestAnimationFrame(loop);}
requestAnimationFrame(loop);
</script>
"""

def style(fig, h=360, title=None):
    fig.update_layout(template="plotly_white", height=h, title=title, margin=dict(l=10, r=10, t=45, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0)", font=dict(family="Inter"))
    return fig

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
def run_analysis(record_id, max_beats):
    model, device = load_model()
    df, signal = build_beat_table(record_id)
    df = df.iloc[:max_beats].reset_index(drop=True)
    X = extract_windows(df, signal)
    Xp = np.stack([preprocess_window(w) for w in X])
    out = []
    with torch.no_grad():
        for i in range(0, len(Xp), 256):
            b = torch.from_numpy(Xp[i:i + 256]).float().unsqueeze(1).to(device)
            out.append(torch.softmax(model(b), dim=1).cpu().numpy())
    probs = np.concatenate(out)
    df["prediction"] = [CLASSES[i] for i in probs.argmax(1)]
    df["confidence"] = probs.max(1)
    for j, c in enumerate(CLASSES):
        df[f"p_{c}"] = probs[:, j]
    return df, signal, Xp

def kpi(label, value, sub, color="#0f172a"):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v" style="color:{color}">{value}</div><div class="s">{sub}</div></div>'

model, device = load_model()

st.markdown("""
<div class="hero"><h1>🫀 CardioScope</h1>
<p>AI-assisted heartbeat screening on real ECG recordings from the MIT-BIH Arrhythmia Database.</p>
<span class="pill">1D Residual CNN</span><span class="pill">Tested on unseen patients</span>
<span class="pill">Explainable</span><span class="pill">Research demo</span></div>
""", unsafe_allow_html=True)
st.write("")

if model is None:
    st.error("Trained model file not found: artifacts/best_model.pt. Train it in Colab, then push it with `git add -f artifacts/best_model.pt`.")
    st.stop()

with st.sidebar:
    st.markdown("## Settings")
    record_id = st.selectbox("ECG recording", TEST_RECORDS, help="These recordings belong to patients the model never saw during training.")
    max_beats = st.slider("Beats to analyze", 100, 2000, 600, 100, help="More beats = more detail but slower.")
    threshold = st.slider("Flag beats below confidence", 0.50, 0.99, 0.80, 0.01,
                          help="Beats the model is unsure about are marked for human review.")
    run = st.button("Analyze recording")
    st.caption(f"Running on: {device}")

if run:
    st.session_state["job"] = (record_id, max_beats)

if "job" not in st.session_state:
    a, b = st.columns([1.1, 1])
    with a:
        components.html(HEART_HTML.replace("__RATIO__", "0.03").replace("__BPM__", "72"), height=420)
    with b:
        st.markdown("""
        <div class="card"><h3 style="margin-top:0">How it works</h3>
        <div class="step"><div class="num">1</div><div><b>Pick a recording</b><br><span style="color:#64748b">Use the sidebar on the left.</span></div></div><br>
        <div class="step"><div class="num">2</div><div><b>Press Analyze</b><br><span style="color:#64748b">The AI checks every heartbeat.</span></div></div><br>
        <div class="step"><div class="num">3</div><div><b>Review the results</b><br><span style="color:#64748b">See flagged beats, 3D views, and why the model decided.</span></div></div>
        </div>""", unsafe_allow_html=True)
    st.markdown('<div class="disclaimer">Research demonstration only. Not a medical device and not for clinical diagnosis.</div>', unsafe_allow_html=True)
    st.stop()

rec, mb = st.session_state["job"]
try:
    t0 = time.time()
    with st.spinner("Loading ECG and analyzing heartbeats..."):
        df, signal, Xp = run_analysis(rec, mb)
    latency = time.time() - t0
except Exception as e:
    st.error("Could not load this recording. The data server may be busy. Please try again in a minute.")
    st.exception(e)
    st.stop()

n = len(df)
abn = int((df.prediction != "Normal").sum())
review = int((df.confidence < threshold).sum())
pct = 100 * abn / max(n, 1)

if pct < 5:
    cls, msg = "v-ok", f"Mostly regular rhythm. {abn} of {n} beats ({pct:.1f}%) were flagged as unusual."
elif pct < 20:
    cls, msg = "v-warn", f"Some unusual beats found. {abn} of {n} beats ({pct:.1f}%) were flagged. Review them in the Beat Details tab."
else:
    cls, msg = "v-bad", f"Many unusual beats found. {abn} of {n} beats ({pct:.1f}%) were flagged. This pattern needs expert review."
st.markdown(f'<div class="verdict {cls}">Recording {rec}: {msg}</div>', unsafe_allow_html=True)
st.write("")

k = st.columns(4)
k[0].markdown(kpi("Beats analyzed", f"{n:,}", f"Recording {rec}"), unsafe_allow_html=True)
k[1].markdown(kpi("Regular", f"{n-abn:,}", "Classified as normal", COLORS["Normal"]), unsafe_allow_html=True)
k[2].markdown(kpi("Unusual", f"{abn:,}", f"{pct:.1f}% of beats", COLORS["Ventricular"]), unsafe_allow_html=True)
k[3].markdown(kpi("Needs review", f"{review:,}", f"Confidence below {threshold:.2f}", COLORS["Supraventricular"]), unsafe_allow_html=True)
st.write("")

t1, t2, t3, t4, t5 = st.tabs(["Overview", "3D Explorer", "Beat Details", "Data & Export", "About"])

with t1:
    a, b = st.columns([1.1, 1])
    with a:
        components.html(HEART_HTML.replace("__RATIO__", f"{pct/100:.4f}").replace("__BPM__", "72"), height=420)
    with b:
        seg = signal[: FS * 8]
        fig = go.Figure(go.Scatter(y=seg, mode="lines", line=dict(color="#4f46e5", width=2), fill="tozeroy", fillcolor="rgba(99,102,241,.08)"))
        sub = df[(df.center_sample < FS * 8) & (df.prediction != "Normal")]
        fig.add_trace(go.Scatter(x=sub.center_sample, y=signal[sub.center_sample.values], mode="markers",
                                 marker=dict(size=11, color="#ef4444", line=dict(color="white", width=2)), name="Unusual beat"))
        fig.update_layout(xaxis_title="Time (samples)", yaxis_title="Amplitude (mV)", showlegend=True,
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(style(fig, 260, "ECG trace with flagged beats (first 8 seconds)"), use_container_width=True)
        counts = df.prediction.value_counts().reindex(CLASSES, fill_value=0)
        donut = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.62,
                                 marker=dict(colors=[COLORS[c] for c in counts.index]), textinfo="percent"))
        st.plotly_chart(style(donut, 240, "Beat types"), use_container_width=True)
    st.markdown("#### What the beat types mean")
    st.markdown('<div class="card">' + "".join(
        f'<div class="legend"><span class="dot" style="background:{COLORS[c]}"></span><b style="min-width:150px">{c}</b><span style="color:#64748b">{PLAIN[c]}</span></div>'
        for c in CLASSES) + '</div>', unsafe_allow_html=True)

with t2:
    st.caption("Each dot is one heartbeat. Beats with similar shapes sit close together. Drag to rotate, scroll to zoom.")
    if n >= 5:
        emb = PCA(n_components=3, random_state=0).fit_transform(Xp)
        f3 = go.Figure()
        for c in CLASSES:
            m = (df.prediction == c).values
            if m.any():
                f3.add_trace(go.Scatter3d(x=emb[m, 0], y=emb[m, 1], z=emb[m, 2], mode="markers", name=c,
                    marker=dict(size=4, color=COLORS[c], opacity=.85),
                    text=[f"Beat {i} | confidence {cf:.2f}" for i, cf in zip(df.beat_index[m], df.confidence[m])], hoverinfo="text"))
        f3.update_layout(scene=dict(xaxis_title="", yaxis_title="", zaxis_title=""), legend=dict(orientation="h", y=1.05))
        st.plotly_chart(style(f3, 540, "Heartbeat shape map"), use_container_width=True)
        surf = go.Figure(go.Surface(z=Xp[:60], colorscale="Viridis", showscale=False))
        surf.update_layout(scene=dict(xaxis_title="Time", yaxis_title="Beat #", zaxis_title="Signal"))
        st.plotly_chart(style(surf, 460, "Waterfall of 60 consecutive beats"), use_container_width=True)
    else:
        st.info("Analyze at least 5 beats to see the 3D view.")

with t3:
    default = int(df[df.prediction != "Normal"].index[0]) if abn else 0
    idx = st.slider("Choose a beat", 0, n - 1, default)
    row = df.iloc[idx]
    x = torch.from_numpy(Xp[idx]).float().unsqueeze(0)
    imp = occlusion_importance(model, x, device)
    a, b = st.columns([1.3, 1])
    with a:
        lo, hi = float(Xp[idx].min()), float(Xp[idx].max())
        fig = go.Figure()
        fig.add_trace(go.Bar(y=imp * (hi - lo) + lo, base=lo, marker_color="rgba(239,68,68,.25)", name="Model focus"))
        fig.add_trace(go.Scatter(y=Xp[idx], mode="lines", line=dict(color="#4f46e5", width=3), name="ECG"))
        fig.update_layout(bargap=0, legend=dict(orientation="h", y=1.12), xaxis_title="Time", yaxis_title="Signal")
        st.plotly_chart(style(fig, 380, f"Beat {int(row.beat_index)}: AI says {row.prediction}"), use_container_width=True)
    with b:
        pr = [row[f"p_{c}"] for c in CLASSES]
        bar = go.Figure(go.Bar(x=pr, y=CLASSES, orientation="h", marker_color=[COLORS[c] for c in CLASSES],
                               text=[f"{p:.0%}" for p in pr], textposition="outside"))
        bar.update_layout(xaxis=dict(range=[0, 1.15]), yaxis=dict(autorange="reversed"))
        st.plotly_chart(style(bar, 380, "AI confidence by type"), use_container_width=True)
    st.markdown(f"**Expert label in dataset:** {row.label} &nbsp;|&nbsp; **AI prediction:** {row.prediction} ({row.confidence:.0%})")
    if row.confidence < threshold:
        st.warning("The AI is not confident about this beat. A human reviewer should check it.")
    st.caption("The red area shows which part of the heartbeat influenced the AI the most.")

with t4:
    show = df[["beat_index", "symbol", "label", "prediction", "confidence"]].rename(
        columns={"beat_index": "Beat", "symbol": "Symbol", "label": "Expert label", "prediction": "AI prediction", "confidence": "Confidence"})
    only = st.toggle("Show only unusual beats", value=False)
    if only:
        show = show[show["AI prediction"] != "Normal"]
    st.dataframe(show, use_container_width=True, height=380,
                 column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f")})
    st.download_button("Download results (CSV)", show.to_csv(index=False).encode(), f"ecg_results_{rec}.csv", "text/csv")
    st.caption(f"Analysis finished in {latency:.1f} s on {device}.")

with t5:
    st.markdown("""
    <div class="card"><h3 style="margin-top:0">About this project</h3>
    <p>CardioScope classifies heartbeats from the MIT-BIH Arrhythmia Database into Normal, Supraventricular, Ventricular, Fusion, and Unknown groups
    using a 1D residual CNN with squeeze-and-excitation attention.</p>
    <ul>
    <li><b>Patient-wise evaluation:</b> test recordings come from patients not used for training.</li>
    <li><b>Class imbalance:</b> rare beat types are handled with class weights and focal loss.</li>
    <li><b>Explainability:</b> occlusion maps show which part of a beat drove the prediction.</li>
    </ul>
    <p style="color:#991b1b"><b>Important:</b> this is a research prototype. It is not a medical device and must not be used for diagnosis.</p></div>
    """, unsafe_allow_html=True)

st.markdown('<div class="disclaimer">Research demonstration only. Not a medical device and not for clinical diagnosis.</div>', unsafe_allow_html=True)
