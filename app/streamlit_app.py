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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.config import CLASSES, FS, TEST_RECORDS
from src.data_loading import build_beat_table, extract_windows
from src.model import ECGResNet1D
from src.preprocessing import preprocess_window
from src.explainability import occlusion_importance

st.set_page_config(page_title="CardioScope 3D | ECG Heartbeat Screening", page_icon="🫀", layout="wide")

COLORS = {"Normal": "#10b981", "Supraventricular": "#f59e0b", "Ventricular": "#ef4444",
          "Fusion": "#8b5cf6", "Unknown": "#64748b"}
PLAIN = {
    "Normal": "Regular heartbeat",
    "Supraventricular": "Early beat from the upper chambers",
    "Ventricular": "Early beat from the lower chambers",
    "Fusion": "Mixed normal and ventricular beat",
    "Unknown": "Unclear or noisy beat",
}
CL_COLORS = ["#2563eb", "#f97316", "#16a34a", "#db2777", "#7c3aed", "#0891b2", "#ca8a04", "#475569"]

HEART_HTML = '\n<style>\n*{box-sizing:border-box} body{margin:0;font-family:Inter,Segoe UI,Arial,sans-serif}\n#wrap{position:relative;width:100%;height:__H__px;border-radius:22px;overflow:hidden;\n background:radial-gradient(ellipse at 50% 35%,#16324f 0%,#0b1b30 55%,#07111f 100%);\n box-shadow:0 18px 40px rgba(15,23,42,.35);border:1px solid #1e3a5f}\ncanvas#cv{width:100%;height:100%;display:block;cursor:grab}\n.lbl{position:absolute;transform:translate(-50%,-130%);padding:5px 11px;border-radius:999px;font-size:13px;font-weight:700;\n color:#fff;background:rgba(8,20,36,.82);border:1px solid rgba(255,255,255,.35);white-space:nowrap;pointer-events:none;\n box-shadow:0 4px 12px rgba(0,0,0,.4)}\n.lbl:after{content:"";position:absolute;left:50%;bottom:-6px;width:2px;height:6px;background:rgba(255,255,255,.6)}\n#hud{position:absolute;left:16px;top:14px;color:#fff}\n#hud .t{font-size:20px;font-weight:800;letter-spacing:-.01em}\n#hud .s{font-size:13px;color:#a8c4e6;margin-top:2px}\n#chips{position:absolute;right:14px;top:14px;display:flex;gap:8px;flex-direction:column;align-items:flex-end}\n.chip{padding:7px 13px;border-radius:12px;font-size:13px;font-weight:700;color:#fff;background:rgba(8,20,36,.8);border:1px solid rgba(255,255,255,.25)}\n.chip b{font-size:18px}\n#status{position:absolute;left:16px;bottom:128px;padding:7px 13px;border-radius:12px;font-size:14px;font-weight:700;color:#fff;background:rgba(16,185,129,.85)}\n#ecgbox{position:absolute;left:14px;right:14px;bottom:12px;height:104px;border-radius:14px;background:rgba(5,12,22,.82);border:1px solid rgba(255,255,255,.18)}\n#ecg{width:100%;height:100%;display:block}\n#ecgt{position:absolute;left:12px;top:6px;font-size:12px;font-weight:700;color:#7dd3c0}\n#hint{position:absolute;right:16px;bottom:128px;font-size:12px;color:#b6cbe6}\n</style>\n<div id="wrap">\n <canvas id="cv"></canvas>\n <div id="hud"><div class="t">Live 3D heart model</div><div class="s">Drag to rotate &bull; scroll to zoom</div></div>\n <div id="chips">\n  <div class="chip">Heart rate <b>__BPM__</b> bpm</div>\n  <div class="chip">Unusual beats <b>__PCT__%</b></div>\n </div>\n <div id="status">Normal rhythm</div>\n <div id="hint">Electrical signal travels from the pacemaker (SA node) to the apex</div>\n <div id="ecgbox"><div id="ecgt">ECG LIVE (simulated from the recording\'s unusual-beat rate)</div><canvas id="ecg"></canvas></div>\n</div>\n<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>\n<script>\nconst RATIO=__RATIO__, BPM=__BPM__;\nconst wrap=document.getElementById(\'wrap\'), cv=document.getElementById(\'cv\');\nconst W=wrap.clientWidth, H=wrap.clientHeight;\nconst renderer=new THREE.WebGLRenderer({canvas:cv,antialias:true,alpha:true});\nrenderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2)); renderer.setSize(W,H,false);\nconst scene=new THREE.Scene();\nconst cam=new THREE.PerspectiveCamera(40,W/H,0.1,500); cam.position.set(0,1,40);\nscene.add(new THREE.AmbientLight(0xffffff,0.55));\nconst key=new THREE.DirectionalLight(0xffffff,1.15); key.position.set(10,14,18); scene.add(key);\nconst rim=new THREE.DirectionalLight(0x6aa8ff,0.9); rim.position.set(-14,4,-10); scene.add(rim);\nconst warm=new THREE.PointLight(0xff5a5a,0.7,60); warm.position.set(0,-6,12); scene.add(warm);\n\nfunction f(x,y,z){const a=x*x+2.25*y*y+z*z-1; return a*a*a-x*x*z*z*z-0.1125*y*y*z*z*z;}\nfunction radius(dx,dy,dz){let lo=0,hi=2.4; for(let i=0;i<38;i++){const m=(lo+hi)/2; if(f(dx*m,dy*m,dz*m)<0) lo=m; else hi=m;} return lo;}\nfunction surf(fx,fy,fz,off){const l=Math.hypot(fx,fy,fz); const dx=fx/l,dy=fy/l,dz=fz/l; const r=radius(dx,dy,dz)*(off||1);\n  return new THREE.Vector3(dx*r, dz*r, -dy*r);}\n\nconst S=11, heart=new THREE.Group(); heart.scale.set(S,S,S); scene.add(heart);\nconst g=new THREE.SphereGeometry(1,170,170), P=g.attributes.position, cols=new Float32Array(P.count*3);\nconst cMus=new THREE.Color(\'#a8131e\'), cDeep=new THREE.Color(\'#6e0b14\'), cFat=new THREE.Color(\'#e0a35c\'), tmp=new THREE.Color();\nfor(let i=0;i<P.count;i++){\n  let x=P.getX(i),y=P.getY(i),z=P.getZ(i); const l=Math.hypot(x,y,z); x/=l;y/=l;z/=l;\n  let r=radius(x,y,z);\n  r*=1+0.012*Math.sin(14*x+3*z)*Math.sin(12*y+2*x)+0.01*Math.sin(22*z)*Math.cos(18*x);\n  const px=x*r, py=z*r, pz=-y*r; P.setXYZ(i,px,py,pz);\n  const fat=Math.max(0,Math.min(1,(py-0.55)*2.2))*(0.55+0.45*Math.sin(17*px+5*pz));\n  const deep=Math.max(0,Math.min(1,(-py+0.2)*0.8))*0.5+(px>0?0.18:0);\n  tmp.copy(cMus).lerp(cDeep,deep).lerp(cFat,fat*0.75);\n  const n=0.92+0.08*Math.sin(40*px)*Math.sin(37*py)*Math.sin(41*pz);\n  cols[i*3]=tmp.r*n; cols[i*3+1]=tmp.g*n; cols[i*3+2]=tmp.b*n;\n}\ng.setAttribute(\'color\',new THREE.BufferAttribute(cols,3)); g.computeVertexNormals();\nconst mat=new THREE.MeshPhysicalMaterial({vertexColors:true,roughness:0.42,metalness:0.0,clearcoat:0.85,clearcoatRoughness:0.28,\n  emissive:new THREE.Color(0x000000),emissiveIntensity:1});\nconst hm=new THREE.Mesh(g,mat); heart.add(hm);\n\nfunction tube(pts,rad,color,rough){const c=new THREE.CatmullRomCurve3(pts);\n  const m=new THREE.Mesh(new THREE.TubeGeometry(c,60,rad,18,false),new THREE.MeshPhysicalMaterial({color:color,roughness:rough||0.45,clearcoat:0.6}));\n  heart.add(m); return c;}\nconst V=(x,y,z)=>new THREE.Vector3(x,y,z);\ntube([V(0.12,0.8,0.0),V(0.15,1.25,0.0),V(0.35,1.62,-0.05),V(0.7,1.62,-0.15),V(0.95,1.3,-0.25),V(1.0,0.85,-0.3)],0.15,0xc2262e);\ntube([V(-0.1,0.85,0.3),V(-0.12,1.2,0.38),V(-0.35,1.5,0.3),V(-0.75,1.48,0.15)],0.13,0x4f6fd6);\ntube([V(-0.55,0.55,0.0),V(-0.58,1.05,0.02),V(-0.6,1.55,0.0)],0.12,0x3b56b0);\ntube([V(-0.5,0.5,-0.3),V(-0.8,0.9,-0.45),V(-1.0,1.3,-0.5)],0.09,0x6f89dd);\nfunction coronary(a,b,c,d,e,f2){const pts=[];for(let t=0;t<=1.001;t+=0.04) pts.push(surf(a+b*t,c,d+e*t,1.012)); tube(pts,0.022,0xe8b14f,0.5);}\ncoronary(0.5,-0.4,-0.75,0.8,-1.7); coronary(0.2,-0.2,-0.85,0.75,-1.55);\ncoronary(-0.55,0.35,-0.75,0.5,-1.0); coronary(0.7,-0.5,-0.55,0.4,-1.2);\nconst path=new THREE.CatmullRomCurve3([surf(-0.5,-0.7,0.85,1.02),surf(-0.25,-0.85,0.25,1.02),surf(0.05,-0.85,-0.3,1.02),surf(0.15,-0.7,-0.95,1.02)]);\nheart.add(new THREE.Mesh(new THREE.TubeGeometry(path,60,0.012,8,false),new THREE.MeshBasicMaterial({color:0x7dd3fc,transparent:true,opacity:.55})));\nconst pulse=new THREE.Mesh(new THREE.SphereGeometry(0.06,16,16),new THREE.MeshBasicMaterial({color:0x7dd3fc})); heart.add(pulse);\nconst halo=new THREE.Mesh(new THREE.SphereGeometry(0.13,16,16),new THREE.MeshBasicMaterial({color:0x7dd3fc,transparent:true,opacity:.35})); heart.add(halo);\nconst sa=surf(-0.5,-0.7,0.85,1.03), saM=new THREE.Mesh(new THREE.SphereGeometry(0.07,16,16),new THREE.MeshBasicMaterial({color:0xfde047})); saM.position.copy(sa); heart.add(saM);\nconst ring=new THREE.Mesh(new THREE.RingGeometry(1.5,1.56,120),new THREE.MeshBasicMaterial({color:0x4aa3ff,transparent:true,opacity:.35,side:THREE.DoubleSide}));\nring.rotation.x=-Math.PI/2; ring.position.y=-1.25; heart.add(ring);\nheart.rotation.z=-0.2;\n\nconst anchors=[[\'Aorta\',V(0.85,1.55,-0.15)],[\'Pulmonary artery\',V(-0.4,1.5,0.3)],[\'Vena cava\',V(-0.6,1.55,0.0)],\n [\'Right atrium\',V(-0.75,0.35,0.55)],[\'Left ventricle\',V(0.55,-0.1,0.7)],[\'Apex (tip)\',V(0.12,-1.0,0.15)],[\'Pacemaker (SA node)\',sa]];\nconst lbls=anchors.map(a=>{const d=document.createElement(\'div\');d.className=\'lbl\';d.textContent=a[0];wrap.appendChild(d);return d;});\n\nlet rotY=0.5,rotX=0.12,drag=false,px0=0,py0=0,idle=0;\ncv.addEventListener(\'pointerdown\',e=>{drag=true;px0=e.clientX;py0=e.clientY;cv.style.cursor=\'grabbing\';cv.setPointerCapture(e.pointerId);});\ncv.addEventListener(\'pointerup\',e=>{drag=false;cv.style.cursor=\'grab\';});\ncv.addEventListener(\'pointermove\',e=>{if(!drag)return;rotY+=(e.clientX-px0)*0.008;rotX+=(e.clientY-py0)*0.006;rotX=Math.max(-1.1,Math.min(1.1,rotX));px0=e.clientX;py0=e.clientY;idle=0;});\ncv.addEventListener(\'wheel\',e=>{e.preventDefault();cam.position.z=Math.max(22,Math.min(60,cam.position.z+e.deltaY*0.02));},{passive:false});\n\nfunction gauss(p,c,w){const d=(p-c)/w;return Math.exp(-d*d);}\nfunction hash(n){const s=Math.sin(n*127.1+311.7)*43758.5453;return s-Math.floor(s);}\nfunction isEct(b){return hash(b)<Math.min(0.5,RATIO*2.5);}\nfunction ecgVal(ph,ect){\n  if(ect) return -0.1*gauss(ph,0.12,0.02)+1.25*gauss(ph,0.28,0.05)-0.7*gauss(ph,0.4,0.05)-0.25*gauss(ph,0.55,0.06);\n  return 0.14*gauss(ph,0.12,0.025)-0.12*gauss(ph,0.245,0.008)+1.0*gauss(ph,0.265,0.01)-0.22*gauss(ph,0.285,0.01)+0.28*gauss(ph,0.5,0.05);\n}\nconst ec=document.getElementById(\'ecg\'), ex=ec.getContext(\'2d\'), st=document.getElementById(\'status\');\nfunction drawECG(t){\n  const w=ec.clientWidth,h=ec.clientHeight; if(ec.width!==w*2){ec.width=w*2;ec.height=h*2;} ex.setTransform(2,0,0,2,0,0); ex.clearRect(0,0,w,h);\n  ex.strokeStyle=\'rgba(125,211,192,.12)\'; ex.lineWidth=1; for(let x=0;x<w;x+=24){ex.beginPath();ex.moveTo(x,0);ex.lineTo(x,h);ex.stroke();} for(let y=0;y<h;y+=20){ex.beginPath();ex.moveTo(0,y);ex.lineTo(w,y);ex.stroke();}\n  const T=3.2, bps=BPM/60; ex.lineWidth=2.2; ex.strokeStyle=\'#5eead4\'; ex.beginPath();\n  for(let x=0;x<w;x++){const tt=t-T+(x/w)*T; const b=Math.floor(tt*bps), ph=tt*bps-b; const e=isEct(b);\n    const v=ecgVal(ph,e); const y=h*0.72-v*h*0.52; if(x===0)ex.moveTo(x,y); else ex.lineTo(x,y);} ex.stroke();\n}\nfunction bump(p,c,w){return gauss(p,c,w);}\nconst clock=new THREE.Clock();\nfunction loop(){\n  const t=clock.getElapsedTime(), bps=BPM/60, b=Math.floor(t*bps), p=t*bps-b, ect=isEct(b);\n  const s=1+0.022*bump(p,0.12,0.05)+0.05*bump(p,0.30,0.08); hm.scale.set(s,s,s);\n  mat.emissive.setHex(ect?0xff1a1a:0x330000); mat.emissiveIntensity=ect?1.4*bump(p,0.28,0.1):0.25*bump(p,0.3,0.1);\n  const q=ect?Math.min(1,0.45+p*1.2):Math.min(1,p/0.22); const pt=path.getPoint(ect?Math.min(1,0.45+p*1.4):q);\n  pulse.position.copy(pt); halo.position.copy(pt); const vis=(ect?p<0.5:p<0.28);\n  pulse.visible=vis; halo.visible=vis; const col=ect?0xff4d4d:0x7dd3fc; pulse.material.color.setHex(col); halo.material.color.setHex(col);\n  saM.scale.setScalar(1+0.6*bump(p,0.02,0.04));\n  ring.scale.setScalar(1+0.12*bump(p,0.3,0.12)); ring.material.opacity=0.25+0.3*bump(p,0.3,0.12);\n  idle+=1; if(!drag&&idle>120) rotY+=0.0025;\n  heart.rotation.y=rotY+Math.sin(t*0.4)*0.06; heart.rotation.x=rotX;\n  st.textContent=ect?\'Unusual beat detected\':\'Normal rhythm\'; st.style.background=ect?\'rgba(239,68,68,.92)\':\'rgba(16,185,129,.88)\';\n  renderer.render(scene,cam);\n  const c=new THREE.Vector3(); heart.getWorldPosition(c);\n  anchors.forEach((a,i)=>{const wp=a[1].clone(); heart.localToWorld(wp);\n    const front=wp.clone().sub(c).dot(cam.position.clone().sub(c))>0.0; const n=wp.clone().project(cam);\n    lbls[i].style.display=front?\'block\':\'none\'; lbls[i].style.left=((n.x*0.5+0.5)*W)+\'px\'; lbls[i].style.top=((-n.y*0.5+0.5)*H)+\'px\';});\n  drawECG(t); requestAnimationFrame(loop);\n}\nloop();\n</script>\n'

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family:'Inter',sans-serif; font-size:17px; }
.stApp { background:#e9eef5; color:#0b1220; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1320px; padding-top:1.2rem; }
section[data-testid="stSidebar"] { background:#0f2238; }
section[data-testid="stSidebar"] * { color:#e8f0fb !important; }
section[data-testid="stSidebar"] .stSlider label, section[data-testid="stSidebar"] label { font-weight:700; font-size:.95rem; }
h1,h2,h3,h4 { color:#0b1220; letter-spacing:-.02em; font-weight:800; }
p, li { color:#1e293b; }
.topbar { display:flex; align-items:center; justify-content:space-between; background:#0f2238; color:white;
  padding:18px 26px; border-radius:18px; box-shadow:0 10px 26px rgba(15,34,56,.3); }
.topbar h1 { color:white; margin:0; font-size:1.9rem; }
.topbar .sub { color:#9db7d8; font-size:.95rem; margin-top:2px; }
.tag { background:#1b3a5c; color:#bfe0ff; padding:6px 12px; border-radius:10px; font-size:.82rem; font-weight:700; margin-left:8px; }
.sec { font-size:1.35rem; font-weight:800; margin:26px 0 4px; }
.secsub { color:#475569; margin-bottom:12px; font-size:1rem; }
.card { background:white; border:1px solid #d5dde8; border-radius:16px; padding:20px 22px; box-shadow:0 4px 14px rgba(15,34,56,.07); }
.kpi { background:white; border:1px solid #d5dde8; border-radius:16px; padding:18px 20px; box-shadow:0 4px 14px rgba(15,34,56,.07); border-left:6px solid var(--c); }
.kpi .l { font-size:.85rem; color:#475569; font-weight:700; text-transform:uppercase; letter-spacing:.05em; }
.kpi .v { font-size:2.5rem; font-weight:800; line-height:1.15; color:var(--c); }
.kpi .s { font-size:.92rem; color:#475569; }
.verdict { border-radius:16px; padding:18px 24px; font-weight:700; font-size:1.12rem; border:2px solid; }
.v-ok { background:#e8f8f0; color:#064e3b; border-color:#34d399; }
.v-warn { background:#fff6e0; color:#7c2d12; border-color:#fbbf24; }
.v-bad { background:#feeceb; color:#7f1d1d; border-color:#f87171; }
.clgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:14px; }
.clcard { background:white; border-radius:16px; padding:16px 18px; border:1px solid #d5dde8; border-top:7px solid var(--c); box-shadow:0 4px 14px rgba(15,34,56,.07); }
.clcard .n { font-weight:800; font-size:1.15rem; }
.clcard .m { color:#334155; font-size:.98rem; margin-top:6px; line-height:1.5; }
.clcard .big { font-size:1.9rem; font-weight:800; color:var(--c); }
.legend { display:flex; align-items:center; gap:12px; padding:10px 0; border-bottom:1px solid #eef2f7; font-size:1rem; }
.dot { width:14px; height:14px; border-radius:50%; }
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] { background:white; border:1px solid #cbd5e1; border-radius:12px; padding:10px 20px; font-weight:700; }
.stTabs [data-baseweb="tab"] p { font-size:1rem; font-weight:700; color:#0b1220; }
.stTabs [aria-selected="true"] { background:#0f2238; border-color:#0f2238; }
.stTabs [aria-selected="true"] p { color:white; }
.stButton>button { border-radius:12px; font-weight:800; padding:.75rem 1.2rem; border:0; color:white !important; font-size:1rem;
  background:linear-gradient(90deg,#e11d48,#be123c); box-shadow:0 8px 20px rgba(225,29,72,.35); width:100%; }
.stButton>button:hover { filter:brightness(1.08); transform:translateY(-1px); }
.disclaimer { font-size:.85rem; color:#475569; text-align:center; padding:18px 0; }
</style>
""", unsafe_allow_html=True)

def style(fig, h=380, title=None):
    fig.update_layout(template="plotly_white", height=h, title=dict(text=title, font=dict(size=18, color="#0b1220")),
                      margin=dict(l=10, r=10, t=55, b=10), paper_bgcolor="white", plot_bgcolor="white",
                      font=dict(family="Inter", size=14, color="#0b1220"))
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

def heart_html(ratio, bpm, height=600):
    return (HEART_HTML.replace("__RATIO__", f"{ratio:.4f}").replace("__BPM__", str(bpm))
            .replace("__PCT__", f"{ratio*100:.1f}").replace("__H__", str(height)))

def kpi(label, value, sub, color):
    return f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'

def section(title, sub):
    st.markdown(f'<div class="sec">{title}</div><div class="secsub">{sub}</div>', unsafe_allow_html=True)

model, device = load_model()

st.markdown("""
<div class="topbar"><div><h1>🫀 CardioScope 3D</h1>
<div class="sub">AI heartbeat screening on real ECG recordings (MIT-BIH Arrhythmia Database)</div></div>
<div><span class="tag">1D ResNet CNN</span><span class="tag">Unseen-patient testing</span><span class="tag">Research demo</span></div></div>
""", unsafe_allow_html=True)

if model is None:
    st.error("Trained model file not found: artifacts/best_model.pt. Train it in Colab, then push it with `git add -f artifacts/best_model.pt`.")
    st.stop()

with st.sidebar:
    st.markdown("## Step 1: Choose data")
    record_id = st.selectbox("ECG recording", TEST_RECORDS, help="Recordings from patients the model never saw in training.")
    max_beats = st.slider("Beats to analyze", 100, 2000, 600, 100)
    st.markdown("## Step 2: Settings")
    threshold = st.slider("Flag if confidence below", 0.50, 0.99, 0.80, 0.01)
    k_clusters = st.slider("Number of beat clusters", 2, 8, 4)
    st.markdown("## Step 3: Run")
    run = st.button("Analyze recording")
    st.caption(f"Running on: {device}")

if run:
    st.session_state["job"] = (record_id, max_beats)

if "job" not in st.session_state:
    section("Welcome", "Press Analyze recording in the left panel. Until then, this is a demo of the 3D heart with a normal rhythm.")
    components.html(heart_html(0.0, 72), height=620)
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
    cls, msg = "v-warn", f"Some unusual beats found. {abn} of {n} beats ({pct:.1f}%) were flagged. See the Beat Details tab."
else:
    cls, msg = "v-bad", f"Many unusual beats found. {abn} of {n} beats ({pct:.1f}%) were flagged. This pattern needs expert review."

st.write("")
st.markdown(f'<div class="verdict {cls}">Recording {rec}: {msg}</div>', unsafe_allow_html=True)
st.write("")
k = st.columns(4)
k[0].markdown(kpi("Beats analyzed", f"{n:,}", f"Recording {rec}", "#0f2238"), unsafe_allow_html=True)
k[1].markdown(kpi("Regular beats", f"{n-abn:,}", "Classified as normal", COLORS["Normal"]), unsafe_allow_html=True)
k[2].markdown(kpi("Unusual beats", f"{abn:,}", f"{pct:.1f}% of all beats", COLORS["Ventricular"]), unsafe_allow_html=True)
k[3].markdown(kpi("Needs human review", f"{review:,}", f"Confidence below {threshold:.2f}", COLORS["Supraventricular"]), unsafe_allow_html=True)

t1, t2, t3, t4, t5 = st.tabs(["3D Heart", "Beat Clusters", "Beat Details", "Data & Export", "About"])

with t1:
    section("Live 3D heart", "The heart beats at a normal rate. Red flashes show how often unusual beats occur in this recording.")
    components.html(heart_html(pct / 100, 72), height=620)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        seg = signal[: FS * 8]
        fig = go.Figure(go.Scatter(y=seg, mode="lines", line=dict(color="#1d4ed8", width=2.2), name="ECG"))
        sub = df[(df.center_sample < FS * 8) & (df.prediction != "Normal")]
        fig.add_trace(go.Scatter(x=sub.center_sample, y=signal[sub.center_sample.values], mode="markers", name="Unusual beat",
                                 marker=dict(size=13, color="#ef4444", line=dict(color="white", width=2))))
        fig.update_layout(xaxis_title="Time (samples)", yaxis_title="Amplitude (mV)", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(style(fig, 330, "Real ECG trace with flagged beats (first 8 seconds)"), use_container_width=True)
    with c2:
        counts = df.prediction.value_counts().reindex(CLASSES, fill_value=0)
        donut = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.6,
                                 marker=dict(colors=[COLORS[c] for c in counts.index]), textinfo="percent", textfont=dict(size=14)))
        st.plotly_chart(style(donut, 330, "Beat types found"), use_container_width=True)
    section("What each beat type means", "Plain-language guide")
    st.markdown('<div class="card">' + "".join(
        f'<div class="legend"><span class="dot" style="background:{COLORS[c]}"></span><b style="min-width:170px">{c}</b><span>{PLAIN[c]}</span></div>'
        for c in CLASSES) + '</div>', unsafe_allow_html=True)

with t2:
    section("Beat clusters", "Beats with similar shapes are grouped automatically. Each group gets a clear label, size, and main beat type.")
    if n < max(10, k_clusters * 3):
        st.info("Analyze more beats to see clusters.")
    else:
        emb = PCA(n_components=3, random_state=0).fit_transform(Xp)
        km = KMeans(n_clusters=k_clusters, n_init=10, random_state=0).fit(Xp)
        df["cluster"] = km.labels_
        order = df.groupby("cluster").size().sort_values(ascending=False).index.tolist()
        names, info = {}, {}
        for r_i, cl in enumerate(order):
            sub = df[df.cluster == cl]
            dom = sub.prediction.value_counts().idxmax()
            share = 100 * (sub.prediction == dom).mean()
            letter = chr(65 + r_i)
            names[cl] = f"Cluster {letter}"
            info[cl] = dict(letter=letter, size=len(sub), dom=dom, share=share, conf=sub.confidence.mean(),
                            unusual=100 * (sub.prediction != "Normal").mean(), color=CL_COLORS[r_i % len(CL_COLORS)])
        cards = '<div class="clgrid">' + "".join(
            f'<div class="clcard" style="--c:{info[c]["color"]}"><div class="n">{names[c]}</div>'
            f'<div class="big">{info[c]["size"]:,} beats</div>'
            f'<div class="m">Mostly <b>{info[c]["dom"]}</b> ({info[c]["share"]:.0f}%)<br>'
            f'Unusual beats: <b>{info[c]["unusual"]:.0f}%</b><br>Average AI confidence: <b>{info[c]["conf"]:.2f}</b></div></div>'
            for c in order) + '</div>'
        st.markdown(cards, unsafe_allow_html=True)
        st.write("")
        color_by = st.radio("Color the 3D map by", ["Cluster", "AI prediction"], horizontal=True)
        f3 = go.Figure()
        if color_by == "Cluster":
            groups = [(names[c], info[c]["color"], (df.cluster == c).values) for c in order]
        else:
            groups = [(c, COLORS[c], (df.prediction == c).values) for c in CLASSES]
        for nm, colr, m in groups:
            if m.any():
                f3.add_trace(go.Scatter3d(x=emb[m, 0], y=emb[m, 1], z=emb[m, 2], mode="markers", name=nm,
                    marker=dict(size=5, color=colr, opacity=.88, line=dict(color="white", width=0.5)),
                    text=[f"Beat {i}<br>{p} ({cf:.0%})" for i, p, cf in zip(df.beat_index[m], df.prediction[m], df.confidence[m])], hoverinfo="text"))
        for c in order:
            m = (df.cluster == c).values
            f3.add_trace(go.Scatter3d(x=[emb[m, 0].mean()], y=[emb[m, 1].mean()], z=[emb[m, 2].mean()], mode="markers+text",
                text=[f"<b>{names[c]}</b>"], textposition="top center", textfont=dict(size=16, color="#0b1220"),
                marker=dict(size=11, color=info[c]["color"], symbol="diamond", line=dict(color="black", width=2)), showlegend=False, hoverinfo="skip"))
        f3.update_layout(scene=dict(xaxis_title="Shape axis 1", yaxis_title="Shape axis 2", zaxis_title="Shape axis 3",
                                    xaxis=dict(backgroundcolor="#f1f5f9"), yaxis=dict(backgroundcolor="#f1f5f9"), zaxis=dict(backgroundcolor="#f1f5f9")),
                         legend=dict(orientation="h", y=1.06, font=dict(size=14)))
        st.plotly_chart(style(f3, 620, "3D map of heartbeat shapes (drag to rotate, scroll to zoom)"), use_container_width=True)
        wv = go.Figure()
        for c in order:
            wv.add_trace(go.Scatter(y=Xp[(df.cluster == c).values].mean(0), mode="lines", name=names[c], line=dict(color=info[c]["color"], width=4)))
        wv.update_layout(xaxis_title="Time within beat", yaxis_title="Average signal", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(style(wv, 380, "Average heartbeat shape of each cluster"), use_container_width=True)

with t3:
    section("Beat details", "Pick one beat to see what the AI decided and which part of the heartbeat it used.")
    default = int(df[df.prediction != "Normal"].index[0]) if abn else 0
    idx = st.slider("Choose a beat number", 0, n - 1, default)
    row = df.iloc[idx]
    x = torch.from_numpy(Xp[idx]).float().unsqueeze(0)
    imp = occlusion_importance(model, x, device)
    a, b = st.columns([1.3, 1])
    with a:
        lo, hi = float(Xp[idx].min()), float(Xp[idx].max())
        fig = go.Figure()
        fig.add_trace(go.Bar(y=imp * (hi - lo), base=lo, marker_color="rgba(239,68,68,.28)", name="Model focus"))
        fig.add_trace(go.Scatter(y=Xp[idx], mode="lines", line=dict(color="#1d4ed8", width=3.5), name="ECG"))
        fig.update_layout(bargap=0, legend=dict(orientation="h", y=1.15), xaxis_title="Time", yaxis_title="Signal")
        st.plotly_chart(style(fig, 400, f"Beat {int(row.beat_index)}: AI says {row.prediction}"), use_container_width=True)
    with b:
        pr = [row[f"p_{c}"] for c in CLASSES]
        bar = go.Figure(go.Bar(x=pr, y=CLASSES, orientation="h", marker_color=[COLORS[c] for c in CLASSES],
                               text=[f"{p:.0%}" for p in pr], textposition="outside", textfont=dict(size=14)))
        bar.update_layout(xaxis=dict(range=[0, 1.2]), yaxis=dict(autorange="reversed"))
        st.plotly_chart(style(bar, 400, "AI confidence by type"), use_container_width=True)
    st.markdown(f'<div class="card"><b>Expert label:</b> {row.label} &nbsp;&nbsp;|&nbsp;&nbsp; <b>AI prediction:</b> {row.prediction} ({row.confidence:.0%})<br>'
                f'<span style="color:#475569">The red area shows the part of the heartbeat that influenced the AI the most.</span></div>', unsafe_allow_html=True)
    if row.confidence < threshold:
        st.warning("The AI is not confident about this beat. A human reviewer should check it.")

with t4:
    section("Data and export", "Every analyzed beat, with the expert label and the AI prediction.")
    show = df[["beat_index", "symbol", "label", "prediction", "confidence"]].rename(
        columns={"beat_index": "Beat", "symbol": "Symbol", "label": "Expert label", "prediction": "AI prediction", "confidence": "Confidence"})
    only = st.toggle("Show only unusual beats", value=False)
    if only:
        show = show[show["AI prediction"] != "Normal"]
    st.dataframe(show, use_container_width=True, height=400,
                 column_config={"Confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f")})
    st.download_button("Download results (CSV)", show.to_csv(index=False).encode(), f"ecg_results_{rec}.csv", "text/csv")
    st.caption(f"Analysis finished in {latency:.1f} s on {device}.")

with t5:
    st.markdown("""
    <div class="card"><h3 style="margin-top:0">About this project</h3>
    <p>CardioScope classifies heartbeats from the MIT-BIH Arrhythmia Database into Normal, Supraventricular, Ventricular, Fusion, and Unknown groups
    with a 1D residual CNN using squeeze-and-excitation attention.</p>
    <ul>
    <li><b>Unseen-patient testing:</b> test recordings come from patients not used for training.</li>
    <li><b>Imbalanced data:</b> rare beat types are handled with class weights and focal loss.</li>
    <li><b>Explainability:</b> occlusion maps show which part of a beat drove each prediction.</li>
    <li><b>Clusters:</b> K-means groups beats by waveform shape, independent of the AI labels.</li>
    <li><b>3D heart:</b> an illustrative model. Its rhythm is simulated from the recording's unusual-beat rate and is not patient-specific anatomy.</li>
    </ul>
    <p style="color:#991b1b"><b>Important:</b> this is a research prototype. It is not a medical device and must not be used for diagnosis.</p></div>
    """, unsafe_allow_html=True)

st.markdown('<div class="disclaimer">Research demonstration only. Not a medical device and not for clinical diagnosis.</div>', unsafe_allow_html=True)
