import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st
import torch
import plotly.graph_objects as go

from src.config import CLASSES, FS
from src.data_loading import build_beat_table, extract_windows
from src.model import ECGResNet1D
from src.preprocessing import preprocess_window

st.set_page_config(page_title="ECG Heartbeat Screening", layout="wide")

@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ECGResNet1D(num_classes=len(CLASSES))
    model_path = PROJECT_ROOT / "artifacts" / "best_model.pt"
    if not model_path.exists():
        st.error("Trained model not found. Upload artifacts/best_model.pt to GitHub.")
        st.stop()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model, device

model, device = load_model()

st.title("ECG Heartbeat Screening")
st.caption("Research demonstration only. Not a medical device and not for clinical diagnosis.")

record_id = st.text_input("MIT-BIH record ID", "100")

if st.button("Analyze record"):
    try:
        df, signal = build_beat_table(record_id)
        X = extract_windows(df, signal)
    except Exception as e:
        st.error(
            "Could not load this MIT-BIH record online. "
            "PhysioNet may be unavailable or rate-limiting this app."
        )
        st.exception(e)
        st.stop()

    if len(X) == 0:
        st.warning("No valid heartbeat windows were found for this record.")
        st.stop()

    preds, confs = [], []
    progress = st.progress(0.0)

    for i, raw in enumerate(X):
        x = preprocess_window(raw)
        tensor = torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        preds.append(int(probs.argmax()))
        confs.append(float(probs.max()))
        progress.progress((i + 1) / len(X))

    df["prediction"] = [CLASSES[p] for p in preds]
    df["confidence"] = confs
    abnormal = df[df["prediction"] != "Normal"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Beats analyzed", len(df))
    c2.metric("Normal", int((df.prediction == "Normal").sum()))
    c3.metric("Abnormal", len(abnormal))
    c4.metric("Mean confidence", f"{np.mean(confs):.2f}")

    st.subheader("Per-beat results")
    st.dataframe(
        df[["beat_index", "symbol", "label", "prediction", "confidence"]],
        use_container_width=True,
    )

    st.subheader("ECG preview")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=signal[:FS * 10],
        mode="lines",
        line=dict(color="#31d0aa", width=1.4),
    ))
    fig.update_layout(
        template="plotly_dark",
        height=420,
        xaxis_title="Sample",
        yaxis_title="ECG amplitude",
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download predictions CSV",
        df.to_csv(index=False).encode(),
        file_name=f"ecg_predictions_{record_id}.csv",
        mime="text/csv",
    )
