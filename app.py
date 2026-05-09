"""
app.py  –  IR Species Classifier
UPES Minor Project 2026
"""

import streamlit as st
from PIL import Image
import pandas as pd

from modules.model_loader import load_model
from modules.predictor import predict_species, CLASSES
from modules.preprocess import enhance_for_display

st.set_page_config(
    page_title="IR Classifier",
    page_icon="IR",           # FIX 1: was "🐆" — emoji renders as "keyboard_double_arrow" on Windows
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Syne:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace !important;
    background-color: #080c18 !important;
    color: #cbd5e1 !important;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; }
.stApp { background: #080c18 !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d1425 !important;
    border-right: 1px solid #1e3a5f !important;
}
[data-testid="stSidebar"] * {
    color: #94a3b8 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #e2e8f0 !important; }
[data-testid="stSidebar"] hr { border-color: #1e3a5f !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0a0e1a !important;
    border-bottom: 1px solid #1e3a5f !important;
    padding: 0 40px !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #475569 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    padding: 14px 20px !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
}
.stTabs [aria-selected="true"] {
    color: #00d4ff !important;
    border-bottom: 2px solid #00d4ff !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] {
    padding: 32px 40px !important;
    background: #080c18 !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: transparent !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: rgba(0,212,255,0.03) !important;
    border: 1.5px dashed rgba(0,212,255,0.3) !important;
    border-radius: 12px !important;
    padding: 30px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    background: rgba(0,212,255,0.06) !important;
    border-color: rgba(0,212,255,0.6) !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p {
    color: #475569 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background: rgba(0,212,255,0.12) !important;
    border: 1px solid rgba(0,212,255,0.4) !important;
    color: #00d4ff !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    font-weight: 700 !important;
    letter-spacing: 1px !important;
    padding: 8px 20px !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background: rgba(0,212,255,0.22) !important;
}

/* ── Header ── */
.ir-header {
    background: linear-gradient(135deg, #0d1b2a 0%, #0b1520 100%);
    border-bottom: 1px solid #1e3a5f;
    padding: 22px 40px;
    display: flex; align-items: center; justify-content: space-between;
}
.ir-logo { display: flex; align-items: center; gap: 14px; }
.ir-logo-icon {
    width: 46px; height: 46px; border-radius: 10px;
    background: linear-gradient(135deg, #00d4ff 0%, #0066ff 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 22px; flex-shrink: 0;
}
.ir-logo-text h1 {
    font-family: 'Syne', sans-serif !important;
    font-size: 20px; font-weight: 800; color: #fff !important;
    margin: 0; letter-spacing: 1px;
}
.ir-logo-text p { font-size: 11px; color: #475569; letter-spacing: 1.5px; margin: 3px 0 0; }
.ir-badge {
    background: rgba(0,212,255,0.08); border: 1px solid rgba(0,212,255,0.3);
    color: #00d4ff !important; padding: 6px 16px; border-radius: 20px;
    font-size: 11px; letter-spacing: 1px;
}

/* ── Stats strip ── */
.stats-strip {
    display: grid; grid-template-columns: repeat(4, 1fr);
    gap: 1px; background: #1e3a5f; border-bottom: 1px solid #1e3a5f;
}
.stat-cell { background: #0a0e1a; padding: 16px 24px; }
.stat-cell-label { font-size: 10px; color: #334155; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 4px; }
.stat-cell-value { font-family: 'Syne', sans-serif !important; font-size: 18px; font-weight: 700; color: #e2e8f0; }
.stat-cell-sub   { font-size: 10px; color: #22c55e; margin-top: 2px; }

/* ── Panels ── */
.panel {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px; overflow: hidden;
}
.panel-hdr {
    padding: 14px 20px; border-bottom: 1px solid rgba(255,255,255,0.06);
    display: flex; align-items: center; gap: 10px;
}
.panel-dot   { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.panel-title { font-size: 10px; font-weight: 600; color: #475569; letter-spacing: 2px; text-transform: uppercase; }
.panel-body  { padding: 20px; }

.s-label {
    font-size: 10px; color: #334155; letter-spacing: 2.5px;
    text-transform: uppercase; margin: 20px 0 8px; font-weight: 600;
}

.stImage img {
    border-radius: 10px !important;
    filter: grayscale(25%) contrast(1.08) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
}

/* ── Result ── */
.result-box {
    background: linear-gradient(135deg, rgba(0,212,255,0.06), rgba(0,102,255,0.05));
    border: 1px solid rgba(0,212,255,0.18);
    border-radius: 12px; padding: 20px 24px; margin-bottom: 18px;
}
.result-species {
    font-family: 'Syne', sans-serif !important;
    font-size: 30px; font-weight: 800; color: #fff !important;
    text-transform: uppercase; letter-spacing: 3px;
}
.result-sci  { font-size: 12px; color: #475569; margin-top: 2px; font-style: italic; }
.result-conf { font-size: 13px; color: #00d4ff; margin-top: 8px; }

.cbar-row  { margin-bottom: 12px; }
.cbar-head { display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 5px; }
.cbar-name { color: #64748b; text-transform: uppercase; letter-spacing: 1px; }
.cbar-pct  { color: #e2e8f0; font-weight: 600; }
.cbar-track { height: 5px; background: rgba(255,255,255,0.05); border-radius: 3px; }
.cbar-fill  { height: 100%; border-radius: 3px; }

.info-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 16px; }
.info-cell { background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 8px; padding: 10px 14px; }
.info-key  { font-size: 9px; color: #334155; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 3px; }
.info-val  { font-size: 12px; color: #94a3b8; }

.warn-box {
    background: rgba(234,179,8,0.08); border: 1px solid rgba(234,179,8,0.25);
    border-radius: 8px; padding: 10px 16px; font-size: 12px; color: #ca8a04; margin-top: 12px;
}

/* ── Analytics ── */
.m-card {
    background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px; padding: 18px 20px; text-align: center;
}
.m-card-val { font-family: 'Syne', sans-serif !important; font-size: 28px; font-weight: 800; color: #fff !important; }
.m-card-lbl { font-size: 10px; color: #475569; letter-spacing: 1.5px; text-transform: uppercase; margin-top: 4px; }

.stButton button {
    background: linear-gradient(135deg, #0055dd, #00bcd4) !important;
    color: #fff !important; border: none !important; border-radius: 10px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important; font-weight: 700 !important;
    letter-spacing: 1.5px !important; text-transform: uppercase !important;
    padding: 12px 24px !important; width: 100% !important;
}

/* ── About ── */
.tech-item {
    background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06);
    border-left: 3px solid #00d4ff; border-radius: 8px; padding: 10px 14px; margin-bottom: 8px;
}
.tech-key { font-size: 11px; color: #e2e8f0; font-weight: 600; }
.tech-val  { font-size: 11px; color: #475569; margin-top: 2px; }

.team-item {
    background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06);
    border-radius: 8px; padding: 10px 14px; margin-bottom: 6px;
    display: flex; align-items: center; gap: 12px;
}
.team-avatar {
    width: 34px; height: 34px; border-radius: 50%;
    background: linear-gradient(135deg, #0066ff, #00d4ff);
    display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: 700; color: #fff; flex-shrink: 0;
}
.team-name { font-size: 12px; color: #e2e8f0; font-weight: 600; }
.team-id   { font-size: 10px; color: #475569; margin-top: 2px; }

.empty-state {
    text-align: center; padding: 60px 20px; color: #334155;
    border: 1.5px dashed rgba(255,255,255,0.06); border-radius: 14px;
}
.empty-icon { font-size: 36px; margin-bottom: 12px; opacity: 0.4; }
.empty-text { font-size: 12px; letter-spacing: 1px; }

.ir-footer {
    margin: 40px 40px 0; border-top: 1px solid rgba(255,255,255,0.05);
    padding: 16px 0; text-align: center;
    font-size: 10px; color: #1e293b; letter-spacing: 2px; text-transform: uppercase;
}

/* ── Upload label ── */
.upload-label {
    font-size: 10px; color: #334155; letter-spacing: 2.5px;
    text-transform: uppercase; margin: 0 0 10px; font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="ir-header">
  <div class="ir-logo">
    <div class="ir-logo-icon" style="font-size:20px;color:white;font-weight:800;letter-spacing:-1px">IR</div>
    <div class="ir-logo-text">
      <h1>IR SPECIES CLASSIFIER</h1>
      <p>Few-Shot Fine-Grained Classification &nbsp;·&nbsp; EfficientNet-B0 &nbsp;·&nbsp; UPES 2026</p>
    </div>
  </div>
  <span class="ir-badge">&#9679;&nbsp; MODEL ACTIVE</span>
</div>
<div class="stats-strip">
  <div class="stat-cell">
    <div class="stat-cell-label">Architecture</div>
    <div class="stat-cell-value" style="font-size:14px">EfficientNet-B0</div>
    <div class="stat-cell-sub">Pretrained &nbsp;·&nbsp; TIMM</div>
  </div>
  <div class="stat-cell">
    <div class="stat-cell-label">Input</div>
    <div class="stat-cell-value">224 px</div>
    <div class="stat-cell-sub">Grayscale &nbsp;·&nbsp; 1 channel</div>
  </div>
  <div class="stat-cell">
    <div class="stat-cell-label">Classes</div>
    <div class="stat-cell-value">3</div>
    <div class="stat-cell-sub">Jaguar &nbsp;·&nbsp; Cheetah &nbsp;·&nbsp; Tiger</div>
  </div>
  <div class="stat-cell">
    <div class="stat-cell-label">Loss</div>
    <div class="stat-cell-value">Weighted CE</div>
    <div class="stat-cell-sub">Adam optimizer</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
sci = {"jaguar": "Panthera onca", "cheetah": "Acinonyx jubatus", "tiger": "Panthera tigris"}

with st.sidebar:
    st.markdown("## Settings")
    st.divider()
    conf_threshold = st.slider("Confidence threshold", 0.0, 1.0, 0.4, 0.05)
    show_enhanced  = st.checkbox("Show IR-enhanced preview", value=True)
    st.divider()
    st.markdown("### Species Classes")
    for c in CLASSES:
        st.markdown(
            f"<div style='padding:8px 0;border-bottom:1px solid rgba(255,255,255,0.05)'>"
            f"<span style='font-size:12px;color:#94a3b8;font-weight:600'>{c.capitalize()}</span><br>"
            f"<span style='font-size:10px;color:#334155;font-style:italic'>{sci[c]}</span>"
            f"</div>", unsafe_allow_html=True)
    st.divider()
    st.markdown(
        "<div style='font-size:10px;color:#334155;text-align:center;line-height:1.8;letter-spacing:1px'>"
        "IR SPECIES CLASSIFIER v1.0<br>EfficientNet-B0 &nbsp;·&nbsp; PyTorch<br><br>"
        "Yash &nbsp;·&nbsp; Raghuveer &nbsp;·&nbsp; Vinay &nbsp;·&nbsp; Shaurya<br>"
        "UPES Dehradun</div>",
        unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
model, device = load_model()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["  Identify Species  ", "  Analytics  ", "  About  "])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — IDENTIFY
# ════════════════════════════════════════════════════════════════════════════════
with tab1:

    # FIX 2: collapsed label + manual markdown label above — prevents duplicate button
    st.markdown('<p class="upload-label">Drop an infrared or big-cat image &nbsp;·&nbsp; JPG &nbsp;PNG &nbsp;BMP &nbsp;TIFF &nbsp;WEBP</p>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "upload",                        # internal label string (not shown)
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        label_visibility="collapsed",    # was "visible" — hiding prevents the double button
    )

    if uploaded is None:
        st.markdown("""
        <div class="empty-state" style="margin-top:16px">
          <div class="empty-icon">[ no image ]</div>
          <div class="empty-text">Select an image above to begin identification</div>
        </div>
        """, unsafe_allow_html=True)

    else:
        if model is None:
            st.error("Model not loaded — place best_ir_model.pth in the project root.")
        else:
            pil_image = Image.open(uploaded).convert("RGB")
            col_img, col_res = st.columns([1, 1], gap="large")

            with col_img:
                st.markdown(
                    '<div class="panel">'
                    '<div class="panel-hdr"><div class="panel-dot" style="background:#00d4ff"></div>'
                    '<span class="panel-title">Input Image</span></div>'
                    '<div class="panel-body">', unsafe_allow_html=True)

                display_img = enhance_for_display(pil_image) if show_enhanced else pil_image
                st.image(display_img,
                         caption="IR-enhanced (CLAHE)" if show_enhanced else "Original",
                         use_container_width=True)

                st.markdown("""
                <div class="info-grid">
                  <div class="info-cell"><div class="info-key">Preprocessing</div><div class="info-val">Grayscale 224px</div></div>
                  <div class="info-cell"><div class="info-key">Normalise</div><div class="info-val">Mean 0.5 Std 0.5</div></div>
                  <div class="info-cell"><div class="info-key">Augment</div><div class="info-val">Gaussian noise</div></div>
                  <div class="info-cell"><div class="info-key">Input ch.</div><div class="info-val">1 (grayscale)</div></div>
                </div>""", unsafe_allow_html=True)
                st.markdown('</div></div>', unsafe_allow_html=True)

            with col_res:
                st.markdown(
                    '<div class="panel">'
                    '<div class="panel-hdr"><div class="panel-dot" style="background:#22c55e"></div>'
                    '<span class="panel-title">Classification Result</span></div>'
                    '<div class="panel-body">', unsafe_allow_html=True)

                with st.spinner("Running EfficientNet-B0 inference..."):
                    pred_class, confidences, top_conf = predict_species(model, device, pil_image)

                bar_colors = {
                    "jaguar":  "linear-gradient(90deg,#f59e0b,#fbbf24)",
                    "cheetah": "linear-gradient(90deg,#10b981,#34d399)",
                    "tiger":   "linear-gradient(90deg,#ef4444,#f87171)",
                }
                sci_names = {"jaguar": "Panthera onca", "cheetah": "Acinonyx jubatus", "tiger": "Panthera tigris"}

                st.markdown(f"""
                <div class="result-box">
                  <div style="font-size:10px;color:#334155;letter-spacing:2px;text-transform:uppercase;margin-bottom:4px">Identified Species</div>
                  <div class="result-species">{pred_class}</div>
                  <div class="result-sci">{sci_names[pred_class]}</div>
                  <div class="result-conf">Confidence: {top_conf:.1f}% &nbsp;&middot;&nbsp; Top-1 Prediction</div>
                </div>
                """, unsafe_allow_html=True)

                if top_conf < conf_threshold * 100:
                    st.markdown(
                        f'<div class="warn-box">Low confidence ({top_conf:.1f}%) — below threshold '
                        f'({conf_threshold*100:.0f}%). Result may be unreliable.</div>',
                        unsafe_allow_html=True)

                st.markdown('<div class="s-label">Class Probabilities</div>', unsafe_allow_html=True)
                for cls in sorted(CLASSES, key=lambda c: -confidences[c]):
                    v = confidences[cls]
                    is_top = cls == pred_class
                    st.markdown(f"""
                    <div class="cbar-row">
                      <div class="cbar-head">
                        <span class="cbar-name">{">> " if is_top else ""}{cls}</span>
                        <span class="cbar-pct">{v:.1f}%</span>
                      </div>
                      <div class="cbar-track">
                        <div class="cbar-fill" style="width:{v:.1f}%;background:{bar_colors[cls]}"></div>
                      </div>
                    </div>""", unsafe_allow_html=True)

                st.markdown('</div></div>', unsafe_allow_html=True)

            if "history" not in st.session_state:
                st.session_state["history"] = []
            st.session_state["history"].append({
                "filename":   uploaded.name,
                "prediction": pred_class,
                "confidence": round(top_conf, 2),
                **{f"conf_{c}": round(confidences[c], 2) for c in CLASSES}
            })


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — ANALYTICS
# ════════════════════════════════════════════════════════════════════════════════
with tab2:
    history = st.session_state.get("history", [])
    if not history:
        st.markdown("""
        <div class="empty-state">
          <div class="empty-text">No classifications yet — go to Identify Species and upload an image first</div>
        </div>""", unsafe_allow_html=True)
    else:
        df = pd.DataFrame(history)
        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            st.markdown(f'<div class="m-card"><div class="m-card-val">{len(df)}</div><div class="m-card-lbl">Images Classified</div></div>', unsafe_allow_html=True)
        with m2:
            top_pred = df["prediction"].value_counts().idxmax().capitalize()
            st.markdown(f'<div class="m-card"><div class="m-card-val">{top_pred}</div><div class="m-card-lbl">Most Predicted</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="m-card"><div class="m-card-val">{df["confidence"].mean():.1f}%</div><div class="m-card-lbl">Avg Confidence</div></div>', unsafe_allow_html=True)

        st.markdown('<div class="s-label" style="margin-top:28px">Prediction Breakdown</div>', unsafe_allow_html=True)
        counts = df["prediction"].value_counts().reset_index()
        counts.columns = ["Species", "Count"]
        st.bar_chart(counts.set_index("Species"), color="#00d4ff")

        st.markdown('<div class="s-label">Confidence Over Time</div>', unsafe_allow_html=True)
        st.line_chart(df.set_index("filename")[["conf_jaguar","conf_cheetah","conf_tiger"]],
                      color=["#f59e0b","#10b981","#ef4444"])

        st.markdown('<div class="s-label">Full Session History</div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)
        if st.button("Clear History"):
            st.session_state["history"] = []
            st.rerun()


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ════════════════════════════════════════════════════════════════════════════════
with tab3:
    col_l, col_r = st.columns([3, 2], gap="large")

    with col_l:
        st.markdown("""
<div style="color:#94a3b8;line-height:1.8;font-size:13px">
<div class="s-label">Project Overview</div>
<p>Classifies big cat species — Jaguar, Cheetah, Tiger — from infrared imagery under limited-data conditions.</p>

<div class="s-label" style="margin-top:20px">Approaches Compared</div>
<div style="background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);border-radius:10px;padding:14px 18px;margin-bottom:10px">
  <div style="color:#64748b;font-size:11px;font-weight:600;margin-bottom:4px;letter-spacing:1px">PROTOTYPICAL NETWORKS</div>
  Near-100% training accuracy but severe overfitting on unseen IR images.
</div>
<div style="background:rgba(0,212,255,0.04);border:1px solid rgba(0,212,255,0.15);border-radius:10px;padding:14px 18px;margin-bottom:10px">
  <div style="color:#00d4ff;font-size:11px;font-weight:600;margin-bottom:4px;letter-spacing:1px">SELECTED: EFFICIENTNET-B0 TRANSFER LEARNING</div>
  Single-channel grayscale IR. ~50% test accuracy — realistic for the small mixed dataset.
</div>

<div class="s-label" style="margin-top:20px">Dataset</div>
<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:8px">
  <div style="background:rgba(245,158,11,0.06);border:1px solid rgba(245,158,11,0.2);border-radius:8px;padding:12px;text-align:center">
    <div style="color:#f59e0b;font-size:13px;font-weight:700">JAGUAR</div>
    <div style="color:#475569;font-size:10px;margin-top:4px">Synthetic IR</div>
  </div>
  <div style="background:rgba(16,185,129,0.06);border:1px solid rgba(16,185,129,0.2);border-radius:8px;padding:12px;text-align:center">
    <div style="color:#10b981;font-size:13px;font-weight:700">CHEETAH</div>
    <div style="color:#475569;font-size:10px;margin-top:4px">Real IR</div>
  </div>
  <div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.2);border-radius:8px;padding:12px;text-align:center">
    <div style="color:#ef4444;font-size:13px;font-weight:700">TIGER</div>
    <div style="color:#475569;font-size:10px;margin-top:4px">Synthetic IR</div>
  </div>
</div>
</div>""", unsafe_allow_html=True)

    with col_r:
        st.markdown('<div class="s-label">Tech Stack</div>', unsafe_allow_html=True)
        for key, val in [("Model","EfficientNet-B0 (TIMM)"),("Framework","PyTorch"),
                         ("Preprocess","OpenCV + NumPy"),("UI","Streamlit"),
                         ("Analytics","Pandas + Matplotlib"),("Python","3.10+")]:
            st.markdown(f'<div class="tech-item"><div class="tech-key">{key}</div><div class="tech-val">{val}</div></div>',
                        unsafe_allow_html=True)

        st.markdown('<div class="s-label" style="margin-top:20px">Team</div>', unsafe_allow_html=True)
        for name, sid, ini in [("Yash Yadav","500124301","YY"),("Raghuveer Singh","500122561","RS"),
                                ("Vinay Rana","500122694","VR"),("Shaurya Singh","500121911","SS")]:
            st.markdown(f"""
            <div class="team-item">
              <div class="team-avatar">{ini}</div>
              <div><div class="team-name">{name}</div><div class="team-id">{sid}</div></div>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div style="margin-top:12px;background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);
                    border-radius:8px;padding:12px 14px;font-size:11px;color:#334155;text-align:center">
          Guide: Dr. Surbhi Saraswat<br>UPES Dehradun &nbsp;·&nbsp; CSE
        </div>""", unsafe_allow_html=True)

st.markdown("""
<div class="ir-footer">
  IR Species Classifier &nbsp;·&nbsp; EfficientNet-B0 &nbsp;·&nbsp; UPES Dehradun 2026
</div>""", unsafe_allow_html=True)
