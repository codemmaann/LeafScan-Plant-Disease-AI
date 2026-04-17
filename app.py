import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import time
from processing import preprocess_image, segment_leaf, segment_disease_spots, extract_features
from model import predict_disease, is_model_trained
from visualization import (
    create_analysis_figure,
    create_feature_radar,
    create_severity_gauge
)

#Page Config
st.set_page_config(
    page_title="LeafScan — Plant Disease AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg:        #0a0f0a;
    --surface:   #111811;
    --border:    #1e2e1e;
    --green:     #4ade80;
    --green-dim: #166534;
    --yellow:    #fbbf24;
    --red:       #f87171;
    --text:      #e2e8e2;
    --muted:     #6b7d6b;
}

html, body, [class*="css"] {
    background-color: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem 3rem; max-width: 1400px; }

/* Hero */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2.5rem;
}
.hero-eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: var(--green);
    margin-bottom: 0.75rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.5rem, 5vw, 4.5rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #fff;
    line-height: 1.05;
    margin: 0 0 0.75rem;
}
.hero h1 span { color: var(--green); }
.hero p {
    font-size: 1rem;
    color: var(--muted);
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.6;
}

/* Upload zone */
.upload-section {
    background: var(--surface);
    border: 1px dashed var(--border);
    border-radius: 16px;
    padding: 2.5rem;
    transition: border-color 0.2s;
}
.upload-section:hover { border-color: var(--green-dim); }

/* Result cards */
.result-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.result-card.highlight {
    border-color: var(--green-dim);
    background: #0d1f0d;
}

/* Disease badge */
.disease-badge {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    border-radius: 99px;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.badge-healthy  { background: #14532d; color: #86efac; }
.badge-mild     { background: #713f12; color: #fde68a; }
.badge-moderate { background: #7c2d12; color: #fed7aa; }
.badge-severe   { background: #450a0a; color: #fca5a5; }

/* Metric tile */
.metric-tile {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--green);
    line-height: 1;
}
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--muted);
    margin-top: 0.35rem;
}

/* Section headers */
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
}

/* Progress bar override */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #22c55e, #4ade80);
    border-radius: 99px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface);
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 8px;
    color: var(--muted);
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.05em;
}
.stTabs [aria-selected="true"] {
    background: var(--green-dim) !important;
    color: var(--green) !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }

/* Matplotlib figures — transparent bg */
.stImage img { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# Hero
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">🌿 AI-Powered Phytopathology</div>
    <h1>Leaf<span>Scan</span></h1>
    <p>Upload a plant leaf image to detect disease, assess severity, and explore visual diagnostics.</p>
</div>
""", unsafe_allow_html=True)

# Upload
col_up, col_info = st.columns([2, 1], gap="large")

with col_up:
    st.markdown('<div class="section-label">Image Upload</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Drop your leaf image here",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        label_visibility="collapsed"
    )

with col_info:
    st.markdown('<div class="section-label">Supported Diseases</div>', unsafe_allow_html=True)
    diseases = [
        ("🟢", "Healthy"),
        ("🔴", "Blight"),
    ]
    for icon, name in diseases:
        st.markdown(f"<small style='color:#6b7d6b;font-family:DM Mono,monospace'>{icon} {name}</small>", unsafe_allow_html=True)

# Model Status Banner
if not is_model_trained():
    st.markdown("""
    <div style='background:#1a1200;border:1px solid #713f12;border-radius:12px;
                padding:1rem 1.5rem;margin-bottom:1.5rem;display:flex;align-items:center;gap:1rem'>
        <span style='font-size:1.5rem'>⚠️</span>
        <div>
            <div style='color:#fbbf24;font-family:DM Mono,monospace;font-size:0.75rem;
                        font-weight:600;letter-spacing:0.1em;text-transform:uppercase'>
                No Trained Model Found — Using Rule-Based Fallback
            </div>
            <div style='color:#92400e;font-size:0.85rem;margin-top:0.2rem'>
                Run <code style='background:#292006;padding:0.1rem 0.4rem;border-radius:4px;
                color:#fbbf24'>python dataset_download.py</code> then
                <code style='background:#292006;padding:0.1rem 0.4rem;border-radius:4px;
                color:#fbbf24'>python train.py</code> to enable the Scikit-learn classifier.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Main Analysis
if uploaded is not None:
    # Load image
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    st.markdown("---")

    # Progress pipeline
    with st.status("Analyzing leaf image…", expanded=True) as status:
        st.write("Preprocessing & enhancement…")
        enhanced, gray, denoised = preprocess_image(img_bgr)
        time.sleep(0.3)

        st.write("Segmenting leaf region…")
        leaf_mask, leaf_overlay = segment_leaf(img_bgr)
        time.sleep(0.3)

        st.write("Detecting disease spots…")
        spot_mask, spot_overlay = segment_disease_spots(img_bgr, leaf_mask)
        time.sleep(0.3)

        st.write("Extracting features…")
        features = extract_features(img_bgr, leaf_mask, spot_mask)
        time.sleep(0.3)

        st.write("Running classifier…")
        result = predict_disease(features)
        time.sleep(0.3)

        status.update(label="Analysis complete!", state="complete", expanded=False)

    # Top metrics row
    st.markdown("### Results")

    m1, m2, m3, m4 = st.columns(4)
    severity_color = (
        "var(--green)"  if result["severity_score"] < 20 else
        "var(--yellow)" if result["severity_score"] < 50 else
        "var(--red)"
    )

    with m1:
        st.markdown(f"""
        <div class="metric-tile">
            <div class="metric-value" style="font-size:1.1rem;color:var(--text)">{result['disease_name']}</div>
            <div class="metric-label">Detected Class</div>
        </div>""", unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-tile">
            <div class="metric-value" style="color:{severity_color}">{result['severity_score']:.0f}%</div>
            <div class="metric-label">Disease Severity</div>
        </div>""", unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="metric-tile">
            <div class="metric-value">{result['confidence']:.0f}%</div>
            <div class="metric-label">Confidence</div>
        </div>""", unsafe_allow_html=True)

    with m4:
        infected_pct = features.get("infected_area_pct", 0)
        st.markdown(f"""
        <div class="metric-tile">
            <div class="metric-value" style="color:{'var(--red)' if infected_pct>30 else 'var(--yellow)'}">{infected_pct:.1f}%</div>
            <div class="metric-label">Infected Area</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # Tabs
    tab1, tab2, tab3 = st.tabs(["Visual Pipeline", "Feature Analysis", "Report"])

    with tab1:
        fig = create_analysis_figure(img_rgb, enhanced, leaf_overlay, spot_overlay, gray, spot_mask)
        st.pyplot(fig, use_container_width=True)

    with tab2:
        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown('<div class="section-label">Texture & Color Features</div>', unsafe_allow_html=True)
            radar_fig = create_feature_radar(features)
            st.pyplot(radar_fig, use_container_width=True)
        with fc2:
            st.markdown('<div class="section-label">Severity Gauge</div>', unsafe_allow_html=True)
            gauge_fig = create_severity_gauge(result["severity_score"])
            st.pyplot(gauge_fig, use_container_width=True)

        st.markdown('<div class="section-label">Raw Feature Values</div>', unsafe_allow_html=True)
        feat_cols = st.columns(3)
        items = list(features.items())
        for i, (k, v) in enumerate(items):
            with feat_cols[i % 3]:
                label = k.replace("_", " ").title()
                st.markdown(f"""
                <div style='padding:0.5rem 0; border-bottom:1px solid var(--border)'>
                    <span style='font-family:DM Mono,monospace;font-size:0.7rem;color:var(--muted)'>{label}</span><br>
                    <span style='font-family:Syne,sans-serif;font-size:1rem;color:var(--text)'>{v:.3f}</span>
                </div>""", unsafe_allow_html=True)

    with tab3:
        st.markdown('<div class="section-label">Diagnostic Report</div>', unsafe_allow_html=True)
        badge_class = (
            "badge-healthy"  if result["severity_score"] < 20 else
            "badge-mild"     if result["severity_score"] < 40 else
            "badge-moderate" if result["severity_score"] < 65 else
            "badge-severe"
        )
        severity_label = (
            "Healthy"  if result["severity_score"] < 20 else
            "Mild"     if result["severity_score"] < 40 else
            "Moderate" if result["severity_score"] < 65 else
            "Severe"
        )

        st.markdown(f"""
        <div class="result-card highlight">
            <div style='margin-bottom:0.75rem;display:flex;gap:0.5rem;align-items:center'>
                <span class="disease-badge {badge_class}">{severity_label}</span>
                <span style='font-family:DM Mono,monospace;font-size:0.65rem;color:var(--muted);
                             background:var(--border);padding:0.2rem 0.6rem;border-radius:99px'>
                    {result.get("model_type","")}
                </span>
            </div>
            <h3 style='font-family:Syne,sans-serif;margin:0 0 0.5rem;font-size:1.4rem'>{result['disease_name']}</h3>
            <p style='color:var(--muted);margin:0;line-height:1.7'>{result['description']}</p>
        </div>
        """, unsafe_allow_html=True)

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("""<div class="result-card">
            <div class="section-label">Recommended Actions</div>""", unsafe_allow_html=True)
            for action in result["recommendations"]:
                st.markdown(f"<p style='margin:0.3rem 0;color:var(--text);font-size:0.9rem'>→ {action}</p>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with r2:
            st.markdown("""<div class="result-card">
            <div class="section-label">Classification Scores</div>""", unsafe_allow_html=True)
            for cls, score in result["all_scores"].items():
                pct = score * 100
                color = "var(--green)" if cls == result["disease_name"] else "var(--muted)"
                st.markdown(f"""
                <div style='margin-bottom:0.6rem'>
                    <div style='display:flex;justify-content:space-between;margin-bottom:0.2rem'>
                        <span style='font-size:0.8rem;color:{color};font-family:DM Mono,monospace'>{cls}</span>
                        <span style='font-size:0.8rem;color:{color};font-family:DM Mono,monospace'>{pct:.1f}%</span>
                    </div>
                    <div style='height:4px;background:var(--border);border-radius:99px;overflow:hidden'>
                        <div style='height:100%;width:{pct}%;background:{"var(--green)" if cls == result["disease_name"] else "var(--green-dim)"};border-radius:99px'></div>
                    </div>
                </div>""", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

else:
    # Empty state
    st.markdown("""
    <div style='text-align:center;padding:4rem 2rem;color:#3a4f3a'>
        <div style='font-size:4rem;margin-bottom:1rem'>🍃</div>
        <p style='font-family:DM Mono,monospace;font-size:0.8rem;letter-spacing:0.1em;text-transform:uppercase'>
            Upload a leaf image to begin analysis
        </p>
    </div>
    """, unsafe_allow_html=True)
