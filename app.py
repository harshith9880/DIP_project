"""
app.py
------
ArtifySketch – Streamlit Web UI
Run with: streamlit run app.py
"""

import io
import os
import time
import numpy as np
import cv2
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
load_dotenv()

# Must be first Streamlit call
st.set_page_config(
    page_title="ArtifySketch – Sketch Colorizer",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local imports ────────────────────────────────────────────────────────────
from pipeline import run_pipeline
from core.palette import PALETTE_NAMES, get_palette

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* ── Root / Page ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* ── Hero Banner ── */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem 1rem;
}
.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.35rem;
    letter-spacing: -1px;
}
.hero .subtitle {
    font-size: 1.1rem;
    color: #a5b4fc;
    font-weight: 400;
    max-width: 580px;
    margin: 0 auto;
    line-height: 1.6;
}

/* ── Glass Cards ── */
.glass-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 16px;
    padding: 1.5rem;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    margin-bottom: 1.2rem;
    transition: border-color 0.3s ease;
}
.glass-card:hover {
    border-color: rgba(167,139,250,0.45);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(15,12,41,0.85) !important;
    border-right: 1px solid rgba(255,255,255,0.09) !important;
}
[data-testid="stSidebar"] * {
    color: #e0e7ff !important;
}

/* ── Palette Swatches ── */
.swatch-row {
    display: flex;
    gap: 7px;
    flex-wrap: wrap;
    margin-top: 8px;
}
.swatch {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    border: 2px solid rgba(255,255,255,0.25);
    transition: transform 0.2s;
    box-shadow: 0 2px 8px rgba(0,0,0,0.4);
}
.swatch:hover { transform: scale(1.15); }

/* ── Stats Pills ── */
.stat-pill {
    display: inline-block;
    background: linear-gradient(135deg, rgba(167,139,250,0.25), rgba(96,165,250,0.25));
    border: 1px solid rgba(167,139,250,0.4);
    border-radius: 50px;
    padding: 4px 16px;
    font-size: 0.85rem;
    font-weight: 600;
    color: #c4b5fd;
    margin: 4px 4px 4px 0;
}

/* ── Step badges ── */
.step-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-weight: 600;
    font-size: 0.85rem;
    color: #a78bfa;
    margin-bottom: 6px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.step-num {
    background: linear-gradient(135deg, #7c3aed, #4f46e5);
    color: white;
    border-radius: 50%;
    width: 22px;
    height: 22px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    flex-shrink: 0;
}

/* ── Buttons (native Streamlit) ── */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.6rem 2rem !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    transition: transform 0.18s, box-shadow 0.18s !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.4) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(124,58,237,0.55) !important;
}

/* ── Images ── */
[data-testid="stImage"] img {
    border-radius: 12px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.45);
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #a5b4fc !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
}

/* ── Progress / spinner ── */
.stSpinner * { color: #a78bfa !important; }

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* ── Metric ── */
[data-testid="stMetricValue"] { color: #c4b5fd !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: #818cf8 !important; }

/* ── Select / Slider labels ── */
.stSelectbox label, .stSlider label, .stRadio label { color: #c4b5fd !important; font-weight: 500 !important; }

/* ── Expandable sections ── */
.streamlit-expanderHeader { color: #a78bfa !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#   Helpers
# ═══════════════════════════════════════════════════════════════════════════

def pil_to_cv2(pil_img: Image.Image) -> np.ndarray:
    """PIL → BGR numpy array."""
    arr = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def cv2_to_pil(bgr: np.ndarray) -> Image.Image:
    """BGR numpy array → PIL."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def gray_to_pil(gray: np.ndarray) -> Image.Image:
    return Image.fromarray(gray)


def build_swatch_html(palette_name: str) -> str:
    """Render colour swatches as HTML circles."""
    palette = get_palette(palette_name)
    swatches = ""
    for b, g, r in palette:
        swatches += f'<div class="swatch" style="background:rgb({r},{g},{b});"></div>'
    return f'<div class="swatch-row">{swatches}</div>'


def encode_png(img_pil: Image.Image) -> bytes:
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return buf.getvalue()


def create_diagnostic_grid(result: dict) -> np.ndarray:
    """Create a 2x2 diagnostic montage from pipeline intermediates."""
    prep = result["preprocessed"]

    gray_3ch = cv2.cvtColor(prep["gray"], cv2.COLOR_GRAY2BGR)
    binary_3ch = cv2.cvtColor(prep["binary"], cv2.COLOR_GRAY2BGR)
    edge_3ch = cv2.cvtColor(result["edges"], cv2.COLOR_GRAY2BGR)
    final = result["colorized"]

    h, w = gray_3ch.shape[:2]
    target_h, target_w = 256, 256

    def resize(im):
        return cv2.resize(im, (target_w, target_h), interpolation=cv2.INTER_AREA)

    def label(im, text):
        out = im.copy()
        cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 100, 200), 1, cv2.LINE_AA)
        return out

    row1 = np.hstack([label(resize(gray_3ch), "1. Grayscale"),
                      label(resize(binary_3ch), "2. Binary Threshold")])
    row2 = np.hstack([label(resize(edge_3ch), "3. Edge Map"),
                      label(resize(final), "4. Colorized")])
    grid = np.vstack([row1, row2])

    # Dark border between cells
    h2, w2 = grid.shape[:2]
    mid_y, mid_x = h2 // 2, w2 // 2
    cv2.line(grid, (0, mid_y), (w2, mid_y), (40, 30, 80), 2)
    cv2.line(grid, (mid_x, 0), (mid_x, h2), (40, 30, 80), 2)
    return grid


# ═══════════════════════════════════════════════════════════════════════════
#   Hero Banner
# ═══════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero">
    <h1>🎨 ArtifySketch</h1>
    <p class="subtitle">
        Transform black-and-white sketches into vibrant, artistically
        colourized images using Digital Image Processing techniques.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════
#   Sidebar – Controls
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Pipeline Settings")
    st.markdown("---")

    st.markdown("### 🎭 Artistic Style")
    palette_name = st.selectbox(
        "Colour Palette",
        options=PALETTE_NAMES,
        index=PALETTE_NAMES.index("Pastel"),
    )
    st.markdown(build_swatch_html(palette_name), unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔬 Processing Parameters")

    seg_method = st.radio(
        "Segmentation Method",
        options=["floodfill", "contour"],
        captions=["Better for enclosed regions", "Outline-based filling"],
        index=0,
    )

    thresh_method = st.radio(
        "Thresholding Method",
        options=["adaptive", "otsu", "simple"],
        captions=["Best for varied lighting", "Statistical optimum", "Fixed 127"],
        index=0,
    )

    noise_ksize = st.slider("Denoising Kernel Size", 3, 15, 5, step=2)
    min_area = st.slider("Min Region Area (px)", 50, 2000, 300, step=50)
    blend_alpha = st.slider("Colour Blend Strength", 0.4, 1.0, 0.90, step=0.05)

    st.markdown("---")
    st.markdown("### ✨ Extra Effects")
    apply_texture = st.checkbox("Paint Texture Overlay", value=False)
    shuffle_colors = st.checkbox("Shuffle Palette Order", value=True)
    seed_val = st.number_input("Random Seed (0 = random)", min_value=0,
                                max_value=9999, value=0, step=1)
    color_seed = None if seed_val == 0 else int(seed_val)

    st.markdown("---")
    st.markdown("### 🔲 Line & Background")
    line_col_hex = st.color_picker("Sketch Line Colour", "#000000")
    bg_col_hex = st.color_picker("Background Colour", "#FFFFFF")

    def hex_to_bgr(h: str):
        h = h.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (b, g, r)

    line_color = hex_to_bgr(line_col_hex)
    background_color = hex_to_bgr(bg_col_hex)

    st.markdown("---")
    st.markdown("### 🤖 AI Enhancement")
    use_semantic = st.toggle(
        "✨ Semantic Coloring (AI)",
        value=False,
        help="Uses Gemini AI to identify regions (sky, face, grass, etc.) and assign "
             "palette colors semantically. Requires GEMINI_API_KEY in environment.",
    )
    if use_semantic:
        st.info("AI will label each region before coloring. "
                "Makes one Gemini API call per image.")
        if not os.environ.get("GEMINI_API_KEY"):
            st.warning("⚠️ GEMINI_API_KEY not found in environment. "
                       "Add it to your .env file.")

    st.markdown("---")
    st.caption("ArtifySketch v1.0 · DIP Project")


# ═══════════════════════════════════════════════════════════════════════════
#   Main Content Layout
# ═══════════════════════════════════════════════════════════════════════════

upload_col, result_col = st.columns([1, 1], gap="large")

# ── Upload Zone ─────────────────────────────────────────────────────────────
with upload_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown('<div class="step-badge"><span class="step-num">1</span> Upload Your Sketch</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop a B&W sketch image here",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tiff"],
        label_visibility="collapsed",
    )

    if uploaded:
        pil_input = Image.open(uploaded)
        st.image(pil_input, caption="📎 Uploaded sketch", use_container_width=True)
        w, h = pil_input.size
        st.markdown(
            f'<span class="stat-pill">📐 {w} × {h} px</span>'
            f'<span class="stat-pill">🗂 {uploaded.name}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.info("👆 Upload a black-and-white sketch to get started. "
                "PNG/JPG/BMP formats supported.")
    st.markdown('</div>', unsafe_allow_html=True)

    # Colorise button
    colorize_clicked = st.button("🎨 Colorize Sketch!", use_container_width=True,
                                 disabled=uploaded is None)

# ── Result Zone ─────────────────────────────────────────────────────────────
with result_col:
    if "result" not in st.session_state:
        st.session_state.result = None

    if colorize_clicked and uploaded is not None:
        cv2_img = pil_to_cv2(pil_input)

        with st.spinner("🔄 Running ArtifySketch pipeline…"):
            t0 = time.perf_counter()
            result = run_pipeline(
                img=cv2_img,
                palette_name=palette_name,
                segmentation_method=seg_method,
                thresh_method=thresh_method,
                noise_ksize=noise_ksize,
                min_area=min_area,
                line_color=line_color,
                background_color=background_color,
                blend_alpha=blend_alpha,
                shuffle_colors=shuffle_colors,
                color_seed=color_seed,
                apply_paint_texture=apply_texture,
                use_semantic=use_semantic,
            )
            elapsed = time.perf_counter() - t0

        st.session_state.result = result
        st.session_state.elapsed = elapsed
        st.session_state.pil_input = pil_input

    if st.session_state.result is not None:
        result = st.session_state.result
        elapsed = st.session_state.elapsed

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<div class="step-badge"><span class="step-num">2</span> Colorized Result</div>',
                    unsafe_allow_html=True)

        output_pil = cv2_to_pil(result["colorized"])
        st.image(output_pil, caption="✨ ArtifySketch Output", use_container_width=True)

        # Show fallback warning if semantic mode was on but AI failed
        if use_semantic and result.get("semantic_fallback", False):
            st.warning(
                "⚠️ AI labeling fell back to defaults — Gemini API call failed "
                "(quota limit or server error). Colors assigned randomly. "
                "Check `ai_error.log` in the project folder for details."
            )
        elif use_semantic and result.get("semantic_labels"):
            from collections import Counter
            label_counts = Counter(result["semantic_labels"].values())
            labels_str = ", ".join(f"{v}×{k}" for k, v in label_counts.most_common(6))
            st.success(f"✅ AI labels applied: {labels_str}")

        # Stats row
        m1, m2, m3 = st.columns(3)
        m1.metric("Regions Found", result["num_regions"])
        m2.metric("Palette", result["palette_used"])
        m3.metric("Time", f"{elapsed:.2f}s")

        # Download
        png_bytes = encode_png(output_pil)
        st.download_button(
            label="⬇️ Download Colorized Image",
            data=png_bytes,
            file_name=f"artifysketch_{palette_name.lower()}.png",
            mime="image/png",
            use_container_width=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="glass-card" style="min-height:300px;'
                    'display:flex;align-items:center;justify-content:center;">'
                    '<p style="color:#6366f1;font-size:1.1rem;text-align:center;">'
                    '🎨 Your colourized image will appear here after processing.'
                    '</p></div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
#   Pipeline Diagnostic Tabs (shown after processing)
# ═══════════════════════════════════════════════════════════════════════════

if st.session_state.result is not None:
    result = st.session_state.result

    st.markdown("---")
    st.markdown("## 🔬 Pipeline Diagnostics")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview Grid",
        "🖤 Preprocessing",
        "🔲 Segmentation",
        "🎨 Palette",
        "📈 Statistics",
    ])

    with tab1:
        grid = create_diagnostic_grid(result)
        grid_pil = cv2_to_pil(grid)
        st.image(grid_pil, caption="Pipeline Overview (Grayscale → Binary → Edges → Output)",
                 use_container_width=True)

    with tab2:
        prep = result["preprocessed"]
        c1, c2, c3 = st.columns(3)
        c1.image(gray_to_pil(prep["gray"]),
                 caption="① Grayscale", use_container_width=True)
        c2.image(gray_to_pil(prep["denoised"]),
                 caption="② Denoised", use_container_width=True)
        c3.image(gray_to_pil(prep["binary"]),
                 caption="③ Binary Threshold", use_container_width=True)

    with tab3:
        edge_pil = gray_to_pil(result["edges"])
        masks = result["masks"]

        ec, mc = st.columns(2)
        ec.image(edge_pil, caption="Canny Edge Map", use_container_width=True)

        # Show top-4 masks
        n_preview = min(4, len(masks))
        if n_preview > 0:
            mask_cols = mc.columns(2)
            for i in range(n_preview):
                mask_cols[i % 2].image(
                    gray_to_pil(result["masks"][i]),
                    caption=f"Region {i+1}",
                    use_container_width=True,
                )
        else:
            mc.warning("No regions detected. Try lowering the Min Region Area.")

    with tab4:
        palette_colors = get_palette(palette_name)
        st.markdown(f"### {palette_name} Palette")
        cols = st.columns(len(palette_colors))
        for i, (b, g, r) in enumerate(palette_colors):
            with cols[i]:
                color_img = np.full((80, 80, 3), (b, g, r), dtype=np.uint8)
                st.image(cv2_to_pil(color_img), use_container_width=True)
                st.caption(f"#{r:02X}{g:02X}{b:02X}")

    with tab5:
        inp = st.session_state.pil_input
        out = cv2_to_pil(result["colorized"])
        iw, ih = inp.size
        ow, oh = out.size

        stats_data = {
            "Metric": [
                "Input Dimensions",
                "Output Dimensions",
                "Regions Detected",
                "Palette Used",
                "Segmentation Method",
                "Thresholding Method",
                "Denoising Kernel",
                "Min Region Area",
                "Blend Strength",
                "Processing Time",
            ],
            "Value": [
                f"{iw} × {ih} px",
                f"{ow} × {oh} px",
                str(result["num_regions"]),
                result["palette_used"],
                seg_method,
                thresh_method,
                f"{noise_ksize}×{noise_ksize}",
                f"{min_area} px²",
                f"{blend_alpha:.0%}",
                f"{st.session_state.elapsed:.3f}s",
            ],
        }
        import pandas as pd
        df = pd.DataFrame(stats_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════
#   Footer
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#4f46e5; font-size:0.85rem; padding:0.5rem;">
    <strong>ArtifySketch</strong> · Digital Image Processing Project ·
    Built with Python, OpenCV &amp; Streamlit
</div>
""", unsafe_allow_html=True)
