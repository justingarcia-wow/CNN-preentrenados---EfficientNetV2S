"""
app.py
------
Interfaz Streamlit para el Clasificador Visual con EfficientNetV2S.
Ejecutar con:  streamlit run app.py
"""

import streamlit as st
from PIL import Image
from model import load_model, predict

# ---------------------------------------------------------------------------
# Configuración de página
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="VisionV2 · Clasificador Inteligente",
    page_icon="🔍",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Estilos personalizados
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    /* Fuentes */
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600&display=swap');

    /* Fondo y texto general */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: #0d0f14;
        color: #e8e8f0;
    }

    /* Ocultar menú de Streamlit */
    #MainMenu, footer, header { visibility: hidden; }

    /* Contenedor principal */
    .block-container {
        padding-top: 2rem;
        max-width: 780px;
    }

    /* Título principal */
    .hero-title {
        font-family: 'Space Mono', monospace;
        font-size: 2.6rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -1px;
        line-height: 1.1;
        margin-bottom: 0.2rem;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #7a7f99;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    .badge {
        display: inline-block;
        background: #1a1f2e;
        border: 1px solid #2a3050;
        color: #6ee7b7;
        font-family: 'Space Mono', monospace;
        font-size: 0.72rem;
        padding: 3px 10px;
        border-radius: 20px;
        margin-bottom: 1.2rem;
        letter-spacing: 1px;
    }

    /* Sección de resultados */
    .result-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.8rem;
        color: #5a6080;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        margin-top: 2rem;
        border-bottom: 1px solid #1e2235;
        padding-bottom: 0.5rem;
    }

    /* Tarjeta de predicción individual */
    .pred-card {
        background: #12151f;
        border: 1px solid #1e2438;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        gap: 14px;
    }

    .pred-rank {
        font-family: 'Space Mono', monospace;
        font-size: 1.1rem;
        font-weight: 700;
        color: #334060;
        min-width: 28px;
    }

    .pred-rank.top {
        color: #6ee7b7;
    }

    .pred-label {
        flex: 1;
        font-size: 1rem;
        font-weight: 600;
        color: #dde0f0;
    }

    .pred-conf {
        font-family: 'Space Mono', monospace;
        font-size: 0.95rem;
        font-weight: 700;
        color: #6ee7b7;
    }

    /* Barra de progreso personalizada */
    .bar-bg {
        background: #1a1f2e;
        border-radius: 4px;
        height: 5px;
        margin-top: 6px;
    }

    .bar-fill {
        height: 5px;
        border-radius: 4px;
        background: linear-gradient(90deg, #6ee7b7, #3b82f6);
    }

    /* Info del modelo */
    .model-info {
        background: #0f1219;
        border: 1px solid #1e2438;
        border-radius: 10px;
        padding: 14px 20px;
        font-size: 0.85rem;
        color: #5a6080;
        margin-top: 2.5rem;
        font-family: 'Space Mono', monospace;
        line-height: 1.8;
    }

    .model-info span {
        color: #6ee7b7;
    }

    /* Uploader */
    [data-testid="stFileUploader"] {
        border: 1.5px dashed #2a3050 !important;
        border-radius: 12px !important;
        background: #0f1219 !important;
        padding: 1rem !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------

st.markdown('<div class="badge">⚡ EfficientNetV2S · ImageNet · 83.9% Top-1</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">VisionV2</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Clasificador visual inteligente impulsado por EfficientNetV2S</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Carga del modelo (cacheado para no recargar en cada interacción)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()

with st.spinner("⏳ Cargando modelo EfficientNetV2S..."):
    model = get_model()

# ---------------------------------------------------------------------------
# Cámara
# ---------------------------------------------------------------------------

camera_photo = st.camera_input("📸 Apunta la cámara y captura una imagen")

# ---------------------------------------------------------------------------
# Predicción y resultados
# ---------------------------------------------------------------------------

if camera_photo is not None:
    image = Image.open(camera_photo)

    # Mostrar imagen cargada
    st.image(image, caption="Imagen cargada", use_container_width=True)

    with st.spinner("🔍 Analizando imagen..."):
        results = predict(model, image, top_k=5)

    # Encabezado de resultados
    st.markdown('<div class="result-header">📊 Predicciones del modelo</div>', unsafe_allow_html=True)

    # Tarjetas de predicción
    for r in results:
        is_top = r["rank"] == 1
        rank_class = "pred-rank top" if is_top else "pred-rank"
        bar_width = r["confidence"]

        st.markdown(f"""
        <div class="pred-card">
            <div class="{rank_class}">#{r['rank']}</div>
            <div style="flex:1">
                <div class="pred-label">{r['label']}</div>
                <div class="bar-bg">
                    <div class="bar-fill" style="width:{bar_width}%"></div>
                </div>
            </div>
            <div class="pred-conf">{r['confidence']}%</div>
        </div>
        """, unsafe_allow_html=True)

    # Resultado principal destacado
    top = results[0]
    st.success(f"✅ El modelo identifica: **{top['label']}** con {top['confidence']}% de confianza.")

# ---------------------------------------------------------------------------
# Footer técnico
# ---------------------------------------------------------------------------

st.markdown(f"""
<div class="model-info">
    🧠 Modelo: <span>EfficientNetV2S</span> &nbsp;|&nbsp;
    📦 Parámetros: <span>21.6M</span> &nbsp;|&nbsp;
    🖼️ Input: <span>384 × 384 px</span> &nbsp;|&nbsp;
    🏷️ Clases: <span>1,000 (ImageNet)</span>
</div>
""", unsafe_allow_html=True)
