import base64
import io

import streamlit as st
import tensorflow as tf
import numpy as np

from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

st.set_page_config(
    page_title="Smart Fashion Recognition",
    page_icon="👕",
    layout="wide"
)


# ---------------------------------------------------------------------------
# MODEL  (unchanged from the original app)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "resnet50_best.keras",
        custom_objects={"preprocess_input": preprocess_input},
        safe_mode=False
    )

model = load_model()

class_names = [
    "Bags",
    "Jackets",
    "Jeans",
    "Shirts",
    "Shoes"
]


# ---------------------------------------------------------------------------
# DESIGN: styles
# Palette: navy #0E1A2B / #09121F, ivory #F6F0E3, cream #EDE3CE,
#          bronze #A9743F, muted gold #C9A46A
# Fonts: system fonts only (no external services).
# ---------------------------------------------------------------------------
CSS = """
<style>
:root {
    --navy-deep: #09121F;
    --navy: #0E1A2B;
    --navy-card: #14243A;
    --navy-line: rgba(201, 164, 106, 0.22);
    --ivory: #F6F0E3;
    --cream: #EDE3CE;
    --bronze: #A9743F;
    --bronze-dark: #7A5128;
    --gold: #C9A46A;
    --ink: #17202E;
    --ink-soft: #4A5568;
    --mist: #A7B1C2;
    --serif: "Iowan Old Style", "Palatino Linotype", Palatino, Constantia, Georgia, serif;
    --sans: "Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif;
}

html, body, .stApp, section.stMain { scroll-behavior: smooth; }

.stApp {
    background:
        radial-gradient(1100px 520px at 85% -8%, rgba(169, 116, 63, 0.18), transparent 60%),
        var(--navy);
    font-family: var(--sans);
}

/* hide default Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"],
[data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }

.block-container {
    max-width: 1180px !important;
    padding: 104px 28px 0 28px !important;
}

/* ---------- navigation ---------- */
.nav {
    position: fixed; top: 0; left: 0; right: 0; z-index: 1000;
    display: flex; align-items: center; justify-content: space-between;
    padding: 18px max(28px, calc((100vw - 1124px) / 2));
    background: rgba(9, 18, 31, 0.88);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--navy-line);
}
.brand {
    font-family: var(--serif); font-size: 1.15rem; letter-spacing: 0.22em;
    color: var(--ivory) !important; text-decoration: none !important; font-weight: 600;
}
.nav .brand span { color: var(--gold) !important; }
.nav-links { display: flex; gap: 30px; }
.nav-links a {
    color: var(--mist) !important; text-decoration: none !important; font-size: 0.95rem;
    padding: 4px 0; border-bottom: 1px solid transparent;
    transition: color .2s ease, border-color .2s ease;
}
.nav-links a:hover, .nav-links a:focus-visible { color: var(--ivory) !important; border-color: var(--gold); outline: none; }

.anchor { scroll-margin-top: 90px; }

/* ---------- hero ---------- */
.hero {
    display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 48px;
    align-items: center; padding: 36px 0 72px 0;
}
.hero h1 {
    font-family: var(--serif); font-weight: 500; color: var(--ivory);
    font-size: clamp(2.6rem, 6vw, 4.6rem); line-height: 1.04;
    letter-spacing: -0.015em; margin: 0 0 22px 0; padding: 0;
}
.hero p.lead {
    color: var(--mist); font-size: 1.12rem; line-height: 1.7;
    max-width: 34rem; margin: 0 0 34px 0;
}
.cta {
    display: inline-block; padding: 15px 30px; border-radius: 999px;
    background: linear-gradient(135deg, var(--gold), var(--bronze));
    color: #1B1208 !important; font-weight: 600; text-decoration: none !important;
    font-size: 1rem; transition: transform .2s ease, box-shadow .2s ease;
}
.cta:hover { transform: translateY(-2px); box-shadow: 0 10px 28px rgba(169, 116, 63, 0.35); }
.cta:focus-visible { outline: 2px solid var(--ivory); outline-offset: 3px; }
.hero-note { color: var(--mist); font-size: 0.88rem; margin-top: 18px; }
.hero-art { display: flex; justify-content: center; }
.hero-art svg { width: 100%; max-width: 380px; height: auto; }

/* ---------- section headings ---------- */
.section-head { margin: 0 0 30px 0; }
.section-head h2 {
    font-family: var(--serif); font-weight: 500; font-size: clamp(1.8rem, 3.4vw, 2.5rem);
    color: var(--ivory); margin: 0 0 10px 0; padding: 0; letter-spacing: -0.01em;
}
.section-head p { color: var(--mist); margin: 0; font-size: 1.02rem; max-width: 40rem; line-height: 1.6; }

/* ---------- studio (upload + result) panel ---------- */
.st-key-studio {
    background: var(--ivory); border-radius: 28px; padding: 40px 40px 44px 40px;
    box-shadow: 0 30px 70px rgba(0, 0, 0, 0.35);
    margin-bottom: 84px;
}
.st-key-studio [data-testid="stWidgetLabel"] * { color: var(--ink); }
.studio-title {
    font-family: var(--serif); font-size: clamp(1.7rem, 3vw, 2.2rem);
    color: var(--ink); margin: 0 0 6px 0; font-weight: 500;
}
.studio-sub { color: var(--ink-soft); margin: 0 0 28px 0; line-height: 1.6; }

/* uploader */
.st-key-studio [data-testid="stFileUploader"] section {
    background: var(--cream); border: 2px dashed var(--bronze);
    border-radius: 20px; padding: 28px 20px;
    transition: background .2s ease, border-color .2s ease;
}
.st-key-studio [data-testid="stFileUploader"] section:hover { background: #E8DCC0; border-color: var(--bronze-dark); }
.st-key-studio [data-testid="stFileUploader"] section * { color: var(--ink) !important; }
.st-key-studio [data-testid="stFileUploader"] small { color: var(--ink-soft) !important; }
.st-key-studio [data-testid="stFileUploader"] section button {
    background: var(--navy) !important; border: none !important; border-radius: 999px !important;
}
.st-key-studio [data-testid="stFileUploader"] section button,
.st-key-studio [data-testid="stFileUploader"] section button * { color: var(--ivory) !important; }
.st-key-studio [data-testid="stFileUploaderFile"],
.st-key-studio [data-testid="stFileChip"] { background: #fff !important; border-radius: 12px; }
.st-key-studio [data-testid="stFileUploaderFile"] *,
.st-key-studio [data-testid="stFileChip"] * { color: var(--ink) !important; }
.st-key-studio [data-testid="stFileUploaderFile"] button,
.st-key-studio [data-testid="stFileChip"] button { background: transparent !important; }

/* predict button */
.st-key-studio .stButton > button {
    width: 100%; border-radius: 999px; border: none; padding: 14px 24px;
    background: linear-gradient(135deg, var(--navy), #1E3556);
    transition: transform .2s ease, box-shadow .2s ease;
}
.st-key-studio .stButton > button,
.st-key-studio .stButton > button * { color: var(--ivory) !important; font-weight: 600; font-size: 1rem; }
.st-key-studio .stButton > button:hover { transform: translateY(-2px); box-shadow: 0 12px 26px rgba(14, 26, 43, 0.35); }
.st-key-studio .stButton > button:focus-visible { outline: 2px solid var(--bronze); outline-offset: 3px; }

/* preview card */
.preview-card {
    background: #fff; border-radius: 22px; padding: 12px; margin: 22px 0 18px 0;
    box-shadow: 0 14px 34px rgba(23, 32, 46, 0.14); border: 1px solid #E4D9BF;
}
.preview-card img { width: 100%; max-height: 420px; object-fit: contain; border-radius: 14px; display: block; background: #FBF8F0; }
.preview-card .cap { color: var(--ink-soft); font-size: 0.85rem; padding: 10px 6px 2px 6px; }

/* result card */
.result-card {
    background: var(--navy); border-radius: 24px; padding: 34px 32px;
    box-shadow: 0 18px 40px rgba(14, 26, 43, 0.28);
}
.result-label { color: var(--gold); font-size: 0.92rem; margin: 0 0 6px 0; }
.result-class {
    font-family: var(--serif); color: var(--ivory); font-size: clamp(2.4rem, 5vw, 3.4rem);
    line-height: 1.05; margin: 0 0 26px 0; font-weight: 500;
}
.conf-row { display: flex; justify-content: space-between; align-items: baseline; color: var(--mist); font-size: 0.95rem; margin-bottom: 10px; }
.conf-row strong { color: var(--ivory); font-family: var(--serif); font-size: 1.7rem; font-weight: 500; }
.bar { height: 12px; border-radius: 999px; background: rgba(246, 240, 227, 0.12); overflow: hidden; }
.bar > i { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--bronze), var(--gold)); }
.prob-title { color: var(--ivory); font-family: var(--serif); font-size: 1.25rem; margin: 30px 0 14px 0; padding-top: 24px; border-top: 1px solid var(--navy-line); }
.prob { display: grid; grid-template-columns: 78px 1fr 62px; gap: 12px; align-items: center; margin-bottom: 11px; color: var(--mist); font-size: 0.93rem; }
.prob .bar { height: 8px; }
.prob.top { color: var(--ivory); font-weight: 600; }
.prob .pct { text-align: right; font-variant-numeric: tabular-nums; }

.empty-card {
    border: 1px dashed rgba(122, 81, 40, 0.55); border-radius: 24px; padding: 44px 30px;
    color: var(--ink-soft); text-align: center; line-height: 1.7; background: rgba(237, 227, 206, 0.5);
}
.empty-card b { display: block; font-family: var(--serif); font-size: 1.5rem; color: var(--ink); font-weight: 500; margin-bottom: 8px; }

/* ---------- categories ---------- */
.cat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 18px; margin-bottom: 84px; }
.cat-card {
    background: var(--navy-card); border: 1px solid var(--navy-line); border-radius: 22px;
    padding: 30px 24px 28px 24px;
    transition: transform .25s ease, border-color .25s ease, background .25s ease;
}
.cat-card:hover { transform: translateY(-5px); border-color: var(--gold); background: #182B45; }
.cat-card svg { width: 54px; height: 54px; color: var(--gold); margin-bottom: 18px; }
.cat-card h3 { font-family: var(--serif); color: var(--ivory); font-weight: 500; font-size: 1.4rem; margin: 0 0 8px 0; padding: 0; }
.cat-card p { color: var(--mist); font-size: 0.92rem; line-height: 1.6; margin: 0; }

/* ---------- about ---------- */
.about {
    display: grid; grid-template-columns: 1fr 1fr; gap: 44px; align-items: start;
    background: var(--cream); border-radius: 28px; padding: 46px 44px; margin-bottom: 70px;
}
.about h2 { font-family: var(--serif); font-weight: 500; font-size: clamp(1.8rem, 3.2vw, 2.4rem); color: var(--ink); margin: 0 0 14px 0; padding: 0; }
.about p { color: var(--ink-soft); line-height: 1.75; margin: 0; }
.facts { display: grid; gap: 14px; }
.fact { background: var(--ivory); border-radius: 16px; padding: 16px 20px; border-left: 4px solid var(--bronze); }
.fact b { display: block; color: var(--ink); font-family: var(--serif); font-size: 1.12rem; font-weight: 600; margin-bottom: 2px; }
.fact span { color: var(--ink-soft); font-size: 0.93rem; line-height: 1.5; }

/* ---------- footer ---------- */
.footer { border-top: 1px solid var(--navy-line); padding: 30px 0 40px 0; text-align: center; color: var(--mist); font-size: 0.92rem; }

/* ---------- responsive ---------- */
@media (max-width: 860px) {
    .hero { grid-template-columns: 1fr; gap: 20px; padding-bottom: 52px; }
    .hero-art { order: -1; }
    .hero-art svg { max-width: 240px; }
    .about { grid-template-columns: 1fr; padding: 32px 24px; gap: 26px; }
    .st-key-studio { padding: 26px 18px 30px 18px; border-radius: 22px; }
    .nav-links { gap: 18px; }
    .brand { font-size: 0.92rem; letter-spacing: 0.14em; }
    .block-container { padding: 92px 16px 0 16px !important; }
    .nav { padding: 14px 16px; }
    .result-card { padding: 26px 22px; }
}
@media (max-width: 420px) {
    .nav-links a { font-size: 0.85rem; }
    .prob { grid-template-columns: 64px 1fr 54px; }
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; scroll-behavior: auto !important; }
}
</style>
"""


# ---------------------------------------------------------------------------
# DESIGN: static HTML blocks (flat strings: no blank lines / indentation,
# so Streamlit's markdown parser never turns them into code blocks)
# ---------------------------------------------------------------------------
NAV_HTML = (
    '<nav class="nav">'
    '<a class="brand" href="#home" target="_self">SMART FASHION <span>AI</span></a>'
    '<div class="nav-links">'
    '<a href="#home" target="_self">Home</a>'
    '<a href="#categories" target="_self">Categories</a>'
    '<a href="#about" target="_self">About</a>'
    '</div></nav>'
)

HERO_ART = (
    '<svg viewBox="0 0 400 480" role="img" aria-label="A jacket on a hanger inside an arched frame">'
    '<defs><linearGradient id="arch" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0" stop-color="#1E3556"/><stop offset="1" stop-color="#0E1A2B"/></linearGradient></defs>'
    '<path d="M30 462 V205 C30 92 112 28 200 28 C288 28 370 92 370 205 V462 Z" fill="url(#arch)" stroke="#C9A46A" stroke-width="1.5"/>'
    '<path d="M52 462 V208 C52 108 124 50 200 50 C276 50 348 108 348 208 V462" fill="none" stroke="#A9743F" stroke-width="1" stroke-dasharray="3 7"/>'
    '<g fill="none" stroke="#C9A46A" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M200 118 C200 104 222 100 222 86 C222 72 202 70 197 82"/>'
    '<path d="M200 120 L108 182 C98 189 102 202 114 202 H286 C298 202 302 189 292 182 Z"/>'
    '</g>'
    '<g fill="rgba(201,164,106,0.10)" stroke="#E4C894" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M142 198 L200 184 L258 198 L318 240 L302 306 L280 296 V424 H120 V296 L98 306 L82 240 Z"/>'
    '</g>'
    '<g fill="none" stroke="#A9743F" stroke-width="1.8" stroke-linecap="round">'
    '<path d="M200 184 V424"/><path d="M142 330 H176"/><path d="M224 330 H258"/>'
    '<path d="M168 198 L200 226 L232 198"/>'
    '</g>'
    '<circle cx="200" cy="262" r="3" fill="#C9A46A"/><circle cx="200" cy="296" r="3" fill="#C9A46A"/>'
    '</svg>'
)

HERO_HTML = (
    '<section class="hero anchor" id="home">'
    '<div>'
    '<h1>Discover Fashion with AI</h1>'
    '<p class="lead">Upload a photo of a clothing or accessory item and our ResNet50 deep learning '
    'model will tell you whether it is a bag, jacket, jeans, shirt or pair of shoes, '
    'with a confidence score for every category.</p>'
    '<a class="cta" href="#studio" target="_self">Upload an image</a>'
    '<div class="hero-note">Accepts JPG, JPEG and PNG files.</div>'
    '</div>'
    f'<div class="hero-art">{HERO_ART}</div>'
    '</section>'
)

STUDIO_HEAD = (
    '<div class="anchor" id="studio"></div>'
    '<div class="studio-title">Try the recognizer</div>'
    '<p class="studio-sub">Drop in a product photo, then press Predict Category to see what the model sees.</p>'
)

# Simple line icons, one per category (stroke uses currentColor)
ICON_ATTRS = 'viewBox="0 0 64 64" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"'
CATEGORIES = [
    ("Jeans", "Denim trousers in every cut, from straight leg to skinny.",
     '<path d="M20 8 H44 L47 56 H36 L32 28 L28 56 H17 Z"/><path d="M20 15 H44"/><path d="M32 15 V28"/>'),
    ("Jackets", "Blazers, bombers and coats that layer over the rest.",
     '<path d="M24 8 L32 16 L40 8 L54 18 L48 32 L44 29 V56 H20 V29 L16 32 L10 18 Z"/><path d="M32 16 V56"/><path d="M24 42 H28"/><path d="M36 42 H40"/>'),
    ("Shirts", "Tees, button-ups and tops with a collar or without.",
     '<path d="M22 8 L32 14 L42 8 L56 18 L50 28 L44 25 V56 H20 V25 L14 28 L8 18 Z"/><path d="M24 8 L32 20 L40 8"/><circle cx="32" cy="32" r="1"/><circle cx="32" cy="42" r="1"/>'),
    ("Shoes", "Sneakers, boots and every kind of footwear.",
     '<path d="M6 40 C6 35 12 36 16 30 L21 21 L30 27 C34 31 44 31 52 35 C58 38 58 46 54 46 H8 C6 46 6 44 6 40 Z"/><path d="M6 46 H56"/><path d="M24 29 L28 24"/>'),
    ("Bags", "Totes, backpacks and handbags in any shape.",
     '<path d="M14 24 H50 L54 56 H10 Z"/><path d="M24 24 V18 C24 8 40 8 40 18 V24"/>'),
]

CATEGORIES_HTML = (
    '<section class="anchor" id="categories">'
    '<div class="section-head"><h2>Five categories, one model</h2>'
    '<p>The recognizer is trained to tell these five fashion product types apart.</p></div>'
    '<div class="cat-grid">'
    + "".join(
        f'<div class="cat-card"><svg {ICON_ATTRS}>{icon}</svg><h3>{name}</h3><p>{desc}</p></div>'
        for name, desc, icon in CATEGORIES
    )
    + '</div></section>'
)

ABOUT_HTML = (
    '<section class="about anchor" id="about">'
    '<div><h2>About this project</h2>'
    '<p>Smart Fashion Product Recognition is an AI-powered tool that identifies a fashion product '
    'from a single photo. Behind the interface sits a ResNet50 deep learning model, trained for '
    'image classification across five product categories.</p></div>'
    '<div class="facts">'
    '<div class="fact"><b>AI-powered recognition</b><span>Upload a photo and get a category in seconds.</span></div>'
    '<div class="fact"><b>ResNet50 model</b><span>A deep convolutional network trained for this task.</span></div>'
    '<div class="fact"><b>Five product categories</b><span>Bags, Jackets, Jeans, Shirts and Shoes.</span></div>'
    '<div class="fact"><b>Image classification</b><span>Each image gets a probability for every category.</span></div>'
    '</div></section>'
)

FOOTER_HTML = '<div class="footer">Smart Fashion Product Recognition | Powered by ResNet50</div>'

EMPTY_HTML = (
    '<div class="empty-card"><b>Your result will appear here</b>'
    'Upload an image and press Predict Category to see the predicted category, '
    'confidence and the probability for each class.</div>'
)


def preview_html(pil_image):
    """Display-only thumbnail. Never used for prediction."""
    thumb = pil_image.copy()
    thumb.thumbnail((900, 900))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return (
        '<div class="preview-card">'
        f'<img src="data:image/jpeg;base64,{b64}" alt="Uploaded product preview"/>'
        '<div class="cap">Uploaded image</div></div>'
    )


def result_html(predicted_class, confidence, probabilities):
    """Result card. All numbers come straight from the model output."""
    width = max(0.0, min(float(confidence), 100.0))
    order = sorted(range(len(class_names)), key=lambda i: probabilities[i], reverse=True)
    rows = ""
    for rank, i in enumerate(order):
        pct = float(probabilities[i]) * 100
        top = " top" if rank == 0 else ""
        rows += (
            f'<div class="prob{top}"><span>{class_names[i]}</span>'
            f'<div class="bar"><i style="width:{max(0.0, min(pct, 100.0)):.2f}%"></i></div>'
            f'<span class="pct">{pct:.2f}%</span></div>'
        )
    return (
        '<div class="result-card">'
        '<div class="result-label">Predicted Category</div>'
        f'<div class="result-class">{predicted_class}</div>'
        f'<div class="conf-row"><span>Confidence</span><strong>{confidence:.2f}%</strong></div>'
        f'<div class="bar"><i style="width:{width:.2f}%"></i></div>'
        '<div class="prob-title">Class probabilities</div>'
        f'{rows}</div>'
    )


# ---------------------------------------------------------------------------
# PAGE
# ---------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(NAV_HTML, unsafe_allow_html=True)
st.markdown(HERO_HTML, unsafe_allow_html=True)

with st.container(key="studio"):
    st.markdown(STUDIO_HEAD, unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")

    result = None

    with left:
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.markdown(preview_html(image), unsafe_allow_html=True)

            if st.button("Predict Category"):

                # ---- prediction workflow: identical to the original app ----
                image = image.resize((224, 224))

                image_array = np.array(image, dtype=np.float32)
                image_array = np.expand_dims(image_array, axis=0)

                predictions = model.predict(image_array)

                predicted_index = np.argmax(predictions[0])
                predicted_class = class_names[predicted_index]

                confidence = predictions[0][predicted_index] * 100
                # ------------------------------------------------------------

                result = (predicted_class, confidence, predictions[0])

    with right:
        if result is None:
            st.markdown(EMPTY_HTML, unsafe_allow_html=True)
        else:
            st.markdown(result_html(*result), unsafe_allow_html=True)

st.markdown(CATEGORIES_HTML, unsafe_allow_html=True)
st.markdown(ABOUT_HTML, unsafe_allow_html=True)
st.markdown(FOOTER_HTML, unsafe_allow_html=True)
