import io
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw

try:
    import tensorflow as tf
except ImportError:
    tf = None

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="ပြောင်းရောဂါ စစ်ဆေးမှုရလဒ်နှင့် ကုသမှုအစီအစဉ် — CanopyLens",
    page_icon="🌽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# CONFIGURATION
# =========================
CLASS_NAMES = ["Healthy", "Blight", "Common_Rust"]

DISPLAY_NAMES = {
    "Healthy": "ကျန်းမာသော ပြောင်းရွက် (Healthy)",
    "Blight": "ပြောင်းရွက်ခြောက်ရောဂါ (Leaf Blight)",
    "Common_Rust": "ပြောင်းရွက်သံချေးရောဂါ (Common Rust)",
}

SCIENTIFIC_NAMES = {
    "Healthy": "Zea mays (Healthy Tissue)",
    "Blight": "Exserohilum turcicum",
    "Common_Rust": "Puccinia sorghi",
}

SEVERITY_META = {
    "Healthy": {
        "badge": "ပုံမှန်အခြေအနေ (ကောင်းမွန်)",
        "urgency": "ပုံမှန်စောင့်ကြည့်ရန်",
        "color": "#006C4A",
        "bg": "#82F5C1",
        "affected_area": "0.0 ha",
        "incidence": "0.0%",
        "phi_days": "0 days",
        "summary": "စိုက်ခင်းကွက် ၇ (CP-888 ပြောင်းမျိုး) ရှိ ပြောင်းရွက်နမူနာတွင် မှိုရောဂါလက္ခဏာ မတွေ့ရှိရပါ။ အရွက်မျက်နှာပြင် စိမ်းလန်းကျန်းမာနေသဖြင့် ပုံမှန်ရေသွင်းမြေဩဇာကျွေးခြင်းကို ဆက်လက်ဆောင်ရွက်ပါ။",
    },
    "Blight": {
        "badge": "ပြင်းထန်မှု မြင့်မား",
        "urgency": "၄၈ နာရီအတွင်း ဆောင်ရွက်ရန်",
        "color": "#BA1A1A",
        "bg": "#FFDAD6",
        "affected_area": "18.5 ha",
        "incidence": "26.0%",
        "phi_days": "21 days",
        "summary": "စိုက်ခင်းကွက် ၇ (CP-888 ပြောင်းမျိုး) တွင် Exserohilum turcicum မှိုရောဂါကို တွေ့ရှိရပါသည်။ အပေါ်ပိုင်းအရွက်များတွင် ရှည်လျားသော မီးခိုးစိမ်းရောင် အနာကွက်များ စတင်ပျံ့နှံ့နေသဖြင့် နှံမထွက်မီ မှိုသတ်ဆေးဖျန်းရန် အကြံပြုပါသည်။",
    },
    "Common_Rust": {
        "badge": "ပြင်းထန်မှု အလယ်အလတ်",
        "urgency": "၇၂ နာရီအတွင်း ဆောင်ရွက်ရန်",
        "color": "#7F2500",
        "bg": "#FFC9B7",
        "affected_area": "9.2 ha",
        "incidence": "14.5%",
        "phi_days": "14 days",
        "summary": "စိုက်ခင်းကွက် ၇ (CP-888 ပြောင်းမျိုး) တွင် Puccinia sorghi သံချေးမှိုရောဂါ အစက်အပြောက်များ စတင်တွေ့ရှိရပါသည်။ အရွက်မျက်နှာပြင် နှစ်ဖက်လုံးတွင် အညိုရောင်အဖုငယ်များ ပွားများမလာစေရန် စောစီးစွာ ထိန်းချုပ်ကုသရန် လိုအပ်ပါသည်။",
    },
}

TREATMENT_PROTOCOLS = {
    "Healthy": {
        "chemical": {
            "agent": "ဓာတုဆေးဝါး အသုံးပြုရန် မလိုအပ်ပါ",
            "rate": "0.0 L/ha",
            "group": "N/A",
            "steps": [
                "လက်ရှိတွင် မှိုသတ်ဆေး ဖျန်းရန် မလိုအပ်ပါ။",
                "နိုက်ထရိုဂျင်နှင့် ပိုတက်စီယမ် မြေဩဇာကို အချိုးညီစွာ ကျွေးပေးပါ။",
                "၇ ရက်တစ်ကြိမ် စိုက်ခင်းအတွင်း ပုံမှန်ကွင်းဆင်းစစ်ဆေးပါ။",
            ],
        },
        "organic": {
            "agent": "EM ဇီဝမြေဩဇာ / ပင်လယ်ရေမှော်အားဆေး",
            "rate": "1.5 L/ha (ရေ 350 L)",
            "cert": "Organic စံနှုန်းမီ",
            "desc": "အပင်၏ ကိုယ်ခံအားစနစ် ကောင်းမွန်စေရန် နံနက်ခင်းပိုင်းတွင် အရွက်ဖျန်းအားဆေး ပက်ဖျန်းပေးနိုင်ပါသည်။",
        },
        "cultural": {
            "action": "ပေါင်းမြက်ရှင်းလင်းခြင်းနှင့် ရေသွင်းရေထုတ် ညှိနှိုင်းခြင်း",
            "airflow": "+25% စိုက်တန်းကြား",
            "desc": "စိုက်ခင်းအတွင်း ရေမဝပ်စေရန် ရေနုတ်မြောင်းများကို ပုံမှန်စစ်ဆေးရှင်းလင်းပါ။",
        },
    },
    "Blight": {
        "chemical": {
            "agent": "Azoxystrobin + Propiconazole",
            "rate": "1.0 L/ha (ရေ 350 L)",
            "group": "FRAC Group 11 + 3",
            "steps": [
                "ပြောင်းပင်အလယ်ပိုင်းနှင့် အပေါ်ပိုင်းအရွက်များသို့ ဆေးရည်နှံ့စပ်စေရန် နော်ဇယ် 350 L/ha နှုန်းဖြင့် ချိန်ညှိပါ။",
                "အပူချိန် 30 °C အောက် နံနက်ခင်းပိုင်းတွင်သာ ဆေးဖျန်းပြီး အရွက်လောင်ကျွမ်းမှုကို ကာကွယ်ပါ။",
                "၁၀ ရက်အကြာတွင် အတန်း ၁၂ နှင့် ၁၈ ၌ ရောဂါပြန်လည်စစ်ဆေးမှု ပြုလုပ်ပါ။",
            ],
        },
        "organic": {
            "agent": "Trichoderma viride ဇီဝမှိုဆေး",
            "rate": "2.5 kg/ha (ရေ 400 L)",
            "cert": "Organic စံနှုန်းမီ",
            "desc": "အကျိုးပြုမှိုဖြင့် ရောဂါဖြစ်စေသော မှိုများကို ယှဉ်ပြိုင်နှိမ်နင်းပေးပါသည်။ မိုးရွာပြီးနောက် ၁၂ မီလီမီတာကျော်ပါက ပြန်လည်ဖျန်းပေးရန် လိုအပ်ပါသည်။",
        },
        "cultural": {
            "action": "ရောဂါရအောက်ခြေအရွက်များ ရှင်းလင်းခြင်း",
            "airflow": "+30% စိုက်တန်းကြား",
            "desc": "ရောဂါကူးစက်ခံထားရသော အောက်ခြေအရွက် ၂–၃ ရွက်ကို ဖယ်ရှားပေးခြင်းဖြင့် စိုက်ခင်းအတွင်း စိုထိုင်းဆကို လျှော့ချနိုင်ပါသည်။",
        },
    },
    "Common_Rust": {
        "chemical": {
            "agent": "Mancozeb 80% WP သို့မဟုတ် Trifloxystrobin",
            "rate": "2.0 kg/ha (ရေ 350 L)",
            "group": "FRAC Group M03 / 11",
            "steps": [
                "အရွက်အပေါ်မျက်နှာပြင်နှင့် အောက်မျက်နှာပြင် နှစ်ဖက်လုံး ဆေးထိတွေ့စေရန် ဖျန်းပေးပါ။",
                "လေတိုက်နှုန်း 12 km/h အောက်ရှိသော နံနက်စောစောပိုင်းတွင်သာ ဆောင်ရွက်ပါ။",
                "၇ မှ ၁၀ ရက်အတွင်း ရောဂါပြန့်ပွားမှုနှုန်းကို ပြန်လည်တိုင်းတာပါ။",
            ],
        },
        "organic": {
            "agent": "Neem Oil (တမာပိုးသတ်ဆေး) + ဇီဝဆာလဖာ",
            "rate": "2.0 L/ha (ရေ 350 L)",
            "cert": "Organic စံနှုန်းမီ",
            "desc": "သံချေးမှိုမျိုးစေ့များ ပေါက်ပွားမှုကို ဟန့်တားရန် အပတ်စဉ် နံနက်ခင်းတွင် ဖျန်းပေးနိုင်ပါသည်။",
        },
        "cultural": {
            "action": "ရောဂါဒဏ်ခံနိုင်ရည်ရှိသော မျိုးစေ့ရွေးချယ်ခြင်းနှင့် ပင်ကြားညှိခြင်း",
            "airflow": "+20% စိုက်တန်းကြား",
            "desc": "စိုက်ခင်းအတွင်း စိုထိုင်းဆလွန်ကဲမှု မဖြစ်စေရန် ညနေပိုင်း ရေဖျန်းခြင်းကို ရှောင်ကြဉ်ပါ။",
        },
    },
}

SPRAY_SLOTS = [
    {"id": "slot1", "day": "ယနေ့ ညနေ", "time": "17:00–19:30", "note": "လေ 15 km/h • သတိပြုရန်", "status": "warning"},
    {"id": "slot2", "day": "မနက်ဖြန် နံနက်", "time": "05:30–09:00", "note": "လေ 6 km/h • အကောင်းဆုံး", "status": "optimal"},
    {"id": "slot3", "day": "၃ ရက်မြောက်", "time": "06:00–09:30", "note": "လေ 8 km/h • အကောင်းဆုံး", "status": "optimal"},
    {"id": "slot4", "day": "၄ ရက်မြောက်", "time": "မိုး 65%", "note": "ဆေးပျယ်နိုင်ခြေ", "status": "danger"},
]

IMAGE_SIZE = (224, 224)
BASE_DIR = Path(__file__).resolve().parent

MODEL_CANDIDATES = [
    Path(r"C:\Users\HomeZ\Desktop\Corn_Disease_Detection\models\corn_disease_model.keras"),
    BASE_DIR / "models" / "corn_disease_model.keras",
    BASE_DIR / "models" / "corn_disease_model.h5",
    BASE_DIR / "corn_disease_model.keras",
]


# =========================
# CUSTOM CSS (CanopyLens Design System + Animations)
# =========================
def inject_custom_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+Myanmar:wght@400;500;600;700;800&display=swap');

        :root {
            --ink: #17251f;
            --muted: #66756d;
            --green: #176b45;
            --green-dark: #104d34;
            --green-soft: #e8f4ec;
            --lime: #c7e7a5;
            --canvas: #f4f7f3;
            --surface: #ffffff;
            --line: #e1e9e2;
            --shadow: 0 8px 28px rgba(26, 62, 42, .07);
            --radius: 18px;
        }

        html, body, [class*="css"] {
            font-family: 'DM Sans', 'Noto Sans Myanmar', sans-serif !important;
            color: var(--ink);
        }
        .stApp { background: var(--canvas); }
        [data-testid="stHeader"] { background: rgba(244,247,243,.88); }
        [data-testid="stSidebar"] {
            background: #eef4ee;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] > div { padding-top: 1.25rem; }
        .block-container {
            max-width: 1500px;
            padding-top: 1.6rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 { color: var(--ink) !important; letter-spacing: -.025em; }
        h1 { font-weight: 800 !important; }
        h2, h3 { font-weight: 750 !important; }
        p, label, .stCaption { color: var(--muted); }
        [data-testid="stMetric"] {
            background: #f7faf7;
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 14px 16px;
        }
        [data-testid="stMetricLabel"] { color: var(--muted) !important; }
        [data-testid="stMetricValue"] { color: var(--green-dark) !important; font-weight: 800; }
        [data-testid="stFileUploader"] section {
            border: 1.5px dashed #a9c6b1;
            border-radius: 15px;
            background: #f8fbf8;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px;
            min-height: 2.8rem;
            font-weight: 700;
            border: 1px solid #d8e4da;
            transition: all .18s ease;
        }
        .stButton > button[kind="primary"] {
            background: var(--green);
            border-color: var(--green);
            color: white;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--green);
            color: var(--green-dark);
            transform: translateY(-1px);
            box-shadow: 0 5px 14px rgba(23,107,69,.10);
        }
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
            border-radius: 11px;
            border-color: #d8e4da;
            background: white;
        }
        [data-testid="stTabs"] button {
            font-weight: 700;
            border-radius: 10px 10px 0 0;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 14px;
            overflow: hidden;
        }
        .cl-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: var(--radius);
            padding: 22px;
            margin-bottom: 18px;
            box-shadow: var(--shadow);
            animation: fadeSlideUp .28s ease-out;
        }
        .cl-header {
            background: linear-gradient(115deg, #124c35 0%, #176b45 62%, #2e865b 100%);
            color: white;
            border: 0;
            border-radius: 20px;
            padding: 22px 26px;
            margin-bottom: 20px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            box-shadow: 0 12px 30px rgba(16,77,52,.18);
        }
        .cl-header * { color: white !important; }
        .cl-brand-badge {
            background: rgba(255,255,255,.16);
            color: white;
            padding: 7px 13px;
            border: 1px solid rgba(255,255,255,.22);
            border-radius: 999px;
            font-weight: 800;
            font-size: 14px;
            display: inline-flex;
            align-items: center;
            gap: 7px;
        }
        .cl-mono {
            font-family: 'DM Sans', monospace !important;
            font-variant-numeric: tabular-nums;
        }
        .cl-headline {
            font-size: clamp(22px, 2vw, 30px);
            font-weight: 800;
            line-height: 1.35;
            margin: 10px 0;
            color: var(--ink);
        }
        .cl-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 7px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            margin: 0 6px 7px 0;
        }
        .cl-metric-box {
            background: #f7faf7;
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 14px;
            min-height: 76px;
            transition: transform .15s ease, border-color .15s ease;
        }
        .cl-metric-box:hover { border-color: #a9c6b1; transform: translateY(-1px); }
        .cl-candidate-row {
            padding: 14px 16px;
            border-radius: 13px;
            border: 1px solid var(--line);
            background: white;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 9px;
            transition: all .15s ease;
        }
        .cl-candidate-row.active {
            background: var(--green-soft);
            border: 1.5px solid #70a985;
        }
        .cl-candidate-row:hover { border-color: #70a985; }
        .cl-banner {
            background: #e8f4ec;
            color: #104d34;
            border: 1px solid #acd0b6;
            border-radius: 13px;
            padding: 14px 18px;
            margin-bottom: 16px;
            font-weight: 700;
            animation: fadeSlideUp .2s ease-out;
        }
        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @media (max-width: 768px) {
            .block-container { padding: 1rem .8rem 2rem; }
            .cl-card { padding: 16px; border-radius: 15px; }
            .cl-header { padding: 18px; border-radius: 16px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================
# MODEL LOADING & INFERENCE
# =========================
@st.cache_resource
def load_cnn_model_from_path(path_str: str):
    if tf is None:
        return None, "TensorFlow မသွင်းရသေးပါ (pip install tensorflow)"
    target = Path(path_str)
    if not target.exists():
        return None, f"ဖိုင်မတွေ့ပါ: {target}"
    try:
        model = tf.keras.models.load_model(str(target), compile=False)
        return model, None
    except Exception as exc:
        return None, f"Model Load အမှား: {exc}"


def resolve_model(custom_path_str: str):
    candidates = []
    if custom_path_str and custom_path_str.strip():
        candidates.append(Path(custom_path_str.strip().strip('"').strip("'")))
    candidates.extend(MODEL_CANDIDATES)

    last_error = None
    seen = set()
    for candidate in candidates:
        resolved_str = str(candidate)
        if resolved_str in seen:
            continue
        seen.add(resolved_str)
        if candidate.exists():
            model, err = load_cnn_model_from_path(resolved_str)
            if model is not None:
                return model, candidate, None
            last_error = err
    return None, None, last_error


def create_sample_leaf_image() -> Image.Image:
    img = Image.new("RGB", (640, 480), (235, 240, 232))
    draw = ImageDraw.Draw(img)
    draw.polygon([(40, 390), (190, 140), (590, 70), (490, 320), (160, 440)], fill=(58, 122, 54))
    draw.line([(65, 395), (565, 95)], fill=(154, 198, 122), width=6)
    draw.ellipse((180, 190, 355, 245), fill=(138, 132, 102), outline=(105, 84, 58), width=3)
    draw.ellipse((295, 235, 475, 290), fill=(145, 136, 104), outline=(105, 84, 58), width=3)
    draw.ellipse((150, 295, 295, 340), fill=(132, 122, 92), outline=(98, 76, 52), width=2)
    return img


def draw_lesion_overlay(image: Image.Image, predicted_class: str) -> Image.Image:
    annotated = image.convert("RGBA")
    overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = annotated.size

    if predicted_class == "Healthy":
        draw.rectangle(
            [int(w * 0.12), int(h * 0.15), int(w * 0.88), int(h * 0.85)],
            outline=(0, 108, 74, 220),
            width=4,
            fill=(130, 245, 193, 30),
        )
    elif predicted_class == "Blight":
        boxes = [
            (0.21, 0.30, 0.56, 0.46, (186, 26, 26)),
            (0.41, 0.52, 0.75, 0.67, (186, 26, 26)),
            (0.27, 0.69, 0.54, 0.81, (127, 37, 0)),
        ]
        for x1, y1, x2, y2, rgb in boxes:
            draw.rectangle(
                [int(w * x1), int(h * y1), int(w * x2), int(h * y2)],
                outline=(*rgb, 235),
                width=4,
                fill=(*rgb, 48),
            )
    else:
        boxes = [
            (0.25, 0.28, 0.48, 0.48, (127, 37, 0)),
            (0.50, 0.36, 0.74, 0.58, (186, 26, 26)),
            (0.32, 0.58, 0.62, 0.78, (127, 37, 0)),
        ]
        for x1, y1, x2, y2, rgb in boxes:
            draw.rectangle(
                [int(w * x1), int(h * y1), int(w * x2), int(h * y2)],
                outline=(*rgb, 235),
                width=4,
                fill=(*rgb, 48),
            )

    return Image.alpha_composite(annotated, overlay).convert("RGB")


def predict_disease(image: Image.Image, model):
    resized = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(resized, dtype=np.float32) / 255.0

    if model is not None:
        batch = np.expand_dims(arr, axis=0)
        preds = model.predict(batch, verbose=0)[0]
        # Apply softmax if logits are returned
        if not np.isclose(np.sum(preds), 1.0, atol=1e-2) or np.any(preds < 0):
            exp_preds = np.exp(preds - np.max(preds))
            preds = exp_preds / np.sum(exp_preds)
        probs = {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))}
        mode = "CNN Model (.keras) ချိတ်ဆက်ပြီး"
    else:
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        brown_mask = (r > g * 0.92) & (g > b * 1.05) & (r > 0.32)
        rust_mask = (r > g * 1.15) & (r > 0.40)
        brown_ratio = float(np.mean(brown_mask))
        rust_ratio = float(np.mean(rust_mask))

        if rust_ratio > 0.08:
            probs = {"Healthy": 0.042, "Blight": 0.075, "Common_Rust": 0.883}
        elif brown_ratio > 0.05:
            probs = {"Healthy": 0.012, "Blight": 0.952, "Common_Rust": 0.036}
        else:
            probs = {"Healthy": 0.941, "Blight": 0.038, "Common_Rust": 0.021}
        mode = "Demo Preview Mode"

    top_class = max(probs, key=probs.get)
    return top_class, probs, mode


# =========================
# SESSION STATE INIT
# =========================
if "history" not in st.session_state:
    st.session_state.history = [
        {
            "စစ်ဆေးချိန်": "2026-12-11 07:15",
            "စိုက်ခင်းကွက်": "စိုက်ခင်းကွက် ၇ (အတန်း ၁၂)",
            "ရောဂါအမည်": DISPLAY_NAMES["Blight"],
            "ယုံကြည်မှု (%)": 95.2,
            "ရွေးချယ်ထားသော အချိန်ဇယား": "မနက်ဖြန် နံနက် • 05:30–09:00",
        }
    ]

if "selected_slot" not in st.session_state:
    st.session_state.selected_slot = "မနက်ဖြန် နံနက် • 05:30–09:00"

if "banner_message" not in st.session_state:
    st.session_state.banner_message = None


# =========================
# MAIN APPLICATION
# =========================
def main():
    inject_custom_css()

    # -------------------------
    # SIDEBAR
    # -------------------------
    with st.sidebar:
        st.markdown("## 🌽 CanopyLens")
        st.caption("စိုက်ခင်းကျန်းမာရေး စောင့်ကြည့်ရေး Dashboard")
        st.caption("ပြောင်းရွက်ရောဂါ ရှာဖွေစစ်ဆေးခြင်းနှင့် ကုသမှုစီမံခန့်ခွဲမှု စနစ်")
        st.divider()

        parcel_name = st.text_input("စိုက်ခင်းကွက် / အတန်း", value="စိုက်ခင်းကွက် ၇ • အတန်း ၁၂")
        cultivar = st.selectbox("ပြောင်းမျိုးအမည်", ["CP-888 ပြောင်းမျိုး", "Yezin Hybrid-10", "NK-621", "Pioneer P4546"])

        uploaded_file = st.file_uploader(
            "ပြောင်းရွက်ပုံ တင်ရန် (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
            help="224 × 224 အရွယ်အစားသို့ အလိုအလျောက် ပြောင်းလဲစစ်ဆေးပါမည်။",
        )

        st.divider()
        st.markdown("**စိုက်ခင်း ပတ်ဝန်းကျင်အခြေအနေ**")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            temp_c = st.number_input("အပူချိန် (°C)", value=24.8, step=0.2)
        with col_s2:
            humidity = st.number_input("စိုထိုင်းဆ (%)", value=82, step=1)

        st.divider()
        st.markdown("**CNN Model လမ်းကြောင်း (Model Path)**")
        custom_model_path = st.text_input(
            "Model ဖိုင်တည်နေရာ",
            value=r"C:\Users\HomeZ\Desktop\Corn_Disease_Detection\models\corn_disease_model.keras",
            help="သင့်စက်ထဲရှိ .keras သို့မဟုတ် .h5 ဖိုင်လမ်းကြောင်းကို ထည့်သွင်းနိုင်ပါသည်။",
        )

        model, active_model_path, model_error = resolve_model(custom_model_path)

        if active_model_path is not None:
            st.success(f"Model ချိတ်ဆက်ပြီး: `{active_model_path.name}`")
        else:
            st.warning("Model မတွေ့သေးပါ — Demo Mode ဖြင့် ပြသနေပါသည်။")
            if model_error:
                st.caption(f"အသေးစိတ်: {model_error}")

    # -------------------------
    # TOP APPLICATION BAR
    # -------------------------
    st.markdown(
        """
        <div class="cl-header">
            <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
                <span style="font-weight:700; font-size:14px;">🌱 စိုက်ခင်းစောင့်ကြည့်ရေး</span>
                <span style="color:#C4C5D7;">/</span>
                <span class="cl-brand-badge">🔬 CanopyLens</span>
                <span class="cl-mono" style="color:#434655; font-size:13px;">CL-2026-0914</span>
            </div>
            <div style="font-size:13px; color:#434655;">
                စိုက်ခင်းကွက် ၇ • <b>{}</b>
            </div>
        </div>
        """.format(cultivar),
        unsafe_allow_html=True,
    )

    # Action Bar Buttons
    top_col1, top_col2, top_col3 = st.columns([6, 2, 2])
    with top_col2:
        history_df = pd.DataFrame(st.session_state.history)
        csv_bytes = history_df.to_csv(index=False).encode("utf-8-sig")
        if st.download_button(
            label="📄 ကုသမှုမှတ်တမ်း ထုတ်ယူရန် (CSV)",
            data=csv_bytes,
            file_name="canopylens_treatment_report.csv",
            mime="text/csv",
            use_container_width=True,
        ):
            st.session_state.banner_message = (
                f"ကုသမှုမှတ်တမ်း CL-2026-0914 ကို စိုက်ခင်းကွက် ၇ ({st.session_state.selected_slot}) အတွက် CSV ထုတ်ယူပြီးပါပြီ။"
            )

    with top_col3:
        if st.button("🚜 ဆေးဖျန်းအဖွဲ့ တာဝန်ပေးရန်", type="primary", use_container_width=True):
            st.session_state.banner_message = (
                f"ဆေးဖျန်းအဖွဲ့ (ခ) အတွက် လုပ်ငန်းအမိန့် ပေးပို့ပြီးပါပြီ — {st.session_state.selected_slot} ({parcel_name})။"
            )

    if st.session_state.banner_message:
        b_col1, b_col2 = st.columns([11, 1])
        with b_col1:
            st.markdown(f'<div class="cl-banner">✅ {st.session_state.banner_message}</div>', unsafe_allow_html=True)
        with b_col2:
            if st.button("ပိတ်ရန်"):
                st.session_state.banner_message = None
                st.rerun()

    # -------------------------
    # RUN PREDICTION
    # -------------------------
    if uploaded_file is not None:
        specimen_img = Image.open(uploaded_file)
        specimen_title = f"ပြောင်းရွက်နမူနာ ({uploaded_file.name})"
    else:
        specimen_img = create_sample_leaf_image()
        specimen_title = "ပြောင်းရွက်နမူနာ #07-A (နမူနာပုံ)"

    pred_class, probs, inference_mode = predict_disease(specimen_img, model)
    meta = SEVERITY_META[pred_class]
    protocol = TREATMENT_PROTOCOLS[pred_class]
    confidence_pct = probs[pred_class] * 100.0

    if uploaded_file is not None:
        file_key = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("last_uploaded_key") != file_key:
            st.session_state.last_uploaded_key = file_key
            st.session_state.history.insert(
                0,
                {
                    "စစ်ဆေးချိန်": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "စိုက်ခင်းကွက်": parcel_name,
                    "ရောဂါအမည်": DISPLAY_NAMES[pred_class],
                    "ယုံကြည်မှု (%)": round(confidence_pct, 1),
                    "ရွေးချယ်ထားသော အချိန်ဇယား": st.session_state.selected_slot,
                },
            )

    # -------------------------
    # WORKBENCH GRID
    # -------------------------
    left_col, right_col = st.columns([5, 7], gap="large")

    with left_col:
        st.markdown('<div class="cl-card">', unsafe_allow_html=True)
        st.subheader(specimen_title)
        st.caption(f"{parcel_name} • {cultivar} • {inference_mode}")

        layer_choice = st.radio(
            "ပုံကြည့်ရှုမှု အလွှာ ရွေးချယ်ရန်",
            options=["မူရင်းပုံ", "ရောဂါကွက်ပြမြေပုံ"],
            horizontal=True,
            label_visibility="collapsed",
        )

        display_img = (
            draw_lesion_overlay(specimen_img, pred_class)
            if layer_choice == "ရောဂါကွက်ပြမြေပုံ"
            else specimen_img
        )
        st.image(display_img, use_container_width=True)

        lesion_pct = "0.0%" if pred_class == "Healthy" else ("21.6%" if pred_class == "Blight" else "14.2%")
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; padding-top:8px; border-top:1px solid #C4C5D7;">
                <span style="color:#434655; font-size:14px;">ရောဂါကူးစက်ဧရိယာ</span>
                <span class="cl-mono" style="color:{meta['color']}; font-weight:600;">{lesion_pct} မျက်နှာပြင်</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        t1, t2, t3 = st.columns(3)
        with t1:
            st.markdown(
                f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">ရိုက်ကူးချိန်</div><div class="cl-mono" style="font-weight:600;">{datetime.now().strftime("%I:%M %p")}</div></div>',
                unsafe_allow_html=True,
            )
        with t2:
            st.markdown(
                f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">စိုက်ခင်းအပူချိန်</div><div class="cl-mono" style="font-weight:600;">{temp_c:.1f} °C</div></div>',
                unsafe_allow_html=True,
            )
        with t3:
            st.markdown(
                f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">စိုထိုင်းဆ</div><div class="cl-mono" style="font-weight:600;">{humidity}% RH</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="cl-card">', unsafe_allow_html=True)
        st.subheader("ဖြစ်နိုင်ခြေရှိသော ရောဂါများ")
        sorted_classes = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        for cls_key, prob_val in sorted_classes:
            is_top = cls_key == pred_class
            active_cls = "active" if is_top else ""
            score_color = "#0037B0" if is_top else "#434655"
            st.markdown(
                f"""
                <div class="cl-candidate-row {active_cls}">
                    <div>
                        <div style="font-weight:600; font-size:15px;">{DISPLAY_NAMES[cls_key]}</div>
                        <div style="font-size:13px; color:#434655; font-style:italic;">{SCIENTIFIC_NAMES[cls_key]}</div>
                    </div>
                    <div class="cl-mono" style="font-size:18px; font-weight:700; color:{score_color};">{prob_val*100:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        chart_df = pd.DataFrame(
            {
                "ရောဂါအမျိုးအစား": [DISPLAY_NAMES[k] for k in CLASS_NAMES],
                "ယုံကြည်မှု (%)": [round(probs[k] * 100, 1) for k in CLASS_NAMES],
            }
        )
        fig = px.bar(
            chart_df,
            x="ယုံကြည်မှု (%)",
            y="ရောဂါအမျိုးအစား",
            orientation="h",
            text="ယုံကြည်မှု (%)",
            color="ရောဂါအမျိုးအစား",
            color_discrete_sequence=["#006C4A", "#0037B0", "#7F2500"],
        )
        fig.update_layout(
            height=200,
            margin=dict(l=0, r=10, t=10, b=0),
            showlegend=False,
            xaxis_range=[0, 105],
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="cl-card">', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div>
                <span class="cl-pill" style="background:{meta['bg']}; color:{meta['color']};">⚠️ {meta['badge']}</span>
                <span class="cl-pill" style="background:#FFC9B7; color:#7F2500;">⏱️ {meta['urgency']}</span>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap; margin-top:8px;">
                <div style="flex:1; min-width:240px;">
                    <div class="cl-headline">{DISPLAY_NAMES[pred_class]}</div>
                    <p style="color:#434655; font-size:15px; line-height:1.6;">{meta['summary']}</p>
                </div>
                <div class="cl-metric-box" style="text-align:right; min-width:130px;">
                    <div style="font-size:12px; color:#434655;">AI ယုံကြည်မှုနှုန်း</div>
                    <div class="cl-mono" style="font-size:24px; font-weight:700; color:#0037B0;">{confidence_pct:.1f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("ထိခိုက်ဧရိယာ", meta["affected_area"])
        with m2:
            st.metric("ရောဂါဖြစ်ပွားနှုန်း", meta["incidence"])
        with m3:
            st.metric("ရိတ်သိမ်းမီ စောင့်ဆိုင်းရက်", meta["phi_days"])
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="cl-card">', unsafe_allow_html=True)
        st.subheader("ကုသမှု လုပ်ငန်းစဉ်")
        st.caption("ကုသမှုနည်းလမ်းကို ရွေးချယ်ပြီး စိုက်ခင်းလုပ်ငန်းစဉ်များကို စစ်ဆေးပါ။")

        tab_chem, tab_org, tab_cult = st.tabs(["🧪 ဓာတုဆေးဝါး", "🌿 သဘာဝနည်း", "🌱 စိုက်ပျိုးနည်းစနစ်"])

        with tab_chem:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(
                    f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">အသုံးပြုဆေး</div><div style="font-weight:600;">{protocol["chemical"]["agent"]}</div></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">ဆေးနှုန်းထား</div><div class="cl-mono" style="font-weight:600;">{protocol["chemical"]["rate"]}</div></div>',
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">FRAC အုပ်စု</div><div class="cl-mono" style="font-weight:600;">{protocol["chemical"]["group"]}</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("**စိုက်ခင်းအတွင်း လုပ်ဆောင်ရန်**")
            for idx, step_text in enumerate(protocol["chemical"]["steps"]):
                st.checkbox(step_text, value=(idx == 0), key=f"step_{pred_class}_{idx}")

        with tab_org:
            o1, o2, o3 = st.columns(3)
            with o1:
                st.markdown(
                    f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">အသုံးပြုပစ္စည်း</div><div style="font-weight:600;">{protocol["organic"]["agent"]}</div></div>',
                    unsafe_allow_html=True,
                )
            with o2:
                st.markdown(
                    f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">ဆေးနှုန်းထား</div><div class="cl-mono" style="font-weight:600;">{protocol["organic"]["rate"]}</div></div>',
                    unsafe_allow_html=True,
                )
            with o3:
                st.markdown(
                    f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">အသိအမှတ်ပြု</div><div style="font-weight:600;color:#006C4A;">{protocol["organic"]["cert"]}</div></div>',
                    unsafe_allow_html=True,
                )
            st.info(protocol["organic"]["desc"])

        with tab_cult:
            u1, u2 = st.columns(2)
            with u1:
                st.markdown(
                    f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">စိုက်ပျိုးရေးစီမံမှု</div><div style="font-weight:600;">{protocol["cultural"]["action"]}</div></div>',
                    unsafe_allow_html=True,
                )
            with u2:
                st.markdown(
                    f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">လေဝင်လေထွက် တိုးတက်မှု</div><div class="cl-mono" style="font-weight:600;color:#006C4A;">{protocol["cultural"]["airflow"]}</div></div>',
                    unsafe_allow_html=True,
                )
            st.info(protocol["cultural"]["desc"])
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="cl-card">', unsafe_allow_html=True)
        st.subheader("ဆေးဖျန်းရန် အချိန်ဇယား")
        st.caption("လေတိုက်နှုန်းနည်းသော (<12 km/h) အကောင်းဆုံးအချိန်ကို ရွေးချယ်ပါ။")

        slot_cols = st.columns(4)
        for idx, slot in enumerate(SPRAY_SLOTS):
            slot_label = f"{slot['day']} • {slot['time']}"
            is_selected = st.session_state.selected_slot == slot_label
            with slot_cols[idx]:
                btn_type = "primary" if is_selected else "secondary"
                if st.button(
                    f"{slot['day']}\n{slot['time']}\n({slot['note']})",
                    key=f"btn_{slot['id']}",
                    type=btn_type,
                    use_container_width=True,
                ):
                    st.session_state.selected_slot = slot_label
                    st.rerun()

        st.markdown(
            f"<div style='margin-top:10px; font-size:14px;'>ရွေးချယ်ထားသော အချိန်ဇယား: <b style='color:#0037B0;'>{st.session_state.selected_slot}</b></div>",
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="cl-card">', unsafe_allow_html=True)
        st.subheader("စစ်ဆေးမှု မှတ်တမ်း (Prediction History)")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
