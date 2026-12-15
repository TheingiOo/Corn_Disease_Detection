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
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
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
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Noto+Sans+Myanmar:wght@400;500;600;700&family=Noto+Serif+Myanmar:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

        :root {
            --primary: #0037B0;
            --primary-container: #1D4ED8;
            --secondary: #006C4A;
            --secondary-container: #82F5C1;
            --tertiary: #7F2500;
            --tertiary-container: #FFC9B7;
            --error: #BA1A1A;
            --error-container: #FFDAD6;
            --surface: #FAF8FF;
            --surface-low: #F3F2FE;
            --surface-card: #FFFFFF;
            --outline: #C4C5D7;
            --text-main: #1A1B23;
            --text-muted: #434655;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', 'Noto Sans Myanmar', sans-serif !important;
            color: var(--text-main);
        }

        .stApp {
            /* Full-page maize-field photographic background with a soft overlay
               to keep Burmese text and form controls readable. */
            background-image:
              linear-gradient(rgba(247, 250, 242, .82), rgba(247, 250, 242, .86)),
              url("https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=2400&q=85");
            background-size: cover;
            background-position: center center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }
        [data-testid="stHeader"] { background: rgba(0,0,0,0); }
        .block-container { max-width: 1450px; padding-top: 1.5rem; padding-bottom: 3rem; }
        .hero-banner {
            position: relative; overflow: hidden; min-height: 245px;
            border: 1px solid rgba(39, 92, 57, .16); border-radius: 22px;
            background: linear-gradient(115deg, rgba(255,255,255,.96), rgba(235,247,225,.92));
            box-shadow: 0 14px 38px rgba(31, 83, 49, .10);
            margin: 4px 0 24px; display: flex; align-items: center;
        }
        .field-art { position: absolute; inset: 0 0 0 auto; width: 62%; height: 100%; opacity: .98; }
        .hero-copy { position: relative; z-index: 1; padding: 30px 34px; max-width: 650px; }
        .hero-kicker { color: #39734a; letter-spacing: 2px; font-size: 11px; font-weight: 800; margin-bottom: 10px; }
        .hero-copy .cl-headline { font-size: clamp(23px, 3vw, 34px); color: #183e2b; margin: 0 0 10px; }
        .hero-subtitle { color: #52645a; font-size: 15px; line-height: 1.8; }
        .single-disease { padding: 20px; border: 1px solid #a8cbb1; background: linear-gradient(135deg, #f2fbf3, #ffffff); border-radius: 15px; }
        .single-score { color: #17643b; font-size: 28px; font-weight: 800; }

        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .cl-card {
            background: rgba(255, 255, 255, .94);
            border: 1px solid var(--outline);
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 16px;
            transition: transform 0.18s ease-out, box-shadow 0.18s ease-out, border-color 0.18s ease-out;
            animation: fadeSlideUp 0.25s ease-out;
        }

        .cl-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(0, 55, 176, 0.08);
            border-color: var(--primary);
        }

        .cl-header {
            background: var(--surface-card);
            border: 1px solid var(--outline);
            border-radius: 10px;
            padding: 16px 24px;
            margin-bottom: 18px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }

        .cl-brand-badge {
            background: var(--primary);
            color: #FFFFFF;
            padding: 4px 10px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 14px;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }

        .cl-mono {
            font-family: 'JetBrains Mono', monospace !important;
            font-variant-numeric: tabular-nums;
        }

        .cl-headline {
            font-family: 'Fraunces', 'Noto Serif Myanmar', 'Noto Sans Myanmar', serif !important;
            font-size: 28px;
            font-weight: 700;
            line-height: 1.3;
            margin: 8px 0;
            color: var(--text-main);
        }

        .cl-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            margin-right: 6px;
        }

        .cl-metric-box {
            background: var(--surface-low);
            border: 1px solid var(--outline);
            border-radius: 8px;
            padding: 12px 14px;
            transition: transform 0.15s ease, background-color 0.15s ease;
        }

        .cl-metric-box:hover {
            background: #EAE9FB;
            transform: translateY(-1px);
        }

        .cl-candidate-row {
            padding: 12px 14px;
            border-radius: 8px;
            border: 1px solid var(--outline);
            background: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 8px;
            transition: all 0.15s ease;
        }

        .cl-candidate-row.active {
            background: var(--surface-low);
            border: 1.5px solid var(--primary);
        }

        .cl-candidate-row:hover {
            border-color: var(--primary);
        }

        .cl-banner {
            background: var(--secondary-container);
            color: #004D35;
            border: 1px solid #25A475;
            border-radius: 8px;
            padding: 12px 18px;
            margin-bottom: 16px;
            font-weight: 600;
            animation: fadeSlideUp 0.2s ease-out;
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
    st.markdown(
        """
        <div class="hero-banner">
          <svg class="field-art" viewBox="0 0 1100 250" role="img" aria-label="စိမ်းလန်းသော ပြောင်းခင်း">
            <defs>
              <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stop-color="#d8f3e4"/><stop offset="1" stop-color="#f3f8df"/>
              </linearGradient>
              <linearGradient id="hill" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stop-color="#6eaa55"/><stop offset="1" stop-color="#174f35"/>
              </linearGradient>
            </defs>
            <rect width="1100" height="250" rx="22" fill="url(#sky)"/>
            <circle cx="930" cy="48" r="28" fill="#f7c85a"/>
            <path d="M0 142 Q180 78 360 142 T720 132 T1100 120 V250 H0Z" fill="#9acb78"/>
            <path d="M0 174 Q220 115 430 175 T850 160 T1100 158 V250 H0Z" fill="url(#hill)"/>
            <g stroke="#174f35" stroke-width="5" stroke-linecap="round" fill="none">
              <path d="M90 250 Q90 160 65 108 M90 205 Q35 168 20 145 M90 190 Q145 148 160 120"/>
              <path d="M250 250 Q250 145 225 88 M250 210 Q190 175 180 145 M250 190 Q305 145 325 105"/>
              <path d="M430 250 Q430 150 410 92 M430 208 Q365 170 350 138 M430 185 Q485 145 510 112"/>
              <path d="M650 250 Q650 142 630 82 M650 210 Q585 170 570 138 M650 188 Q710 145 730 105"/>
              <path d="M850 250 Q850 150 830 92 M850 210 Q790 170 775 138 M850 188 Q910 145 930 105"/>
              <path d="M1030 250 Q1030 160 1010 112 M1030 210 Q980 175 965 148 M1030 190 Q1070 155 1090 128"/>
            </g>
            <g fill="#3f8d4e">
              <path d="M65 108 Q20 70 12 112 Q48 133 65 108Z"/><path d="M160 120 Q183 76 205 103 Q192 132 160 120Z"/>
              <path d="M225 88 Q185 52 174 91 Q202 112 225 88Z"/><path d="M325 105 Q350 65 373 91 Q358 121 325 105Z"/>
              <path d="M410 92 Q375 54 360 94 Q387 114 410 92Z"/><path d="M510 112 Q535 72 557 98 Q543 128 510 112Z"/>
              <path d="M630 82 Q592 45 580 84 Q607 105 630 82Z"/><path d="M730 105 Q753 65 775 92 Q760 122 730 105Z"/>
              <path d="M830 92 Q795 54 780 94 Q807 114 830 92Z"/><path d="M930 105 Q955 65 978 92 Q963 122 930 105Z"/>
            </g>
            <path d="M0 230 Q270 190 540 230 T1100 220" fill="none" stroke="#c5df8b" stroke-width="5" opacity=".8"/>
          </svg>
          <div class="hero-copy">
            <div class="hero-kicker">CANOPYLENS · SMART FARMING</div>
            <div class="cl-headline">AI နည်းပညာဖြင့် ပြောင်းရောဂါ စစ်ဆေးခြင်း</div>
            <div class="hero-subtitle">ပြောင်းရွက်ပုံကို တင်ပြီး AI ဖြင့် ရောဂါအမျိုးအစားကို စစ်ဆေးနိုင်ပါသည်။</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Main-page inputs: only variety and leaf image are required.
    with st.container():
        st.subheader("စစ်ဆေးရန် အချက်အလက်များ")
        input_col1, input_col2 = st.columns([1, 1.5], gap="large")
        with input_col1:
            cultivar = st.selectbox(
                "ပြောင်းမျိုးအမည်",
                ["CP-888 ပြောင်းမျိုး", "Yezin Hybrid-10", "NK-621", "Pioneer P4546"],
            )
            st.caption("စိုက်ပျိုးထားသော ပြောင်းမျိုးကို ရွေးချယ်ပါ။")
        with input_col2:
            uploaded_file = st.file_uploader(
                "ပြောင်းရွက်ပုံ တင်ရန်",
                type=["jpg", "jpeg", "png"],
                help="JPG သို့မဟုတ် PNG ဖိုင်ကို ရွေးချယ်ပါ။",
            )
        run_col1, run_col2, run_col3 = st.columns([1, 2, 1])
        with run_col2:
            check_clicked = st.button(
                "🔍 စစ်ဆေးရန်",
                type="primary",
                use_container_width=True,
            )

    if check_clicked:
        if uploaded_file is None:
            st.warning("စစ်ဆေးရန် ပြောင်းရွက်ပုံကို ဦးစွာ တင်ပေးပါ။")
            st.stop()
        st.session_state["show_results"] = True
        st.session_state["analysis_image_bytes"] = uploaded_file.getvalue()
        st.session_state["analysis_image_name"] = uploaded_file.name
        st.session_state["analysis_image_size"] = uploaded_file.size
        st.session_state["analysis_cultivar"] = cultivar

    if not st.session_state.get("show_results", False):
        st.info("ပြောင်းမျိုးအမည်ရွေးချယ်ပြီး ပြောင်းရွက်ပုံတင်ကာ “စစ်ဆေးရန်” ကို နှိပ်ပါ။")
        return

    cultivar = st.session_state.get("analysis_cultivar", cultivar)
    image_bytes = st.session_state["analysis_image_bytes"]
    specimen_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    specimen_title = f"ပြောင်းရွက်နမူနာ ({st.session_state['analysis_image_name']})"
    model, active_model_path, model_error = resolve_model("")
    if active_model_path is not None:
        st.success(f"CNN Model ချိတ်ဆက်ပြီး: {active_model_path.name}")
    else:
        st.warning("CNN Model မတွေ့သေးပါ။ Demo Preview Mode ဖြင့် စစ်ဆေးနေပါသည်။")
        if model_error:
            st.caption(f"အသေးစိတ်: {model_error}")

    pred_class, probs, inference_mode = predict_disease(specimen_img, model)
    meta = SEVERITY_META[pred_class]
    protocol = TREATMENT_PROTOCOLS[pred_class]
    confidence_pct = probs[pred_class] * 100.0

    file_key = f"{st.session_state['analysis_image_name']}_{st.session_state['analysis_image_size']}"
    if st.session_state.get("last_uploaded_key") != file_key:
        st.session_state.last_uploaded_key = file_key
        st.session_state.history.insert(
            0,
            {
                "စစ်ဆေးချိန်": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "စိုက်ခင်းကွက်": cultivar,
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
        st.subheader(specimen_title)
        st.caption(f"ပြောင်းမျိုး: {cultivar} • {inference_mode}")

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

        st.markdown(
            f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">စစ်ဆေးချိန်</div><div class="cl-mono" style="font-weight:600;">{datetime.now().strftime("%I:%M %p")}</div></div>',
            unsafe_allow_html=True,
        )

        st.subheader("ဖြစ်နိုင်ဆုံး ရောဂါ")
        st.markdown(
            f"""
            <div class="cl-candidate-row active single-disease">
                <div>
                    <div style="font-weight:700; font-size:19px;">{DISPLAY_NAMES[pred_class]}</div>
                    <div style="font-size:14px; color:#52645a; font-style:italic;">{SCIENTIFIC_NAMES[pred_class]}</div>
                    <div style="font-size:13px; color:#52645a; margin-top:7px;">AI ခန့်မှန်းယုံကြည်မှု</div>
                </div>
                <div class="cl-mono single-score">{confidence_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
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

        st.subheader("စစ်ဆေးမှု မှတ်တမ်း (Prediction History)")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
