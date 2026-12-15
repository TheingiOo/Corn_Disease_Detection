from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

try:
    import tensorflow as tf
except ImportError:
    tf = None


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "corn_disease_model.keras"
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ["Healthy", "Blight", "Common_Rust"]
ACRES_TO_HECTARES = 0.40468564224
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
CULTIVARS = ["CP-888 ပြောင်းမျိုး", "Yezin Hybrid-10", "NK-621", "Pioneer P4546"]

DISEASE_INFO = {
    "Healthy": {
        "display_name": "ရောဂါလက္ခဏာမတွေ့ရသော ပြောင်းပင် (Healthy)",
        "scientific_name": "Zea mays (Healthy Tissue)",
        "badge": "ပုံမှန်အခြေအနေ (ကောင်းမွန်)",
        "summary": "တင်ထားသော ပြောင်းရွက်ပုံတွင် မှိုရောဂါလက္ခဏာ မတွေ့ရှိပါ။ ပုံမှန်စောင့်ကြည့်ထိန်းသိမ်းပါ။",
    },
    "Blight": {
        "display_name": "ပြောင်းရွက်ခြောက်ရောဂါ (Leaf Blight)",
        "scientific_name": "Exserohilum turcicum",
        "badge": "ပြင်းထန်မှု မြင့်မား",
        "summary": "Leaf Blight လက္ခဏာဖြစ်နိုင်သည့် အနာကွက်များ တွေ့ရှိနိုင်ပါသည်။ သီးနှံအတွက် မှတ်ပုံတင်ထားသော ဆေးနှင့် ဒေသခံစိုက်ပျိုးရေးပညာရှင်၏ အကြံပြုချက်ကို အတည်ပြုပါ။",
    },
    "Common_Rust": {
        "display_name": "ပြောင်းရွက်သံချေးရောဂါ (Common Rust)",
        "scientific_name": "Puccinia sorghi",
        "badge": "ပြင်းထန်မှု အလယ်အလတ်",
        "summary": "သံချေးရောဂါလက္ခဏာဖြစ်နိုင်သည့် အစက်အပြောက်များ တွေ့ရှိနိုင်ပါသည်။ သီးနှံအတွက် မှတ်ပုံတင်ထားသော ဆေးနှင့် ဒေသခံစိုက်ပျိုးရေးပညာရှင်၏ အကြံပြုချက်ကို အတည်ပြုပါ။",
    },
}

TREATMENT_INFO = {
    "Healthy": {
        "chemical_agent": "ဓာတုဆေးဝါး အသုံးပြုရန် မလိုအပ်ပါ",
        "chemical_rate": "0.0 L/ha",
        "chemical_steps": ["လက်ရှိတွင် မှိုသတ်ဆေးဖျန်းရန် မလိုအပ်ပါ။", "၇ ရက်တစ်ကြိမ် စိုက်ခင်းကို ပုံမှန်စစ်ဆေးပါ။"],
        "organic_agent": "EM ဇီဝမြေဩဇာ / ပင်လယ်ရေမှော်အားဆေး",
        "organic_rate": "1.5 L/ha (ရေ 350 L)",
        "cultural": {
            "action": "ပေါင်းမြက်ရှင်းလင်းခြင်းနှင့် ရေသွင်းရေထုတ် ညှိနှိုင်းခြင်း",
            "airflow": "ပြောင်းတန်းကြားအကွာအဝေးကို ၂၅% ပိုကျယ်ထားပါ",
            "description": "စိုက်ခင်းတွင် ရေမဝပ်စေရန် ရေနုတ်မြောင်းများကို စစ်ဆေးပါ။",
        },
        "best_time": None,
        "action": "မှိုသတ်ဆေး မဖြန်းရန်။ ပုံမှန်စောင့်ကြည့်ထိန်းသိမ်းရန်။",
        "before": ["အရွက်နှင့် ပင်စည်များကို ပုံမှန်စစ်ဆေးပါ။", "ရေနုတ်မြောင်းနှင့် စိုက်ခင်းသန့်ရှင်းမှုကို စစ်ဆေးပါ။"],
        "during": ["ဓာတုမှိုသတ်ဆေး မလိုအပ်ပါ။"],
        "after": ["၇ ရက်တစ်ကြိမ် စိုက်ခင်းကို ပြန်လည်စစ်ဆေးပါ။"],
        "interval": "ဆေးပြန်ဖြန်းရန် မလိုအပ်ပါ။ ၇ ရက်တစ်ကြိမ် စောင့်ကြည့်ပါ။",
        "samples": [],
    },
    "Blight": {
        "chemical_agent": "Azoxystrobin + Propiconazole",
        "chemical_rate": "1.0 L/ha (ရေ 350 L)",
        "chemical_steps": ["အရွက်များပေါ် ဆေးရည်ညီညာစွာ ထိတွေ့စေပါ။", "အပူချိန်မြင့်ချိန်တွင် မဖျန်းပါနှင့်။", "၁၀ ရက်အကြာတွင် ရောဂါအခြေအနေကို ပြန်စစ်ပါ။"],
        "organic_agent": "Trichoderma viride ဇီဝမှိုဆေး",
        "organic_rate": "2.5 kg/ha (ရေ 400 L)",
        "cultural": {
            "action": "ရောဂါရအောက်ခြေအရွက်များ ရှင်းလင်းခြင်း",
            "airflow": "ပြောင်းတန်းကြားအကွာအဝေးကို ၃၅% ပိုကျယ်ထားပါ",
            "description": "ရောဂါရအရွက်များကို ဖယ်ရှား၍ စိုထိုင်းဆကို လျှော့ချပါ။",
        },
        "best_time": "မနက် 06:00–09:00၊ အရွက်ပေါ်နှင်းခြောက်ပြီးနောက်၊ လေငြိမ်ပြီး မိုးရွာရန်မရှိသည့်အချိန်။",
        "action": "Leaf Blight အတွက် မှတ်ပုံတင်ထားသော သင့်လျော်သည့် မှိုသတ်ဆေးကိုသာ ဆေးအညွှန်းအတိုင်း အသုံးပြုပါ။",
        "before": ["ရောဂါလက္ခဏာရှိသော အရွက်များနှင့် စိုက်ခင်းအခြေအနေကို စစ်ဆေးပါ။", "မိုးရွာနိုင်ခြေ၊ လေတိုက်နှုန်းနှင့် အရွက်ခြောက်သွေ့မှုကို စစ်ဆေးပါ။", "ဆေးဘူးအညွှန်းပါ နှုန်းထား၊ PPE နှင့် ရိတ်သိမ်းမီစောင့်ဆိုင်းရမည့်ကာလကို အတည်ပြုပါ။"],
        "during": ["ဆေးရည်ကို အရွက်မျက်နှာပြင်ပေါ် ညီညာစွာ ထိတွေ့စေရန် ဖျန်းပါ။", "လေပြင်းခြင်း၊ အပူချိန်မြင့်ခြင်းနှင့် မိုးရွာနိုင်ခြေရှိခြင်းတို့တွင် မဖျန်းပါနှင့်။", "လက်အိတ်၊ မျက်နှာကာနှင့် အကာအကွယ်အဝတ်အစား ဝတ်ဆင်ပါ။"],
        "after": ["ဖျန်းကိရိယာကို သန့်ရှင်းပြီး ကျန်ဆေးရည်ကို အညွှန်းအတိုင်း စွန့်ပစ်ပါ။", "အညွှန်းပါ ပြန်ဝင်ခွင့်ကာလမပြည့်မီ လူနှင့်တိရစ္ဆာန်များကို စိုက်ခင်းထဲ မဝင်စေပါနှင့်။", "၁၀ ရက်ခန့်အကြာတွင် ရောဂါအခြေအနေကို ပြန်စစ်ပါ။"],
        "interval": "ပြန်လည်ဖြန်းရန်ကာလကို ဆေးဘူးအညွှန်းနှင့် ဒေသခံစိုက်ပျိုးရေးပညာရှင်၏ အကြံပြုချက်အတိုင်း သတ်မှတ်ပါ။",
        "samples": [
            {"type": "ဓာတုဆေးပုံစံ", "name": "AZOXYSTROBIN + PROPICONAZOLE", "color": "#2E7D52"},
            {"type": "ဇီဝဆေးပုံစံ", "name": "TRICHODERMA BIOFUNGICIDE", "color": "#25805B"},
        ],
    },
    "Common_Rust": {
        "chemical_agent": "Mancozeb 80% WP သို့မဟုတ် Trifloxystrobin",
        "chemical_rate": "2.0 kg/ha (ရေ 350 L)",
        "chemical_steps": ["အရွက်အပေါ်နှင့် အောက်မျက်နှာပြင်နှစ်ဖက်လုံးကို ဖုံးလွှမ်းစေပါ။", "လေပြင်းချိန်နှင့် မိုးရွာနိုင်ချိန်တွင် မဖျန်းပါနှင့်။", "၇–၁၀ ရက်အတွင်း ရောဂါပြန့်ပွားမှုကို ပြန်စစ်ပါ။"],
        "organic_agent": "Neem Oil (တမာပိုးသတ်ဆေး) + ဇီဝဆာလဖာ",
        "organic_rate": "2.0 L/ha (ရေ 350 L)",
        "cultural": {
            "action": "ရောဂါဒဏ်ခံနိုင်ရည်ရှိသော မျိုးစေ့ရွေးချယ်ခြင်းနှင့် ပင်ကြားညှိခြင်း",
            "airflow": "ပြောင်းတန်းကြားအကွာအဝေးကို ၂၀% ပိုကျယ်ထားပါ",
            "description": "စိုက်ခင်းစိုထိုင်းဆ မလွန်ကဲစေရန် ညနေပိုင်းရေဖျန်းခြင်းကို ရှောင်ပါ။",
        },
        "best_time": "မနက် 06:00–09:00၊ အရွက်ပေါ်နှင်းခြောက်ပြီးနောက်၊ လေငြိမ်ပြီး မိုးရွာရန်မရှိသည့်အချိန်။",
        "action": "Common Rust အတွက် မှတ်ပုံတင်ထားသော သင့်လျော်သည့် မှိုသတ်ဆေးကိုသာ ဆေးအညွှန်းအတိုင်း အသုံးပြုပါ။",
        "before": ["အရွက်အပေါ်နှင့် အောက်မျက်နှာပြင်ရှိ သံချေးရောင်အဖုများကို စစ်ဆေးပါ။", "လေတိုက်နှုန်းနည်းပြီး မိုးရွာရန်မရှိသော အချိန်ကို ရွေးပါ။", "ဆေးဘူးအညွှန်းပါ နှုန်းထား၊ PPE နှင့် ရိတ်သိမ်းမီစောင့်ဆိုင်းရမည့်ကာလကို စစ်ဆေးပါ။"],
        "during": ["အရွက်အပေါ်နှင့် အောက်မျက်နှာပြင်နှစ်ဖက်လုံးသို့ ဆေးရည်ညီညာစွာရောက်စေပါ။", "လေပြင်းချိန်နှင့် မိုးရွာနိုင်ချိန်တွင် မဖျန်းပါနှင့်။", "ဆေးဘူးအညွှန်းပါ အကာအကွယ်ပစ္စည်းများကို အသုံးပြုပါ။"],
        "after": ["ဖျန်းကိရိယာကို သန့်ရှင်းပြီး ကျန်ဆေးရည်ကို အညွှန်းအတိုင်း စွန့်ပစ်ပါ။", "အညွှန်းပါ ပြန်ဝင်ခွင့်ကာလမပြည့်မီ စိုက်ခင်းထဲ မဝင်ပါနှင့်။", "၇–၁၀ ရက်အတွင်း ရောဂါပြန့်ပွားမှုကို ပြန်စစ်ပါ။"],
        "interval": "ပြန်လည်ဖြန်းရန်ကာလကို ဆေးဘူးအညွှန်းအတိုင်းသာ သတ်မှတ်ပါ။",
        "samples": [
            {"type": "ဓာတုဆေးပုံစံ", "name": "MANCOZEB 80% WP", "color": "#AD7020"},
            {"type": "သဘာဝနည်း ဆေးပုံစံ", "name": "NEEM OIL + BIO-SULFUR", "color": "#25805B"},
        ],
    },
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if tf is None:
        raise RuntimeError("TensorFlow is required. Install project requirements first.")
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Model file was not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    if model.input_shape[1:] != (224, 224, 3) or model.output_shape[-1] != len(CLASS_NAMES):
        raise RuntimeError(
            f"Unexpected model shape: input={model.input_shape}, output={model.output_shape}"
        )
    app.state.model = model
    yield


app = FastAPI(
    title="CanopyLens Corn Disease API",
    description="Image inference and spray-amount estimates for the CanopyLens mobile app.",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": getattr(app.state, "model", None) is not None}


@app.post("/predict")
def predict(
    image: UploadFile = File(...),
    acres: float = Form(..., gt=0, le=100000),
    cultivar: str = Form(...),
):
    if cultivar not in CULTIVARS:
        raise HTTPException(status_code=422, detail="Choose a supported corn variety.")

    image_bytes = image.file.read(MAX_IMAGE_BYTES + 1)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    try:
        with Image.open(BytesIO(image_bytes)) as uploaded_image:
            if uploaded_image.width * uploaded_image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions are too large.")
            uploaded_image.load()
            resized = uploaded_image.convert("RGB").resize(IMAGE_SIZE)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Upload a valid JPG or PNG image.") from exc

    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    predictions = np.asarray(
        app.state.model.predict(np.expand_dims(image_array, axis=0), verbose=0)[0],
        dtype=np.float64,
    )
    if predictions.shape != (len(CLASS_NAMES),) or not np.isfinite(predictions).all():
        raise HTTPException(status_code=500, detail="The model returned invalid predictions.")
    if not np.isclose(np.sum(predictions), 1.0, atol=1e-2) or np.any(predictions < 0):
        logits = predictions - np.max(predictions)
        exponentials = np.exp(logits)
        predictions = exponentials / np.sum(exponentials)

    class_index = int(np.argmax(predictions))
    disease_key = CLASS_NAMES[class_index]
    disease = DISEASE_INFO[disease_key]
    treatment = TREATMENT_INFO[disease_key]
    hectares = acres * ACRES_TO_HECTARES
    if disease_key == "Blight":
        product_amount = hectares * 1.0
        product_unit = "L"
        water_liters = hectares * 350
        no_spray = False
    elif disease_key == "Common_Rust":
        product_amount = hectares * 2.0
        product_unit = "kg"
        water_liters = hectares * 350
        no_spray = False
    else:
        product_amount = 0.0
        product_unit = None
        water_liters = 0.0
        no_spray = True

    return {
        "disease_key": disease_key,
        "cultivar": cultivar,
        "display_name": disease["display_name"],
        "scientific_name": disease["scientific_name"],
        "badge": disease["badge"],
        "summary": disease["summary"],
        "confidence": float(predictions[class_index]),
        "probabilities": {
            CLASS_NAMES[index]: float(probability)
            for index, probability in enumerate(predictions)
        },
        "application": {
            "no_spray": no_spray,
            "acres": acres,
            "hectares": hectares,
            "chemical_agent": treatment["chemical_agent"],
            "chemical_rate": treatment["chemical_rate"],
            "product_amount": product_amount,
            "product_unit": product_unit,
            "water_liters": water_liters,
        },
        "chemical_steps": treatment["chemical_steps"],
        "organic": {
            "agent": treatment["organic_agent"],
            "rate": treatment["organic_rate"],
        },
        "cultural": treatment["cultural"],
        "sample_products": treatment["samples"],
        "spray_guidance": {
            "best_time": treatment["best_time"],
            "action": treatment["action"],
            "before": treatment["before"],
            "during": treatment["during"],
            "after": treatment["after"],
            "interval": treatment["interval"],
        },
        "safety_note": "ခန့်မှန်းပမာဏသည် app ထဲရှိ နှုန်းထားကို အခြေခံထားသည်။ အသုံးမပြုမီ သီးနှံအတွက် မှတ်ပုံတင်ထားမှုနှင့် ဆေးဘူးအညွှန်းကို အတည်ပြုပါ။",
    }
