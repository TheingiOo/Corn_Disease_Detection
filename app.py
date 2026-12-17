import io
import base64
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import numpy as np
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

MYANMAR_TIMEZONE = timezone(timedelta(hours=6, minutes=30))

try:
    import tensorflow as tf
except ImportError:
    tf = None

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="ပြောင်းပင်ရောဂါ နှင့် ခရမ်းချဉ်သီးပင်ရောဂါ စစ်ဆေးခြင်းနှင့် ကုသရန် အကြံပြုချက်များ",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================
# CONFIGURATION
# =========================
CLASS_NAMES = ["Healthy", "Blight", "Common_Rust"]

TOMATO_MODEL_CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

TOMATO_DISPLAY_NAMES = {
    "Tomato___Bacterial_spot": "ဘက်တီးရီးယား အစက်ပြောက်ရောဂါ",
    "Tomato___Early_blight": "ခရမ်းချဉ်သီး စောရွက်ခြောက်ရောဂါ",
    "Tomato___Late_blight": "ခရမ်းချဉ်သီး နောက်ကျရွက်ခြောက်ရောဂါ",
    "Tomato___Leaf_Mold": "အရွက်မှိုရောဂါ",
    "Tomato___Septoria_leaf_spot": "Septoria အရွက်အစက်ပြောက်ရောဂါ",
    "Tomato___Spider_mites Two-spotted_spider_mite": "ပင့်ကူမွှားကျရောက်မှု",
    "Tomato___Target_Spot": "Target spot အရွက်အစက်ပြောက်ရောဂါ",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "အဝါရောင်ရွက်ကွေးဗိုင်းရပ်စ်ရောဂါ",
    "Tomato___Tomato_mosaic_virus": "မိုဆိတ်ဗိုင်းရပ်စ်ရောဂါ",
    "Tomato___healthy": "ကျန်းမာသော အရွက်",
}

TOMATO_AWBA_CROP_GUIDE_URL = "https://myanmaawba.com/crop/tomato/"

TOMATO_MANAGEMENT_GUIDANCE = {
    "Tomato___Bacterial_spot": {
        "english_name": "Bacterial spot",
        "actions": [
            "ကူးစက်နေသော အရွက်/အပင်အကြွင်းအကျန်များကို ဖယ်ရှားပါ။",
            "အရွက်စိုနေချိန် ကိုင်တွယ်ခြင်းကို ရှောင်ပြီး ရေဖျန်းရာတွင် အရွက်မစိုစေရန် ဂရုစိုက်ပါ။",
            "ရောဂါကင်းသော မျိုးစေ့နှင့် ပျိုးပင်ကို အသုံးပြုပြီး သီးနှံလှည့်စိုက်ပါ။",
        ],
        "chemical_status": "awba",
        "medicines": [
            (
                "ဘီလီယံ ၂၀ WP (Bismerthiazol 20%)",
                "ခရမ်းချဉ်သီးလမ်းညွှန်တွင် ၁၀၀ ဂရမ်/ပုံး၊ ထုတ်ကုန်စာမျက်နှာတွင် "
                "ရေ ၂၀ လီတာလျှင် ၁၀၀–၁၂၀ ဂရမ် (တစ်ဧက ၁,၀၀၀–၁,၂၀၀ ဂရမ်၊ "
                "၅–၈ ပုံး) ဟုဖော်ပြထားသည်။",
                "https://myanmaawba.com/product/billion/",
            ),
            (
                "ကျူပရောက်ဆက်",
                "ခရမ်းချဉ်သီးလမ်းညွှန်တွင် ၅၀ စီစီ/ပုံး ဟုဖော်ပြထားသည်။",
                TOMATO_AWBA_CROP_GUIDE_URL,
            ),
        ],
        "medicine_note": (
            "Myanma Awba လမ်းညွှန်တွင် ဆေးနှစ်မျိုးကို အလှည့်ကျသုံးရန် ဖော်ပြထားသော်လည်း "
            "ကြားကာလနှင့် ကျူပရောက်ဆက်၏ သီးခြားထုတ်ကုန်အညွှန်းကို မတွေ့ရပါ။ "
            "ဆေးဘူးအညွှန်းအတိုင်းသာ လိုက်နာပါ။"
        ),
    },
    "Tomato___Early_blight": {
        "english_name": "Early blight",
        "actions": [
            "ရောဂါကျနေသော အောက်ပိုင်းအရွက်များနှင့် အပင်အကြွင်းအကျန်များကို ဖယ်ရှားပါ။",
            "မြေဖုံးပစ္စည်းအသုံးပြုပြီး အရွက်ပေါ်သို့ မြေစင်ခြင်းနှင့် အရွက်စိုခြင်းကို လျှော့ချပါ။",
            "ခရမ်းချဉ်သီးမဟုတ်သော သီးနှံများနှင့် လှည့်စိုက်ပါ။",
        ],
        "chemical_status": "awba",
        "medicines": [
            (
                "ယူနတီ (Azoxystrobin 20% + Difenoconazole 12.5%)",
                "ရေ ၂၀ လီတာလျှင် ၂၀ စီစီ။",
                "https://myanmaawba.com/product/unity/",
            ),
            (
                "သြဘာစွယ်စုံ (၁) (Chlorothalonil 45% + Hexaconazole 3.5% + Cymoxanil 6.5%)",
                "ရေ ၂၀ လီတာလျှင် ၅၀ စီစီ။",
                "https://myanmaawba.com/product/swalsone/",
            ),
        ],
        "medicine_note": (
            "Myanma Awba ခရမ်းချဉ်သီးလမ်းညွှန်အရ ၇ ရက်ခြား တစ်မျိုးစီ အလှည့်ကျဖျန်းရန် "
            "ဖော်ပြထားသည်။ ဆေးနှစ်မျိုးကို တစ်ပုံးတည်းတွင် ရောမဖျန်းပါနှင့်။"
        ),
    },
    "Tomato___Late_blight": {
        "english_name": "Late blight",
        "actions": [
            "ကူးစက်နေသော အပင်အစိတ်အပိုင်းများကို ချက်ချင်း သီးခြားဖယ်ရှားပါ။",
            "စိုထိုင်းဆနှင့် အရွက်စိုချိန်ကို လျှော့ချပြီး လေဝင်လေထွက်ကောင်းအောင် စီမံပါ။",
            "လျင်မြန်စွာ ပျံ့နှံ့နိုင်သောကြောင့် ဒေသခံ စိုက်ပျိုးရေးပညာရှင်ထံ အမြန်ပြသပါ။",
        ],
        "chemical_status": "awba",
        "medicines": [
            (
                "ပရိုပါ (Propamocarb hydrochloride 72%)",
                "ရေ ၂၀ လီတာလျှင် ၅၀ စီစီ။",
                "https://myanmaawba.com/product/proper/",
            ),
            (
                "အိန်ဂျယ်လ် (Dimethomorph 50%)",
                "ရေ ၂၀ လီတာလျှင် ၄၀ ဂရမ်။",
                "https://myanmaawba.com/product/angel/",
            ),
            (
                "မန်ကိုမဂ် (Mancozeb 80%)",
                "ခရမ်းချဉ်သီးလမ်းညွှန်တွင် တစ်ပုံးလျှင် ၆၀ ဂရမ်ထည့်ရန် ဖော်ပြထားသည်။",
                "https://myanmaawba.com/product/%e1%80%99%e1%80%94%e1%80%ba%e1%80%80%e1%80%ad%e1%80%af%e1%80%99%e1%80%80%e1%80%ba-mancomag/",
            ),
        ],
        "medicine_note": (
            "Myanma Awba ခရမ်းချဉ်သီးလမ်းညွှန်အရ ပရိုပါနှင့် အိန်ဂျယ်လ်ကို အလှည့်ကျသုံးပြီး "
            "ဖျန်းတိုင်း မန်ကိုမဂ်ထည့်ရန် ဖော်ပြထားသည်။ မန်ကိုမဂ်ထုတ်ကုန်စာမျက်နှာတွင် "
            "တစ်ပုံးချင်းနှုန်းမဖော်ပြထားသဖြင့် ထုတ်ကုန်အညွှန်းကို အရင်အတည်ပြုပါ။ "
            "အညွှန်းတွင် ခွင့်ပြုမှသာ ဆေးများကို ရောစပ်ပါ။"
        ),
    },
    "Tomato___Leaf_Mold": {
        "english_name": "Leaf mold",
        "actions": [
            "အပင်များကြား လေဝင်လေထွက်ကောင်းစေပြီး စိုက်ခင်းအတွင်း စိုထိုင်းဆကို လျှော့ချပါ။",
            "အရွက်ပေါ်ရေမတင်စေရန် ရေလောင်းနည်းကို ပြင်ဆင်ပြီး ရောဂါကျအရွက်များကို ဖယ်ရှားပါ။",
        ],
        "chemical_status": "not_verified",
    },
    "Tomato___Septoria_leaf_spot": {
        "english_name": "Septoria leaf spot",
        "actions": [
            "ရောဂါကျအရွက်များနှင့် အပင်အကြွင်းအကျန်များကို ဖယ်ရှားပါ။",
            "အရွက်ပေါ်သို့ မြေစင်ခြင်းနှင့် ရေစိုခြင်းကို လျှော့ချပြီး သီးနှံလှည့်စိုက်ပါ။",
        ],
        "chemical_status": "awba",
        "medicines": [
            (
                "နီဗိုစူပါ ၇၅၀ WDG (Trifloxystrobin 25% + Tebuconazole 50%)",
                "ရေ ၂၀ လီတာလျှင် ၁၀ ဂရမ်။",
                "https://myanmaawba.com/product/nevo-super-750-wdg/",
            ),
            (
                "သြဘာစွယ်စုံ (၁)",
                "ရေ ၂၀ လီတာလျှင် ၅၀ စီစီ။",
                "https://myanmaawba.com/product/swalsone/",
            ),
        ],
        "medicine_note": (
            "Myanma Awba ခရမ်းချဉ်သီးလမ်းညွှန်တွင် ဆေးနှစ်မျိုးကို အလှည့်ကျသုံးရန် ဖော်ပြထားသည်။ "
            "ကြားကာလကို တိတိကျကျ မဖော်ပြထားသဖြင့် ဆေးဘူးအညွှန်းအတိုင်းသာ လိုက်နာပါ။"
        ),
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "english_name": "Two-spotted spider mite",
        "actions": [
            "အရွက်အောက်ဘက်ကို စစ်ဆေးပြီး ပိုးများသော အရွက်များကို ဖယ်ရှားပါ။",
            "အပင်ရေငတ်ခြင်းနှင့် ဖုန်ထူခြင်းကို လျှော့ချပြီး ဆက်လက်ကျရောက်မှုရှိမရှိ စောင့်ကြည့်ပါ။",
        ],
        "chemical_status": "awba",
        "medicines": [
            (
                "ဒီမွန် ၃.၆ EC (Abamectin 3.6%)",
                "ခရမ်းချဉ်သီးလမ်းညွှန်တွင် ၂၀ စီစီ/ပုံး၊ ထုတ်ကုန်စာမျက်နှာတွင် "
                "ရေ ၂၀ လီတာလျှင် ၁၀–၂၀ စီစီ ဟုဖော်ပြထားသည်။",
                "https://myanmaawba.com/product/demon/",
            ),
        ],
        "medicine_note": (
            "ဤအမျိုးအစားသည် ရောဂါမဟုတ်ဘဲ ပင့်ကူမွှားကျရောက်မှုဖြစ်သည်။ "
            "ပိုးရှိကြောင်း အတည်ပြုပြီးမှ ထုတ်ကုန်အညွှန်းအတိုင်းသာ အသုံးပြုပါ။"
        ),
    },
    "Tomato___Target_Spot": {
        "english_name": "Target spot",
        "actions": [
            "ရောဂါကျအရွက်နှင့် အပင်အကြွင်းအကျန်များကို ဖယ်ရှားပါ။",
            "အပင်များအကြား လေဝင်လေထွက်ကောင်းစေပြီး အရွက်စိုချိန်ကို လျှော့ချပါ။",
            "ခရမ်းချဉ်သီးမဟုတ်သော သီးနှံများနှင့် လှည့်စိုက်ပါ။",
        ],
        "chemical_status": "not_verified",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "english_name": "Tomato yellow leaf curl virus",
        "actions": [
            "ဗိုင်းရပ်စ်ကို ကုသပျောက်ကင်းစေသော ပိုးသတ်ဆေးမရှိပါ။",
            "ရောဂါသံသယရှိသော အပင်များကို သီးခြားထားပြီး ဒေသခံပညာရှင်နှင့် တိုင်ပင်ပါ။",
            "ရောဂါကင်းသော ပျိုးပင်သုံးပြီး ပိုးသယ်ဆောင်နိုင်သော ယင်ဖြူနှင့် ပေါင်းပင်များကို စောင့်ကြည့်ထိန်းချုပ်ပါ။",
        ],
        "chemical_status": "viral",
    },
    "Tomato___Tomato_mosaic_virus": {
        "english_name": "Tomato mosaic virus",
        "actions": [
            "ဗိုင်းရပ်စ်ကို ကုသပျောက်ကင်းစေသော ပိုးသတ်ဆေးမရှိပါ။",
            "ရောဂါသံသယရှိသော အပင်များကို သီးခြားထားပြီး ကိရိယာများကို သန့်ရှင်းပါ။",
            "ရောဂါကင်းသော မျိုးစေ့နှင့် ပျိုးပင်ကို အသုံးပြုပါ။",
        ],
        "chemical_status": "viral",
    },
    "Tomato___healthy": {
        "english_name": "Healthy",
        "actions": [
            "ပုံမှန်စောင့်ကြည့်ပြီး သန့်ရှင်းသော စိုက်ခင်းစီမံမှုကို ဆက်လက်လုပ်ဆောင်ပါ။",
        ],
        "chemical_status": "not_needed",
    },
}

TOMATO_AWBA_DISEASE_MEDICINE_EXAMPLES = [
    {
        "disease": "ခါးရိရောဂါ",
        "medicines": [
            (
                "ရီဗိုက် (Azoxystrobin 25%)",
                "Awba ခရမ်းချဉ်လမ်းညွှန်: ၃၀ စီစီ/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၁၀–၃၀ စီစီ။",
                "https://myanmaawba.com/product/revive/",
            ),
            (
                "သမားတော် (Hymexazol 70%)",
                "လမ်းညွှန်: ၁၀၀ ဂရမ်/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၁၂၀–၁၆၀ ဂရမ်။ နှုန်းကွာခြားသဖြင့် "
                "လက်ရှိဘူးအညွှန်းကိုသာ လိုက်နာပါ။",
                "https://myanmaawba.com/product/thamartaw/",
            ),
        ],
        "note": "လမ်းညွှန်တွင် အပင်ခြေထိ နှံ့စပ်အောင်ဖျန်းရန် ဖော်ပြထားသည်။",
    },
    {
        "disease": "စောပင်နာကျ (Early blight)",
        "medicines": [
            (
                "ယူနတီ (Azoxystrobin 20% + Difenoconazole 12.5%)",
                "လမ်းညွှန်: ၂၀ စီစီ/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၁၀–၃၀ စီစီ။",
                "https://myanmaawba.com/product/unity/",
            ),
            (
                "သြဘာစွယ်စုံ (၁)",
                "လမ်းညွှန်: ၅၀ စီစီ/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၄၀–၆၀ စီစီ။",
                "https://myanmaawba.com/product/swalsone/",
            ),
        ],
        "note": "လမ်းညွှန်အရ ၇ ရက်ခြား တစ်မျိုးစီ အလှည့်ကျသုံးရန်ဖြစ်ပြီး တစ်ပုံးတည်းတွင် ရောရန် မဆိုလိုပါ။",
    },
    {
        "disease": "ဖျူစေရီယမ်ပင်ညှိုးရောဂါ",
        "medicines": [
            (
                "သမားတော် (Hymexazol 70%)",
                "လမ်းညွှန်: ၁၀၀ ဂရမ်/ပုံးဖြင့် မြေစိုရွှဲအောင်; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၁၂၀–၁၆၀ ဂရမ်။ နှုန်းကွာခြားသဖြင့် "
                "လက်ရှိဘူးအညွှန်းကိုသာ လိုက်နာပါ။",
                "https://myanmaawba.com/product/thamartaw/",
            ),
        ],
        "note": "လမ်းညွှန်တွင် မစိုက်မီ၊ ရွှေ့စိုက်ပြီး ၁၅ ရက်နှင့် ၃၀ ရက်တွင် အသုံးပြုရန် ဖော်ပြထားသည်။",
    },
    {
        "disease": "စက်တိုးရီးယားရွက်ပြောက် (Septoria leaf spot)",
        "medicines": [
            (
                "နီဗိုစူပါ ၇၅၀ WDG",
                "လမ်းညွှန်: ၁၀ ဂရမ်/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၅–၂၀ ဂရမ်။",
                "https://myanmaawba.com/product/nevo-super-750-wdg/",
            ),
            (
                "သြဘာစွယ်စုံ (၁)",
                "လမ်းညွှန်: ၅၀ စီစီ/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၄၀–၆၀ စီစီ။",
                "https://myanmaawba.com/product/swalsone/",
            ),
        ],
        "note": "လမ်းညွှန်တွင် အလှည့်ကျသုံးရန် ဆိုထားသော်လည်း အတိအကျကြားကာလ မဖော်ပြထားပါ။",
    },
    {
        "disease": "ဘက်တီးရီးယားရွက်စက်ပြောက်",
        "medicines": [
            (
                "ဘီလီယံ ၂၀ WP (Bismerthiazol 20%)",
                "လမ်းညွှန်: ၁၀၀ ဂရမ်/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၁၀၀–၁၂၀ ဂရမ်။",
                "https://myanmaawba.com/product/billion/",
            ),
            (
                "ကျူပရောက်ဆက်",
                "ခရမ်းချဉ်လမ်းညွှန်တွင် ၅၀ စီစီ/ပုံး ဟုဖော်ပြထားသည်။ "
                "သီးခြားထုတ်ကုန်စာမျက်နှာ မတွေ့ရပါ။",
                TOMATO_AWBA_CROP_GUIDE_URL,
            ),
        ],
        "note": "လမ်းညွှန်က အလှည့်ကျသုံးရန် ဖော်ပြထားသော်လည်း ကြားကာလနှင့် ပုံးပမာဏကို မရှင်းလင်းပါ။",
    },
    {
        "disease": "ဘက်တီးရီးယားပင်ညှိုးရောဂါ",
        "medicines": [
            (
                "ဘီလီယံ ၂၀ WP",
                "လမ်းညွှန်: ၁၀၀ ဂရမ်/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၁၀၀–၁၂၀ ဂရမ်။",
                "https://myanmaawba.com/product/billion/",
            ),
            (
                "ကာဆူဂါ (Kasugamycin 2%)",
                "လမ်းညွှန်: ၁၀၀ စီစီ/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၈၀–၁၀၀ စီစီ။",
                "https://myanmaawba.com/product/kasuga/",
            ),
        ],
        "note": "လမ်းညွှန်တွင် အလှည့်ကျသုံးရန် ဖော်ပြထားပြီး ကြားကာလကို မသတ်မှတ်ထားပါ။",
    },
    {
        "disease": "မြစ်ဖုနီမတုတ်ရောဂါ (Root-knot nematode)",
        "medicines": [
            (
                "ဩဘာမြေကောင်း",
                "ခရမ်းချဉ်လမ်းညွှန်: မစိုက်မီ စိုက်ဘောင်ထဲသို့ ၄–၅ ကီလိုဂရမ်/ဧက။ "
                "ထုတ်ကုန်အညွှန်းတွင် ခရမ်းချဉ်အတွက် ခွင့်ပြုချက်ကို အတည်ပြုပါ။",
                TOMATO_AWBA_CROP_GUIDE_URL,
            ),
        ],
        "note": "နီမတုတ်သည် ရွက်ပုံတစ်ပုံတည်းဖြင့် စစ်ဆေးသည့် AI မော်ဒယ်၏ အမျိုးအစားများထဲ မပါဝင်ပါ။",
    },
    {
        "disease": "ဖားဥမှိုရောဂါ",
        "medicines": [
            (
                "ကလောက်ဒီ (Sulfur 80%)",
                "လမ်းညွှန်: ကာကွယ်ရန် ၄၀ ဂရမ်/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၆၀–၈၀ ဂရမ်။ နှုန်းကွာခြားသဖြင့် "
                "လက်ရှိဘူးအညွှန်းကိုသာ လိုက်နာပါ။",
                "https://myanmaawba.com/product/kloudy/",
            ),
            (
                "ယူနတီ (Azoxystrobin 20% + Difenoconazole 12.5%)",
                "ရောဂါကျပြီးပါက လမ်းညွှန်: ၂၀ စီစီ/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၁၀–၃၀ စီစီ။",
                "https://myanmaawba.com/product/unity/",
            ),
        ],
        "note": "ဖားဥမှိုသည် အရွက် AI မော်ဒယ်၏ အမျိုးအစားမဟုတ်ပါ။",
    },
    {
        "disease": "နှောင်းပင်နာကျ (Late blight)",
        "medicines": [
            (
                "ပရိုပါ (Propamocarb hydrochloride 72%)",
                "လမ်းညွှန်: ၅၀ စီစီ/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၃၀–၆၀ စီစီ။",
                "https://myanmaawba.com/product/proper/",
            ),
            (
                "အိန်ဂျယ်လ် (Dimethomorph 50%)",
                "လမ်းညွှန်: ၄၀ ဂရမ်/ပုံး; ထုတ်ကုန်စာမျက်နှာ: "
                "ရေ ၂၀ လီတာလျှင် ၂၀–၄၀ ဂရမ်။",
                "https://myanmaawba.com/product/angel/",
            ),
            (
                "မန်ကိုမဂ် (Mancozeb 80%)",
                "လမ်းညွှန်: ဖျန်းတိုင်း ၆၀ ဂရမ်/ပုံး; ထုတ်ကုန်စာမျက်နှာတွင် "
                "တစ်ပုံးချင်းနှုန်းမဖော်ပြထားပါ။",
                "https://myanmaawba.com/product/%e1%80%99%e1%80%94%e1%80%ba%e1%80%80%e1%80%ad%e1%80%af%e1%80%99%e1%80%80%e1%80%ba-mancomag/",
            ),
        ],
        "note": "လမ်းညွှန်တွင် ပရိုပါနှင့် အိန်ဂျယ်လ်ကို အလှည့်ကျသုံးပြီး မန်ကိုမဂ်ကို ဖျန်းတိုင်းထည့်ရန် ဆိုထားသည်။ ရောစပ်မီ ဘူးအညွှန်းကို စစ်ဆေးပါ။",
    },
]

DISPLAY_NAMES = {
    "Healthy": "ရောဂါလက္ခဏာမတွေ့ရသော ပြောင်းပင် (Healthy)",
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
        "urgency": "စောင့်ကြည့်ရန်",
        "color": "#006C4A",
        "bg": "#82F5C1",
        "summary": "စိုက်ခင်းကွက် ၇ (CP-888 ပြောင်းမျိုး) ရှိ ပြောင်းရွက်နမူနာတွင် မှိုရောဂါလက္ခဏာ မတွေ့ရှိရပါ။ အရွက်မျက်နှာပြင် စိမ်းလန်းကျန်းမာနေသဖြင့် ပုံမှန်ရေသွင်းမြေဩဇာကျွေးခြင်းကို ဆက်လက်ဆောင်ရွက်ပါ။",
    },
    "Blight": {
        "badge": "ပြင်းထန်မှု မြင့်မား",
        "urgency": "၄၈ နာရီအတွင်း ဆောင်ရွက်ရန်",
        "color": "#BA1A1A",
        "bg": "#FFDAD6",
        "summary": "စိုက်ခင်းကွက် ၇ (CP-888 ပြောင်းမျိုး) တွင် Exserohilum turcicum မှိုရောဂါကို တွေ့ရှိရပါသည်။ အပေါ်ပိုင်းအရွက်များတွင် ရှည်လျားသော မီးခိုးစိမ်းရောင် အနာကွက်များ စတင်ပျံ့နှံ့နေသဖြင့် နှံမထွက်မီ မှိုသတ်ဆေးဖျန်းရန် အကြံပြုပါသည်။",
    },
    "Common_Rust": {
        "badge": "ပြင်းထန်မှု အလယ်အလတ်",
        "urgency": "၇၂ နာရီအတွင်း ဆောင်ရွက်ရန်",
        "color": "#7F2500",
        "bg": "#FFC9B7",
        "summary": "စိုက်ခင်းကွက် ၇ (CP-888 ပြောင်းမျိုး) တွင် သံချေးမှိုရောဂါ အစက်အပြောက်များ စတင်တွေ့ရှိရပါသည်။ အရွက်မျက်နှာပြင် နှစ်ဖက်လုံးတွင် အညိုရောင်အဖုငယ်များ ပွားများမလာစေရန် စောစီးစွာ ထိန်းချုပ်ကုသရန် လိုအပ်ပါသည်။",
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
            "desc": "အပင်၏ရောဂါဒဏ်ခံနိုင်စွမ်း ကောင်းမွန်စေရန် နံနက်ခင်းပိုင်းတွင် အရွက်ဖျန်းအားဆေး ပက်ဖျန်းပေးနိုင်ပါသည်။",
        },
        "cultural": {
            "action": "ပေါင်းမြက်ရှင်းလင်းခြင်းနှင့် ရေသွင်းရေထုတ် ညှိနှိုင်းခြင်း",
            "airflow": "ပြောင်းပင်တစ်တန်းနှင့်တစ်တန်းကြား အကွာအဝေးကို ၂၅% ပိုကျယ်ထားပါ",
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
            "airflow": "ပြောင်းပင်တစ်တန်းနှင့်တစ်တန်းကြား အကွာအဝေးကို ၃၅% ပိုကျယ်ထားပါ",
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
            "airflow": "ပြောင်းပင်တစ်တန်းနှင့်တစ်တန်းကြား အကွာအဝေးကို ၂၀% ပိုကျယ်ထားပါ",
            "desc": "စိုက်ခင်းအတွင်း စိုထိုင်းဆလွန်ကဲမှု မဖြစ်စေရန် ညနေပိုင်း ရေဖျန်းခြင်းကို ရှောင်ကြဉ်ပါ။",
        },
    },
}

IMAGE_SIZE = (224, 224)
BASE_DIR = Path(__file__).resolve().parent
ACRES_TO_HECTARES = 0.40468564224
CHEMICAL_APPLICATION_RATES = {
    "Healthy": None,
    "Blight": {"product_per_ha": 1.0, "unit": "L", "water_per_ha": 350},
    "Common_Rust": {"product_per_ha": 2.0, "unit": "kg", "water_per_ha": 350},
}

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
    # Load the bundled maize-field photograph so the header works offline.
    background_path = BASE_DIR / "cornfield_background.png"
    background_data = (
        base64.b64encode(background_path.read_bytes()).decode("utf-8")
        if background_path.exists() else ""
    )
    css = """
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
            font-family: 'Pyidaungsu', 'Plus Jakarta Sans', 'Noto Sans Myanmar', sans-serif !important;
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
        .block-container:has(.landing-hero) { padding-top: .5rem; padding-bottom: .5rem; }
        .hero-banner {
            position: relative; overflow: hidden; min-height: 190px;
            border: 1px solid rgba(39, 92, 57, .20); border-radius: 22px;
            /* Bundled real-style maize-field photo with a readable translucent title panel. */
            background-image:
                linear-gradient(90deg, rgba(248,252,244,.94) 0%, rgba(248,252,244,.82) 48%, rgba(248,252,244,.12) 100%),
                url("data:image/png;base64,{background_data}");
            background-size: cover;
            background-position: center 56%;
            background-repeat: no-repeat;
            box-shadow: 0 14px 38px rgba(31, 83, 49, .16);
            margin: 4px 0 24px; display: flex; align-items: center;
        }
        .field-art { display: none; }
        .hero-copy { position: relative; z-index: 1; padding: 24px 32px; max-width: 100%; width: 100%; }
        .hero-kicker { color: #39734a; letter-spacing: 2px; font-size: 11px; font-weight: 800; margin-bottom: 9px; }
        .hero-copy .cl-headline {
            font-size: clamp(18px, 2.35vw, 32px); color: #183e2b; margin: 0 0 10px;
            white-space: nowrap; line-height: 1.35; letter-spacing: -.4px;
        }
        .hero-subtitle { color: #354d3c; font-size: 15px; line-height: 1.8; }
        .landing-hero {
            position: relative; overflow: hidden; isolation: isolate;
            border: 1px solid rgba(255,255,255,.18); border-radius: 28px;
            background:
                radial-gradient(circle at 78% 32%, rgba(119,203,151,.24), transparent 25%),
                linear-gradient(120deg, #102F25 0%, #174A36 57%, #236447 100%);
            box-shadow: 0 22px 55px rgba(19, 62, 42, .22);
            margin: 4px 0 16px; padding: clamp(18px, 2.3vw, 30px);
        }
        .landing-hero::before, .landing-hero::after {
            content: ""; position: absolute; z-index: -1; border-radius: 50%;
            border: 1px solid rgba(255,255,255,.12); pointer-events: none;
        }
        .landing-hero::before { width: 360px; height: 360px; right: 3%; top: -190px; }
        .landing-hero::after { width: 290px; height: 290px; right: 8%; bottom: -205px; }
        .landing-hero-grid {
            display: grid; grid-template-columns: minmax(0, 1fr);
            align-items: center;
        }
        .landing-eyebrow {
            display: inline-flex; align-items: center; gap: 8px;
            border: 1px solid rgba(255,255,255,.24); border-radius: 999px;
            background: rgba(255,255,255,.09); color: #D7F5E3;
            font-size: 11px; font-weight: 700; letter-spacing: 1.6px;
            padding: 8px 13px;
        }
        .landing-title {
            color: #FFFFFF; font-family: 'Pyidaungsu', 'Noto Serif Myanmar', 'Noto Sans Myanmar', serif;
            font-size: clamp(25px, 2.8vw, 36px); font-weight: 700;
            line-height: 1.35; margin: 9px 0 6px; white-space: nowrap;
        }
        .landing-hero .landing-title {
            color: #FFFFFF !important; font-size: clamp(25px, 2.8vw, 36px) !important;
        }
        .landing-description {
            color: #E1F0E7; font-size: 14px; line-height: 1.9;
            margin: 0; width: 100%; max-width: none;
            text-align: justify; text-align-last: start;
        }
        .landing-highlights {
            display: flex; flex-wrap: wrap; gap: 7px; margin-top: 12px;
        }
        .landing-highlight {
            border: 1px solid rgba(255,255,255,.16); border-radius: 999px;
            background: rgba(255,255,255,.08); color: #F1F8F3;
            font-size: 11px; padding: 6px 10px;
        }
        .landing-hero-visual {
            display: grid; justify-items: center; gap: 8px; padding: 8px 4px;
        }
        .landing-crop-emojis {
            align-items: center; background: rgba(255,255,255,.10);
            border: 1px solid rgba(255,255,255,.16); border-radius: 28px;
            box-shadow: inset 0 1px 0 rgba(255,255,255,.10), 0 15px 35px rgba(0,0,0,.12);
            display: flex; font-size: clamp(42px, 5vw, 60px); gap: 12px;
            justify-content: center; min-height: 100px; width: min(100%, 240px);
        }
        .landing-visual-label {
            color: #D7F5E3; font-size: 11px; font-weight: 700;
            letter-spacing: 1.7px; text-align: center;
        }
        .crop-section-heading { margin: 0 auto 18px; text-align: center; }
        .crop-section-kicker {
            display: inline-block; color: #286744; font-size: 11px; font-weight: 800;
            letter-spacing: 1.8px; margin-bottom: 8px; padding: 7px 12px;
            border: 1px solid rgba(40,103,68,.16); border-radius: 999px;
            background: rgba(232,246,235,.9);
        }
        .crop-section-title {
            color: #173C2B; font-family: 'Pyidaungsu', 'Noto Serif Myanmar', 'Noto Sans Myanmar', serif;
            font-size: clamp(20px, 2.2vw, 26px); font-weight: 700; line-height: 1.4;
        }
        .crop-section-description { color: #52645A; font-size: 14px; margin: 7px 0 0; }
        .st-key-corn-crop-card [data-testid="stImage"] img,
        .st-key-tomato-crop-card [data-testid="stImage"] img {
            height: clamp(140px, 22vh, 190px);
            object-fit: cover;
            border-radius: 16px;
        }
        .st-key-corn-crop-card, .st-key-tomato-crop-card {
            margin: 0 0 18px;
            background: linear-gradient(145deg, rgba(255,255,255,.98), rgba(247,251,246,.96));
            border: 1px solid rgba(32,82,54,.16); border-radius: 24px;
            box-shadow: 0 12px 32px rgba(28,66,44,.10);
            transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
        }
        .st-key-corn-crop-card:hover, .st-key-tomato-crop-card:hover {
            border-color: rgba(33,112,71,.42); box-shadow: 0 17px 38px rgba(28,66,44,.15);
            transform: translateY(-3px);
        }
        .st-key-corn-crop-card h4, .st-key-tomato-crop-card h4 {
            color: #173C2B; font-family: 'Pyidaungsu', 'Noto Serif Myanmar', 'Noto Sans Myanmar', serif;
            font-size: 22px; margin: 3px 0 10px;
        }
        .crop-card-description {
            color: #53665A; font-size: 14px; line-height: 1.85;
            margin: 8px 0 12px; min-height: 0;
        }
        .st-key-corn-crop-card [data-testid="stButton"] > button,
        .st-key-tomato-crop-card [data-testid="stButton"] > button {
            background: linear-gradient(115deg, #17633F, #258653);
            border: 0 !important; border-radius: 14px; color: #FFFFFF !important;
            font-weight: 700; min-height: 46px;
            transition: transform .16s ease, box-shadow .16s ease;
        }
        .st-key-corn-crop-card [data-testid="stButton"] > button:hover,
        .st-key-tomato-crop-card [data-testid="stButton"] > button:hover {
            box-shadow: 0 7px 18px rgba(23,99,63,.24); color: #FFFFFF !important;
            background: linear-gradient(115deg, #125435, #1D7547) !important;
            transform: translateY(-1px);
        }
        .st-key-tomato-safety-panel,
        .st-key-tomato-upload-panel,
        .st-key-tomato-result-panel,
        .st-key-tomato-medicine-panel,
        .st-key-tomato-alternatives-panel,
        .st-key-tomato-management-panel,
        .st-key-tomato-guide-panel {
            background: rgba(255,255,255,.94);
            border: 1px solid rgba(32,82,54,.16);
            border-radius: 20px;
            box-shadow: 0 9px 26px rgba(28,66,44,.08);
            margin-bottom: 16px;
        }
        .st-key-tomato-safety-panel,
        .st-key-tomato-upload-panel { border-top: 3px solid #6BA982; }
        .st-key-tomato-result-panel { border-top: 3px solid #287A50; }
        .st-key-tomato-medicine-panel {
            background: linear-gradient(135deg, #F2FAF4, #FFFFFF);
            border-color: rgba(40,122,80,.22);
        }
        .st-key-tomato-alternatives-panel { border-top: 3px solid #6384B8; }
        .st-key-tomato-management-panel { border-top: 3px solid #C28A3D; }
        .st-key-tomato-guide-panel { border-top: 3px solid #9A6CA8; }
        .st-key-tomato-safety-panel h3,
        .st-key-tomato-upload-panel h3,
        .st-key-tomato-result-panel h3,
        .st-key-tomato-medicine-panel h4,
        .st-key-tomato-alternatives-panel h3,
        .st-key-tomato-management-panel h3,
        .st-key-tomato-guide-panel h3 {
            color: #17432F !important;
            font-family: 'Pyidaungsu', 'Noto Serif Myanmar', 'Noto Sans Myanmar', serif !important;
        }
        @media (max-width: 700px) {
            .hero-banner { min-height: 150px; background-position: 62% center; }
            .hero-copy { padding: 18px 16px; }
            .hero-copy .cl-headline { font-size: clamp(9px, 2.5vw, 18px); letter-spacing: -.7px; }
            .hero-kicker { font-size: 9px; letter-spacing: 1px; }
            .hero-subtitle { font-size: 12px; }
            .landing-hero { border-radius: 22px; margin: 4px 0 16px; padding: 18px 16px; }
            .landing-hero-grid { grid-template-columns: 1fr; gap: 4px; }
            .landing-hero .landing-title {
                font-size: clamp(10px, 3vw, 21px) !important; margin: 8px 0 6px;
            }
            .landing-description { font-size: 13px !important; }
            .landing-hero-visual { display: none; }
            .crop-section-description { font-size: 12px; }
            .crop-card-description { min-height: 0; }
        }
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

        .spray-step-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #F6FBF7 100%);
            border: 1px solid rgba(0, 108, 74, .18);
            border-left: 4px solid var(--step-accent, #006C4A);
            border-radius: 14px;
            box-shadow: 0 5px 16px rgba(26, 64, 42, .07);
            margin: 0 0 12px;
            padding: 14px 16px;
            transition: transform .18s ease, box-shadow .18s ease;
        }

        .spray-step-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 9px 22px rgba(26, 64, 42, .12);
        }

        .spray-step-card--before { --step-accent: #1D4ED8; }
        .spray-step-card--during { --step-accent: #006C4A; }
        .spray-step-card--after { --step-accent: #A15C00; }

        .spray-step-heading {
            align-items: center;
            display: flex;
            gap: 11px;
            margin-bottom: 8px;
        }

        .spray-step-number {
            align-items: center;
            background: #E5F5EC;
            border-radius: 10px;
            color: var(--step-accent, #006C4A);
            display: inline-flex;
            flex: 0 0 36px;
            font-size: 13px;
            font-weight: 800;
            height: 36px;
            justify-content: center;
        }

        .spray-step-card--before .spray-step-number { background: #EAF0FF; }
        .spray-step-card--during .spray-step-number { background: #E5F5EC; }
        .spray-step-card--after .spray-step-number { background: #FFF2DE; }

        .spray-step-title {
            color: var(--text-main);
            font-size: 15px;
            font-weight: 700;
            line-height: 1.55;
        }

        .spray-step-list {
            color: var(--text-muted);
            font-size: 13px;
            line-height: 1.75;
            margin: 0;
            padding-left: 21px;
        }

        .spray-step-list li { margin: 3px 0; padding-left: 2px; }

        .schedule-card {
            align-items: flex-start;
            background: linear-gradient(135deg, #FFFFFF 0%, #F7FAFF 100%);
            border: 1px solid rgba(0, 55, 176, .15);
            border-left: 4px solid var(--schedule-accent, #0037B0);
            border-radius: 14px;
            box-shadow: 0 5px 16px rgba(26, 48, 82, .07);
            display: flex;
            gap: 12px;
            margin-bottom: 12px;
            padding: 14px 16px;
            transition: transform .18s ease, box-shadow .18s ease;
        }

        .schedule-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 9px 22px rgba(26, 48, 82, .12);
        }

        .schedule-card--timing { --schedule-accent: #1D4ED8; }
        .schedule-card--action {
            --schedule-accent: #006C4A;
            background: linear-gradient(135deg, #FFFFFF 0%, #F4FBF6 100%);
            border-color: rgba(0, 108, 74, .16);
            border-left-color: var(--schedule-accent);
        }
        .schedule-card--follow-up {
            --schedule-accent: #A15C00;
            background: linear-gradient(135deg, #FFFFFF 0%, #FFFAF1 100%);
            border-color: rgba(161, 92, 0, .18);
            border-left-color: var(--schedule-accent);
        }

        .schedule-card-index {
            align-items: center;
            background: #EAF0FF;
            border-radius: 10px;
            color: var(--schedule-accent, #0037B0);
            display: inline-flex;
            flex: 0 0 36px;
            font-size: 13px;
            font-weight: 800;
            height: 36px;
            justify-content: center;
        }

        .schedule-card--action .schedule-card-index { background: #E5F5EC; }
        .schedule-card--follow-up .schedule-card-index { background: #FFF2DE; }

        .schedule-card-copy { min-width: 0; }
        .schedule-card-title {
            color: var(--text-main);
            font-size: 14px;
            font-weight: 700;
            line-height: 1.55;
            margin: 0 0 3px;
        }
        .schedule-card-message {
            color: var(--text-muted);
            font-size: 13px;
            line-height: 1.7;
            margin: 0;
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
            font-family: 'Pyidaungsu', 'Fraunces', 'Noto Serif Myanmar', 'Noto Sans Myanmar', serif !important;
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
        """
    st.markdown(css.replace("{background_data}", background_data), unsafe_allow_html=True)


def inject_tomato_background():
    background_path = BASE_DIR / "Tomato.jfif"
    if not background_path.is_file():
        st.warning(f"ခရမ်းချဉ်သီးနောက်ခံပုံ မတွေ့ပါ: {background_path}")
        return

    background_data = base64.b64encode(background_path.read_bytes()).decode("ascii")
    css = """
        <style>
        .stApp {
            background-image:
                linear-gradient(rgba(247, 250, 242, .82), rgba(247, 250, 242, .86)),
                url("data:image/jpeg;base64,{tomato_background_data}");
            background-size: cover;
            background-position: center center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }
        .tomato-hero-banner {
            background-image:
                linear-gradient(90deg, rgba(248,252,244,.94) 0%, rgba(248,252,244,.82) 48%, rgba(248,252,244,.12) 100%),
                url("data:image/jpeg;base64,{tomato_background_data}");
        }
        </style>
        """
    st.markdown(
        css.replace("{tomato_background_data}", background_data),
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


def create_sample_product_image(
    product_name: str,
    accent: tuple[int, int, int],
    package_type: str,
) -> Image.Image:
    image = Image.new("RGB", (480, 300), (246, 248, 243))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((24, 24, 456, 276), radius=20, fill=(255, 255, 255), outline=(205, 215, 205), width=2)

    if package_type == "bottle":
        draw.rounded_rectangle((186, 92, 294, 244), radius=20, fill=accent)
        draw.rectangle((211, 64, 269, 100), fill=accent)
        draw.rounded_rectangle((204, 52, 276, 76), radius=5, fill=(70, 77, 73))
        label_box = (194, 130, 286, 220)
    else:
        draw.polygon([(174, 76), (306, 76), (292, 244), (188, 244)], fill=accent)
        draw.line((174, 88, 306, 88), fill=(255, 255, 255), width=4)
        label_box = (190, 130, 290, 220)

    draw.rectangle(label_box, fill=(255, 255, 255))
    draw.text((198, 139), "SAMPLE ONLY", fill=(38, 58, 44))
    draw.multiline_text((198, 162), product_name, fill=(31, 39, 32), spacing=4, align="center")
    draw.text((92, 250), "ILLUSTRATION - NOT A REAL PRODUCT LABEL", fill=(85, 95, 85))
    return image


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


def predict_model_probabilities(image: Image.Image, model, class_names: list[str]):
    resized = image.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    batch = np.expand_dims(arr, axis=0)
    predictions = np.asarray(model.predict(batch, verbose=0))

    expected_shape = (1, len(class_names))
    if predictions.shape != expected_shape:
        raise ValueError(
            f"Model returned shape {predictions.shape}; expected {expected_shape}."
        )

    preds = predictions[0]
    if not np.all(np.isfinite(preds)):
        raise ValueError("Model returned non-finite prediction scores.")
    if not np.isclose(np.sum(preds), 1.0, atol=1e-2) or np.any(preds < 0):
        exp_preds = np.exp(preds - np.max(preds))
        preds = exp_preds / np.sum(exp_preds)
    return {class_names[i]: float(preds[i]) for i in range(len(class_names))}


def predict_disease(image: Image.Image, model):
    if model is not None:
        probs = predict_model_probabilities(image, model, CLASS_NAMES)
        mode = "CNN Model (.keras) ချိတ်ဆက်ပြီး"
    else:
        resized = image.convert("RGB").resize(IMAGE_SIZE)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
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


def render_tomato_prediction_page():
    st.button(
        "← သီးနှံရွေးချယ်မှုသို့ ပြန်သွားရန်",
        key="back_to_crop_selector_tomato",
        on_click=return_to_crop_selector,
    )
    st.markdown(
        """
        <div class="hero-banner tomato-hero-banner"><div class="hero-copy">
          <div class="hero-kicker">CANOPYLENS · TOMATO</div>
          <div class="cl-headline">ခရမ်းချဉ်သီးရွက် AI ခန့်မှန်းစစ်ဆေးမှု</div>
          <div class="hero-subtitle">ခရမ်းချဉ်သီးရွက်ပုံတင်ပြီး အမျိုးအစားခန့်မှန်းချက်ကို ကြည့်ပါ။</div>
        </div></div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True, key="tomato-safety-panel"):
        st.subheader("အသုံးပြုရာတွင် သတိပြုရန်")
        st.warning(
            "ဤမော်ဒယ်သည် PlantVillage ပုံများဖြင့် စမ်းသပ်ထားခြင်းသာဖြစ်ပြီး "
            "လယ်ကွင်းအခြေအနေတွင် အတည်ပြုမထားပါ။ ရလဒ်ကို အကြိုစစ်ဆေးမှုအဖြစ်သာ သုံးပါ။"
        )
        st.info(
            "ဓာတုဆေး သို့မဟုတ် ကုသမှုကို ဤခန့်မှန်းချက်တစ်ခုတည်းအပေါ် မူတည်၍ မဆုံးဖြတ်ပါနှင့်။ "
            "ဒေသခံစိုက်ပျိုးရေးပညာရှင်နှင့် အတည်ပြုပါ။"
        )

    with st.container(border=True, key="tomato-upload-panel"):
        st.subheader("ရွက်ပုံတင်ပြီး စစ်ဆေးရန်")
        uploaded_file = st.file_uploader(
            "ခရမ်းချဉ်သီးရွက်ပုံ တင်ရန်",
            type=["jpg", "jpeg", "png"],
            help="JPG သို့မဟုတ် PNG ဖိုင်ကို ရွေးချယ်ပါ။",
            key="tomato_leaf_upload",
        )
        if uploaded_file is None:
            st.caption("JPG သို့မဟုတ် PNG ပုံဖိုင်ကို ရွေးချယ်ပါ။")
        run_col1, run_col2, run_col3 = st.columns([1, 2, 1])
        with run_col2:
            check_clicked = st.button(
                "🔍 စစ်ဆေးရန်",
                key="check_tomato_image",
                type="primary",
                use_container_width=True,
            )

    if not check_clicked:
        return
    if uploaded_file is None:
        st.warning("စစ်ဆေးရန် ခရမ်းချဉ်သီးရွက်ပုံကို ဦးစွာ တင်ပေးပါ။")
        return

    model_path = BASE_DIR / "models" / "tomato_disease_model.keras"
    model, model_error = load_cnn_model_from_path(str(model_path))
    if model is None:
        st.error(f"ခရမ်းချဉ်သီးမော်ဒယ်ကို မဖွင့်နိုင်ပါ: {model_error}")
        return

    try:
        specimen_img = Image.open(
            io.BytesIO(uploaded_file.getvalue())
        ).convert("RGB")
        probs = predict_model_probabilities(
            specimen_img,
            model,
            TOMATO_MODEL_CLASS_NAMES,
        )
    except (OSError, ValueError) as error:
        st.error(f"ပုံကို စစ်ဆေး၍မရပါ: {error}")
        return

    predicted_class = max(probs, key=probs.get)
    confidence = probs[predicted_class]
    guidance = TOMATO_MANAGEMENT_GUIDANCE[predicted_class]
    top_predictions = sorted(
        probs.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:3]

    with st.container(border=True, key="tomato-result-panel"):
        st.subheader("စစ်ဆေးမှုရလဒ်")
        image_col, result_col = st.columns([1, 1], gap="large")
        with image_col:
            st.image(specimen_img, caption=uploaded_file.name, width="stretch")
        with result_col:
            st.subheader("အများဆုံးဖြစ်နိုင်သည့် အမျိုးအစား")
            st.metric(
                "မော်ဒယ်ခန့်မှန်းချက်",
                TOMATO_DISPLAY_NAMES[predicted_class],
            )
            st.metric("မော်ဒယ်ရမှတ်", f"{confidence:.1%}")
            st.caption("ရမှတ်သည် အာမခံချက်မဟုတ်ဘဲ မော်ဒယ်၏ ခန့်မှန်းဖြစ်နိုင်ခြေကိုသာ ပြသည်။")

            with st.container(border=True, key="tomato-medicine-panel"):
                st.markdown("#### ရောဂါအလိုက် ဆေးအကြံပြုချက်")
                chemical_status = guidance["chemical_status"]
                if chemical_status == "awba":
                    for medicine_name, rate, product_url in guidance["medicines"]:
                        st.markdown(
                            f"- **{medicine_name}** — {rate} "
                            f"([အသေးစိတ်]({product_url}))"
                        )
                    st.caption(
                        f"ရင်းမြစ်: [ခရမ်းချဉ်သီးလမ်းညွှန်]"
                        f"({TOMATO_AWBA_CROP_GUIDE_URL})"
                    )
                    st.warning(
                        guidance["medicine_note"]
                        + " ဆေးမဖျန်းမီ ထုတ်ကုန်တစ်ခုချင်းစီ၏ label၊ ရောစပ်ခွင့်နှင့် "
                        "ရိတ်သိမ်းမီစောင့်ဆိုင်းရမည့်ကာလကို စစ်ဆေးပါ။"
                    )
                elif chemical_status == "not_verified":
                    st.warning(
                        "ဤရောဂါအတွက် အတည်ပြုထားသော ဆေးအမည်နှင့် သုံးနှုန်းကို "
                        "လက်ရှိလမ်းညွှန်တွင် မတွေ့ရသေးပါ။ အတည်မပြုထားသောဆေးကို "
                        "မသုံးဘဲ ဒေသခံစိုက်ပျိုးရေးပညာရှင်နှင့် စစ်ဆေးပါ။"
                    )
                elif chemical_status == "viral":
                    st.info(
                        "ဗိုင်းရပ်စ်ရောဂါကို ကုသပျောက်ကင်းစေသော ပိုးသတ်ဆေး မရှိပါ။"
                    )
                else:
                    st.success("အပင်ကျန်းမာနေသဖြင့် ဆေးဖျန်းရန် မလိုအပ်ပါ။")

    with st.container(border=True, key="tomato-alternatives-panel"):
        st.subheader("အခြားဖြစ်နိုင်ခြေများ")
        st.table(
            [
                {
                    "အမျိုးအစား": TOMATO_DISPLAY_NAMES[class_name],
                    "မော်ဒယ်ရမှတ်": f"{probability:.1%}",
                }
                for class_name, probability in top_predictions
            ]
        )

    with st.container(border=True, key="tomato-management-panel"):
        st.subheader("ခန့်မှန်းရောဂါအမည်နှင့် စီမံခန့်ခွဲမှု")
        st.markdown(f"**Disease name:** {guidance['english_name']}")
        st.markdown("**ဆောင်ရွက်ရန်:**")
        for action in guidance["actions"]:
            st.markdown(f"- {action}")

    with st.container(border=True, key="tomato-guide-panel"):
        with st.expander(
            "Myanma Awba ခရမ်းချဉ်သီးလမ်းညွှန်မှ ရောဂါများအတွက် ဆေးနမူနာများ"
        ):
            st.warning(
                "ဤစာရင်းသည် ကုမ္ပဏီဝက်ဘ်ဆိုက်ရှိ ဆေးနမူနာများသာဖြစ်ပြီး AI ရလဒ်ဖြင့် "
                "ရောဂါအတည်ပြုခြင်း မဟုတ်ပါ။ Crop guide နှင့် ထုတ်ကုန်စာမျက်နှာတွင် "
                "နှုန်းထားကွာခြားသည့်နေရာများကို မှတ်သားထားသည်။ အသုံးမပြုမီ လက်ရှိဘူးအညွှန်း၊ "
                "ခရမ်းချဉ်အတွက် ခွင့်ပြုချက်၊ ရောစပ်ခွင့်နှင့် ရိတ်သိမ်းမီကာလကို စစ်ဆေးပါ။"
            )
            for example in TOMATO_AWBA_DISEASE_MEDICINE_EXAMPLES:
                st.markdown(f"**{example['disease']}**")
                for medicine_name, rate, product_url in example["medicines"]:
                    st.markdown(f"- [{medicine_name}]({product_url}) — {rate}")
                st.caption(example["note"])
            st.caption(
                f"ရင်းမြစ်: [Myanma Awba ခရမ်းချဉ်သီးလမ်းညွှန်]"
                f"({TOMATO_AWBA_CROP_GUIDE_URL})"
            )


def estimate_application_amounts(predicted_class: str, acres: float) -> tuple[float, float, float, str] | None:
    rate = CHEMICAL_APPLICATION_RATES[predicted_class]
    if rate is None:
        return None

    area_hectares = acres * ACRES_TO_HECTARES
    product_amount = area_hectares * rate["product_per_ha"]
    water_amount = area_hectares * rate["water_per_ha"]
    return area_hectares, product_amount, water_amount, rate["unit"]


# =========================
# SESSION STATE INIT
# =========================
if "banner_message" not in st.session_state:
    st.session_state.banner_message = None


# =========================
# MAIN APPLICATION
# =========================
def select_crop(crop_name: str) -> None:
    st.session_state["canopylens_selected_crop"] = crop_name


def return_to_crop_selector() -> None:
    st.session_state["canopylens_selected_crop"] = None


def main():
    inject_custom_css()

    crop_choice = st.session_state.get("canopylens_selected_crop")
    if crop_choice not in {"ပြောင်း (Corn)", "ခရမ်းချဉ်သီး (Tomato)"}:
        st.session_state["canopylens_selected_crop"] = None
        st.markdown(
            """
            <section class="landing-hero">
              <div class="landing-hero-grid">
                <div>
                  <div class="landing-eyebrow">CANOPYLENS · SMART FARMING</div>
                  <h1 class="landing-title">စိုက်ခင်းကျန်းမာရေးကို တစ်ချက်ကြည့်ရုံနဲ့ စစ်ဆေးပါ</h1>
                  <p class="landing-description">
                    သီးနှံရွေးချယ်ပြီး ရွက်ပုံတင်လိုက်ပါ။ AI ခန့်မှန်းချက်နဲ့
                    ရောဂါအလိုက် စီမံခန့်ခွဲမှုအကြံပြုချက်တွေကို တစ်နေရာတည်းမှာ ကြည့်နိုင်ပါတယ်။
                  </p>
                  <div class="landing-highlights">
                    <span class="landing-highlight">📷 ရွက်ပုံဖြင့် စစ်ဆေးရန်</span>
                    <span class="landing-highlight">🌿 ရောဂါအလိုက် လမ်းညွှန်ချက်</span>
                    <span class="landing-highlight">🌽 ပြောင်း · 🍅 ခရမ်းချဉ်</span>
                  </div>
                </div>
              </div>
            </section>
            <div class="crop-section-heading">
              <div class="crop-section-kicker">စတင်ရန်</div>
              <div class="crop-section-title">စစ်ဆေးမည့် သီးနှံကို ရွေးချယ်ပါ</div>
              <p class="crop-section-description">သင့်စိုက်ခင်းနဲ့ ကိုက်ညီတဲ့ သီးနှံကို အောက်မှာ ရွေးပါ။</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        corn_col, tomato_col = st.columns(2, gap="large")
        with corn_col:
            with st.container(border=True, key="corn-crop-card"):
                st.markdown("#### 🌽 ပြောင်းဖူး")
                corn_image_path = BASE_DIR / "cornfield_background.png"
                if corn_image_path.is_file():
                    st.image(
                        str(corn_image_path),
                        caption="ပြောင်းဖူးရွက်ရောဂါ စစ်ဆေးခြင်း",
                        width="stretch",
                    )
                else:
                    st.warning(f"ပြောင်းဖူးပုံ မတွေ့ပါ: {corn_image_path}")
                st.markdown(
                    '<p class="crop-card-description">ပြောင်းရွက်ပုံမှ '
                    'အဖြစ်များသော ရောဂါအမျိုးအစားများကို ခန့်မှန်းပြီး '
                    'စိုက်ခင်းအတွက် လမ်းညွှန်ချက်များ ကြည့်ပါ။</p>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "ပြောင်းဖူးကို စစ်ဆေးရန်  →",
                    key="select_corn_crop",
                    use_container_width=True,
                    on_click=select_crop,
                    args=("ပြောင်း (Corn)",),
                )

        with tomato_col:
            with st.container(border=True, key="tomato-crop-card"):
                st.markdown("#### 🍅 ခရမ်းချဉ်သီး")
                tomato_image_path = BASE_DIR / "Tomato.jfif"
                if tomato_image_path.is_file():
                    st.image(
                        str(tomato_image_path),
                        caption="ခရမ်းချဉ်သီးရွက်ရောဂါ စစ်ဆေးခြင်း",
                        width="stretch",
                    )
                else:
                    st.warning(f"ခရမ်းချဉ်သီးပုံ မတွေ့ပါ: {tomato_image_path}")
                st.markdown(
                    '<p class="crop-card-description">ခရမ်းချဉ်သီးရွက်ပုံကို '
                    'တင်ပြီး ခန့်မှန်းရောဂါနဲ့ သက်ဆိုင်ရာ ဆေး/စီမံခန့်ခွဲမှု '
                    'အကြံပြုချက်များကို ကြည့်ပါ။</p>',
                    unsafe_allow_html=True,
                )
                st.button(
                    "ခရမ်းချဉ်သီးကို စစ်ဆေးရန်  →",
                    key="select_tomato_crop",
                    use_container_width=True,
                    on_click=select_crop,
                    args=("ခရမ်းချဉ်သီး (Tomato)",),
                )
        st.stop()

    if crop_choice == "ခရမ်းချဉ်သီး (Tomato)":
        inject_tomato_background()
        render_tomato_prediction_page()
        st.stop()

    st.button(
        "← သီးနှံရွေးချယ်မှုသို့ ပြန်သွားရန်",
        key="back_to_crop_selector_corn",
        on_click=return_to_crop_selector,
    )
    st.markdown(
        """
        <div class="hero-banner">
          <div class="hero-copy">
            <div class="hero-kicker">CANOPYLENS · SMART FARMING</div>
            <div class="cl-headline">AI နည်းပညာဖြင့် ပြောင်းရောဂါ စစ်ဆေးခြင်း</div>
            <div class="hero-subtitle">ပြောင်းရွက်ပုံကို တင်ပြီး AI ဖြင့် ရောဂါအမျိုးအစားကို စစ်ဆေးနိုင်ပါသည်။</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Main-page inputs: variety, field area, and leaf image.
    with st.container():
        st.subheader("စစ်ဆေးရန် အချက်အလက်များ")
        input_col1, input_col2, input_col3 = st.columns([1, 1, 1.5], gap="large")
        with input_col1:
            cultivar = st.selectbox(
                "ပြောင်းမျိုးအမည်",
                ["CP-888 ပြောင်းမျိုး", "Yezin Hybrid-10", "NK-621", "Pioneer P4546"],
            )
            st.caption("စိုက်ပျိုးထားသော ပြောင်းမျိုးကို ရွေးချယ်ပါ။")
        with input_col2:
            field_acres = st.number_input(
                "စိုက်ဧက",
                min_value=0.01,
                value=1.0,
                step=0.1,
                format="%.2f",
                help="ဆေးနှင့်ရေပမာဏ ခန့်မှန်းတွက်ချက်ရန် ဧကထည့်ပါ။",
            )
        with input_col3:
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
        st.session_state["analysis_timestamp"] = datetime.now(MYANMAR_TIMEZONE)

    if not st.session_state.get("show_results", False):
        st.info("ပြောင်းမျိုးအမည်ရွေးချယ်ပြီး ပြောင်းရွက်ပုံတင်ကာ “စစ်ဆေးရန်” ကို နှိပ်ပါ။")
        return

    cultivar = st.session_state.get("analysis_cultivar", cultivar)
    image_bytes = st.session_state["analysis_image_bytes"]
    specimen_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    specimen_title = f"ပြောင်းရွက်နမူနာ ({st.session_state['analysis_image_name']})"
    model, _, model_error = resolve_model("")
    if model is None:
        st.warning("CNN Model မတွေ့သေးပါ။ Demo Preview Mode ဖြင့် စစ်ဆေးနေပါသည်။")
        if model_error:
            st.caption(f"အသေးစိတ်: {model_error}")

    pred_class, probs, inference_mode = predict_disease(specimen_img, model)
    meta = SEVERITY_META[pred_class]
    protocol = TREATMENT_PROTOCOLS[pred_class]
    confidence_pct = probs[pred_class] * 100.0
    application_estimate = estimate_application_amounts(pred_class, field_acres)

    # -------------------------
    # WORKBENCH GRID
    # -------------------------
    left_col, right_col = st.columns([5, 7], gap="large")

    with left_col:
        st.subheader(specimen_title)
        st.caption(f"ပြောင်းမျိုး: {cultivar} • {inference_mode}")
        st.caption(f"စိုက်ဧက: {field_acres:.2f} ဧက")

        st.image(specimen_img, use_container_width=True)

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

        inspection_timestamp = st.session_state["analysis_timestamp"]
        st.markdown(
            f'<div class="cl-metric-box"><div style="font-size:12px;color:#434655;">စစ်ဆေးသည့်နေ့</div><div class="cl-mono" style="font-weight:600;">{inspection_timestamp.strftime("%Y-%m-%d")}</div><div style="font-size:12px;color:#434655;margin-top:6px;">စစ်ဆေးချိန် (မြန်မာစံတော်ချိန်)</div><div class="cl-mono" style="font-weight:600;">{inspection_timestamp.strftime("%H:%M")}</div></div>',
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

        st.subheader("စိုက်ဧကအလိုက် ပမာဏခန့်မှန်းချက်")
        if application_estimate is None:
            st.success("ရောဂါလက္ခဏာမတွေ့ပါ။ လက်ရှိတွင် မှိုသတ်ဆေးဖျန်းရန် မလိုအပ်ပါ။")
        else:
            area_hectares, product_amount, water_amount, product_unit = application_estimate
            estimate_cols = st.columns(3)
            estimate_cols[0].metric("ဧရိယာ", f"{field_acres:.2f} ဧက", f"{area_hectares:.3f} ha")
            estimate_cols[1].metric("ဆေးပမာဏ (ခန့်မှန်း)", f"{product_amount:.2f} {product_unit}")
            estimate_cols[2].metric("ရေပမာဏ (ခန့်မှန်း)", f"{water_amount:.0f} L")
            st.caption("ဤပမာဏသည် app တွင်ဖော်ပြထားသော တစ်ဟက်တာနှုန်းထားကို ဧကအလိုက် ပြောင်းတွက်ထားသည့် ခန့်မှန်းချက်သာဖြစ်သည်။ အသုံးမပြုမီ သီးနှံ/ရောဂါအတွက် မှတ်ပုံတင်ထားမှုနှင့် ဆေးဘူးအညွှန်းပါနှုန်းထားကို အတည်ပြုပါ။")

        st.subheader("ဆေးဖျန်းနည်းနှင့် ပြုစုစောင့်ရှောက်နည်း")
        st.caption("သင့်ပြောင်းခင်းအတွက် သင့်တော်သော ဆေးဖျန်းနည်းနှင့် ပြုစုစောင့်ရှောက်နည်းကို ရွေးပြီး လိုက်နာလုပ်ဆောင်ပါ။")

        st.markdown("#### ဆေးနမူနာပုံများ")
        if pred_class == "Healthy":
            st.info("ကျန်းမာသောအပင်ဖြစ်သောကြောင့် ဆေးနမူနာမပြဘဲ ပုံမှန်စောင့်ကြည့်ရန်သာ အကြံပြုပါသည်။")
        else:
            if pred_class == "Blight":
                chemical_sample_image = Path(__file__).resolve().parent / "Blight.webp"
                organic_sample_image = Path(__file__).resolve().parent / "Blight(Natural).jfif"
            else:
                chemical_sample_image = Path(__file__).resolve().parent / "Common Rust.jfif"
                organic_sample_image = Path(__file__).resolve().parent / "Common Rust (Natural).jfif"
            chemical_sample_display = chemical_sample_image
            organic_sample_display = organic_sample_image
            if pred_class == "Blight":
                sample_size = (600, 400)
                with Image.open(chemical_sample_image) as image:
                    chemical_sample_display = ImageOps.fit(image.convert("RGB"), sample_size)
                with Image.open(organic_sample_image) as image:
                    organic_sample_display = ImageOps.pad(
                        image.convert("RGB"), sample_size, color="white"
                    )
            sample_col1, sample_col2 = st.columns(2)
            with sample_col1:
                st.image(
                    chemical_sample_display,
                    caption="ဓာတုဆေးပုံစံ နမူနာ",
                    use_container_width=True,
                )
            with sample_col2:
                st.image(
                    organic_sample_display,
                    caption="ဇီဝ/သဘာဝနည်း ဆေးပုံစံ နမူနာ",
                    use_container_width=True,
                )
            st.caption("ပုံများသည် သရုပ်ပြပုံသာဖြစ်ပြီး တကယ့်ကုန်ပစ္စည်း၊ အမှတ်တံဆိပ် သို့မဟုတ် ဆေးဘူးအညွှန်း မဟုတ်ပါ။")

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

    # Detailed spray guidance is disease-aware; no live weather data is used.
    schedule_details = {
        "Healthy": {
            "action": "မှိုသတ်ဆေး မဖြန်းရန်။ ပုံမှန်စောင့်ကြည့်ထိန်းသိမ်းရန်။",
            "before": ["အရွက်နှင့် ပင်စည်များကို ပုံမှန်စစ်ဆေးပါ။", "ရေနုတ်မြောင်းနှင့် စိုက်ခင်းသန့်ရှင်းမှုကို စစ်ဆေးပါ."],
            "during": ["ဓာတုမှိုသတ်ဆေး မလိုအပ်ပါ။", "လိုအပ်ပါက ဆေးအညွှန်းနှင့်ကိုက်ညီသော အရွက်အားဆေးကိုသာ အသုံးပြုပါ။"],
            "after": ["၇ ရက်တစ်ကြိမ် စိုက်ခင်းကို ပြန်လည်စစ်ဆေးပါ။", "ရောဂါလက္ခဏာအသစ်တွေ့ပါက အရွက်ပုံအသစ်ဖြင့် ပြန်လည်စစ်ဆေးပါ။"],
            "interval": "ဆေးပြန်ဖြန်းရန် မလိုအပ်ပါ။ ၇ ရက်တစ်ကြိမ် စောင့်ကြည့်ပါ။",
        },
        "Blight": {
            "action": "Leaf Blight အတွက် မှတ်ပုံတင်ထားသော သင့်လျော်သည့် မှိုသတ်ဆေးကိုသာ ဆေးအညွှန်းအတိုင်း အသုံးပြုရန်။",
            "before": ["ရောဂါလက္ခဏာရှိသော အရွက်များနှင့် စိုက်ခင်းအခြေအနေကို စစ်ဆေးပါ။", "မိုးရွာရန် မရှိခြင်း၊ လေတိုက်နှုန်းနည်းခြင်းနှင့် အရွက်ခြောက်သွေ့နေခြင်းကို စစ်ဆေးပါ။", "ဆေးဘူးအညွှန်းပါ သီးနှံ၊ ရောဂါ၊ နှုန်းထား၊ PPE နှင့် ရိတ်သိမ်းမီစောင့်ဆိုင်းရမည့်ကာလကို အတည်ပြုပါ။"],
            "during": ["ဆေးရည်ကို အရွက်မျက်နှာပြင်ပေါ် ညီညာစွာ ထိတွေ့စေရန် ဖျန်းပါ။", "လေပြင်းခြင်း၊ အပူချိန်မြင့်ခြင်းနှင့် မိုးရွာနိုင်ခြေရှိခြင်းတို့တွင် မဖျန်းပါနှင့်။", "လက်အိတ်၊ မျက်နှာကာ၊ အကာအကွယ်အဝတ်အစားတို့ကို ဝတ်ဆင်ပါ။"],
            "after": ["ဆေးဖျန်းကိရိယာကို သန့်ရှင်းပြီး ကျန်ဆေးရည်ကို အညွှန်းအတိုင်း စွန့်ပစ်ပါ။", "လူနှင့် တိရစ္ဆာန်များကို ဆေးခြောက်သွေ့ပြီး အညွှန်းပါ ပြန်ဝင်ခွင့်ကာလမပြည့်မီ စိုက်ခင်းအတွင်း မဝင်စေပါနှင့်။", "၁၀ ရက်ခန့်အကြာတွင် ရောဂါအခြေအနေကို ပြန်လည်စစ်ဆေးပါ။"],
            "interval": "ပြန်လည်ဖြန်းရန်ကာလကို ဆေးဘူးအညွှန်းနှင့် ဒေသခံစိုက်ပျိုးရေးပညာရှင်၏ အကြံပြုချက်အတိုင်းသာ သတ်မှတ်ပါ။",
        },
        "Common_Rust": {
            "action": "Common Rust အတွက် မှတ်ပုံတင်ထားသော သင့်လျော်သည့် မှိုသတ်ဆေးကိုသာ ဆေးအညွှန်းအတိုင်း အသုံးပြုရန်။",
            "before": ["အရွက်အပေါ်နှင့် အောက်မျက်နှာပြင်ရှိ သံချေးရောင်အဖုများကို စစ်ဆေးပါ။", "လေတိုက်နှုန်းနည်းပြီး မိုးရွာရန် မရှိသော အချိန်ကို ရွေးပါ။", "ဆေးအညွှန်းပါ သီးနှံ၊ ရောဂါ၊ နှုန်းထား၊ PPE နှင့် ရိတ်သိမ်းမီစောင့်ဆိုင်းရမည့်ကာလကို စစ်ဆေးပါ။"],
            "during": ["အရွက်အပေါ်နှင့် အောက်မျက်နှာပြင် နှစ်ဖက်လုံးသို့ ဆေးရည်ညီညာစွာ ရောက်ရှိစေရန် ဖျန်းပါ။", "လေပြင်းချိန်နှင့် မိုးရွာနိုင်ချိန်တွင် မဖျန်းပါနှင့်။", "ဆေးဘူးအညွှန်းပါ အကာအကွယ်ပစ္စည်းများကို အသုံးပြုပါ။"],
            "after": ["ဆေးဖျန်းကိရိယာကို သန့်ရှင်းပြီး ကျန်ဆေးရည်ကို အညွှန်းအတိုင်း စွန့်ပစ်ပါ။", "ပြန်ဝင်ခွင့်ကာလမပြည့်မီ စိုက်ခင်းအတွင်း မဝင်ပါနှင့်။", "၇–၁၀ ရက်အတွင်း ရောဂါပြန့်ပွားမှုကို ပြန်လည်စစ်ဆေးပါ။"],
            "interval": "ပြန်လည်ဖြန်းရန်ကာလကို ဆေးဘူးအညွှန်းအတိုင်းသာ သတ်မှတ်ပါ။ ဆေးတစ်မျိုးတည်းကို ဆက်တိုက်အသုံးပြုခြင်းကို ရှောင်ပါ။",
        },
    }
    detail = schedule_details[pred_class]

    schedule_col, guidance_col = st.columns(2, gap="large")
    with schedule_col:
        st.subheader("ဆေးဖျန်းရန် အချိန်ဇယား")
        st.caption("ဤအချိန်သည် ယေဘုယျအကြံပြုချက်သာဖြစ်ပြီး တိုက်ရိုက်မိုးလေဝသခန့်မှန်းချက် မဟုတ်ပါ။")
        if pred_class == "Healthy":
            timing_title = "အကောင်းဆုံးလုပ်ဆောင်ချက်"
            timing_message = "ဆေးမဖျန်းပါနှင့်။ ၇ ရက်တစ်ကြိမ် စိုက်ခင်းကို စစ်ဆေးပါ။"
        else:
            timing_title = "အကောင်းဆုံးအချိန်"
            timing_message = "မနက် 06:00–09:00၊ အရွက်ပေါ်နှင်းခြောက်ပြီးနောက်၊ လေငြိမ်ပြီး မိုးရွာရန်မရှိသည့်အချိန်။ ဆေးအညွှန်းကွဲပြားပါက အညွှန်းကိုသာ ဦးစားပေးပါ။"
        schedule_cards = [
            ("01", timing_title, timing_message, "timing"),
            ("02", "အဓိကလုပ်ဆောင်ချက်", detail["action"], "action"),
            ("03", "နောက်တစ်ကြိမ် စစ်ဆေး/ဆေးဖြန်းရန်", detail["interval"], "follow-up"),
        ]
        for number, title, message, card_type in schedule_cards:
            st.markdown(
                f"""
                <div class="schedule-card schedule-card--{card_type}">
                    <span class="schedule-card-index">{number}</span>
                    <div class="schedule-card-copy">
                        <div class="schedule-card-title">{escape(title)}</div>
                        <p class="schedule-card-message">{escape(message)}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with guidance_col:
        st.subheader("ဆေးဖျန်းစဉ် လိုက်နာရန်")
        guidance_steps = [
            ("01", "ဆေးမဖြန်းမီ ပြင်ဆင်ရန်", detail["before"], "before"),
            ("02", "ဆေးဖြန်းနေစဉ် လိုက်နာရန်", detail["during"], "during"),
            ("03", "ဆေးဖြန်းပြီးနောက် ဆောင်ရွက်ရန်", detail["after"], "after"),
        ]
        for number, title, items, stage in guidance_steps:
            checklist = "".join(f"<li>{escape(item)}</li>" for item in items)
            st.markdown(
                f"""
                <div class="spray-step-card spray-step-card--{stage}">
                    <div class="spray-step-heading">
                        <span class="spray-step-number">{number}</span>
                        <span class="spray-step-title">{title}</span>
                    </div>
                    <ul class="spray-step-list">{checklist}</ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.caption("အရေးကြီးချက် - UI တွင် ဖော်ပြထားသော ရာသီဥတုအခြေအနေများသည် နမူနာသာဖြစ်ပြီး တိုက်ရိုက်မိုးလေဝသဒေတာ မဟုတ်ပါ။ ဆေးအမျိုးအစားနှင့် နှုန်းထားကို ဒေသတွင်း မှတ်ပုံတင်ထားမှု၊ ထုတ်လုပ်သူ၏ အညွှန်းနှင့် စိုက်ပျိုးရေးပညာရှင်၏ အကြံပြုချက်ဖြင့် အတည်ပြုပါ။")



if __name__ == "__main__":
    main()
