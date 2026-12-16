"""Add crop selector and honest not-ready screens to existing app.py.
Run from the repository root. Creates app.py.bak and preserves the existing Corn flow.
"""
from pathlib import Path

app = Path("app.py")
if not app.exists():
    raise SystemExit("Run this script in the folder containing app.py.")
source = app.read_text(encoding="utf-8")
anchor = "def main():\n    inject_custom_css()\n"
if "CANOPYLENS MULTI-CROP SELECTOR" in source:
    raise SystemExit("Multi-crop selector already installed.")
if anchor not in source:
    raise SystemExit("Expected insertion point not found; app.py left unchanged.")

insert = r'''
    # CANOPYLENS MULTI-CROP SELECTOR
    # Existing Corn analysis code below remains unchanged.
    crop_choice = st.selectbox(
        "စစ်ဆေးမည့် သီးနှံကို ရွေးချယ်ပါ",
        ["ပြောင်း (Corn)", "ပဲတီစိမ်း (Mung Bean)", "စပါး (Rice)"],
        key="canopylens_crop_selector",
    )
    if crop_choice != "ပြောင်း (Corn)":
        crop_info = {
            "ပဲတီစိမ်း (Mung Bean)": {
                "name": "Mung Bean",
                "classes": ["Healthy", "Cercospora Leaf Spot", "Powdery Mildew", "Rust", "Anthracnose"],
                "model": "models/mungbean_disease_model.keras",
            },
            "စပါး (Rice)": {
                "name": "Rice",
                "classes": ["Healthy", "Bacterial Leaf Blight", "Brown Spot", "Leaf Blast", "Leaf Smut"],
                "model": "models/rice_disease_model.keras",
            },
        }[crop_choice]
        st.markdown(
            """
            <div class="hero-banner"><div class="hero-copy">
              <div class="hero-kicker">CANOPYLENS · MULTI-CROP</div>
              <div class="cl-headline">သီးနှံရောဂါ စစ်ဆေးမှု</div>
              <div class="hero-subtitle">သီးနှံတစ်မျိုးချင်းစီအတွက် သီးခြား Dataset နှင့် CNN Model အသုံးပြုမည့် စနစ်။</div>
            </div></div>
            """,
            unsafe_allow_html=True,
        )
        st.warning(
            f"{crop_info['name']} အတွက် Dataset နှင့် CNN Model မရှိသေးပါ။ "
            "လက်ရှိအချိန်တွင် AI ရောဂါခန့်မှန်းချက် မထုတ်ပေးသေးပါ။"
        )
        st.info("Dataset စုဆောင်းပြီး အတည်ပြုလေ့ကျင့်ပြီးမှ ရောဂါစစ်ဆေးမှုကို ဖွင့်ပေးပါမည်။ လက်ရှိ Corn Model ကို မပြောင်းလဲထားပါ။")
        st.subheader("စတင်ပြင်ဆင်ထားသော ရောဂါအတန်းများ")
        st.write("၊ ".join(crop_info["classes"]))
        st.caption(f"အနာဂတ် Model ဖိုင်တည်နေရာ: {crop_info['model']}")
        st.subheader("နောက်တစ်ဆင့်")
        st.markdown(
            "1. သီးနှံတစ်မျိုးချင်းစီအတွက် မှန်ကန်စွာ label လုပ်ထားသော ပုံများ စုဆောင်းရန်။\n"
            "2. Train / Validation / Test အဖြစ် ခွဲရန်။\n"
            "3. သီးခြား CNN Model လေ့ကျင့်ပြီး Test set ဖြင့် စမ်းသပ်ရန်။\n"
            "4. စိုက်ပျိုးရေးပညာရှင်ဖြင့် ရောဂါအမည်နှင့် အကြံပြုချက်များ အတည်ပြုပြီးမှ အသုံးပြုရန်။"
        )
        st.stop()

'''
updated = source.replace(anchor, anchor + insert, 1)
app.with_suffix(".py.bak").write_text(source, encoding="utf-8")
app.write_text(updated, encoding="utf-8")
print("app.py updated. Original backup: app.py.bak")
