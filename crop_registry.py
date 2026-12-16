"""Separate model registry; never overwrites the original corn model."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 25
SEED = 42

CROPS = {
    "corn": {
        "label": "ပြောင်း (Corn)",
        "model_path": BASE_DIR / "models" / "corn_disease_model.keras",
        "classes": ["Healthy", "Blight", "Common_Rust"],
    },
    "tomato": {
        "label": "ခရမ်းချဉ်သီး (Tomato)",
        "model_path": BASE_DIR / "models" / "tomato_disease_model.keras",
        "classes": [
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
        ],
    },
    "rice": {
        "label": "စပါး (Rice)",
        "model_path": BASE_DIR / "models" / "rice_disease_model.keras",
        "classes": ["Healthy", "Bacterial_Leaf_Blight", "Brown_Spot", "Leaf_Blast", "Leaf_Smut"],
    },
}

def dataset_split_dir(crop_key: str, split: str) -> Path:
    if crop_key not in ("tomato", "rice"):
        raise ValueError("Training is only configured for tomato and rice.")
    if split not in ("train", "validation", "test"):
        raise ValueError("split must be train, validation, or test")
    return BASE_DIR / "datasets" / crop_key / split
