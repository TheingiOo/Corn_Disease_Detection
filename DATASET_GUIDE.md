# CanopyLens Multi-Crop Dataset Guide

## Model separation
- Existing Corn model: `models/corn_disease_model.keras` (keep unchanged).
- Tomato model: `models/tomato_disease_model.keras`.
- Rice model: `models/rice_disease_model.keras`.

## Proposed starting labels (confirm labels with an agronomist)
### Tomato (PlantVillage)
Use the exact PlantVillage folder labels:

```text
Tomato___Bacterial_spot
Tomato___Early_blight
Tomato___Late_blight
Tomato___Leaf_Mold
Tomato___Septoria_leaf_spot
Tomato___Spider_mites Two-spotted_spider_mite
Tomato___Target_Spot
Tomato___Tomato_Yellow_Leaf_Curl_Virus
Tomato___Tomato_mosaic_virus
Tomato___healthy
```

The [PlantVillage Hugging Face dataset](https://huggingface.co/datasets/mohanty/PlantVillage) lists 54,306 images overall across 14 crop species and 26 diseases, and provides predefined train/test splits grouped by leaf. Its listed license is CC BY-SA 3.0; follow its attribution and share-alike terms. Keep the provided test split separate, and take validation samples from training data without splitting images of the same leaf across sets.

### Rice
`Healthy`, `Bacterial_Leaf_Blight`, `Brown_Spot`, `Leaf_Blast`, `Leaf_Smut`

These are proposed classes only. They are not proof that a labelled dataset exists or that predictions are ready. Remove any class that cannot be supported by reliable, consistently labelled images.

## Folder layout
For each crop, create `train`, `validation`, and `test` directories. Under each split, create a subfolder for every class using the exact names in `crop_registry.py`.

```text
datasets/
  tomato/
    train/Tomato___Bacterial_spot/
    train/Tomato___Early_blight/
    train/Tomato___Late_blight/
    train/Tomato___Leaf_Mold/
    train/Tomato___Septoria_leaf_spot/
    train/Tomato___Spider_mites Two-spotted_spider_mite/
    train/Tomato___Target_Spot/
    train/Tomato___Tomato_Yellow_Leaf_Curl_Virus/
    train/Tomato___Tomato_mosaic_virus/
    train/Tomato___healthy/
    validation/...
    test/...
  rice/
    train/Healthy/
    train/Bacterial_Leaf_Blight/
    validation/...
    test/...
```

The PlantVillage source provides grouped train/test splits; keep its test split untouched and create validation data from the training split by `leaf_id`. If using another source without predefined splits, use a 70/15/15 split grouped by plant or leaf. Keep near-duplicate photos and images of the same plant in one split. Record the source and licence.

## Train
```bash
pip install -r requirements.txt
python train_crop_model.py --crop tomato
python train_crop_model.py --crop rice
```

Training writes only to the crop-specific model path and does not load or overwrite the Corn model.

For a faster, isolated Tomato candidate on CPU, use:

```bash
python train_multicrop.py --crop tomato --candidate
```

Candidate mode extracts frozen ImageNet MobileNetV2 features once, then trains a small classifier. The first run may need an internet connection to download MobileNetV2 weights. It saves `models/tomato_disease_model_candidate.keras` and its report under `outputs/tomato_candidate`; it does not replace the production Tomato model. Evaluate the held-out test results before enabling Tomato predictions.

## Safety and quality
Do not enable diagnosis until the model is evaluated on a held-out test set and output class order is checked. Do not reuse Corn treatment rates or chemical recommendations for Tomato or Rice. Until models are validated, display a clear “Dataset/Model not ready” message rather than demo predictions.
