# CanopyLens Multi-Crop Dataset Guide

## Model separation
- Existing Corn model: `models/corn_disease_model.keras` (keep unchanged).
- Mung Bean model: `models/mungbean_disease_model.keras`.
- Rice model: `models/rice_disease_model.keras`.

## Proposed starting labels (confirm labels with an agronomist)
### Mung Bean
`Healthy`, `Cercospora_Leaf_Spot`, `Powdery_Mildew`, `Rust`, `Anthracnose`

### Rice
`Healthy`, `Bacterial_Leaf_Blight`, `Brown_Spot`, `Leaf_Blast`, `Leaf_Smut`

These are proposed classes only. They are not proof that a labelled dataset exists or that predictions are ready. Remove any class that cannot be supported by reliable, consistently labelled images.

## Folder layout
For each crop, create `train`, `validation`, and `test` directories. Under each split, create a subfolder for every class using the exact names in `crop_registry.py`.

```text
datasets/
  mungbean/
    train/Healthy/
    train/Cercospora_Leaf_Spot/
    validation/...
    test/...
  rice/
    train/Healthy/
    train/Bacterial_Leaf_Blight/
    validation/...
    test/...
```

Suggested split: 70% train, 15% validation, 15% test. Avoid putting near-duplicate photos or images of the same plant in different splits. Collect varied lighting, backgrounds, growth stages and camera sources; record dataset licence/permission.

## Train
```bash
pip install -r requirements.txt
python train_crop_model.py --crop mungbean
python train_crop_model.py --crop rice
```

Training writes only to the crop-specific model path and does not load or overwrite the Corn model.

## Safety and quality
Do not enable diagnosis until the model is evaluated on a held-out test set and output class order is checked. Do not reuse Corn treatment rates or chemical recommendations for Rice or Mung Bean. Until models are validated, display a clear “Dataset/Model not ready” message rather than demo predictions.
