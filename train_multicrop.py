
import os
import json
import argparse
import hashlib
import random
from pathlib import Path

import tensorflow as tf
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
SEED = 42

CROP_CONFIG = {
    "corn": {
        "folder": "Corn",
        "model_name": "corn_disease_model.keras",
        "classes": [
            "Healthy",
            "Blight",
            "Common_Rust"
        ]
    },

    "mungbean": {
        "folder": "MungBean",
        "model_name": "mungbean_disease_model.keras",
        "classes": [
            "Healthy",
            "Caterpillars",
            "Leaf_Curl",
            "Yellow_Mosaic_Virus"
        ]
    },

    "rice": {
        "folder": "Rice",
        "model_name": "rice_disease_model.keras",
        "classes": [
            "Healthy",
            "Bacterial_Leaf_Blight",
            "Brown_Spot",
            "Leaf_Blast",
            "False_Smut"
        ]
    }
}

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. GPU CONFIGURATION
# ==========================================

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(
            gpu, True
        )
    except RuntimeError:
        pass

print("TensorFlow Version:", tf.__version__)
print("GPU Available:", len(gpus) > 0)


# ==========================================
# 3. BUILD CNN MODEL
# ==========================================

def build_cnn_model(num_classes):

    inputs = tf.keras.Input(
        shape=(224, 224, 3),
        name="corn_leaf_image"
    )

    # Data Augmentation
    x = tf.keras.layers.RandomFlip(
        "horizontal"
    )(inputs)

    x = tf.keras.layers.RandomRotation(
        0.08
    )(x)

    x = tf.keras.layers.RandomZoom(
        0.10
    )(x)

    x = tf.keras.layers.RandomContrast(
        0.10
    )(x)

    # Normalization
    x = tf.keras.layers.Rescaling(
        1.0 / 255
    )(x)

    # CNN Blocks
    for filters in [32, 64, 128, 256]:

        x = tf.keras.layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            use_bias=False
        )(x)

        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)

        x = tf.keras.layers.Conv2D(
            filters,
            (3, 3),
            padding="same",
            use_bias=False
        )(x)

        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)

        x = tf.keras.layers.MaxPooling2D(
            (2, 2)
        )(x)

        dropout_rate = 0.15 if filters < 128 else 0.25

        x = tf.keras.layers.Dropout(
            dropout_rate
        )(x)

    # Classification Head
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(
        256,
        activation="relu"
    )(x)

    x = tf.keras.layers.Dropout(0.4)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# ==========================================
# 4. LOAD DATASET
# ==========================================

def load_dataset(crop_name, config):

    crop_dir = DATASET_DIR / config["folder"]

    train_dir = crop_dir / "train"
    val_dir = crop_dir / "validation"
    test_dir = crop_dir / "test"

    expected_classes = config["classes"]

    if crop_name == "mungbean":
        images_by_class = {class_name: {} for class_name in expected_classes}
        digest_classes = {}
        supported_extensions = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}

        for split in ("train", "validation", "test"):
            split_dir = crop_dir / split
            if not split_dir.exists():
                raise FileNotFoundError(
                    f"Dataset folder not found: {split_dir}"
                )

            actual_classes = sorted(
                path.name for path in split_dir.iterdir()
                if path.is_dir()
            )
            if actual_classes != sorted(expected_classes):
                raise ValueError(
                    f"Class mismatch in {split_dir}\n"
                    f"Expected: {expected_classes}\n"
                    f"Found: {actual_classes}"
                )

            for class_name in expected_classes:
                class_dir = split_dir / class_name
                for image_path in sorted(class_dir.rglob("*")):
                    if not image_path.is_file() or image_path.suffix.lower() not in supported_extensions:
                        continue

                    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                    existing_class = digest_classes.setdefault(digest, class_name)
                    if existing_class != class_name:
                        raise ValueError(
                            f"Identical image appears under multiple classes: "
                            f"{existing_class}, {class_name}"
                        )
                    images_by_class[class_name].setdefault(digest, image_path)

        rng = random.Random(SEED)
        samples_by_split = {"train": [], "validation": [], "test": []}
        for class_name in expected_classes:
            class_images = list(images_by_class[class_name].values())
            if len(class_images) < 3:
                raise ValueError(
                    f"At least 3 unique images are required for {class_name}; "
                    f"found {len(class_images)}"
                )
            rng.shuffle(class_images)
            train_end = max(1, min(len(class_images) - 2, int(len(class_images) * 0.70)))
            validation_end = max(
                train_end + 1,
                min(len(class_images) - 1, int(len(class_images) * 0.85))
            )
            samples_by_split["train"].extend(
                (path, class_name) for path in class_images[:train_end]
            )
            samples_by_split["validation"].extend(
                (path, class_name) for path in class_images[train_end:validation_end]
            )
            samples_by_split["test"].extend(
                (path, class_name) for path in class_images[validation_end:]
            )

        def make_dataset(samples, shuffle):
            paths = [str(path) for path, _ in samples]
            labels = [expected_classes.index(class_name) for _, class_name in samples]
            dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
            if shuffle:
                dataset = dataset.shuffle(
                    len(samples), seed=SEED, reshuffle_each_iteration=True
                )

            def load_image(path, label):
                image = tf.io.decode_image(
                    tf.io.read_file(path), channels=3, expand_animations=False
                )
                image.set_shape([None, None, 3])
                image = tf.image.resize(image, IMAGE_SIZE)
                return image, label

            return dataset.map(
                load_image, num_parallel_calls=tf.data.AUTOTUNE
            ).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

        print(
            "Using deduplicated, stratified MungBean split:",
            {split: len(samples) for split, samples in samples_by_split.items()}
        )
        return (
            make_dataset(samples_by_split["train"], True),
            make_dataset(samples_by_split["validation"], False),
            make_dataset(samples_by_split["test"], False),
        )

    for folder in [train_dir, val_dir]:
        if not folder.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

        actual_classes = sorted(
            p.name for p in folder.iterdir()
            if p.is_dir()
        )

        if actual_classes != sorted(expected_classes):
            raise ValueError(
                f"Class mismatch in {folder}\n"
                f"Expected: {expected_classes}\n"
                f"Found: {actual_classes}"
            )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        class_names=expected_classes,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=SEED
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        class_names=expected_classes,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    test_ds = None

    if test_dir.exists():
        test_classes = sorted(
            p.name for p in test_dir.iterdir()
            if p.is_dir()
        )

        if test_classes != sorted(expected_classes):
            raise ValueError(
                f"Test class mismatch: {test_dir}"
            )

        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            class_names=expected_classes,
            image_size=IMAGE_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
            shuffle=False
        )

    autotune = tf.data.AUTOTUNE

    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    if test_ds is not None:
        test_ds = test_ds.prefetch(autotune)

    return train_ds, val_ds, test_ds


# ==========================================
# 5. PLOT TRAINING HISTORY
# ==========================================

def save_training_plot(history, output_dir, crop_name):

    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)

    plt.plot(
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title(f"{crop_name} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title(f"{crop_name} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        output_dir / "training_history.png",
        dpi=150
    )

    plt.close()


# ==========================================
# 6. TRAIN INDIVIDUAL CROP MODEL
# ==========================================

def train_crop(crop_name, overwrite=False, candidate=False):

    config = CROP_CONFIG[crop_name]

    model_filename = Path(config["model_name"])
    if candidate:
        model_filename = Path(
            f"{model_filename.stem}_candidate{model_filename.suffix}"
        )
    model_path = MODEL_DIR / model_filename

    output_dir = OUTPUT_DIR / (
        f"{crop_name}_candidate" if candidate else crop_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Protect existing model
    if model_path.exists() and not overwrite:

        print("\nExisting model found:", model_path)
        print("Skipping to protect existing model.")
        print("Use --overwrite only if you want to replace it.")

        return

    print("\n" + "=" * 55)
    print(f"TRAINING: {crop_name.upper()}")
    print("=" * 55)

    print("Classes:", config["classes"])
    print("Image Size:", IMAGE_SIZE)

    # Load Dataset
    train_ds, val_ds, test_ds = load_dataset(
        crop_name,
        config
    )

    # Build Model
    model = build_cnn_model(
        num_classes=len(config["classes"])
    )

    model.summary()

    # Callbacks
    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # Training
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        shuffle=False
    )

    # Save best model after restoring best weights
    model.save(model_path)

    # Save Class Names
    class_file = output_dir / "class_names.json"

    with open(class_file, "w", encoding="utf-8") as f:
        json.dump(
            config["classes"],
            f,
            ensure_ascii=False,
            indent=4
        )

    # Save Training History
    history_data = {
        key: [float(v) for v in values]
        for key, values in history.history.items()
    }

    with open(
        output_dir / "history.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history_data,
            f,
            indent=4
        )

    # Save Accuracy and Loss Graph
    save_training_plot(
        history,
        output_dir,
        crop_name
    )

    # Evaluate Test Dataset
    if test_ds is not None:

        print("\nTesting Model...")

        best_model = tf.keras.models.load_model(
            model_path
        )

        test_loss, test_accuracy = best_model.evaluate(
            test_ds,
            verbose=1
        )

        print("\nTest Results")
        print("Test Loss:", round(float(test_loss), 4))
        print("Test Accuracy:", round(float(test_accuracy) * 100, 2), "%")

        with open(
            output_dir / "test_results.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                {
                    "test_loss": float(test_loss),
                    "test_accuracy": float(test_accuracy),
                    "test_accuracy_percent": float(test_accuracy) * 100
                },
                f,
                indent=4
            )

    print("\nTraining Completed:", crop_name.upper())
    print("Model Saved:", model_path)


# ==========================================
# 7. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="CanopyLens Multi-Crop CNN Training"
    )

    parser.add_argument(
        "--crop",
        type=str,
        required=True,
        choices=["corn", "mungbean", "rice", "all"],
        help="Select crop model to train"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing model"
    )

    parser.add_argument(
        "--candidate",
        action="store_true",
        help="Save a separate candidate model and report without replacing existing files"
    )

    args = parser.parse_args()

    if args.crop == "all":

        crops = ["corn", "mungbean", "rice"]

    else:

        crops = [args.crop]

    for crop in crops:

        try:
            train_crop(
                crop,
                overwrite=args.overwrite,
                candidate=args.candidate
            )

        except Exception as error:

            print(f"\nERROR while training {crop}:")
            print(error)

            print("Moving to next crop if available...")

    print("\nCanopyLens Training Process Finished.")
