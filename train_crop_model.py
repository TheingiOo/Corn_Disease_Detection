"""Train an independent CNN for Mung Bean or Rice. Does not touch Corn."""
import argparse
from pathlib import Path
import tensorflow as tf
from crop_registry import CROPS, IMAGE_SIZE, BATCH_SIZE, EPOCHS, SEED, dataset_split_dir

def build_model(num_classes):
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.08)(x)
    x = tf.keras.layers.RandomZoom(0.10)(x)
    x = tf.keras.layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.15 if filters < 128 else 0.25)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def load_split(path, classes, shuffle):
    if not path.exists():
        raise FileNotFoundError(f"Dataset folder missing: {path}")
    return tf.keras.utils.image_dataset_from_directory(
        path, class_names=classes, image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE, label_mode="int", seed=SEED, shuffle=shuffle
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", choices=["mungbean", "rice"], required=True)
    crop = parser.parse_args().crop
    config = CROPS[crop]
    classes = config["classes"]
    train_ds = load_split(dataset_split_dir(crop, "train"), classes, True)
    val_ds = load_split(dataset_split_dir(crop, "validation"), classes, False)
    test_dir = dataset_split_dir(crop, "test")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test dataset folder missing: {test_dir}")
    model = build_model(len(classes))
    output = config["model_path"]
    output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(output), monitor="val_accuracy", save_best_only=True),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
    print(f"Saved {crop} model to {output}")
    print("Evaluate with the held-out test set before enabling predictions.")

if __name__ == "__main__":
    main()
