from pathlib import Path
import json
import shutil

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = Path(
    r"C:\Users\KIIT\Downloads\fruits-360-100x100-main"
    r"\fruits-360-100x100-main\Training"
)

DATA_DIR = PROJECT_DIR / "data" / "selected_training"
MODEL_DIR = PROJECT_DIR / "models"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 5
SEED = 42

# Start with eight classes available in your dataset.
SELECTED_CLASSES = [
    "Almonds 1",
    "Apple 10",
    "Garlic bulb 1",
    "Orange 4",
    "Tomato 8",
    "Walnut 1",
    "Watermelon 1",
    "Zucchini 1",
]

# --------------------------------------------------
# 2. Validate the dataset and select classes
# --------------------------------------------------

if not SOURCE_DIR.is_dir():
    raise FileNotFoundError(
        f"Training folder not found: {SOURCE_DIR}"
    )

missing = [
    name for name in SELECTED_CLASSES
    if not (SOURCE_DIR / name).is_dir()
]

if missing:
    raise FileNotFoundError(
        f"These class folders were not found: {missing}\n"
        "Check their exact names inside the Training folder."
    )

print("Preparing selected grocery classes...")

# Recreate only our curated subset, not your original dataset.
if DATA_DIR.exists():
    shutil.rmtree(DATA_DIR)

DATA_DIR.mkdir(parents=True, exist_ok=True)

for class_name in SELECTED_CLASSES:
    source_class = SOURCE_DIR / class_name
    destination_class = DATA_DIR / class_name

    shutil.copytree(source_class, destination_class)

    image_count = sum(
        1 for p in destination_class.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    print(f"{class_name}: {image_count} images")

# --------------------------------------------------
# 3. Load training and validation images
# --------------------------------------------------

train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)

val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Classes:", class_names)
print("Number of classes:", num_classes)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# --------------------------------------------------
# 4. Build EfficientNetB0 using transfer learning
# --------------------------------------------------

base_model = keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(224, 224, 3),
)

# Initially train only our new classification layers.
base_model.trainable = False

inputs = keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# --------------------------------------------------
# 5. Train and evaluate
# --------------------------------------------------

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
)

loss, accuracy = model.evaluate(val_ds, verbose=1)

print(f"Validation loss: {loss:.4f}")
print(f"Validation accuracy: {accuracy:.4f}")

# --------------------------------------------------
# 6. Save the model and class labels
# --------------------------------------------------

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "grocery_model.keras"
labels_path = MODEL_DIR / "class_names.json"

model.save(model_path)

with labels_path.open("w", encoding="utf-8") as file:
    json.dump(class_names, file, indent=2)

print(f"Model saved to: {model_path}")
print(f"Class labels saved to: {labels_path}")
print("Training completed.")