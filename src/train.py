import sys
import matplotlib
matplotlib.use("Agg")
import os, re, json, shutil, hashlib, random, zipfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score

SEED = 42
keras.utils.set_random_seed(SEED)
os.makedirs("models", exist_ok=True)
os.makedirs("assets", exist_ok=True)
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

if len(sys.argv) != 2:
    sys.exit("Usage: python src/train.py smoker_dataset.zip")
ZIP_PATH = sys.argv[1]

RAW = Path("raw")
shutil.rmtree(RAW, ignore_errors=True)
with zipfile.ZipFile(ZIP_PATH) as zf:
    zf.extractall(RAW)

CLASSES = ["NotSmoking", "Smoking"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def get_label(path):
    for name in [*reversed(path.relative_to(RAW).parts[:-1]), path.stem]:
        n = re.sub(r"[^a-z]", "", name.lower())
        if n.startswith(("notsmok", "nonsmok")):
            return "NotSmoking"
        if n.startswith(("smoking", "smoker")) and "vs" not in n and "dataset" not in n:
            return "Smoking"
    return None

records, seen, unlabeled, bad, dup = [], {}, 0, 0, 0
for p in sorted(RAW.rglob("*")):
    if not p.is_file() or p.suffix.lower() not in EXTS or p.name.startswith("._"):
        continue
    label = get_label(p)
    if label is None:
        unlabeled += 1
        continue
    try:
        with Image.open(p) as im:
            im.convert("RGB").load()
    except Exception:
        bad += 1
        continue
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest in seen:
        dup += 1
        if seen[digest] != label:
            print("Same image in both classes:", p)
        continue
    seen[digest] = label
    records.append((p, label))

paths, labels = zip(*records)
print("Usable:", len(records), "| duplicates:", dup, "| unreadable:", bad, "| unlabeled:", unlabeled)
print({c: labels.count(c) for c in CLASSES})

tr_p, tmp_p, tr_y, tmp_y = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
va_p, te_p, va_y, te_y = train_test_split(tmp_p, tmp_y, test_size=0.50, stratify=tmp_y, random_state=SEED)

WORK = Path("data")
shutil.rmtree(WORK, ignore_errors=True)
for split, ps, ys in [("train", tr_p, tr_y), ("validation", va_p, va_y), ("test", te_p, te_y)]:
    for c in CLASSES:
        (WORK/split/c).mkdir(parents=True)
    for i, (src, y) in enumerate(zip(ps, ys)):
        with Image.open(src) as im:
            im.convert("RGB").save(WORK/split/y/f"{i:05d}.jpg", quality=95)
    print(split, {c: ys.count(c) for c in CLASSES})

IMG_SIZE = (224, 224)

def load(split, shuffle):
    return keras.utils.image_dataset_from_directory(
        WORK/split, label_mode="binary", class_names=CLASSES,
        image_size=IMG_SIZE, batch_size=32, shuffle=shuffle, seed=SEED)

train_ds = load("train", True).prefetch(tf.data.AUTOTUNE)
val_ds = load("validation", False).prefetch(tf.data.AUTOTUNE)
test_ds = load("test", False).prefetch(tf.data.AUTOTUNE)

augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10),
], name="augmentation")

plt.figure(figsize=(9, 9))
for images, ys in train_ds.take(1):
    for i in range(min(9, len(images))):
        plt.subplot(3, 3, i+1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(CLASSES[int(ys[i][0])])
        plt.axis("off")
plt.savefig("assets/samples.png")
plt.show()

def compile_model(model, lr=1e-3):
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model

def callbacks(patience):
    return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6)]

inputs = keras.Input(shape=(224, 224, 3))
x = augmentation(inputs)
x = layers.Rescaling(1./255)(x)
for f in [32, 64, 128]:
    x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.45)(x)
custom_model = compile_model(keras.Model(inputs, layers.Dense(1, activation="sigmoid")(x), name="custom_cnn"))
custom_model.summary()

history_custom = custom_model.fit(train_ds, validation_data=val_ds, epochs=25, callbacks=callbacks(6))

base = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False

inputs = keras.Input(shape=(224, 224, 3))
x = augmentation(inputs)
x = layers.Rescaling(1./127.5, offset=-1)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.30)(x)
mobilenet_model = compile_model(keras.Model(inputs, layers.Dense(1, activation="sigmoid")(x), name="mobilenetv2"))

history_mobilenet = mobilenet_model.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=callbacks(4))

for metric in ["accuracy", "loss"]:
    plt.figure(figsize=(8, 5))
    for name, h in [("Custom CNN", history_custom), ("MobileNetV2", history_mobilenet)]:
        plt.plot(h.history[metric], label=f"{name} train")
        plt.plot(h.history[f"val_{metric}"], "--", label=f"{name} validation")
    plt.title(metric.title()); plt.xlabel("Epoch"); plt.legend()
    plt.savefig(f"assets/{metric}.png")
    plt.show()

y_true = np.concatenate([y.numpy().ravel() for _, y in test_ds]).astype(int)

for name, model in [("Custom_CNN", custom_model), ("MobileNetV2", mobilenet_model)]:
    y_pred = (model.predict(test_ds, verbose=0).ravel() >= 0.5).astype(int)
    report = f"{name}\nTest accuracy: {accuracy_score(y_true, y_pred):.4f}\n" + \
             classification_report(y_true, y_pred, target_names=CLASSES, digits=4, zero_division=0)
    print(report)
    Path(f"assets/{name}_report.txt").write_text(report)
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=CLASSES).plot(cmap="Blues", values_format="d")
    plt.title(name)
    plt.savefig(f"assets/{name}_confusion.png")
    plt.show()

if min(history_mobilenet.history["val_loss"]) <= min(history_custom.history["val_loss"]):
    best_model, best_name = mobilenet_model, "MobileNetV2"
else:
    best_model, best_name = custom_model, "Custom CNN"

best_model.save("models/best_model.keras")
Path("models/model_metadata.json").write_text(json.dumps(
    {"model_name": best_name, "class_names": CLASSES, "image_size": [224, 224], "threshold": 0.5}, indent=2))
print("Best:", best_name)
