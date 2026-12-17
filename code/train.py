import argparse
import json
import os
import time
import traceback

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import keras
import numpy as np
import tensorflow as tf
from keras import applications as apps

from common import AGE_BANDS, CLASSES, FOLDS, MODELS, PREDICTIONS, SEED, WORK, read_data_list

QUICK = WORK / "quick"
QUICK_SCALE = 0.05
DROPOUT = 0.3
HEAD = {"rate": 1e-3, "epochs": 30, "stop": 5, "slow": 3}
WARM_UP = {"rate": 1e-3, "epochs": 2, "stop": 5, "slow": 3}
FINE = {"rate": 1e-4, "epochs": 20, "stop": 4, "slow": 2}
ROTATION, SHIFT, ZOOM, SHEAR = np.deg2rad(8), 0.08, 0.08, np.deg2rad(5)
BACKBONES = {
    "DenseNet121": (apps.DenseNet121, apps.densenet.preprocess_input),
    "DenseNet169": (apps.DenseNet169, apps.densenet.preprocess_input),
    "ResNet50": (apps.ResNet50, apps.resnet50.preprocess_input),
    "MobileNetV2": (apps.MobileNetV2, apps.mobilenet_v2.preprocess_input),
}
BASE = {"roles": ("base", "paediatric", "adult"), "labels": "label", "adults": False, "backbone": "DenseNet121",
        "size": 224, "batch": 32, "fine": True, "weighted": True}
ARMS = {
    "original_labels": {**BASE, "roles": ("base", "paediatric"), "labels": "old_label", "fine": False, "weighted": False},
    "corrected_labels": {**BASE, "roles": ("base", "paediatric"), "fine": False, "weighted": False},
    "adult_added": {**BASE, "fine": False, "weighted": False},
    "fine_tuned": {**BASE, "weighted": False},
    "weighted": BASE,
    "adults_only": {**BASE, "roles": ("base", "adult"), "adults": True},
    "weighted_densenet169": {**BASE, "backbone": "DenseNet169"},
    "weighted_resnet50": {**BASE, "backbone": "ResNet50"},
    "weighted_mobilenetv2": {**BASE, "backbone": "MobileNetV2"},
    "weighted_448": {**BASE, "size": 448, "batch": 16},
}


def load_images(size):
    source = np.load(WORK / "images_512.npy", mmap_mode="r")
    images = np.empty((len(source), size, size), np.uint8)
    for k in range(len(source)):
        images[k] = cv2.resize(source[k], (size, size), interpolation=cv2.INTER_AREA)
    return images


def partitions(data, arm, fold):
    allowed = data.role.isin(arm["roles"]) & ~(arm["adults"] & (data.age_band == AGE_BANDS[0]))
    validation = (fold + 1) % FOLDS
    return {
        "train": np.flatnonzero(allowed & (data.fold >= 0) & ~data.fold.isin([fold, validation])),
        "monitor": np.flatnonzero(allowed & (data.fold == validation)),
        "validation": np.flatnonzero(data.fold == validation),
        "test": np.flatnonzero(data.fold == fold),
        "external": np.flatnonzero(data.role == "external"),
    }


def class_weights(labels, weighted):
    count = np.bincount(labels, minlength=len(CLASSES))
    return (len(labels) / (len(CLASSES) * count) if weighted else np.ones(len(CLASSES))).astype(np.float32)


def random_transforms(n, size, seed):
    draw = tf.unstack(tf.random.stateless_uniform([6, n], seed, -1, 1), num=6)
    angle, shear, zoom_x, zoom_y = draw[0] * ROTATION, draw[1] * SHEAR, 1 + draw[2] * ZOOM, 1 + draw[3] * ZOOM
    a, b = tf.cos(angle) * zoom_x, -tf.sin(angle + shear) * zoom_y
    c, d = tf.sin(angle) * zoom_x, tf.cos(angle + shear) * zoom_y
    centre = (size - 1) / 2
    move_x = centre - a * centre - b * centre + draw[4] * SHIFT * size
    move_y = centre - c * centre - d * centre + draw[5] * SHIFT * size
    zero = tf.zeros([n])
    return tf.stack([a, b, move_x, c, d, move_y, zero, zero], axis=1)


def augment(batch, size, seed):
    return tf.raw_ops.ImageProjectiveTransformV3(
        images=batch, transforms=random_transforms(tf.shape(batch)[0], size, seed), output_shape=[size, size],
        fill_value=0.0, interpolation="BILINEAR", fill_mode="NEAREST")


def dataset(images, rows, labels, weights, arm, training):
    size, preprocess = arm["size"], BACKBONES[arm["backbone"]][1]
    stream = tf.data.Dataset.from_tensor_slices((rows, labels[rows], weights[labels[rows]]))
    stream = stream.shuffle(len(rows), seed=SEED) if training else stream

    def fetch(item, seed):
        index, label, weight = item
        batch = tf.numpy_function(lambda k: images[k], [index], tf.uint8)
        batch = tf.cast(tf.reshape(batch, [-1, size, size, 1]), tf.float32)
        batch = augment(batch, size, seed) if training else batch
        return preprocess(tf.repeat(batch, 3, axis=-1)), label, weight

    seeds = tf.data.Dataset.random(SEED, rerandomize_each_iteration=True).batch(2)
    return tf.data.Dataset.zip(stream.batch(arm["batch"]), seeds).map(fetch, num_parallel_calls=4).prefetch(4)


def build(arm, weights):
    backbone = BACKBONES[arm["backbone"]][0](include_top=False, weights=weights, input_shape=(arm["size"], arm["size"], 3))
    backbone.trainable = False
    inputs = keras.Input((arm["size"], arm["size"], 3))
    x = keras.layers.GlobalAveragePooling2D()(backbone(inputs, training=False))
    outputs = keras.layers.Dense(len(CLASSES), activation="softmax", dtype="float32")(keras.layers.Dropout(DROPOUT)(x))
    return keras.Model(inputs, outputs), backbone


def fit(model, plan, train, validation, scale):
    model.compile(keras.optimizers.Adam(plan["rate"]), "sparse_categorical_crossentropy",
                  weighted_metrics=["accuracy"], jit_compile=False)
    callbacks = [keras.callbacks.EarlyStopping("val_loss", patience=plan["stop"], restore_best_weights=True),
                 keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.2, patience=plan["slow"])]
    epochs = max(1, round(plan["epochs"] * scale))
    history = model.fit(train, validation_data=validation, epochs=epochs, callbacks=callbacks, verbose=0).history
    return {key: [float(v) for v in values] for key, values in history.items()}


def unfreeze(backbone):
    backbone.trainable = True
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def folders(quick):
    return (QUICK, QUICK) if quick else (MODELS, PREDICTIONS)


def run(name, fold, data, images, quick):
    arm, started = ARMS[name], time.time()
    models, predictions = folders(quick)
    keras.utils.set_random_seed(SEED + fold)
    labels = data[arm["labels"]].map(CLASSES.index).to_numpy()
    parts = partitions(data, arm, fold)
    weights = class_weights(labels[parts["train"]], arm["weighted"])
    train = dataset(images, parts["train"], labels, weights, arm, True)
    monitor = dataset(images, parts["monitor"], labels, weights, arm, False)
    model, backbone = build(arm, None if quick else "imagenet")
    scale = QUICK_SCALE if quick else 1
    history = [fit(model, WARM_UP if arm["fine"] else HEAD, train, monitor, scale)]
    if arm["fine"]:
        unfreeze(backbone)
        history.append(fit(model, FINE, train, monitor, scale))
    probabilities = {}
    for part in ("validation", "test", "external"):
        stream = dataset(images, parts[part], labels, weights, arm, False)
        probabilities[part] = model.predict(stream, verbose=0).astype(np.float32)
    keras.Model(model.inputs, model.outputs).save(models / f"model_{name}_{fold}.keras")
    np.savez_compressed(predictions / f"pred_{name}_{fold}.npz", **{f"rows_{p}": parts[p] for p in probabilities},
                        **{f"prob_{p}": v for p, v in probabilities.items()})
    log = {"arm": name, "fold": fold, "seconds": round(time.time() - started), "class_weights": weights.tolist(),
           "sizes": {p: len(r) for p, r in parts.items()}, "history": history}
    with open(models / f"log_{name}_{fold}.json", "w") as handle:
        json.dump(log, handle)
    epochs = [len(h["loss"]) for h in history]
    print(name, fold, f"{log['seconds']} s, epochs {epochs}, val loss {min(history[-1]['val_loss']):.4f}", flush=True)


def attempt(name, fold, data, images, quick):
    try:
        run(name, fold, data, images, quick)
    except Exception:
        print("FAILED", name, fold, flush=True)
        traceback.print_exc()
    keras.backend.clear_session()


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(FOLDS), default=list(range(FOLDS)))
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def main():
    args = arguments()
    tf.config.experimental.enable_op_determinism()
    if tf.config.list_physical_devices("GPU"):
        keras.mixed_precision.set_global_policy("mixed_float16")
    for folder in folders(args.quick):
        folder.mkdir(parents=True, exist_ok=True)
    data = read_data_list()
    images, loaded = None, None
    jobs = [(name, fold) for name in args.arms for fold in args.folds]
    for name, fold in jobs[args.worker::args.workers]:
        if (folders(args.quick)[0] / f"log_{name}_{fold}.json").exists():
            continue
        if loaded != ARMS[name]["size"]:
            loaded = ARMS[name]["size"]
            images = load_images(loaded)
        attempt(name, fold, data, images, args.quick)


if __name__ == "__main__":
    main()
