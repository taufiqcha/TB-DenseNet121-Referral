"""DenseNet121 training and evaluation pipeline (Sections 2.2 to 2.4 of the article).

Preprocessing : RGB, 224 x 224 pixels, pixel values divided by 255.
Partitioning  : stratified 80/20 split (seed 42) into training and held-out partitions.
Augmentation  : training images only; rotation 8 degrees, shifts 8%, zoom 8%, shear 5 degrees,
                nearest filling, no horizontal flip.
Model         : ImageNet backbone with frozen convolutional layers, global average pooling,
                dropout 0.3, and a three-unit softmax layer; Adam, sparse categorical
                cross-entropy, batch size 16.

Modes
  cv     stratified five-fold cross-validation (seed 42) within the training partition,
         15 epochs per fold without callbacks (evaluation level 1)
  final  training on the whole training partition for up to 30 epochs with early stopping
         (patience 5, best weights restored), learning-rate reduction (factor 0.2, patience 3),
         and a checkpoint of the best model, all monitoring the loss on the held-out partition.
         --runs 12 gives the repeated runs (level 2), and --backbone DenseNet169, ResNet50, or
         MobileNetV2 gives the backbone comparison of Table 2 (level 3). Each run writes the
         per-image held-out predictions read by heldout_analysis.py (levels 4 and 5).

Dataset layout: <data>/Normal, <data>/Tuberculosis, and <data>/NonTuberculosis, holding the PNG
images of the public sources of Section 2.1 under their original filenames.

Run   : python3 train.py --data /path/to/dataset --mode cv
        python3 train.py --data /path/to/dataset --mode final --runs 12
        python3 train.py --data /path/to/dataset --mode final --backbone DenseNet169
Add --heldout ../results/heldout_predictions.csv to reuse the exact held-out partition of the
article instead of redrawing the seeded split. Add --quick to run every code path at toy size
(60 images per class, one epoch, random weights).
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np
from PIL import Image
from sklearn.metrics import (accuracy_score, f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize

IMG_SIZE = 224
SEED = 42
BATCH_SIZE = 16
K_FOLDS = 5
CV_EPOCHS = 15
FINAL_EPOCHS = 30
CLASS_DIRS = ["Normal", "Tuberculosis", "NonTuberculosis"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")


def source_of(filename):
    """Public source of an image, read from its original filename (Section 2.1)."""
    if filename.startswith("CHNCXR_"):
        return "Shenzhen"
    if filename.startswith("MCUCXR_"):
        return "Montgomery"
    if filename.startswith(("Normal-", "Tuberculosis-")):
        return "TB Chest X-ray Database"
    return "Darwin"


def load_dataset(data_dir, per_class=None):
    """Section 2.2: read every image, convert it to RGB, resize it, and scale it to [0, 1]."""
    images, labels, filenames = [], [], []
    for cls in CLASS_DIRS:
        files = sorted(glob.glob(os.path.join(data_dir, cls, "*.png")))[:per_class]
        for f in files:
            img = Image.open(f).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            images.append(np.asarray(img, dtype=np.uint8))
            labels.append(cls)
            filenames.append(os.path.basename(f))
    le = LabelEncoder()
    y = le.fit_transform(labels)
    return np.stack(images).astype(np.float32) / 255.0, y, np.array(filenames), list(le.classes_)


def generators():
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    train_datagen = ImageDataGenerator(rotation_range=8, width_shift_range=0.08, height_shift_range=0.08,
                                       zoom_range=0.08, shear_range=5.0, horizontal_flip=False,
                                       fill_mode="nearest")
    return train_datagen, ImageDataGenerator()


def build_model(backbone="DenseNet121", n_classes=3, weights="imagenet"):
    """Section 2.3: frozen ImageNet backbone with the classification head of the article."""
    from tensorflow.keras import applications
    from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
    from tensorflow.keras.models import Model
    base = getattr(applications, backbone)(weights=weights, include_top=False,
                                           input_shape=(IMG_SIZE, IMG_SIZE, 3))
    for layer in base.layers:
        layer.trainable = False
    x = GlobalAveragePooling2D()(base.output)
    x = Dropout(0.3)(x)
    outputs = Dense(n_classes, activation="softmax")(x)
    model = Model(inputs=base.input, outputs=outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def evaluate(y_true, proba, average):
    y_pred = proba.argmax(axis=1)
    return {"loss": float(log_loss(y_true, proba, labels=[0, 1, 2])),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
            "auc": float(roc_auc_score(label_binarize(y_true, classes=[0, 1, 2]), proba, multi_class="ovr"))}


def run_cv(X_train, y_train, args):
    """Evaluation level 1: stratified five-fold cross-validation within the training partition."""
    train_datagen, test_datagen = generators()
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    folds = []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train), 1):
        print(f"Fold {fold}/{K_FOLDS}")
        model = build_model(args.backbone, weights=args.weights)
        model.fit(train_datagen.flow(X_train[tr_idx], y_train[tr_idx], batch_size=BATCH_SIZE, shuffle=True),
                  validation_data=test_datagen.flow(X_train[val_idx], y_train[val_idx],
                                                    batch_size=BATCH_SIZE, shuffle=False),
                  epochs=args.cv_epochs, verbose=args.verbose)
        proba = model.predict(test_datagen.flow(X_train[val_idx], batch_size=BATCH_SIZE, shuffle=False),
                              verbose=0)
        folds.append(evaluate(y_train[val_idx], proba, "weighted"))
    summary = {k: {"mean": float(np.mean([f[k] for f in folds])), "std": float(np.std([f[k] for f in folds]))}
               for k in folds[0]}
    out = {"backbone": args.backbone, "folds": folds, "summary": summary}
    json.dump(out, open(os.path.join(OUT, f"cv_{args.backbone}.json"), "w"), indent=2)
    print(json.dumps(summary, indent=1))


def run_final(X_train, y_train, X_test, y_test, f_test, class_names, args, run):
    """Evaluation levels 2 and 3: one final training run, then its per-image held-out predictions."""
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    train_datagen, test_datagen = generators()
    run_dir = os.path.join(OUT, f"{args.backbone}_run{run:02d}")
    os.makedirs(run_dir, exist_ok=True)
    callbacks = [EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                 ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3),
                 ModelCheckpoint(os.path.join(run_dir, "best_model.keras"), monitor="val_loss",
                                 save_best_only=True)]
    model = build_model(args.backbone, weights=args.weights)
    start = time.time()
    history = model.fit(train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE, shuffle=True),
                        validation_data=test_datagen.flow(X_test, y_test, batch_size=BATCH_SIZE, shuffle=False),
                        epochs=args.final_epochs, callbacks=callbacks, verbose=args.verbose)
    seconds = time.time() - start
    model.save(os.path.join(run_dir, "final_model.keras"))

    proba = model.predict(test_datagen.flow(X_test, batch_size=BATCH_SIZE, shuffle=False), verbose=0)
    with open(os.path.join(run_dir, "heldout_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "reference_label", "predicted_label", "confidence", "source"])
        for name, yt, pr in zip(f_test, y_test, proba):
            w.writerow([name, class_names[yt], class_names[pr.argmax()], f"{pr.max():.8f}", source_of(name)])
    summary = {"backbone": args.backbone, "run": run, "epochs_run": len(history.history["loss"]),
               "training_seconds": round(seconds, 1), "heldout_macro": evaluate(y_test, proba, "macro"),
               "heldout_weighted": evaluate(y_test, proba, "weighted"), "history": history.history}
    json.dump(summary, open(os.path.join(run_dir, "summary.json"), "w"), indent=2, default=float)
    print(f"{args.backbone} run {run}: accuracy {summary['heldout_macro']['accuracy']:.4f}, "
          f"{summary['epochs_run']} epochs, {seconds:.0f} s")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with Normal/, Tuberculosis/, and NonTuberculosis/")
    ap.add_argument("--mode", choices=["cv", "final"], required=True)
    ap.add_argument("--backbone", default="DenseNet121",
                    choices=["DenseNet121", "DenseNet169", "ResNet50", "MobileNetV2"])
    ap.add_argument("--runs", type=int, default=1, help="number of repeated final runs (12 in the article)")
    ap.add_argument("--heldout", help="reuse the held-out partition listed in this predictions CSV, "
                                      "e.g. ../results/heldout_predictions.csv")
    ap.add_argument("--quick", action="store_true", help="toy-size run of every code path")
    ap.add_argument("--verbose", type=int, default=1)
    args = ap.parse_args()
    args.weights, args.cv_epochs, args.final_epochs = "imagenet", CV_EPOCHS, FINAL_EPOCHS
    per_class = None
    if args.quick:
        args.weights, args.cv_epochs, args.final_epochs, per_class = None, 1, 1, 60
    os.makedirs(OUT, exist_ok=True)

    X, y, filenames, class_names = load_dataset(args.data, per_class)
    if args.heldout:
        # the archived held-out partition of the article, read from its per-image predictions
        held = {r["filename"] for r in csv.DictReader(open(args.heldout, encoding="utf-8"))}
        test = np.isin(filenames, list(held))
        X_train, X_test, y_train, y_test = X[~test], X[test], y[~test], y[test]
        f_test = filenames[test]
    else:
        X_train, X_test, y_train, y_test, _, f_test = train_test_split(
            X, y, filenames, test_size=0.2, stratify=y, random_state=SEED)
    print(f"{len(y_train)} training and {len(y_test)} held-out images, classes {class_names}")

    if args.mode == "cv":
        run_cv(X_train, y_train, args)
    else:
        runs = [run_final(X_train, y_train, X_test, y_test, f_test, class_names, args, r)
                for r in range(1, args.runs + 1)]
        acc = [r["heldout_macro"]["accuracy"] for r in runs]
        print(f"held-out accuracy over {len(acc)} run(s): mean {np.mean(acc):.4f}, "
              f"min {np.min(acc):.4f}, max {np.max(acc):.4f}")


if __name__ == "__main__":
    main()
