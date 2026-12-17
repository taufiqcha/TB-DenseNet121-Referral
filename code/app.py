import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import gradio as gr
import keras
import numpy as np

from cam import grad_cam, model_input, overlay, shrink
from common import CHOSEN, CLASSES, MODELS, RESULTS, TB
from radiograph import prepare, read_scan

ROTATION = "0"
TARGETS = ("0.9", "0.95")
MODEL = MODELS / f"model_{CHOSEN}_{ROTATION}.keras"
THRESHOLDS = RESULTS / "tb_thresholds_chosen.csv"
FILE_TYPES = [".png", ".jpg", ".jpeg", ".dcm"]
NOTICE = ("Experimental decision-support tool. It has not been clinically validated and must not be used for "
          "diagnosis. Every image needs a radiologist's reading.")


def load_threshold(path, target):
    with open(path, newline="") as handle:
        rows = {row["rotation"]: row for row in csv.DictReader(handle)}
    return float(rows[ROTATION][target])


def decide(probabilities, threshold):
    if probabilities.argmax() == TB:
        return "Flagged for radiologist reading: the predicted class is TB."
    if probabilities[TB] >= threshold:
        return f"Flagged for radiologist reading: the TB probability reaches the threshold of {threshold}."
    return f"Not flagged: the predicted class is {CLASSES[probabilities.argmax()]} and the TB probability is below {threshold}."


def classify(model, cached):
    batch = model_input(shrink(cached)[None])
    probabilities = model.predict(batch, verbose=0)[0].astype(np.float64)
    maps, _ = grad_cam(model, batch)
    return probabilities, maps[0]


def analyse(path, model, threshold):
    if path is None:
        raise gr.Error("Select a chest radiograph first.")
    try:
        cached, _ = prepare(read_scan(path)[0])
    except Exception as error:
        raise gr.Error("The file cannot be read as a PNG, JPG, or DICOM image.") from error
    probabilities, cam = classify(model, cached)
    labels = {name: float(p) for name, p in zip(CLASSES, probabilities)}
    picture = cv2.cvtColor(overlay(shrink(cached), cam), cv2.COLOR_BGR2RGB)
    return labels, decide(probabilities, threshold), picture


def build_interface(model, threshold, target):
    rule = (f"An image is flagged when the predicted class is TB or the TB probability is at least {threshold}, "
            f"the threshold that reached a TB sensitivity of {target} in validation.")
    return gr.Interface(
        fn=lambda path: analyse(path, model, threshold),
        inputs=gr.File(label="Chest radiograph (PNG, JPG, or DICOM)", file_types=FILE_TYPES, type="filepath"),
        outputs=[gr.Label(num_top_classes=len(CLASSES), label="Class probabilities"), gr.Textbox(label="Decision"),
                 gr.Image(label="Grad-CAM for the TB class", buttons=["download", "fullscreen"])],
        title="Three-class TB screening with radiologist referral",
        description=f"{NOTICE} {rule}",
        flagging_mode="never",
        api_name="predict")


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    parser.add_argument("--target", choices=TARGETS, default=TARGETS[-1])
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


def main():
    args = arguments()
    model = keras.models.load_model(args.model, compile=False)
    threshold = load_threshold(args.thresholds, args.target)
    build_interface(model, threshold, args.target).launch(
        server_name="127.0.0.1", server_port=args.port, run_history=False)


if __name__ == "__main__":
    main()
