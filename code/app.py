"""Gradio web tool for three-class TB screening with confidence-guided referral (Section 2.6).

The tool applies the preprocessing of Section 2.2, returns the three class probabilities with a
Grad-CAM map on conv5_block16_concat, and applies the referral rule of Eq. (1) at tau = 0.70.
The output either reports the predicted class or refers the image to a radiologist.

Run   : python3 app.py --model final_model.keras [--tau 0.70] [--share]
"""
import argparse

import numpy as np
from PIL import Image

from referral import TAU, referral_decision

CLASS_NAMES = ["Non-Tuberculosis", "Normal", "Tuberculosis"]  # label encoding used in training
IMG_SIZE = 224
LAST_CONV_LAYER = "conv5_block16_concat"


def preprocess_image(image):
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return np.expand_dims(np.asarray(image, dtype=np.float32) / 255.0, axis=0)


def make_gradcam_heatmap(img_array, model, last_conv_layer_name=LAST_CONV_LAYER, pred_index=None):
    import tensorflow as tf
    grad_model = tf.keras.models.Model(model.inputs,
                                       [model.get_layer(last_conv_layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model([img_array])
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(image, heatmap, alpha=0.4):
    from matplotlib import colormaps
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    hm = Image.fromarray(np.uint8(255 * heatmap)).resize((base.shape[1], base.shape[0]))
    colored = colormaps["jet"](np.asarray(hm) / 255.0)[..., :3] * 255.0
    return np.uint8((1 - alpha) * base + alpha * colored)


def predict_image(image, model, tau=TAU):
    img_array = preprocess_image(image)
    proba = model.predict(img_array, verbose=0)[0]
    probabilities = {CLASS_NAMES[i]: float(proba[i]) for i in range(len(CLASS_NAMES))}
    decision = referral_decision(proba, CLASS_NAMES, tau)
    heatmap = make_gradcam_heatmap(img_array, model, pred_index=int(np.argmax(proba)))
    return probabilities, decision["text"], overlay_gradcam(image, heatmap)


def build_interface(model, tau=TAU):
    import gradio as gr
    return gr.Interface(
        fn=lambda img: predict_image(img, model, tau),
        inputs=gr.Image(type="pil", label="Chest radiograph"),
        outputs=[gr.Label(num_top_classes=3, label="Class probabilities"),
                 gr.Textbox(label="Decision"),
                 gr.Image(label="Grad-CAM overlay")],
        title="Three-class TB screening with confidence-guided referral",
        description=f"Images with a maximum class probability below {tau:.2f} are referred to a radiologist.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="trained Keras model (.keras)")
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    import tensorflow as tf
    build_interface(tf.keras.models.load_model(a.model), a.tau).launch(share=a.share)
