import cv2
import numpy as np
import tensorflow as tf
from keras import applications as apps

from common import TB

SIZE = 224
IMAGE_WEIGHT, MAP_WEIGHT = 0.6, 0.4


def shrink(cached):
    return cv2.resize(cached, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def model_input(grays):
    return apps.densenet.preprocess_input(np.repeat(grays[..., None].astype(np.float32), 3, axis=-1))


def grad_cam(model, batch):
    kernel, bias = (tf.constant(w, tf.float32) for w in model.layers[-1].get_weights())
    with tf.GradientTape() as tape:
        features = tf.cast(model.layers[1](batch, training=False), tf.float32)
        tape.watch(features)
        logits = tf.reduce_mean(features, axis=(1, 2)) @ kernel + bias
        score = logits[:, TB]
    grads = tape.gradient(score, features)
    maps = tf.nn.relu(tf.reduce_sum(features * tf.reduce_mean(grads, axis=(1, 2), keepdims=True), axis=-1))
    maps = tf.image.resize(maps[..., None], (SIZE, SIZE), method="bilinear")[..., 0].numpy()
    return maps, logits.numpy()


def overlay(gray, cam):
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap(np.uint8(255 * cam / max(cam.max(), 1e-12)), cv2.COLORMAP_JET)
    return cv2.addWeighted(base, IMAGE_WEIGHT, heat, MAP_WEIGHT, 0)
