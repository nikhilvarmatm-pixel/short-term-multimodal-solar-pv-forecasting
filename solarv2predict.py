import sys
from collections import deque
import numpy as np
import pandas as pd
import cv2
import pvlib
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from datasets import load_dataset


class CoordConv2D(layers.Layer):
    def call(self, inputs):
        coords = tf.linspace(-1.0, 1.0, 64)
        xx, yy = tf.meshgrid(coords, coords)
        ones = tf.ones_like(inputs[..., :1])
        xx = ones * xx[None, ..., None]
        yy = ones * yy[None, ..., None]
        return tf.concat([inputs, xx, yy], axis=-1)


def build_multitap_convnext():
    base = tf.keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(64, 64, 3)
    )
    base.trainable = False
    mid_output = None
    for layer in base.layers:
        out_shape = getattr(layer, "output_shape", None)
        if out_shape is None and hasattr(layer, "output"):
            out_shape = tuple(layer.output.shape)
        if out_shape == (None, 8, 8, 192):
            mid_output = layer.output

    extractor = models.Model(
        inputs=base.input,
        outputs=[mid_output, base.output],
        name="Frozen_MultiTap_ConvNeXtTiny"
    )
    extractor.trainable = False
    return extractor


def se_inception_resblock(x, f1, f3_sq, f3, f5_sq, f5, downsample=False):
    stride = 2 if downsample else 1
    reg = regularizers.l2(2e-4)

    p1 = layers.Conv2D(f1, (1, 1), strides=stride, padding="same", kernel_initializer="he_normal", kernel_regularizer=reg)(x)
    p1 = layers.Activation("relu")(layers.BatchNormalization()(p1))

    p3 = layers.Conv2D(f3_sq, (1, 1), strides=1, padding="same", kernel_initializer="he_normal", kernel_regularizer=reg)(x)
    p3 = layers.Activation("relu")(layers.BatchNormalization()(p3))
    p3 = layers.Conv2D(f3, (3, 3), strides=stride, padding="same", kernel_initializer="he_normal", kernel_regularizer=reg)(p3)
    p3 = layers.Activation("relu")(layers.BatchNormalization()(p3))

    p5 = layers.Conv2D(f5_sq, (1, 1), strides=1, padding="same", kernel_initializer="he_normal", kernel_regularizer=reg)(x)
    p5 = layers.Activation("relu")(layers.BatchNormalization()(p5))
    p5 = layers.Conv2D(f5, (5, 5), strides=stride, padding="same", kernel_initializer="he_normal", kernel_regularizer=reg)(p5)
    p5 = layers.Activation("relu")(layers.BatchNormalization()(p5))

    merged = layers.SpatialDropout2D(0.15)(layers.Concatenate(axis=-1)([p1, p3, p5]))
    out_ch = f1 + f3 + f5
    main = layers.BatchNormalization()(
        layers.Conv2D(out_ch, (1, 1), strides=1, padding="same", kernel_initializer="he_normal", kernel_regularizer=reg)(merged)
    )

    se = layers.GlobalAveragePooling2D()(main)
    se = layers.Dense(out_ch // 4, activation="relu", kernel_initializer="he_normal")(se)
    se = layers.Dense(out_ch, activation="sigmoid")(se)
    main = layers.Multiply()([main, layers.Reshape((1, 1, out_ch))(se)])

    skip = layers.AveragePooling2D((2, 2), strides=2, padding="same")(x) if downsample else x
    if skip.shape[-1] != out_ch:
        skip = layers.BatchNormalization()(
            layers.Conv2D(out_ch, (1, 1), strides=1, padding="same", kernel_initializer="he_normal", kernel_regularizer=reg)(skip)
        )

    return layers.Activation("relu")(layers.Add()([main, skip]))


def load_trained_v2_model(weights_path="v2_custom_weights.npz"):
    """Builds the 3-branch V2 model and loads pretrained weights."""
    tf.keras.backend.clear_session()
    cube_input = layers.Input(shape=(64, 64, 15), name="15_Channel_Cube")
    pv_input = layers.Input(shape=(6,), name="PV_History_Ramps")
    reg = regularizers.l2(2e-4)

    # Branch 1
    rgb_t0 = layers.Lambda(lambda x: x[..., 9:12] * 255.0, name="Slice_T0_RGB")(cube_input)
    mid_feat, end_feat = build_multitap_convnext()(rgb_t0, training=False)
    mid_quad = layers.LayerNormalization()(layers.AveragePooling2D(pool_size=(4, 4), strides=4)(mid_feat))
    end_norm = layers.LayerNormalization()(end_feat)
    b1 = layers.Concatenate(axis=-1)([mid_quad, end_norm])
    b1 = layers.Conv2D(128, (1, 1), strides=1, padding="same", activation="gelu", kernel_regularizer=reg)(b1)
    b1 = layers.Conv2D(128, (2, 2), strides=1, padding="valid", activation="gelu", kernel_regularizer=reg)(b1)
    b1 = layers.LayerNormalization()(layers.Dropout(0.30)(layers.Reshape((128,))(b1)))

    # Branch 2
    b2 = CoordConv2D()(cube_input)
    e1 = layers.Conv2D(8, (1, 1), strides=1, padding="same", kernel_initializer="he_normal")(
        layers.AveragePooling2D((2, 2), strides=2, padding="same")(b2)
    )
    e3 = layers.Conv2D(16, (3, 3), strides=2, padding="same", kernel_initializer="he_normal")(b2)
    e5 = layers.Conv2D(8, (5, 5), strides=2, padding="same", kernel_initializer="he_normal")(b2)
    b2 = layers.Activation("relu")(layers.BatchNormalization()(layers.Concatenate(axis=-1)([e1, e3, e5])))

    b2 = se_inception_resblock(b2, f1=12, f3_sq=12, f3=24, f5_sq=8, f5=12, downsample=False)
    b2 = se_inception_resblock(b2, f1=24, f3_sq=24, f3=48, f5_sq=12, f5=24, downsample=True)
    b2 = se_inception_resblock(b2, f1=32, f3_sq=32, f3=64, f5_sq=16, f5=32, downsample=True)

    b2 = layers.Activation("relu")(
        layers.BatchNormalization()(layers.Conv2D(128, (3, 3), strides=2, padding="same", kernel_initializer="he_normal")(b2))
    )
    b2 = layers.Conv2D(128, (4, 4), strides=1, padding="valid", activation="relu", kernel_initializer="he_normal")(b2)
    b2 = layers.LayerNormalization()(layers.Reshape((128,))(b2))

    # Branch 3
    b3 = layers.LayerNormalization()(layers.Dropout(0.25)(layers.Dense(32, activation="gelu", kernel_regularizer=reg)(pv_input)))

    # Fusion Head
    merged = layers.Dropout(0.30)(layers.Concatenate()([b1, b2, b3]))
    fused = layers.Dropout(0.20)(layers.Dense(96, activation="gelu", kernel_regularizer=reg)(merged))
    outputs = layers.Dense(3, activation="linear", name="Delta_Solar_Forecast_kW")(fused)

    model = models.Model(inputs=[cube_input, pv_input], outputs=outputs, name="MultiTap_ThreeBranch_SE_Solar_V2")

    saved = np.load(weights_path)
    loaded_count = 0
    for w in model.weights:
        if w.path in saved:
            w.assign(saved[w.path])
            loaded_count += 1
    assert loaded_count == len(saved.files), f"Mismatch: loaded {loaded_count}/{len(saved.files)} tensors!"
    return model


def get_sun_mask_64(ts, lat=37.42, lon=-122.17, tz="US/Pacific"):
    """Projects solar zenith/azimuth at timestamp `ts` onto a 64x64 binary mask."""
    time_obj = pd.DatetimeIndex([ts]).tz_localize(tz) if ts.tzinfo is None else pd.DatetimeIndex([ts])
    solpos = pvlib.solarposition.get_solarposition(time_obj, lat, lon)
    mask = np.zeros((64, 64), dtype=np.float32)
    r = 32 * (float(solpos["zenith"].item()) / 90.0)
    theta = np.radians(float(solpos["azimuth"].item()) - 90)
    sun_x = int(32 + r * np.cos(theta))
    sun_y = int(32 + r * np.sin(theta))
    if 0 <= sun_x < 64 and 0 <= sun_y < 64:
        mask[sun_y, sun_x] = 1.0
    return mask


def prepare_single_input(frames_rgb, pv_history_kw, timestamp, lat=37.42, lon=-122.17, tz="US/Pacific", max_kw=30.0):
    """
    Prepares model inputs from any custom 4 sky images & 4 PV power readings:
      - frames_rgb: list/array of 4 RGB images (64x64x3, uint8 0..255) at [T-15, T-10, T-5, T0]
      - pv_history_kw: list/array of 4 PV outputs in kW at [T-15, T-10, T-5, T0]
      - timestamp: pandas Timestamp or ISO datetime string at T0
    Returns (cube_batch, pv_batch, p0_kw) with shapes ((1, 64, 64, 15), (1, 6), float).
    """
    img_m15, img_m10, img_m5, img_0 = [cv2.resize(np.asarray(im, dtype=np.uint8), (64, 64)) for im in frames_rgb]
    gray_prev = cv2.cvtColor(img_m5, cv2.COLOR_RGB2GRAY)
    gray_curr = cv2.cvtColor(img_0, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(gray_prev, gray_curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    sun_ch = get_sun_mask_64(pd.to_datetime(timestamp), lat=lat, lon=lon, tz=tz)

    cube = np.dstack((
        img_m15 / 255.0, img_m10 / 255.0, img_m5 / 255.0, img_0 / 255.0,
        flow[..., 0], flow[..., 1], sun_ch
    )).astype(np.float32)[None, ...]

    p_m15, p_m10, p_m5, p0 = [float(v) for v in pv_history_kw]
    pv_feats = np.array([[
        p_m15 / max_kw, p_m10 / max_kw, p_m5 / max_kw, p0 / max_kw,
        (p0 - p_m5) / max_kw, (p_m5 - p_m10) / max_kw
    ]], dtype=np.float32)

    return cube, pv_feats, p0


def predict_forecast(model, cube_batch, pv_batch, p0_kw, max_kw=30.0):
    """Predicts [T+15 min, T+30 min, T+45 min] PV power output in kW."""
    pred_delta = model.predict([cube_batch, pv_batch], verbose=0)
    return np.clip(np.asarray(p0_kw)[..., None] + pred_delta, 0.0, max_kw)


def run_benchmark(model, max_samples=None):
    """Evaluates on Stanford SKIPP'D official blind test split (1,677 cubes if max_samples=None)."""
    test_stream = load_dataset("solarbench/SKIPPD", split="test", streaming=True)
    TARGET_MIN_STRS = {"00", "05", "10", "15", "20", "25", "30", "35", "40", "45", "50", "55"}

    buffer = deque(maxlen=13)
    X_off, pv_off, p0_off, y_off_raw = [], [], [], []

    for row in test_stream:
        raw_ts = str(row["time"])
        if raw_ts[14:16] not in TARGET_MIN_STRS:
            continue
        ts = pd.to_datetime(raw_ts)
        buffer.append({"ts": ts, "img": np.array(row["image"], dtype=np.uint8), "power": float(row["pv"])})

        if len(buffer) == 13:
            t_m15, t_m10, t_m5, t0, _, _, t_p15, _, _, t_p30, _, _, t_p45 = buffer
            if (t_p45["ts"] - t_m15["ts"]).total_seconds() != 3600:
                continue
            cube, pv_feats, p0 = prepare_single_input(
                [t_m15["img"], t_m10["img"], t_m5["img"], t0["img"]],
                [t_m15["power"], t_m10["power"], t_m5["power"], t0["power"]],
                t0["ts"]
            )
            X_off.append(cube[0])       # (64, 64, 15)
            pv_off.append(pv_feats[0])  # (6,)
