# Multi-Tap 3-Branch Multimodal Deep Learning for Short-Term Solar PV Forecasting

[![Python 3.10+](https://shields.io)](https://python.org)
[![TensorFlow 2.15+](https://shields.io)](https://tensorflow.org)
[![Dataset: Stanford SKIPP'D](https://shields.io)](https://huggingface.co)

A multimodal deep learning architecture (**`MultiTap_ThreeBranch_SE_Solar_V2`**) for **15-, 30-, and 45-minute ahead** solar photovoltaic (PV) power forecasting. The model fuses **multi-temporal all-sky fish-eye imagery**, **dense Farneback optical flow**, **astronomical solar position geometry (`pvlib`)**, and **historical PV ramp telemetry** to forecast residual power changes (dP) on Stanford's **SKIPP'D** benchmark dataset (`30 kW` rated rooftop PV system).

![Official Blind Test MAE Comparison](plot3_model_benchmark_mae.png)

---

## Key Contributions

1. **Pixel-Preserving `CoordConv2D` + `SE-Inception-ResNet` Backbone (Branch 2):**
   - Appends normalized spatial coordinate grids (X, Y) in [-1, +1] to preserve the exact geometric distance between incoming cloud fronts and the 1-pixel solar disk mask.
   - Replaces standard strided `1x1` convolutions in the entry stem and residual shortcuts with **`AveragePooling2D((2, 2), strides=2)` (ResNet-D safe downsampling)** so the 1-pixel `pvlib` sun marker is never dropped during spatial reduction.
   - Integrates **Squeeze-and-Excitation (`SE`) channel-attention gates** (`Dense(out_ch // 4, ReLU) -> Dense(out_ch, Sigmoid) -> Multiply`) across multi-scale (`1x1`, `3x3`, `5x5`) Inception residual blocks.
2. **Multi-Tap Frozen `ConvNeXtTiny` Semantic & Texture Extractor (Branch 1):**
   - Taps both intermediate spatial cloud-edge features `(8x8x192)` and deep whole-sky context features `(2x2x768)` from an ImageNet-pretrained `ConvNeXtTiny` backbone at T0.
3. **PV Ramp Momentum Encoder & Residual dP Formulation (Branch 3):**
   - Encodes historical PV output `[P-15, P-10, P-5, P0]` alongside 5-minute ramp momentum `(P0 - P-5)` and `(P-5 - P-10)`.
   - Predicts residual power deltas `[dP+15, dP+30, dP+45]` anchored to current generation P0, reducing forecast error by **27.5% to 41.9%** over Smart Clear-Sky Persistence across all horizons.
4. **Compact Deployment Footprint (`2.75 MB` Custom Weights):**
   - Decouples the `27,822,288` frozen ImageNet backbone parameters from the `764,383` trained parameters (`2.75 MB` compressed archive in `v2_custom_weights.npz` containing `178` weight tensors), enabling fast, reproducible inference without large model files.

---

## Official Blind Test Results (1,677 Cubes)

Evaluated strictly out-of-sample on all **1,677 valid 1-hour sequences** from Stanford's official **SKIPP'D `test` split** across three forecast horizons (`T+15 min`, `T+30 min`, and `T+45 min`):

* **Naive Persistence:** `P_hat(T+h) = P(T0)`
* **Smart Persistence (Clear-Sky):** `P_hat(T+h) = P(T0) * GHI_cs(T+h) / GHI_cs(T0)` (computed via `pvlib` Ineichen clear-sky model at Stanford, CA: `37.42N, 122.17W`)
* **Forecast Skill:** `Skill (%) = (1 - MAE_Model / MAE_Smart_CS) * 100`

### `T+15 min` Forecast Horizon

| Model | Modalities Used | MAE (kW) | RMSE (kW) | R² | Skill vs. Smart CS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Naive Persistence | Current PV (P0) | 2.014 | 3.567 | 0.749 | -4.4% |
| Smart Persistence (Clear-Sky) | Current PV + `pvlib` Clear-Sky GHI | 1.930 | 3.559 | 0.750 | +0.0% |
| PV-Only Ridge Regression | Past 4 PV + Ramps (No Sky) | 2.036 | 3.279 | 0.788 | -5.5% |
| Ours V1 (2-Branch Hybrid) | 15-Ch Sky Cube (No PV Branch) | 1.487 | 3.395 | 0.773 | +22.9% |
| **Ours V2 (3-Branch + SE)** | **15-Ch Sky Cube + PV Ramps** | **1.399** | **3.037** | **0.818** | **+27.5%** |

### `T+30 min` Forecast Horizon

| Model | Modalities Used | MAE (kW) | RMSE (kW) | R² | Skill vs. Smart CS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Naive Persistence | Current PV (P0) | 2.964 | 4.320 | 0.632 | -11.2% |
| Smart Persistence (Clear-Sky) | Current PV + `pvlib` Clear-Sky GHI | 2.665 | 4.164 | 0.658 | +0.0% |
| PV-Only Ridge Regression | Past 4 PV + Ramps (No Sky) | 2.883 | 3.996 | 0.685 | -8.2% |
| Ours V1 (2-Branch Hybrid) | 15-Ch Sky Cube (No PV Branch) | 1.790 | 3.775 | 0.719 | +32.8% |
| **Ours V2 (3-Branch + SE)** | **15-Ch Sky Cube + PV Ramps** | **1.686** | **3.346** | **0.779** | **+36.7%** |

### `T+45 min` Forecast Horizon

| Model | Modalities Used | MAE (kW) | RMSE (kW) | R² | Skill vs. Smart CS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Naive Persistence | Current PV (P0) | 3.759 | 4.995 | 0.522 | -18.5% |
| Smart Persistence (Clear-Sky) | Current PV + `pvlib` Clear-Sky GHI | 3.171 | 4.525 | 0.607 | +0.0% |
| PV-Only Ridge Regression | Past 4 PV + Ramps (No Sky) | 3.585 | 4.637 | 0.588 | -13.0% |
| Ours V1 (2-Branch Hybrid) | 15-Ch Sky Cube (No PV Branch) | 1.923 | 3.903 | 0.708 | +39.4% |
| **Ours V2 (3-Branch + SE)** | **15-Ch Sky Cube + PV Ramps** | **1.843** | **3.443** | **0.773** | **+41.9%** |

---

## Forecast Visualizations

### Volatile Cloudy Ramp Day (`2017-01-03` — `T+30 min` Ahead)
Tracks rapid multi-kilowatt cloud occlusion and recovery events where Clear-Sky Persistence lags behind actual power swings:
![Cloudy Ramp Day Forecast](plot1_cloudy_ramp_forecast.png)

### Clear Sunny Day (`2017-12-29` — `T+30 min` Ahead)
Maintains smooth diurnal clear-sky tracking without spurious ramp oscillations:
![Clear Sunny Day Forecast](plot2_sunny_day_forecast.png)
## Model Architecture (`MultiTap_ThreeBranch_SE_Solar_V2`)

    [Input A: 15_Channel_Cube (64x64x15)]                              [Input B: PV_History_Ramps (6,)]
       |-- Ch 0..11 : 4 RGB Frames (T-15, T-10, T-5, T0)                  +-- [P-15, P-10, P-5, P0, dP1, dP2]

       |-- Ch 12..13: Optical Flow Wind Vectors (U, V)                           |
       +-- Ch 14    : pvlib 1-Pixel Sun Position Mask                            v
             |                                                       +-----------------------+
             +---------------------------+                           |       BRANCH 3        |
             v                           v                           | Dense(32, GELU, L2)   |
    +---------------------+   +---------------------------------+    | Dropout(0.25)         |

    |      BRANCH 1       |   |            BRANCH 2             |    | LayerNormalization()  |
    | Slice T0 RGB (x255) |   | CoordConv2D (64x64x15 -> x17)   |    +-----------+-----------+
    | Frozen ConvNeXtTiny |   | Multi-Scale Entry Stem:         |                |
    |  |-- Mid (8x8x192)  |   |  |-- AvgPool(2x2,s=2)->1x1(8)   |                |
    |  |   AvgPool 4x4    |   |  |-- Conv3x3(16, s=2)           |                |
    |  |   -> LayerNorm   |   |  +-- Conv5x5(8, s=2)            |                |
    |  +-- End (2x2x768)  |   |  Concat(32ch) -> BN -> ReLU     |                |
    |      -> LayerNorm   |   | SE-Inception-ResBlock 1 (48ch)  |                |
    | Concat -> (2x2x960) |   | SE-Inception-ResBlock 2 (96ch)  |                |
    | Conv1x1(128, GELU)  |   | SE-Inception-ResBlock 3 (128ch) |                |
    | Conv2x2(128, GELU)  |   | Conv3x3(128, s=2) -> BN -> ReLU |                |
    | Reshape(128)        |   | Conv4x4(128, valid, ReLU)       |                |
    | Dropout(0.30)       |   | Reshape(128) -> LayerNorm()     |                |
    | LayerNormalization  |   +----------------+----------------+                |
    +----------+----------+                    |                                 |

               |                               |                                 |
               v                               v                                 v
          [b1: (128,)]                    [b2: (128,)]                      [b3: (32,)]

               |                               |                                 |
               +-------------------------------+---------------------------------+
                                               v
                               Concatenate([b1, b2, b3]) -> (288,)
                                               v
                       Dropout(0.30) -> Dense(96, GELU, L2) -> Dropout(0.20)
                                               v
                       Dense(3, activation="linear"): [dP+15, dP+30, dP+45] (kW)
                                               v
                       Final Forecast: P_hat(T+h) = clip(P0 + dP_hat(T+h), 0, 30)

### Layer-by-Layer Breakdown & Parameter Summary
- **Branch 1 (`128` features):** Slices T0 RGB (`9:12`), scales `x255`, taps `ConvNeXtTiny` Mid `(8x8x192 -> AvgPool 4x4 -> LayerNorm)` and End `(2x2x768 -> LayerNorm)` -> `Concat(960)` -> `Conv1x1(128, GELU, L2=2e-4)` -> `Conv2x2(128, valid, GELU, L2=2e-4)` -> `Reshape(128)` -> `Dropout(0.30)` -> `LayerNormalization`.
- **Branch 2 (`128` features):** `CoordConv2D` (`15->17ch`) -> Pixel-preserving stem (`AvgPool+1x1(8)`, `3x3(16)`, `5x5(8)` -> `BN -> ReLU`) -> 3 `SE-Inception-ResBlock` stages (`48 -> 96 -> 128ch`, `he_normal`, `L2=2e-4`, `SpatialDropout2D(0.15)`, `Sigmoid` SE channel gates, ResNet-D `AvgPool` skips) -> `Conv3x3(128, s=2) -> BN -> ReLU` -> `Conv4x4(128, valid, ReLU)` -> `Reshape(128)` -> `LayerNormalization`.
- **Branch 3 (`32` features):** `Dense(32, GELU, L2=2e-4)` -> `Dropout(0.25)` -> `LayerNormalization`.
- **Fusion & Output Head (`288 -> 96 -> 3`):** `Concat(288)` -> `Dropout(0.30)` -> `Dense(96, GELU, L2=2e-4)` -> `Dropout(0.20)` -> `Dense(3, Linear)`.
- **Parameters & Training:** `28,586,671` total (`764,383` trainable / `27,822,288` non-trainable), `Adam(lr=5e-4)`, `ReduceLROnPlateau`, `Huber(delta=1.5)`, trained on `11,177` cubes (days `01-18`/month) and validated on `666` cubes (days `26-28`/month) from `solarbench/SKIPPD`.

---

## Detailed Guide to Every File in This Repository

| File Name | Type / Size | Role & Detailed Contents |
| :--- | :--- | :--- |
| **`solar_pv_forecasting_v2.ipynb`** | Jupyter Notebook (`~650 KB`) | **Complete research, training, and evaluation notebook** with all outputs saved: **Cell 1** streams `solarbench/SKIPPD` (`11,177` train / `666` val cubes); **Cell 2** defines & trains `MultiTap_ThreeBranch_SE_Solar_V2` with `Huber(delta=1.5)`; **Cell 3** evaluates all `1,677` official blind test cubes; **Cell 4** prints the 5-model benchmark table; **Cell 5** generates the three `300 DPI` plots; **Cell 6** exports `v2_custom_weights.npz`. |
| **`solarv2predict.py`** | Python Script (`~9 KB`) | **Standalone inference & benchmark module**: `load_trained_v2_model("v2_custom_weights.npz")` rebuilds V2, auto-downloads `ConvNeXtTiny` ImageNet weights, and verifies all `178` custom tensors; `prepare_single_input(...)` converts any 4 sky frames + 4 PV readings + timestamp into model inputs; `predict_forecast(...)` outputs `[T+15, T+30, T+45]` kW; `run_benchmark(...)` runs a 10-cube demo (`python solarv2predict.py`) or the full `1,677`-cube benchmark (`python solarv2predict.py --benchmark`). |
| **`v2_custom_weights.npz`** | NumPy Archive (`2.75 MB`) | **Pretrained weights file** storing all `178` custom trainable weight tensors and `BatchNormalization` stats (`moving_mean`, `moving_variance`). |
| **`requirements.txt`** | Text File (`~120 B`) | **Dependency list** for `tensorflow`, `numpy`, `pandas`, `opencv-python-headless`, `pvlib`, `datasets`, and `matplotlib`. |
| **`plot1_cloudy_ramp_forecast.png`** | Chart (`300 DPI`) | `T+30 min` forecast tracking on volatile cloudy ramp day (`2017-01-03`). |
| **`plot2_sunny_day_forecast.png`** | Chart (`300 DPI`) | `T+30 min` forecast tracking on clear sunny day (`2017-12-29`). |
| **`plot3_model_benchmark_mae.png`** | Chart (`300 DPI`) | 5-model blind test MAE comparison bar chart across `T+15`, `T+30`, and `T+45 min`. |
| **`README.md`** | Markdown Doc | Main repository documentation, architecture breakdown, benchmark tables, and usage guide. |

---

## Installation & Quick Start

    git clone https://github.com<your-username>/<your-repo-name>.git
    cd <your-repo-name>
    pip install -r requirements.txt

    # Quick 10-cube live demo (~5 seconds) or full 1,677-cube blind test benchmark:
    python solarv2predict.py
    python solarv2predict.py --benchmark

    # Custom single-sample inference in Python:
    from solarv2predict import load_trained_v2_model, prepare_single_input, predict_forecast
    model = load_trained_v2_model("v2_custom_weights.npz")
    cube, pv, p0 = prepare_single_input([img_m15, img_m10, img_m5, img_0], [18.2, 18.5, 17.9, 17.4], "2026-12-01 12:00:00")
    print(predict_forecast(model, cube, pv, p0))
