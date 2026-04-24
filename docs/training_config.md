# Training Configuration

## Environment

- **Platform:** Google Colab
- **Hardware:** GPU runtime (NVIDIA T4 / similar)
- **Framework:** TensorFlow 2.x with Keras API
- **Python:** 3.10+

## Dataset

- **Source:** [COVID-QU-Ex](https://www.kaggle.com/datasets/anasmohammedtahir/covidqu) — Qatar University
- **Total images:** 33,958
- **Split:** Official train (21,753) / val (5,417) / test (6,788)
- **Classes:** 3 (COVID-19, Non-COVID pneumonia, Normal)
- **Class distribution:** Approximately balanced

## Preprocessing

- **Resize:** 224 × 224 pixels (bilinear interpolation)
- **Normalization:** Pixel values scaled to [0, 1]
- **Loader:** `tf.keras.preprocessing.image.ImageDataGenerator`
- **Class rebalancing:** None (dataset is approximately balanced)
- **Data augmentation:** None in the current version *(to verify from notebook)*

## Model Architecture

- **Name:** `COVID_CNN_4Layer`
- **Type:** Custom functional CNN
- **Total parameters:** 456,901 (1.74 MB)
- **Trainable parameters:** 455,939
- **Input:** (224, 224, 3)
- **Output:** (3,) — softmax probabilities

### Layer configuration

| Layer | Output Shape | Params |
|---|---|---|
| Input | (224, 224, 3) | 0 |
| conv1 (Conv2D, 32 filters, 3×3) | (224, 224, 32) | 896 |
| batch_normalization | (224, 224, 32) | 128 |
| activation (ReLU) | (224, 224, 32) | 0 |
| max_pooling (2×2) | (112, 112, 32) | 0 |
| conv2 (Conv2D, 64 filters, 3×3) | (112, 112, 64) | 18,496 |
| batch_normalization | (112, 112, 64) | 256 |
| activation (ReLU) | (112, 112, 64) | 0 |
| max_pooling (2×2) | (56, 56, 64) | 0 |
| conv3 (Conv2D, 128 filters, 3×3) | (56, 56, 128) | 73,856 |
| batch_normalization | (56, 56, 128) | 512 |
| activation (ReLU) | (56, 56, 128) | 0 |
| max_pooling (2×2) | (28, 28, 128) | 0 |
| **conv4_gradcam** (Conv2D, 256 filters, 3×3) | (28, 28, 256) | 295,168 |
| batch_normalization | (28, 28, 256) | 1,024 |
| **last_conv_relu** (Activation) | (28, 28, 256) | 0 |
| max_pooling (2×2) | (14, 14, 256) | 0 |
| global_average_pooling2d | (256,) | 0 |
| dropout (0.5) | (256,) | 0 |
| dense1 | (256,) | 65,792 |
| dropout (0.3) | (256,) | 0 |
| output (Dense, softmax) | (3,) | 771 |

> The `conv4_gradcam` and `last_conv_relu` layers are explicitly named to support Grad-CAM extraction.

## Training

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss | Categorical cross-entropy |
| Metrics | Accuracy |
| Max epochs | 50 |
| Early stopping patience | 10 epochs |
| Early stopping monitor | `val_accuracy` |
| Weights restoration | Best epoch |
| Batch size | *to be filled from notebook* |

## Results

| Metric | Value |
|---|---|
| Best epoch | 39 |
| Best val_accuracy | 94.80% |
| Early stopping triggered at | Epoch 49 |
| Test accuracy | 95.27% |
| Test macro-F1 | 0.95 |
| COVID-19 F1 | 0.99 |
| Non-COVID F1 | 0.94 |
| Normal F1 | 0.93 |

## Reproducibility Notes

- The notebook uses the **official COVID-QU-Ex split** without modification.
- Random seeds: *to be verified from notebook*
- Due to stochastic elements in GPU computation, exact numerical reproduction may vary slightly across hardware.
- The provided `best_model.h5` contains the trained weights used to produce the reported results.
