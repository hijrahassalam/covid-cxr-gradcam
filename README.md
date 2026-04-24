# Three-Class COVID-19 Detection from Chest X-Ray with Grad-CAM

> A lightweight, explainable CNN for classifying chest X-ray images into **COVID-19**, **Non-COVID pneumonia**, and **Normal** categories — trained on the COVID-QU-Ex benchmark dataset.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-in_preparation-red.svg)](#citation)

---

## 📋 Overview

This repository contains the code, trained model, and evaluation artifacts for a custom four-block CNN that performs three-class classification of chest X-ray (CXR) images. The model is designed to be:

- **Lightweight** — only ~457K parameters (1.74 MB), deployable on edge devices and in the browser via TensorFlow.js
- **Explainable** — integrated Grad-CAM visualization on the final convolutional layer to localize clinically relevant lung regions
- **Reproducible** — trained on the publicly available COVID-QU-Ex dataset using its official train/val/test split

### Key Results

| Metric | Value |
|---|---|
| Test set size | 6,788 images |
| **Overall accuracy** | **95.27%** |
| COVID-19 F1-score | **0.99** |
| Non-COVID F1-score | 0.94 |
| Normal F1-score | 0.93 |
| Macro-average F1 | 0.95 |

---

## 🔬 Model Architecture

A custom four-block CNN with Global Average Pooling, designed with Grad-CAM in mind from the start (note the `conv4_gradcam` and `last_conv_relu` layer names).

```
Input (224×224×3)
    ↓
[Conv 3×3, 32]  → BatchNorm → ReLU → MaxPool 2×2
    ↓
[Conv 3×3, 64]  → BatchNorm → ReLU → MaxPool 2×2
    ↓
[Conv 3×3, 128] → BatchNorm → ReLU → MaxPool 2×2
    ↓
[Conv 3×3, 256] → BatchNorm → ReLU → MaxPool 2×2   ← Grad-CAM target layer
    ↓
GlobalAveragePooling → Dropout(0.5) → Dense(256) → Dropout(0.3) → Softmax(3)
```

**Total parameters:** 456,901 (1.74 MB)
**Trainable parameters:** 455,939

---

## 📊 Dataset

This project uses the **COVID-QU-Ex dataset** from Qatar University, comprising 33,958 chest X-ray images with an official train/validation/test split.

| Split | COVID-19 | Non-COVID | Normal | **Total** |
|---|---|---|---|---|
| Training | 7,658 | 7,208 | 6,887 | **21,753** |
| Validation | 1,903 | 1,802 | 1,712 | **5,417** |
| Test | 2,395 | 2,253 | 2,140 | **6,788** |
| **Total** | **11,956** | **11,263** | **10,739** | **33,958** |

**Source:** [Kaggle — COVID-QU-Ex](https://www.kaggle.com/datasets/anasmohammedtahir/covidqu)

> ⚠ The dataset is **not included in this repository**. Please download it directly from Kaggle and place it in `/data/lung-segmentation-data/` (or update the path in the notebook).

---

## 📁 Repository Structure

```
covid-cxr-gradcam/
├── README.md                          ← you are here
├── LICENSE                            ← MIT License
├── requirements.txt                   ← Python dependencies
├── .gitignore
│
├── notebooks/
│   └── covid_gradcam_paper.ipynb      ← end-to-end training + evaluation + Grad-CAM
│
├── model/
│   ├── best_model.h5                  ← trained weights (5.4 MB)
│   └── model_architecture.txt         ← output of model.summary()
│
├── figures/
│   ├── sample_images.png              ← representative samples per class
│   ├── training_history.png           ← accuracy & loss curves
│   ├── confusion_matrix.png           ← 3×3 confusion matrix on test set
│   └── gradcam_results.png            ← Grad-CAM heatmaps for 12 cases
│
└── docs/
    ├── classification_report.txt      ← full sklearn classification report
    └── training_config.md             ← hyperparameters & environment details
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/hijrahassalam/covid-cxr-gradcam.git
cd covid-cxr-gradcam
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run inference on a single image

```python
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model('model/best_model.h5')

# Preprocess image
img = image.load_img('path/to/xray.png', target_size=(224, 224))
x = image.img_to_array(img) / 255.0
x = np.expand_dims(x, axis=0)

# Predict
preds = model.predict(x)
classes = ['COVID-19', 'Non-COVID', 'Normal']
predicted_class = classes[np.argmax(preds)]
confidence = np.max(preds) * 100

print(f"Prediction: {predicted_class} ({confidence:.1f}%)")
```

### 4. Reproduce training

Open `notebooks/covid_gradcam_paper.ipynb` in Google Colab or Jupyter, download the COVID-QU-Ex dataset from Kaggle, update the dataset path, and run all cells.

---

## 🔥 Grad-CAM Visualization

The model attends to clinically meaningful lung regions. Below are representative Grad-CAM heatmaps for each class:

![Grad-CAM Results](figures/gradcam_results.png)

**Key observations:**

- **COVID-19** predictions are driven by bilateral peripheral lung regions, consistent with ground-glass opacity patterns described in clinical literature ([Foust et al., 2020](https://doi.org/10.1148/ryct.2020200214); [Hussain et al., 2025](https://doi.org/10.4102/sajid.v40i1.768)).
- **Non-COVID** predictions show more focal, asymmetric activations — consistent with lobar consolidation.
- **Misclassified cases** exhibit diffuse, low-confidence attention — the model "knows" when it is uncertain.

---

## 📈 Performance Details

### Classification Report

```
              precision    recall  f1-score   support
    COVID-19       0.99      0.98      0.99      2395
   Non-COVID       0.92      0.95      0.94      2253
      Normal       0.94      0.92      0.93      2140

    accuracy                           0.95      6788
   macro avg       0.95      0.95      0.95      6788
weighted avg       0.95      0.95      0.95      6788
```

### Confusion Matrix

![Confusion Matrix](figures/confusion_matrix.png)

The primary source of confusion is the **Normal ↔ Non-COVID boundary** (261 total confusions), which is clinically interpretable since early-stage pneumonia may present with only subtle radiographic findings. Critically, the **COVID-19 false-negative rate is only 1.8%** (43 out of 2,395).

---

## ⚙ Training Configuration

| Hyperparameter | Value |
|---|---|
| Input size | 224 × 224 × 3 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | Categorical cross-entropy |
| Batch size | *see notebook* |
| Max epochs | 50 |
| Early stopping patience | 10 epochs |
| Best epoch | 39 |
| Best validation accuracy | 94.80% |
| Hardware | Google Colab GPU |
| Framework | TensorFlow 2.x / Keras |

---

## 📝 Citation

If you use this code, model, or results in your research, please cite:

```bibtex
@misc{hijrah2026covid,
  title        = {Three-Class COVID-19 Detection from Chest X-Ray Using Explainable CNN
                  with Grad-CAM Visualization on COVID-QU-Ex Dataset},
  author       = {Nur Hijrah As Salam Al Ihsan},
  year         = {2026},
  howpublished = {\url{https://github.com/hijrahassalam/covid-cxr-gradcam}},
  note         = {Manuscript in preparation}
}
```

*This bibtex entry will be updated once the paper is published.*

---

## 🙏 Acknowledgments

- **Dataset:** Qatar University — [COVID-QU-Ex](https://www.kaggle.com/datasets/anasmohammedtahir/covidqu)
- **Grad-CAM method:** Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV. [DOI](https://doi.org/10.1109/ICCV.2017.74)
- **Affiliation:** Direktorat TIK, Universitas Sebelas Maret (UNS), Surakarta, Indonesia
- Built on earlier work from the author's undergraduate thesis on binary CNN-based COVID-19 detection deployed via TensorFlow.js.

---

## 📬 Contact

**Nur Hijrah As Salam Al Ihsan**
Senior Full-Stack Software Engineer, Direktorat TIK
Universitas Sebelas Maret (UNS), Surakarta, Indonesia

📧 hijrahassalam@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/hijrahassalam)
🐙 [GitHub](https://github.com/hijrahassalam)

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

The trained model is released under the same license. The COVID-QU-Ex dataset retains its original license from Qatar University.

---

## ⚠ Disclaimer

This model is a **research prototype** and is **NOT intended for clinical diagnosis**. It has not been evaluated or approved by any regulatory body (FDA, CE, BPOM, etc.) for medical use. Any clinical application would require (a) external validation on independent datasets, (b) radiologist evaluation of model outputs, and (c) appropriate regulatory clearance.
