# 🌱 Crop Disease Detection System

A deep learning web application that classifies crop images as **healthy** or **unhealthy**. Users upload a photo of a crop, fruit or leaf and instantly receive a prediction with a confidence score. The app also detects and rejects images that are not crops, plants, or fruits.

---

## Table of Contents

- [Problem](#problem)
- [Solution](#solution)
- [Dataset](#dataset)
- [Model & Algorithm](#model--algorithm)
- [Results](#results)
- [Web Application](#web-application)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)

---

## Problem

Farmers often lack quick, accessible ways to detect crop diseases early. Manual inspection is slow, requires expert knowledge, and does not scale well for smallholder farmers managing large or multiple plots. Late detection leads to reduced yields, wider disease spread, and financial loss.

## Solution

A web app where a user uploads a crop or leaf photo and gets an instant **Healthy / Unhealthy** prediction with a confidence score, with no expert knowledge required. A built-in input filter checks that the uploaded image actually shows a crop, plant, or fruit before running the prediction.

---

## Dataset

The model was trained on a custom crops image dataset organised into two top-level folders:

```
crops dataset/
├── All Healthy Crops/
│   ├── Apple__Healthy/
│   ├── Banana__Healthy/
│   ├── Cassava__healthy/
│   └── ...
└── All Unhealthy Crops/
    ├── Apple__black_rot/
    ├── Apple__scab/
    ├── Cassava__bacterial_blight/
    └── ...
```

| Class | Number of images |
|-------|------------------|
| Healthy | 17,395 |
| Unhealthy | 39,110 |
| **Total** | **56,505** |

**Crops covered include:** apple, banana, bell pepper, carrot, cassava, cherry, chili, coffee, corn, cucumber, grape, guava, jamun, jujube, tomato, rice and more.

**Conditions covered include:** apple black rot, rust and scab; rotting in apple, banana, bell pepper and carrot; cassava bacterial blight, brown streak, green mottle and mosaic disease; cherry powdery mildew; chili leaf curl, leaf spot, whitefly damage and yellowing; rice leaf blast; and others.

**Labelling:** Each image's label (healthy / unhealthy) comes from the top-level folder it sits in. The specific crop/disease subfolder name is kept as metadata but the model is trained as a **binary** classifier.

**Data split (stratified, so class proportions are preserved):**

| Split | Images |
|-------|--------|
| Train (70%) | 39,553 |
| Validation (15%) | 8,476 |
| Test (15%) | 8,476 |



The dataset is not included in this repository because of its size.

---

## Model & Algorithm

**Type of learning:** Supervised learning, binary image classification, using **transfer learning**.

**Algorithm:** Convolutional Neural Network (CNN) built on **MobileNetV2**, pretrained on ImageNet.

**Architecture:**

```
MobileNetV2 (ImageNet weights, include_top=False)
        ↓
GlobalAveragePooling2D
        ↓
Dropout (0.3)
        ↓
Dense (128, ReLU)
        ↓
Dropout (0.2)
        ↓
Dense (1, Sigmoid)   →  probability of "unhealthy"
```

**Training approach (two phases):**

1. **Phase 1, feature extraction:** MobileNetV2 base frozen, only the custom head trained (Adam, learning rate `1e-3`, up to 15 epochs).
2. **Phase 2, fine-tuning:** top 30 layers of the base unfrozen and retrained at a much lower learning rate (Adam, `1e-5`, up to 10 epochs).

**Techniques used:**

- Data augmentation (rotation, shifts, zoom, horizontal flip)
- Class weighting to handle the ~2.25 : 1 unhealthy-to-healthy imbalance
- `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint` callbacks
- Input size of 224 × 224 with MobileNetV2 preprocessing

**Class mapping:** `healthy = 0`, `unhealthy = 1`

---

## Results

Evaluated on the held-out test set of 8,476 images that the model never saw during training or validation.

**Test accuracy: 93.51%**

**Confusion matrix**

|  | Predicted Healthy | Predicted Unhealthy |
|--|-------------------|---------------------|
| **Actual Healthy** | 2,490 | 120 |
| **Actual Unhealthy** | 430 | 5,436 |

**Classification report**

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Healthy | 0.85 | 0.95 | 0.90 | 2,610 |
| Unhealthy | 0.98 | 0.93 | 0.95 | 5,866 |
| **Accuracy** | | | **0.94** | 8,476 |
| Macro avg | 0.92 | 0.94 | 0.93 | 8,476 |
| Weighted avg | 0.94 | 0.94 | 0.94 | 8,476 |

---

## Web Application

The app is built with **Flask**.

**How it works:**

1. The user selects an image, which is previewed instantly in the browser.
2. On clicking **Predict**, the image is first passed through a general-purpose ImageNet MobileNetV2 as an **input filter** that checks whether the image looks like a crop, plant, or fruit.
3. If it does not look like a crop, the user sees a message explaining that the image is not recognised as a crop.
4. If it passes, the trained crop-health model returns a **Healthy / Unhealthy** label with a **confidence score** and a confidence bar.

**Screenshots:** _Add screenshots of the interface here, for example:_

```markdown
![Healthy prediction](screenshots/healthy.png)
![Unhealthy prediction](screenshots/unhealthy.png)
![Non-crop rejection](screenshots/rejected.png)
```

---

## Project Structure

```
Crop Disease Detection System/
├── model/
│   └── crop_health_model.keras    # Trained model
├── static/
│   ├── style.css                  # Styling
│   └── uploads/                   # Uploaded images (created at runtime)
├── templates/
│   └── index.html                 # Web interface
├── app.py                         # Flask application
├── requirements.txt               # Python dependencies
└── README.md
```

---

## Installation & Usage

**Prerequisites:** Python 3.9+ and `pip`.

1. **Clone the repository**

   ```bash
   git clone https://github.com/joymukami/CropDiseaseDetection.git
   cd CropDiseaseDetection
   ```

2. **(Optional) Create a virtual environment**

   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # macOS / Linux
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Make sure the model file is in place**

   ```
   model/crop_health_model.keras
   ```

5. **Run the app**

   ```bash
   python app.py
   ```

6. **Open your browser** at <http://127.0.0.1:5000>

The first start takes a little while because two models (the crop-health model and the ImageNet filter model) are loaded into memory. The ImageNet weights are downloaded automatically on first run, so an internet connection is needed the first time.

---

## Limitations

- The model is a **binary** classifier. It says whether a crop is healthy or unhealthy, but does **not** name the specific disease.
- The "is this a crop?" filter uses a general-purpose ImageNet model and a confidence heuristic. It can occasionally reject an unusual real crop photo or let through an unrelated image.
- Accuracy depends on image quality, lighting, and similarity to the training data. Photos very different from the training images (for example, cluttered field shots) may give less reliable results.
- Unhealthy recall is 93%, meaning some diseased crops (about 7% in testing) can be missed. Results should support, not replace, expert inspection.

## Future Improvements

- Multi-class classification to identify the specific crop and disease
- A dedicated "not a crop" class trained on non-crop images instead of the ImageNet heuristic
- Treatment and prevention recommendations for each detected disease
- Mobile-friendly camera capture and deployment to a public hosting service
- Explainability (e.g. Grad-CAM heatmaps) to show which part of the leaf drove the prediction

---

## Tech Stack

Python · TensorFlow / Keras · MobileNetV2 · Flask · scikit-learn · NumPy · Pillow · HTML / CSS / JavaScript

## Author

**Joy Mukami**
