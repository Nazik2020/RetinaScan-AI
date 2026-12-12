# Retinal Screening — AI-Assisted Diabetic Retinopathy Detection

An educational web app that grades diabetic retinopathy (DR) severity from  a single retina (fundus) photograph using a fine-tuned CNN, and explains its reasoning with a Grad-CAM heatmap overlay..

**Live demo:** [retina-cnn-analysis-aqbch4bafbb2f9dd.eastus-01.azurewebsites.net](https://retina-cnn-analysis-aqbch4bafbb2f9dd.eastus-01.azurewebsites.net)

> ⚠️ **This is an educational prototype, not a medical device.** It has not been clinically validated or regulatory-approved. See [Disclaimer](#disclaimer) below.

---

## What it does

1. Upload a retina fundus photograph (JPG/PNG)
2. A CNN classifies it into one of five DR severity stages
3. Grad-CAM generates a heatmap showing which regions of the image most influenced the prediction
4. The app returns the predicted stage, a plain-language recommendation, and the heatmap overlay — all in one screen

### Severity stages

| Stage | Label |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

---

## Model

- **Architecture:** EfficientNetB0 pretrained on ImageNet, with a custom classification head (`GlobalAveragePooling2D` → `Dense(128, relu)` → `Dropout(0.5)` → `Dense(5, softmax)`)
- **Approach:** Transfer learning — base model trained frozen first, then fine-tuned with the top ~130 layers unfrozen at a low learning rate (`1e-5`)
- **Dataset:** [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) (3,662 labeled fundus images)
- **Class imbalance handling:** class-weighted loss (the dataset is heavily skewed — ~49% of images are "No DR" vs. ~5% "Severe")
- **Explainability:** Grad-CAM on the final convolutional layer (`top_conv`) of EfficientNetB0

### Validation performance

| Metric | Score |
|---|---|
| Accuracy | 0.71 |
| Macro avg. precision | 0.54 |
| Macro avg. recall | 0.57 |
| Macro avg. F1-score | 0.54 |

These are honest, as-measured numbers on a held-out validation split (732 images) — not marketing figures. Performance is strongest on the majority class ("No DR") and weakest on the rarest classes ("Severe," "Proliferative DR"), which is a direct consequence of how few examples of those classes exist in the training data. See [Limitations](#limitations) below.

---

## Tech stack

- **Model training:** TensorFlow / Keras, trained on Google Colab
- **Backend:** Flask
- **Explainability:** Grad-CAM (custom implementation, gradient tape over `top_conv`)
- **Frontend:** HTML/CSS/vanilla JS (Jinja2 templating), no frontend framework

---

## Project structure

```
aptos_webapp/
├── app.py                  # Flask server and routes
├── model_utils.py          # Model loading, prediction, Grad-CAM logic
├── model/
│   └── aptos_model.keras   # Trained model weights
├── templates/
│   └── index.html          # Upload UI + results display
├── static/
│   └── uploads/            # Uploaded images and generated heatmaps (runtime)
└── requirements.txt
```

---

## Running locally

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd aptos_webapp

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add the trained model file to model/aptos_model.keras
#    (not included in this repo — see note below)

# 4. Run the server
python app.py
```

Then open `http://127.0.0.1:5000` in your browser.

> **Model file note:** `aptos_model.keras` is not committed to this repo due to file size. Train it yourself using the notebook in `/notebook` (APTOS 2019 dataset required), or request the trained weights separately.

---

## How the prediction pipeline works

1. Uploaded image is resized to 256×256 and preprocessed with EfficientNet's official `preprocess_input` function (required — using generic 0–1 rescaling instead of this produces badly degraded predictions, since it doesn't match what the pretrained model expects)
2. The model outputs a probability distribution across the 5 severity classes
3. Grad-CAM computes gradients of the predicted class with respect to the last convolutional layer's feature maps, producing a heatmap of "where the model looked"
4. The heatmap is resized, color-mapped, and blended (40% opacity) over the original image

---

## Limitations

- **Small, imbalanced training set.** Only 193 "Severe" and 295 "Proliferative DR" images exist in the entire dataset — the model has seen relatively little real variation in these classes, and performance on them is correspondingly weaker (see metrics above).
- **Single-dataset training.** The model has only been trained and validated on APTOS 2019. It has not been tested on images from other cameras, populations, or clinical settings, and may not generalize well outside this dataset's image characteristics.
- **Not clinically validated.** No regulatory review, no clinical trial, no comparison against ophthalmologist-graded ground truth outside the original dataset labels.
- **Grad-CAM shows attention, not diagnosis.** The heatmap indicates which pixels influenced the model's decision — it is not a lesion detector and should not be read as pinpointing specific pathology.

---

## Disclaimer

This project was built for educational purposes to practice CNN training, transfer learning, class imbalance handling, and model interpretability (Grad-CAM). **It is not a diagnostic tool, has not been clinically validated, and must not be used to make real medical decisions.** Anyone with concerns about their eye health should consult a licensed ophthalmologist.

---

## Acknowledgments

- [APTOS 2019 Blindness Detection dataset](https://www.kaggle.com/c/aptos2019-blindness-detection) (Kaggle / Asia Pacific Tele-Ophthalmology Society)
- EfficientNet: Tan & Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks* (2019)
- Grad-CAM: Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization* (2017)
