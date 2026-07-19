# RetinaScan AI 👁️

> A clinical-grade web application for automated Diabetic Retinopathy screening, utilizing deep learning to provide instantaneous, explainable diagnostics.

## Overview

RetinaScan AI is a clinical-grade full-stack web application designed to assist medical professionals in the early detection and precise grading of Diabetic Retinopathy from fundus photographs. 

Powered by a fine-tuned EfficientNetB0 neural network (trained on the APTOS 2019 dataset), the system classifies retinal images into five clinical severity stages in real time. It integrates Explainable AI (Grad-CAM) to generate visual heatmaps, explicitly highlighting the specific pathological features that drove the diagnostic prediction. Combined with a premium, responsive UI and clinical PDF reporting, RetinaScan AI streamlines ophthalmological screening pipelines.

## Features
- **Upload & Analyze**: Instantly upload fundus imagery for real-time inference.
- **Clinical-Grade UI**: A highly responsive, premium dashboard tailored for medical environments (TailwindCSS).
- **Explainable AI (XAI)**: Side-by-side visualization of original images and Grad-CAM heatmaps.
- **PDF Export**: Built-in support to generate standardized, print-ready clinical reports.
- **Mobile Responsive**: Fully optimized for use on mobile devices and tablets.

## Tech Stack
- **Backend:** Python, Flask
- **Machine Learning:** TensorFlow, Keras, OpenCV, NumPy
- **Frontend:** HTML5, TailwindCSS (via CDN), JavaScript

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/RetinaScan-AI.git
   cd RetinaScan-AI
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```
   The application will be accessible at `http://127.0.0.1:5000`.

## Architecture Note
This is a stateful Python application and cannot be deployed on static hosting (like GitHub Pages). For production, deployment via Docker, Azure App Service (Web Apps for Containers), or Render is recommended using `gunicorn` as the WSGI HTTP Server.
