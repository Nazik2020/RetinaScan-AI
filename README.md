# RetinaScan AI 👁️

> A clinical-grade web application for automated Diabetic Retinopathy screening, utilizing deep learning to provide instantaneous, explainable diagnostics.

## Overview
RetinaScan AI is a full-stack web application designed to assist medical professionals in identifying and grading Diabetic Retinopathy (DR) from fundus photographs. 

Powered by a fine-tuned **EfficientNetB0** machine learning model trained on the APTOS 2019 dataset, the system classifies images into 5 clinical stages of severity. Furthermore, it implements **Grad-CAM (Gradient-weighted Class Activation Mapping)** to generate heatmaps, providing visual explanations of which specific areas of the retina influenced the AI's decision.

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
