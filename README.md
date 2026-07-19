# RetinaScan AI 👁️

> A clinical-grade web application for automated Diabetic Retinopathy screening, utilizing deep learning to provide instantaneous, explainable diagnostics.

## Overview

RetinaScan AI is a sophisticated, full-stack medical web application meticulously engineered to assist ophthalmologists and healthcare professionals in the early detection and precise grading of Diabetic Retinopathy (DR) from high-resolution fundus photographs. Diabetic Retinopathy remains one of the leading causes of preventable blindness globally, affecting millions of individuals. Because the condition often progresses asymptomatically in its early stages, widespread, accurate, and accessible screening is paramount to effective clinical intervention and long-term patient care. 

At the core of this diagnostic platform is a state-of-the-art deep learning engine, powered by a fine-tuned EfficientNetB0 convolutional neural network. Trained extensively on the comprehensive APTOS 2019 Blindness Detection dataset, the model demonstrates robust, clinical-grade capability in classifying retinal imagery into five standardized severity stages: No DR, Mild, Moderate, Severe, and Proliferative DR. To bridge the critical gap between complex machine learning 'black boxes' and medical trust, RetinaScan AI deeply integrates Explainable AI (XAI) methodologies. By utilizing Gradient-weighted Class Activation Mapping (Grad-CAM), the application dynamically generates localized visual heatmaps. These heatmaps explicitly highlight the specific pathological features within the eye—such as microaneurysms, hard exudates, or hemorrhages—that most significantly influenced the AI's final diagnostic prediction. 

Beyond its robust predictive backend, RetinaScan AI features a premium, clinical-grade user interface constructed with modern web standards and TailwindCSS. The highly responsive design ensures a seamless, frictionless experience across desktop workstations, tablets, and mobile devices, bringing advanced AI diagnostics directly to the point of care. Physicians can instantly upload patient scans, review real-time inference results alongside visual explanations, and effortlessly export standardized, print-ready PDF clinical summaries for electronic health records. By harmonizing high-accuracy inference with transparent AI visualization and a highly intuitive workflow, RetinaScan AI represents a powerful auxiliary tool designed to drastically streamline ophthalmological screening pipelines and enhance overall diagnostic confidence.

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
