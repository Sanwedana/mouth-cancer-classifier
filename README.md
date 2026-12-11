# Mouth Cancer Classification Using Deep Learning

## Overview

The **Mouth Cancer Classifier** is an AI-powered image classification project designed to classify oral cavity images into four categories using Deep Learning.

The project uses **MobileNetV2 with Transfer Learning** to analyze uploaded images and predict their corresponding category with a confidence score.

A user-friendly web interface is developed using **Streamlit**, allowing users to upload an image and view the model's prediction.

This project aims to explore how Artificial Intelligence and Computer Vision can support research in early oral health screening.

##  Objectives

- Develop a deep learning model for oral image classification.
- Apply Transfer Learning using MobileNetV2.
- Classify images into four different categories.
- Display prediction confidence scores.
- Build an interactive web application using Streamlit.
- Explore AI-based approaches for oral health research.

## Classification Categories

The model classifies images into the following four categories:

| Category  | Description                          |
| --------- | ------------------------------------ |
| Normal    | Normal oral tissue                   |
| Variation | Variation from normal oral tissue    |
| OPMD      | Oral Potentially Malignant Disorders |
| Cancer    | Oral cancer category                 |

## Tech Stack

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Model Architecture:** MobileNetV2
- **Transfer Learning:** ImageNet Pre-trained Weights
- **Image Processing:** OpenCV, PIL, NumPy
- **Frontend:** Streamlit
- **Development Environment:** Google Colab, VS Code
- **Model Format:** `.keras`

## Model Architecture

The project uses MobileNetV2, a lightweight Convolutional Neural Network (CNN) architecture.

### Workflow

1. Image Input
2. Image Resizing (224 × 224)
3. Image Preprocessing
4. MobileNetV2 Feature Extraction
5. Classification Layer
6. Softmax Prediction
7. Predicted Category and Confidence Score

## 📂 Project Structure

```text
mouth-cancer-classifier/
│
├── app.py
│
├── mouth_cancer_mobilenetv2.keras
│
├── requirements.txt
│
├── Mouth_Cancer_Detection.ipynb
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/mouth-cancer-classifier.git
```

### 2. Navigate to the Project Directory

```bash
cd mouth-cancer-classifier
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 🖥️ Application Features

- Upload oral cavity images in JPG, JPEG, or PNG format.
- Preview the uploaded image.
- Analyze images using the trained MobileNetV2 model.
- Display the predicted classification.
- Show confidence scores for all four categories.
- Interactive Streamlit dashboard.

## 📊 Model Evaluation

The model can be evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

Actual evaluation results should be added here after completing model testing.

##  Future Enhancements

- Improve classification performance with larger and more diverse datasets.
- Experiment with additional deep learning architectures.
- Enhance model interpretability using Explainable AI (Grad-CAM).
- Deploy the application as a publicly accessible web application.
- Explore real-time image classification capabilities.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is an experimental AI-based image classification system and is **not a clinically validated diagnostic tool**.

Predictions should not be used as a substitute for professional medical examination, diagnosis, or treatment.

## 👩‍💻 Author

**Sanwedana Lokhande**

Computer Science Engineering | AI & Machine Learning Enthusiast

GitHub: [https://github.com/Sanwedana]

---

⭐ If you find this project interesting, consider giving this repository a star!
