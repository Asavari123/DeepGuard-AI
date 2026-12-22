# 🔐 DeepGuard AI – AI-Based Deepfake Image Detection

An AI-powered web application that detects whether an uploaded image is REAL or FAKE using Deep Learning and EfficientNetB0.

## 🚀 Live Project

**Try the application here:**

https://deepguard-ai-elnhzthrxzvuic4zmot7ts.streamlit.app/

## 📌 Project Overview

DeepGuard AI is an image-based deepfake detection system developed using Python, TensorFlow and Streamlit.

The application analyzes uploaded images and predicts whether they are real or potentially manipulated using a trained EfficientNetB0 model.

## ✨ Features

- Image upload (JPG, JPEG and PNG)
- REAL / FAKE image prediction
- Prediction confidence percentage
- Real and Fake probability distribution
- Prediction History
- Download prediction history as CSV
- Model Information dashboard
- Interactive web interface

## 🧠 Model Information

| Parameter | Details |
|---|---|
| Model | EfficientNetB0 |
| Version | V2 |
| Framework | TensorFlow / Keras |
| Input Image Size | 224 × 224 |
| Decision Threshold | 0.80 |
| Output Classes | REAL and FAKE |

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- EfficientNetB0
- Streamlit
- NumPy
- Pandas
- Pillow

## 📂 Project Structure

```text
DeepGuard-AI/
│
├── app.py
├── requirements.txt
│
├── models/
│   ├── deepguard_deployment.h5
│   └── model_config.json
│
└── notebooks/
    └── efficientnet_preprocessing.ipynb.ipynb
```

## ▶️ Run Locally

1. Clone the repository:

```bash
git clone https://github.com/Asavari123/DeepGuard-AI.git
```

2. Open the project folder:

```bash
cd DeepGuard-AI
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## ⚠️ Disclaimer

DeepGuard AI provides AI-based predictions. Results are not a guarantee of image authenticity and should not be treated as definitive proof of manipulation.

## 👨‍💻 Project Links

- **Live Application:** https://deepguard-ai-elnhzthrxzvuic4zmot7ts.streamlit.app/
- **GitHub Repository:** https://github.com/Asavari123/DeepGuard-AI

---

**DeepGuard AI – AI-Based Deepfake Image Detection System**
