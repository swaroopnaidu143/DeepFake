# Advanced Deepfake Detection using Transfer Learning

This project implements a deep learning solution for detecting deepfake images using **transfer learning with the Xception model** in TensorFlow and Keras. The system is capable of training on real vs fake image datasets, evaluating performance, and deploying the trained model as a web application via **Streamlit** or **Flask**.

---

## 📑 Table of Contents
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [Usage](#usage)
  - [1. Training the Model](#1-training-the-model)
  - [2. Running the Streamlit Web App](#2-running-the-streamlit-web-app)
  - [3. Running the Flask Web App](#3-running-the-flask-web-app)
- [Data Preprocessing](#data-preprocessing)
- [Evaluation](#evaluation)

---

## 🚀 Features
- **Deep Learning Model**: Employs the **Xception** architecture for robust classification.  
- **Transfer Learning**: Uses pre-trained ImageNet weights for improved performance with limited data.  
- **Data Augmentation**: Rotation, zoom, and flips to improve generalization.  
- **Comprehensive Evaluation**: Precision, recall, F1-score, and ROC-AUC score.  
- **Deployment Options**: Deploy as an interactive web app with **Streamlit** or **Flask**.  

---

## 🏗 Model Architecture
1. **Base Model**: Xception (pre-trained on ImageNet, `include_top=False`)  
2. **Pooling**: GlobalAveragePooling2D  
3. **Dropout**: 0.5 to prevent overfitting  
4. **Output Layer**: Dense (sigmoid) for binary classification  

**Optimizer**: Adam (lr=0.0001)  
**Loss Function**: Binary Crossentropy  

---

## 🛠 Technologies Used
- TensorFlow / Keras  
- Scikit-learn  
- OpenCV-Python  
- NumPy  
- Streamlit  
- Flask  
- Matplotlib & Seaborn  

---

## 📂 Project Structure
```
deepfake_detection_final_submission/
├── dataset/
│   ├── real/
│   └── fake/
├── saved_model/
│   └── deepfake_model.h5
├── deployment_scripts/
│   ├── streamlit_app.py
│   └── flask_app.py
└── deepfake_detection_advanced_source_code.py
```

---

## ⚙️ Setup and Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd deepfake_detection_final_submission
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

3. Install requirements:
```bash
pip install -r requirements.txt
```

4. Prepare the dataset:
- Place real images in `dataset/real/`
- Place fake images in `dataset/fake/`

---

## ▶️ Usage

### 1. Training the Model
```bash
python deepfake_detection_advanced_source_code.py
```
To save the trained model:
```python
model.save('saved_model/deepfake_model.h5')
```

### 2. Running the Streamlit Web App
```bash
streamlit run deployment_scripts/streamlit_app.py
```

### 3. Running the Flask Web App
```bash
python deployment_scripts/flask_app.py
```
Navigate to: [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## 🧹 Data Preprocessing
- Resizing → 128×128 pixels  
- Normalization → scale [0–255] to [0–1]  
- Data Augmentation → rotation (20°), zoom (20%), width/height shift (20%), horizontal flip  

---

## 📊 Evaluation
After training, performance is evaluated with:  
- **Classification Report**: Precision, Recall, F1-score  
- **ROC-AUC Score**  
- **Confusion Matrix**  

---

## ✅ Example Output
- Training Accuracy: ~90%  
- Validation Accuracy: ~88%  
- ROC-AUC: ~0.92  
- Sample Prediction: `FAKE | Confidence: 95.23%`  

---

## 📌 Notes
- Ensure `deepfake_model.h5` is present in `saved_model/` for deployment.  
- Both Flask and Streamlit deployment scripts can be customized for UI/UX improvements.  

---
