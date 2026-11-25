# Fruits and Vegetables Classification - Xception

## Project Description
This project classifies 36 different fruit and vegetable categories using the Xception architecture and Transfer Learning.

## Dataset
- Total images: 3,825
- Training images: 3,115
- Validation images: 351
- Test images: 359
- Number of classes: 36
- Image size: 128 × 128

## Model Architecture
- Xception
- Pre-trained ImageNet weights
- Global Average Pooling
- Dense Layer
- Dropout
- Softmax Output Layer

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 97.21% |
| Precision (Macro) | 97% |
| Recall (Macro) | 97% |
| F1-score (Macro) | 97% |

## Technologies
- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Streamlit

## Installation

`pip install -r requirements.txt`

## Run Application

`streamlit run app.py`

## Dataset Source

https://www.kaggle.com/datasets/kritikseth/fruit-and-vegetable-image-recognition