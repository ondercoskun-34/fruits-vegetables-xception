import streamlit as st  # Web uygulaması oluşturur
from tensorflow.keras.models import load_model  # Modeli yükler
from keras.applications.xception import preprocess_input  # Xception ön işleme
from PIL import Image  # Görüntüyü okur
import numpy as np  # Sayısal işlemler
import cv2  # Görüntü işleme

model = load_model('fruits_vegetables_xception.keras')  # Modeli yükler

def process_image(img):
    img = np.array(img.convert("RGB"))  # RGB formatına dönüştürür
    img = cv2.resize(img, (128, 128))  # Görüntüyü boyutlandırır
    img = preprocess_input(img.astype('float32'))  # Xception normalizasyonu
    img = np.expand_dims(img, axis=0)  # Giriş boyutunu oluşturur
    return img

st.title("Fruits and Vegetables Classification - Xception")
st.write("Upload a fruit or vegetable image.")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if file is None:  # Görüntü yüklenmediyse
    st.stop()  # Uygulamayı bekletir

img = Image.open(file)  # Görüntüyü açar
st.image(img, caption='Uploaded Image')  # Görüntüyü gösterir

image = process_image(img)  # Ön işleme yapar
prediction = model.predict(image)  # Tahmin yapar
predicted_class = np.argmax(prediction)  # En yüksek olasılıklı sınıfı seçer

# Eğitimde kullanılan sınıf sıralaması
class_names = [
    'capsicum', 'sweetcorn', 'orange', 'tomato',
    'turnip', 'ginger', 'raddish', 'pomegranate',
    'pineapple', 'jalepeno', 'apple', 'carrot',
    'lettuce', 'bell pepper', 'eggplant', 'beetroot',
    'kiwi', 'pear', 'cabbage', 'cauliflower',
    'paprika', 'lemon', 'sweetpotato', 'grapes',
    'cucumber', 'corn', 'banana', 'garlic',
    'chilli pepper', 'watermelon', 'mango', 'peas',
    'onion', 'potato', 'spinach', 'soy beans'
]

st.write(f"Prediction: {class_names[predicted_class]}")  # Tahmini gösterir
st.write(f"Confidence: {np.max(prediction)*100:.2f}%")  # Tahmin güven oranı
# Meyve ve Sebze Tahmin eden Xception Modeli
