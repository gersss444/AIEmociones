import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Documentación del Experimento: Aumento de Datos ---
# Lógica de la Modificación:
# Se aplicaron transformaciones aleatorias para visualizar cómo el modelo reacciona ante datos aumentados.
# CORRECCIÓN: Se eliminó la normalización redundante que causaba ruido estático en la imagen.

# Definición del modelo (copiada de fertestcustom.py)
num_features = 64
num_labels = 7
width, height = 48, 48

def create_model():
    model = Sequential()
    model.add(Conv2D(num_features, kernel_size=(3, 3), activation='relu', input_shape=(width, height, 1), data_format='channels_last', kernel_regularizer=l2(0.01)))
    model.add(Conv2D(num_features, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Dropout(0.5))

    model.add(Conv2D(2*num_features, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Conv2D(2*num_features, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Dropout(0.5))

    model.add(Conv2D(2*2*num_features, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Conv2D(2*2*num_features, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Dropout(0.5))

    model.add(Conv2D(2*2*2*num_features, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(Conv2D(2*2*2*num_features, kernel_size=(3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2), strides=(2, 2)))
    model.add(Dropout(0.5))

    model.add(Flatten())

    model.add(Dense(2*2*2*num_features, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(2*2*num_features, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(2*num_features, activation='relu'))
    model.add(Dropout(0.5))

    model.add(Dense(num_labels, activation='softmax'))

    return model

# Obtener la ruta base del proyecto
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Rutas de los archivos
MODEL_H5_PATH = os.path.join(PROJECT_ROOT, 'base_code', 'fer.h5')
FACE_CASCADE_PATH = os.path.join(PROJECT_ROOT, 'base_code', 'haarcascade_frontalface_default.xml')
TEST_IMAGE_PATH = os.path.join(PROJECT_ROOT, 'base_code', 'test.jpeg')

# Cargar el modelo
try:
    loaded_model = create_model()
    loaded_model.load_weights(MODEL_H5_PATH)
    print("✅ Modelo cargado desde el disco")
except Exception as e:
    print(f"❌ Error al cargar el modelo: {e}")
    exit()

# Configuración para el clasificador de caras
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
if face_cascade.empty():
    print(f"❌ Error: No se pudo cargar el clasificador Haar en {FACE_CASCADE_PATH}")
    exit()

labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Cargar la imagen
full_size_image = cv2.imread(TEST_IMAGE_PATH)
if full_size_image is None:
    print(f"❌ Error: No se pudo cargar la imagen en {TEST_IMAGE_PATH}")
    exit()
print("✅ Imagen de prueba cargada")

# Configuración de Data Augmentation
data_augmentation_generator = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)

print(f"Aplicando aumento de datos a la imagen de prueba...")

# 1. Aplicamos la transformación.
augmented_image_data = data_augmentation_generator.random_transform(full_size_image.astype(np.float32))

# 2. CORRECCIÓN: Convertimos a uint8 Y aseguramos que el array sea contiguo en memoria para OpenCV
augmented_image_display = np.ascontiguousarray(np.clip(augmented_image_data, 0, 255).astype(np.uint8))

print(f"Shape de augmented_image_display: {augmented_image_display.shape}, Dtype: {augmented_image_display.dtype}")

# Convertir a escala de grises usando BGR (OpenCV standard)
gray_augmented = cv2.cvtColor(augmented_image_display, cv2.COLOR_BGR2GRAY)
faces_augmented = face_cascade.detectMultiScale(gray_augmented, 1.3, 10)

print(f"Caras detectadas en imagen aumentada: {len(faces_augmented)}")

for (x, y, w, h) in faces_augmented:
    roi_gray = gray_augmented[y:y + h, x:x + w]
    cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
    
    # Normalización para predicción
    cv2.normalize(cropped_img, cropped_img, alpha=0, beta=1, norm_type=cv2.NORM_L2, dtype=cv2.CV_32F)
    
    # Ahora cv2.rectangle funcionará porque usamos ascontiguousarray
    cv2.rectangle(augmented_image_display, (x, y), (x + w, y + h), (0, 255, 0), 2)
    yhat = loaded_model.predict(cropped_img)
    emotion_label = labels[int(np.argmax(yhat))]
    
    cv2.putText(augmented_image_display, emotion_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    print(f"Emoción detectada: {emotion_label}")

cv2.imshow('Emocion Detectada (Aumento de Datos)', augmented_image_display)
print("Presiona cualquier tecla para cerrar...")
cv2.waitKey(0)
cv2.destroyAllWindows()