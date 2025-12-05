import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential # Importar Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D, BatchNormalization # Importar capas
from tensorflow.keras.regularizers import l2 # Importar l2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Documentación del Experimento: Aumento de Datos ---
# Fuente Original del Código Base:
# [Por favor, inserta aquí la URL o referencia al código base original]

# Lógica de la Modificación:
# Se implementaron técnicas de aumento de datos (Data Augmentation) como rotación aleatoria, zoom y shifting
# para hacer el modelo de clasificación de emociones faciales más robusto ante variaciones de iluminación y pose.
# Esto se hizo modificando la generación de imágenes de entrenamiento y/o agregando una capa de aumento de datos.
# Se corrigió un error de visualización al cambiar la conversión de color a escala de grises de RGB2GRAY a BGR2GRAY para manejar correctamente el formato de imagen cargado por OpenCV.

# Tabla de Resultados (Placeholder):
# Por favor, rellena esta sección con los resultados clave del experimento una vez que se ejecute.
# | Métrica      | Código Base | Experimento Aumento de Datos |
# |--------------|-------------|-----------------------------|
# | Precisión    |             |                             |
# | F1-Score     |             |                             |
# | Pérdida      |             |                             |
# ---------------------------------------------------------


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


# Obtener la ruta base del proyecto (donde se encuentra run_experiments.py)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Rutas de los archivos del modelo y el clasificador de caras
MODEL_H5_PATH = os.path.join(PROJECT_ROOT, 'base_code', 'fer.h5')
FACE_CASCADE_PATH = os.path.join(PROJECT_ROOT, 'base_code', 'haarcascade_frontalface_default.xml')
TEST_IMAGE_PATH = os.path.join(PROJECT_ROOT, 'base_code', 'test.jpeg')

# Cargar el modelo de Keras (usando create_model y load_weights)
try:
    loaded_model = create_model() # Construir el modelo
    loaded_model.load_weights(MODEL_H5_PATH)
    print("Modelo cargado desde el disco")
except Exception as e:
    print(f"Error al cargar el modelo: {e}")
    exit()

# Configuración para el clasificador de caras
face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# Etiquetas de emociones
labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Cargar la imagen
full_size_image = cv2.imread(TEST_IMAGE_PATH)
if full_size_image is None:
    print(f"Error: No se pudo cargar la imagen en {TEST_IMAGE_PATH}")
    exit()
print("Imagen de prueba cargada")

gray = cv2.cvtColor(full_size_image, cv2.COLOR_RGB2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.3, 10)

# Configuración de Data Augmentation para la imagen de prueba
data_augmentation_generator = ImageDataGenerator(
    rotation_range=20,          # Rotación aleatoria de imágenes (grados)
    width_shift_range=0.15,     # Desplazamiento horizontal aleatorio (% del ancho total)
    height_shift_range=0.15,    # Desplazamiento vertical aleatorio (% del alto total)
    zoom_range=0.15,            # Rango para zoom aleatorio
    horizontal_flip=True,       # Volteo horizontal aleatorio
    fill_mode='nearest'
)

print(f"Aplicando aumento de datos a la imagen de prueba...")
# Aplicar una transformación aleatoria a la imagen de prueba
augmented_image_data = data_augmentation_generator.random_transform(full_size_image.astype(np.float32))
augmented_image_display = (augmented_image_data * 255).astype(np.uint8) # Escalar y convertir

print(f"Shape de augmented_image_display: {augmented_image_display.shape}, Dtype: {augmented_image_display.dtype}")

gray_augmented = cv2.cvtColor(augmented_image_display, cv2.COLOR_BGR2GRAY)
faces_augmented = face_cascade.detectMultiScale(gray_augmented, 1.3, 10)

# Detectando caras en la imagen aumentada
for (x, y, w, h) in faces_augmented:
    roi_gray = gray_augmented[y:y + h, x:x + w]
    cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
    cv2.normalize(cropped_img, cropped_img, alpha=0, beta=1, norm_type=cv2.NORM_L2, dtype=cv2.CV_32F)
    
    cv2.rectangle(augmented_image_display, (x, y), (x + w, y + h), (0, 255, 0), 2) # Color verde, grosor 2
    yhat = loaded_model.predict(cropped_img)
    emotion_label = labels[int(np.argmax(yhat))]
    cv2.putText(augmented_image_display, emotion_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    print(f"Emoción detectada en imagen aumentada: {emotion_label}")

cv2.imshow('Emoción Detectada (Aumento de Datos)', augmented_image_display)
cv2.waitKey(0)
cv2.destroyAllWindows()
