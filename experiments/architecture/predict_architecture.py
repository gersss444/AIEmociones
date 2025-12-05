import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential # Importar Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation, Flatten, Conv2D, MaxPooling2D, BatchNormalization # Importar capas
from tensorflow.keras.regularizers import l2 # Importar l2
import os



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

print("Realizando inferencia en la imagen de prueba con el modelo entrenado con arquitectura original...")

# Detectando caras en la imagen original
for (x, y, w, h) in faces:
    roi_gray = gray[y:y + h, x:x + w]
    cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
    cv2.normalize(cropped_img, cropped_img, alpha=0, beta=1, norm_type=cv2.NORM_L2, dtype=cv2.CV_32F)
    
    cv2.rectangle(full_size_image, (x, y), (x + w, y + h), (255, 0, 0), 2) # Color rojo, grosor 2
    yhat = loaded_model.predict(cropped_img)
    emotion_label = labels[int(np.argmax(yhat))]
    cv2.putText(full_size_image, emotion_label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2, cv2.LINE_AA)
    print(f"Emoción detectada (modelo arquitectura original): {emotion_label}")

cv2.imshow('Emoción Detectada (Arquitectura)', full_size_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
