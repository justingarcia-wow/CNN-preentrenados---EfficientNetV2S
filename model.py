"""
model.py
--------
Lógica de carga y predicción con EfficientNetV2S preentrenado en ImageNet.
"""

import numpy as np
from PIL import Image

import tensorflow as tf
from keras.applications import EfficientNetV2S
from keras.applications.efficientnet_v2 import preprocess_input, decode_predictions


# ---------------------------------------------------------------------------
# 1. Carga del modelo (se hace una sola vez gracias al caché de Streamlit)
# ---------------------------------------------------------------------------

def load_model():
    """
    Carga EfficientNetV2S con pesos preentrenados de ImageNet.
    include_top=True → incluye la cabeza de clasificación original (1000 clases).
    """
    model = EfficientNetV2S(weights="imagenet", include_top=True)
    return model


# ---------------------------------------------------------------------------
# 2. Preprocesamiento de imagen
# ---------------------------------------------------------------------------

def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Recibe una imagen PIL, la redimensiona al tamaño esperado por
    EfficientNetV2S (384×384) y aplica el preprocesamiento estándar del modelo.

    Retorna un array listo para model.predict().
    """
    # EfficientNetV2S espera imágenes de 384×384 píxeles
    image = image.convert("RGB")
    image = image.resize((384, 384))

    # Convertir a array NumPy y agregar dimensión de batch
    x = np.array(image, dtype=np.float32)
    x = np.expand_dims(x, axis=0)        # shape: (1, 384, 384, 3)

    # Normalización propia de EfficientNetV2
    x = preprocess_input(x)

    return x


# ---------------------------------------------------------------------------
# 3. Predicción
# ---------------------------------------------------------------------------

def predict(model, image: Image.Image, top_k: int = 5) -> list[dict]:
    """
    Recibe el modelo y una imagen PIL.
    Retorna una lista con las top_k predicciones, cada una con:
        - rank       : posición (1 = más probable)
        - class_id   : código ImageNet (ej. 'n02504013')
        - label      : nombre legible en inglés (ej. 'Indian_elephant')
        - confidence : porcentaje de confianza (0.0 – 100.0)
    """
    x = preprocess_image(image)
    preds = model.predict(x, verbose=0)

    # decode_predictions devuelve [(class_id, label, prob), ...]
    decoded = decode_predictions(preds, top=top_k)[0]

    results = []
    for rank, (class_id, label, prob) in enumerate(decoded, start=1):
        results.append({
            "rank"      : rank,
            "class_id"  : class_id,
            "label"     : label.replace("_", " ").title(),
            "confidence": round(float(prob) * 100, 2),
        })

    return results
