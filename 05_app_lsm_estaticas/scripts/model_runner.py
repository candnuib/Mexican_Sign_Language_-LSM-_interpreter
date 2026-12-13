"""
model_runner.py - Cargador e inferencia del modelo neuronal Keras para LSM.
Carga 'modelo_lsm.keras' y realiza predicciones en tiempo real sobre el vector de 63 landmarks.
Incluye manejo de excepciones y modo simulación si TensorFlow no estuviera instalado.
"""

import os
from typing import List, Tuple, Optional
import numpy as np

# Intentar importar TensorFlow / Keras
KERAS_AVAILABLE = False
load_model_fn = None

try:
    import keras
    load_model_fn = keras.models.load_model
    KERAS_AVAILABLE = True
except ImportError:
    try:
        import tensorflow as tf
        load_model_fn = tf.keras.models.load_model
        KERAS_AVAILABLE = True
    except ImportError:
        KERAS_AVAILABLE = False


class SignModelPredictor:
    """
    Gestiona la carga de 'modelo_lsm.keras' y la predicción en tiempo real.
    """

    def __init__(self, model_path: str, labels: List[str]):
        self.model_path = model_path
        self.labels = labels
        self.model = None
        self.is_loaded = False
        self.status_message = ""

        self._load_model()

    def _load_model(self):
        """Intenta cargar el archivo de modelo .keras"""
        if not KERAS_AVAILABLE:
            self.status_message = "TensorFlow/Keras no está instalado. Modo demostración activo."
            print(f"[model_runner.py] {self.status_message}")
            return

        if not os.path.exists(self.model_path):
            self.status_message = f"Archivo de modelo '{self.model_path}' no encontrado."
            print(f"[model_runner.py] {self.status_message}")
            return

        try:
            print(f"[model_runner.py] Cargando modelo desde: {self.model_path}...")
            self.model = load_model_fn(self.model_path, compile=False)
            self.is_loaded = True
            self.status_message = f"Modelo cargado: {os.path.basename(self.model_path)} ({len(self.labels)} clases)"
            print(f"[model_runner.py] {self.status_message}")
        except Exception as e:
            self.status_message = f"Error al cargar el modelo: {e}"
            print(f"[model_runner.py] {self.status_message}")
            self.model = None
            self.is_loaded = False

    def predict(self, feature_vector: np.ndarray) -> Tuple[Optional[str], float, Optional[np.ndarray]]:
        """
        Ejecuta la inferencia sobre el vector de características de 63 dimensiones (1, 63).

        Retorna:
        --------
        (letra_detectada, confianza, vector_probabilidades_completas)
        """
        if feature_vector is None:
            return None, 0.0, None

        if not self.is_loaded or self.model is None:
            # Modo demostración / simulación si no hay modelo disponible
            return None, 0.0, None

        try:
            # Predicción con el modelo
            preds = self.model(feature_vector, training=False)
            if hasattr(preds, "numpy"):
                probabilities = preds.numpy()[0]
            else:
                probabilities = np.array(preds)[0]

            best_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[best_idx])

            if 0 <= best_idx < len(self.labels):
                detected_letter = self.labels[best_idx]
            else:
                detected_letter = f"Clase_{best_idx}"

            return detected_letter, confidence, probabilities

        except Exception as e:
            print(f"[model_runner.py] Error durante inferencia: {e}")
            return None, 0.0, None
