"""
config.py - Configuración central para el Intérprete LSM en tiempo real.
Permite personalizar rutas, hiperparámetros de detección, etiquetas y audio.
"""

import os
from typing import List, Dict

# ==============================================================================
# 1. RUTAS Y MODELOS
# ==============================================================================
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPTS_DIR)
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Ruta del modelo neuronal entrenado (Keras 3 / static_letters.keras o modelo_lsm.keras)
MODEL_NAME = "static_letters.keras"
MODEL_PATH = os.path.join(MODELS_DIR, MODEL_NAME)

if not os.path.exists(MODEL_PATH):
    fallback_model = os.path.join(MODELS_DIR, "modelo_lsm.keras")
    if os.path.exists(fallback_model):
        MODEL_PATH = fallback_model

# Ruta del modelo de MediaPipe Tasks (.task)
HAND_LANDMARKER_TASK = os.path.join(MODELS_DIR, "hand_landmarker.task")

# Ruta al archivo de etiquetas (labels.txt)
LABELS_FILE = os.path.join(MODELS_DIR, "labels.txt")

def load_labels(filepath: str) -> List[str]:
    """Carga las etiquetas desde un archivo de texto o devuelve la lista por defecto."""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                labels = [line.strip().upper() for line in f.readlines() if line.strip()]
            if labels:
                return labels
        except Exception as e:
            print(f"[config] Error al leer {filepath}: {e}")

    # Lista de 21 clases estáticas LSM
    return [
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "L",
        "M", "N", "O", "P", "R", "S", "T", "U", "V", "W", "Y"
    ]

# Lista editable de etiquetas en memoria
LABELS: List[str] = load_labels(LABELS_FILE)


# ==============================================================================
# 2. UMBRALES DE DETECCIÓN Y ESTABILIDAD
# ==============================================================================
# Umbral mínimo de confianza (50% por defecto, ajustable de 30% a 95% en la UI)
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.50

# Número de frames consecutivos necesarios para considerar la seña estable (ajustable de 1 a 20)
DEFAULT_STABILITY_FRAMES: int = 5

# Tolerancia a parpadeo: frames perdidos tolerados antes de reiniciar contador
MAX_MISSING_FRAMES_TOLERANCE: int = 3

# Modo de autocaptura (manos libres)
DEFAULT_AUTO_CAPTURE: bool = False
AUTO_CAPTURE_COOLDOWN_SEC: float = 1.5

# Efecto espejo en la cámara (Flip horizontal)
DEFAULT_MIRROR_CAMERA: bool = True


# ==============================================================================
# 3. PREPROCESAMIENTO Y NORMALIZACIÓN DE LANDMARKS
# ==============================================================================
# "raw": Coordenadas directas [x, y, z] devueltas por hand_landmarker.task (formato original de entrenamiento).
# "relative_to_wrist": Resta las coordenadas de la muñeca (x0, y0, z0).
# "scaled_relative": Relativo a la muñeca y escalado por la distancia máxima.
# "min_max": Normalización basada en el cuadro delimitador de la mano.
DEFAULT_PREPROCESS_MODE: str = "raw"


# ==============================================================================
# 4. CAPTURA DE VIDEO Y MEDIAPIPE
# ==============================================================================
CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
TARGET_FPS: int = 30

MP_MAX_NUM_HANDS: int = 1
MP_MIN_HAND_DETECTION_CONFIDENCE: float = 0.4
MP_MIN_HAND_PRESENCE_CONFIDENCE: float = 0.4
MP_MIN_TRACKING_CONFIDENCE: float = 0.4


# ==============================================================================
# 5. SALIDA DE AUDIO (TTS) Y PRONUNCIACIÓN EN ESPAÑOL
# ==============================================================================
SPANISH_LETTER_NAMES: Dict[str, str] = {
    "A": "A",
    "B": "Be",
    "C": "Ce",
    "D": "De",
    "E": "E",
    "F": "Efe",
    "G": "Ge",
    "H": "Hache",
    "I": "I",
    "J": "Jota",
    "K": "Ka",
    "L": "Ele",
    "M": "Eme",
    "N": "Ene",
    "Ñ": "Eñe",
    "O": "O",
    "P": "Pe",
    "Q": "Cu",
    "R": "Erre",
    "S": "Ese",
    "T": "Te",
    "U": "U",
    "V": "Uve",
    "W": "Doble u",
    "X": "Equis",
    "Y": "I griega",
    "Z": "Zeta"
}

TTS_SPEECH_RATE: int = 150
TTS_VOLUME: float = 1.0
TTS_LANGUAGE_HINTS = ["es", "spa", "spanish", "es-es", "es-mx"]


# ==============================================================================
# 6. CONFIGURACIÓN VISUAL Y DE INTERFAZ (UI)
# ==============================================================================
UI_THEME = {
    "bg_main": "#121824",
    "bg_card": "#1e293b",
    "bg_card_alt": "#0f172a",
    "fg_text": "#f8fafc",
    "fg_muted": "#94a3b8",
    "accent_primary": "#4f46e5",
    "accent_hover": "#4338ca",
    "success": "#10b981",
    "warning": "#f59e0b",
    "danger": "#ef4444",
    "border": "#334155"
}
