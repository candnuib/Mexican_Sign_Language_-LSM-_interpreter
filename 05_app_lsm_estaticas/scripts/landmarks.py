"""
landmarks.py - Extracción de landmarks de la mano con MediaPipe Tasks (.task)
y preprocesamiento/normalización desacoplado para el modelo Keras.
"""

import os
from typing import List, Tuple, Optional, Any
import numpy as np
import cv2

# Importación condicional de MediaPipe y Tasks API
MEDIAPIPE_AVAILABLE = False
TASKS_AVAILABLE = False
LEGACY_SOLUTIONS_AVAILABLE = False

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True

    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        TASKS_AVAILABLE = True
    except (ImportError, AttributeError):
        TASKS_AVAILABLE = False

    try:
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            LEGACY_SOLUTIONS_AVAILABLE = True
    except Exception:
        LEGACY_SOLUTIONS_AVAILABLE = False

except ImportError:
    mp = None


# Conexiones anatómicas estándar de los 21 landmarks de la mano
HAND_CONNECTIONS = [
    # Pulgar
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Índice
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Medio
    (9, 10), (10, 11), (11, 12),
    # Anular
    (13, 14), (14, 15), (15, 16),
    # Meñique
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Nudillos / Palma
    (5, 9), (9, 13), (13, 17)
]


# ==============================================================================
# FUNCIÓN DE PREPROCESAMIENTO Y NORMALIZACIÓN
# ==============================================================================
def preprocess_landmarks(landmarks, mode: str = "raw") -> np.ndarray:
    """
    Transforma los 21 puntos clave (landmarks) de la mano en un vector (1, 63).

    Modos:
    ------
    - 'raw': Coordenadas directas [x, y, z] de MediaPipe (0.0 a 1.0 para x,y).
             Este es el formato estándar usado al extraer landmarks de fotos con .task.
    - 'relative_to_wrist': Resta la muñeca (x0, y0, z0) a todos los puntos.
    - 'scaled_relative': Relativo a muñeca y dividido por la distancia euclidiana máxima.
    - 'min_max': Normalización min-max de la caja contenedora de la mano.
    """
    coords = []
    for lm in landmarks:
        if hasattr(lm, "x") and hasattr(lm, "y") and hasattr(lm, "z"):
            coords.append([float(lm.x), float(lm.y), float(lm.z)])
        elif isinstance(lm, (list, tuple, np.ndarray)) and len(lm) >= 3:
            coords.append([float(lm[0]), float(lm[1]), float(lm[2])])
        else:
            raise ValueError(f"Formato de landmark inválido: {type(lm)}")

    pts = np.array(coords, dtype=np.float32)  # (21, 3)
    if pts.shape[0] != 21:
        raise ValueError(f"Se esperaban 21 puntos, se obtuvieron {pts.shape[0]}")

    if mode == "raw":
        # Formato directo [x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]
        feature_vector = pts.flatten()

    elif mode == "relative_to_wrist":
        wrist = pts[0].copy()
        feature_vector = (pts - wrist).flatten()

    elif mode == "scaled_relative":
        wrist = pts[0].copy()
        rel_pts = pts - wrist
        max_dist = np.max(np.linalg.norm(rel_pts, axis=1))
        if max_dist > 1e-6:
            rel_pts = rel_pts / max_dist
        feature_vector = rel_pts.flatten()

    elif mode == "min_max":
        min_vals = np.min(pts, axis=0)
        max_vals = np.max(pts, axis=0)
        diff = max_vals - min_vals
        diff[diff < 1e-6] = 1.0
        feature_vector = ((pts - min_vals) / diff).flatten()

    else:
        print(f"[landmarks.py] Modo '{mode}' no reconocido. Usando 'raw'.")
        feature_vector = pts.flatten()

    return np.expand_dims(feature_vector.astype(np.float32), axis=0)


# ==============================================================================
# CLASE EXTRACTORA DE LANDMARKS (HandLandmarkExtractor)
# ==============================================================================
class HandLandmarkExtractor:
    """
    Extrae landmarks de manos usando el modelo MediaPipe Tasks (.task).
    Cuenta con respaldo para la API clásica solutions.hands si correspondiera.
    """

    def __init__(
        self,
        task_path: Optional[str] = None,
        min_detection_confidence: float = 0.4,
        min_presence_confidence: float = 0.4,
        min_tracking_confidence: float = 0.4,
        preprocess_mode: str = "raw"
    ):
        if task_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            task_path = os.path.join(base_dir, "models", "hand_landmarker.task")
        self.task_path = task_path
        self.preprocess_mode = preprocess_mode
        self.detector = None
        self.is_ready = False
        self.engine_type = "none"

        self._init_detector(
            min_detection_confidence, min_presence_confidence, min_tracking_confidence
        )

    def _init_detector(self, min_det: float, min_pres: float, min_track: float):
        """Inicializa el detector con .task o con solutions.hands"""
        # 1. Intentar con MediaPipe Tasks API y el archivo hand_landmarker.task
        if TASKS_AVAILABLE and os.path.exists(self.task_path):
            try:
                base_options = python.BaseOptions(model_asset_path=self.task_path)
                options = vision.HandLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=min_det,
                    min_hand_presence_confidence=min_pres,
                    min_tracking_confidence=min_track
                )
                self.detector = vision.HandLandmarker.create_from_options(options)
                self.engine_type = "tasks_api"
                self.is_ready = True
                print(f"[landmarks.py] MediaPipe HandLandmarker inicializado con '{self.task_path}'")
                return
            except Exception as e:
                print(f"[landmarks.py] Error al cargar HandLandmarker Tasks: {e}")

        # 2. Intentar con la API clásica de MediaPipe Solutions
        if LEGACY_SOLUTIONS_AVAILABLE:
            try:
                self.detector = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=min_det,
                    min_tracking_confidence=min_track
                )
                self.engine_type = "solutions_api"
                self.is_ready = True
                print("[landmarks.py] MediaPipe solutions.hands inicializado.")
                return
            except Exception as e:
                print(f"[landmarks.py] Error al cargar solutions.hands: {e}")

        print("[landmarks.py] ADVERTENCIA: No se pudo inicializar ningún detector de MediaPipe.")
        self.is_ready = False

    def process_frame(
        self, frame_bgr: np.ndarray, draw_overlay: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Any]]:
        """
        Procesa el fotograma actual BGR:
        1. Ejecuta la detección con el detector .task activo.
        2. Si detecta mano, dibuja el esqueleto y conexiones en el frame.
        3. Convierte las coordenadas al vector (1, 63) con preprocess_landmarks().
        """
        if not self.is_ready or frame_bgr is None:
            return frame_bgr, None, None

        out_frame = frame_bgr.copy()
        first_hand_landmarks = None

        # A) Inferencia con Tasks API (.task)
        if self.engine_type == "tasks_api":
            try:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                detection_result = self.detector.detect(mp_image)

                if detection_result.hand_landmarks and len(detection_result.hand_landmarks) > 0:
                    first_hand_landmarks = detection_result.hand_landmarks[0]
            except Exception as e:
                print(f"[landmarks.py] Error en detección Tasks: {e}")

        # B) Inferencia con Solutions API clásica
        elif self.engine_type == "solutions_api":
            try:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False
                res = self.detector.process(frame_rgb)
                if res.multi_hand_landmarks:
                    first_hand_landmarks = res.multi_hand_landmarks[0].landmark
            except Exception as e:
                print(f"[landmarks.py] Error en detección Solutions: {e}")

        # Si no se detectó ninguna mano
        if first_hand_landmarks is None:
            return out_frame, None, None

        # Dibujar landmarks y conexiones directamente sobre el frame OpenCV
        if draw_overlay:
            self._draw_landmarks_on_image(out_frame, first_hand_landmarks)

        # Preprocesar a vector (1, 63)
        try:
            feature_vector = preprocess_landmarks(
                first_hand_landmarks, mode=self.preprocess_mode
            )
        except Exception as e:
            print(f"[landmarks.py] Error al preprocesar vector: {e}")
            feature_vector = None

        return out_frame, feature_vector, first_hand_landmarks

    def _draw_landmarks_on_image(self, image: np.ndarray, landmarks):
        """Dibuja conexiones y articulaciones con colores nítidos y alta visibilidad."""
        h, w, _ = image.shape

        # 1. Dibujar líneas de conexión anatómicas
        for p1_idx, p2_idx in HAND_CONNECTIONS:
            lm1 = landmarks[p1_idx]
            lm2 = landmarks[p2_idx]
            pt1 = (int(lm1.x * w), int(lm1.y * h))
            pt2 = (int(lm2.x * w), int(lm2.y * h))
            # Línea verde esmeralda brillante
            cv2.line(image, pt1, pt2, (80, 240, 120), 2, cv2.LINE_AA)

        # 2. Dibujar puntos de landmarks
        for idx, lm in enumerate(landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)
            # Muñeca y puntas de los dedos con tamaño mayor
            is_tip = idx in (4, 8, 12, 16, 20)
            radius = 6 if is_tip else 4
            outer_color = (0, 160, 255) if is_tip else (255, 255, 255)
            inner_color = (0, 80, 255) if is_tip else (0, 200, 255)

            cv2.circle(image, (cx, cy), radius + 1, outer_color, -1, cv2.LINE_AA)
            cv2.circle(image, (cx, cy), radius - 1, inner_color, -1, cv2.LINE_AA)

    def close(self):
        """Libera los recursos del detector."""
        if self.detector is not None:
            try:
                self.detector.close()
            except Exception:
                pass
