from pathlib import Path
import threading
import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageTk
import tensorflow as tf

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


# ==========================================
# 1. RUTAS Y CONFIGURACIÓN
# ==========================================
BASE_DIR = Path(__file__).resolve().parent


def resolve_asset_path(filename: str) -> Path:
    """Busca primero en ../modelos/ (como en test_model.py) y luego en la carpeta actual."""
    candidate_parent_models = BASE_DIR.parent / "modelos" / filename
    if candidate_parent_models.exists():
        return candidate_parent_models
    return BASE_DIR / filename


MODEL_PATH = str(resolve_asset_path("static_letters.keras"))
LABELS_PATH = resolve_asset_path("labels.txt")
HAND_TASK_PATH = str(resolve_asset_path("hand_landmarker.task"))

CONFIDENCE_THRESHOLD = 0.70     # Umbral mínimo de similitud (0.70 = 70%)
STABLE_FRAMES_REQUIRED = 6      # Predicciones consecutivas iguales para habilitar captura
INFER_EVERY_N_FRAMES = 2        # Ejecuta detección + modelo cada 2 frames para mayor fluidez
DRAW_LANDMARKS = False          # True para dibujar puntos de la mano, False para más fluidez
CAMERA_INDEX = 0

SPEAK_LETTERS = True
SPEAK_WORDS_ON_SPACE = True
SPEAK_LETTER_RATE = 145
SPEAK_WORD_RATE = 160


def load_labels(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró '{path}'.")
    with path.open("r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]
    if not labels:
        raise ValueError(f"'{path}' está vacío.")
    return labels


# ==========================================
# 2. EXTRACCIÓN EXACTA (COMO EN test_model.py)
# ==========================================
def extract_features(hand_landmarks) -> np.ndarray:
    """Extrae X, Y, Z de los 21 landmarks sin alterar escala (63 features)."""
    datos = []
    for punto in hand_landmarks:
        datos.append(punto.x)
        datos.append(punto.y)
        datos.append(punto.z)
    return np.array([datos], dtype=np.float32)


# ==========================================
# 3. MOTOR DE VOZ (TTS EN HILO SECUNDARIO)
# ==========================================
class VoiceEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self.available = pyttsx3 is not None

    def speak(self, text: str, rate: int = 155) -> None:
        text = text.strip()
        if not text or not self.available:
            return

        def _worker():
            with self._lock:
                try:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", rate)
                    selected_voice = None
                    for voice in engine.getProperty("voices"):
                        v_id = (voice.id or "").lower()
                        name = (voice.name or "").lower()
                        langs = " ".join(
                            l.decode("utf-8", errors="ignore").lower()
                            if isinstance(l, bytes)
                            else str(l).lower()
                            for l in (voice.languages or [])
                        )
                        if any(
                            tag in v_id or tag in name or tag in langs
                            for tag in ("es-mx", "es_mx", "spanish", "es")
                        ):
                            selected_voice = voice.id
                            break
                    if selected_voice:
                        engine.setProperty("voice", selected_voice)
                    engine.say(text)
                    engine.runAndWait()
                    engine.stop()
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()


# ==========================================
# 4. APLICACIÓN PRINCIPAL
# ==========================================
class SignInterpreterApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Intérprete LSM - Captura, Espacio y Voz")
        self.root.geometry("1020x650")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.voice = VoiceEngine()
        self.cap = None
        self.detector = None

        try:
            self.etiquetas = load_labels(LABELS_PATH)
            self.modelo = tf.keras.models.load_model(MODEL_PATH)

            if not Path(HAND_TASK_PATH).exists():
                raise FileNotFoundError(f"No se encontró '{HAND_TASK_PATH}'.")

            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=HAND_TASK_PATH),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.detector = mp_vision.HandLandmarker.create_from_options(options)

            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            if not self.cap.isOpened():
                raise RuntimeError("No se pudo abrir la cámara.")
        except Exception as exc:
            messagebox.showerror("Error de inicialización", str(exc))
            self.on_close()
            raise

        self.current_label = None
        self.current_conf = 0.0
        self.stable_count = 0
        self.is_valid_to_capture = False

        self.frame_counter = 0
        self.last_result = None
        self.last_prediction = None  # (letra, conf)

        self._build_ui()
        self._bind_shortcuts()
        self.update_frame()

    def _build_ui(self):
        main_frame = tk.Frame(self.root, padx=12, pady=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        left_frame = tk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        self.video_label = tk.Label(left_frame, bg="#111111")
        self.video_label.pack(fill=tk.BOTH, expand=True)

        right_frame = tk.Frame(main_frame, width=360)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        right_frame.pack_propagate(False)

        tk.Label(right_frame, text="Detección actual", font=("Arial", 12, "bold")).pack(anchor="w")

        self.pred_label = tk.Label(right_frame, text="Letra: -", font=("Arial", 28, "bold"))
        self.pred_label.pack(anchor="w", pady=(4, 0))

        self.conf_label = tk.Label(right_frame, text="Similitud: 0.0%", font=("Arial", 12))
        self.conf_label.pack(anchor="w")

        self.status_label = tk.Label(
            right_frame,
            text="Estado: Sin mano detectada",
            font=("Arial", 10, "bold"),
            fg="#666666",
        )
        self.status_label.pack(anchor="w", pady=(4, 12))

        self.capture_btn = tk.Button(
            right_frame,
            text="Capturar letra (Enter)",
            font=("Arial", 11, "bold"),
            bg="#2563eb",
            fg="white",
            activebackground="#1d4ed8",
            activeforeground="white",
            pady=8,
            command=self.capture_letter,
        )
        self.capture_btn.pack(fill=tk.X, pady=(0, 6))

        self.space_btn = tk.Button(
            right_frame,
            text="Espacio y decir palabra (Espacio)",
            font=("Arial", 10, "bold"),
            bg="#0f766e",
            fg="white",
            activebackground="#115e59",
            activeforeground="white",
            pady=6,
            command=self.insert_space,
        )
        self.space_btn.pack(fill=tk.X, pady=(0, 12))

        tk.Label(right_frame, text="Texto escrito", font=("Arial", 12, "bold")).pack(anchor="w")

        self.text_box = tk.Text(right_frame, height=7, font=("Arial", 18), wrap=tk.WORD)
        self.text_box.pack(fill=tk.BOTH, expand=True, pady=(4, 10))

        row1 = tk.Frame(right_frame)
        row1.pack(fill=tk.X, pady=(0, 6))

        tk.Button(row1, text="Borrar último", font=("Arial", 10), command=self.delete_last_char).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4)
        )
        tk.Button(row1, text="Limpiar todo", font=("Arial", 10), command=self.clear_text).pack(
            side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0)
        )

        tk.Button(
            right_frame,
            text="Leer todo el texto",
            font=("Arial", 10, "bold"),
            command=self.speak_all_text,
        ).pack(fill=tk.X)

        if not self.voice.available:
            tk.Label(
                right_frame,
                text="Nota: instala pyttsx3 para activar voz.",
                font=("Arial", 9),
                fg="#b45309",
            ).pack(anchor="w", pady=(6, 0))

    def _bind_shortcuts(self):
        self.root.bind("<Return>", lambda _e: self.capture_letter())
        self.root.bind("<space>", lambda _e: (self.insert_space(), "break"))
        self.root.bind("<BackSpace>", lambda _e: (self.delete_last_char(), "break"))

    def capture_letter(self):
        if not self.is_valid_to_capture or not self.current_label:
            return
        self.text_box.insert(tk.END, self.current_label)
        self.text_box.see(tk.END)
        if SPEAK_LETTERS:
            self.voice.speak(self.current_label.lower(), rate=SPEAK_LETTER_RATE)

    def insert_space(self):
        content = self.text_box.get("1.0", "end-1c")
        self.text_box.insert(tk.END, " ")
        self.text_box.see(tk.END)

        if SPEAK_WORDS_ON_SPACE and content.strip():
            last_word = content.rstrip().split()[-1]
            self.voice.speak(last_word, rate=SPEAK_WORD_RATE)

    def delete_last_char(self):
        content = self.text_box.get("1.0", "end-1c")
        if content:
            self.text_box.delete("1.0", tk.END)
            self.text_box.insert("1.0", content[:-1])

    def clear_text(self):
        self.text_box.delete("1.0", tk.END)

    def speak_all_text(self):
        content = self.text_box.get("1.0", "end-1c").strip()
        if content:
            self.voice.speak(content, rate=SPEAK_WORD_RATE)

    def update_frame(self):
        if self.cap and self.cap.isOpened() and self.detector:
            ok, frame = self.cap.read()
            if ok:
                frame = cv2.flip(frame, 1)
                self.frame_counter += 1

                run_inference = (
                    self.frame_counter % INFER_EVERY_N_FRAMES == 0
                    or self.last_result is None
                )

                if run_inference:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    self.last_result = self.detector.detect(mp_image)

                    if self.last_result.hand_landmarks:
                        mano = self.last_result.hand_landmarks[0]
                        entrada = extract_features(mano)
                        probs = self.modelo(entrada, training=False).numpy()[0]
                        indice = int(np.argmax(probs))
                        conf = float(probs[indice])
                        letra = self.etiquetas[indice] if indice < len(self.etiquetas) else "?"
                        self.last_prediction = (letra, conf)

                        if letra == self.current_label:
                            self.stable_count += 1
                        else:
                            self.current_label = letra
                            self.stable_count = 1

                        self.current_conf = conf
                        meets_conf = conf >= CONFIDENCE_THRESHOLD
                        meets_stability = self.stable_count >= STABLE_FRAMES_REQUIRED
                        self.is_valid_to_capture = meets_conf and meets_stability
                    else:
                        self.last_prediction = None
                        self.current_label = None
                        self.current_conf = 0.0
                        self.stable_count = 0
                        self.is_valid_to_capture = False

                if self.last_result and self.last_result.hand_landmarks and self.last_prediction:
                    mano = self.last_result.hand_landmarks[0]
                    letra, conf = self.last_prediction

                    self.pred_label.config(text=f"Letra: {letra}")
                    self.conf_label.config(text=f"Similitud: {conf * 100:.1f}%")

                    if self.is_valid_to_capture:
                        self.status_label.config(text="Estado: Listo para capturar", fg="#15803d")
                    elif conf < CONFIDENCE_THRESHOLD:
                        self.status_label.config(
                            text=f"Estado: Similitud menor al {CONFIDENCE_THRESHOLD * 100:.0f}%",
                            fg="#b45309",
                        )
                    else:
                        self.status_label.config(
                            text=f"Estado: Estabilizando ({self.stable_count}/{STABLE_FRAMES_REQUIRED})",
                            fg="#1d4ed8",
                        )

                    if DRAW_LANDMARKS:
                        alto, ancho, _ = frame.shape
                        for p in mano:
                            x = int(p.x * ancho)
                            y = int(p.y * alto)
                            cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

                    cv2.putText(
                        frame,
                        f"{letra} ({conf * 100:.1f}%)",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (0, 255, 0),
                        2,
                    )
                else:
                    self.pred_label.config(text="Letra: -")
                    self.conf_label.config(text="Similitud: 0.0%")
                    self.status_label.config(text="Estado: Sin mano detectada", fg="#666666")
                    cv2.putText(
                        frame,
                        "Sin mano / No hand",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )

                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_pil = Image.fromarray(img_rgb)
                img_tk = ImageTk.PhotoImage(image=img_pil)
                self.video_label.imgtk = img_tk
                self.video_label.configure(image=img_tk)

        self.root.after(15, self.update_frame)

    def on_close(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        if self.detector:
            self.detector.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SignInterpreterApp(root)
    root.mainloop()
