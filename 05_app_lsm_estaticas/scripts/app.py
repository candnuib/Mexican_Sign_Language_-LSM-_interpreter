"""
app.py - Aplicación de escritorio principal para el Intérprete LSM en tiempo real.
Combina Tkinter, OpenCV, MediaPipe Hands y TensorFlow/Keras con salida de audio TTS.
Diseñada para demostración interactiva fluida, visualmente atractiva y robusta.
"""

import sys
import os
import time
import threading
from typing import Optional
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

# Importar módulos del proyecto
import config
from landmarks import HandLandmarkExtractor, MEDIAPIPE_AVAILABLE
from model_runner import SignModelPredictor, KERAS_AVAILABLE
from tts import TTSEngine


class VideoCaptureThread:
    """
    Hilo dedicado para la captura de cámara OpenCV.
    Evita que la lectura de fotogramas bloquee el ciclo de eventos de Tkinter.
    """
    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.cap = None
        self.running = False
        self.lock = threading.Lock()
        self.latest_frame: Optional[np.ndarray] = None
        self.is_opened = False

        self._start_camera()

    def _start_camera(self):
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.is_opened = True
                self.running = True
                self.thread = threading.Thread(target=self._update_loop, daemon=True)
                self.thread.start()
            else:
                self.is_opened = False
                print(f"[app.py] No se pudo abrir la cámara con índice {self.camera_index}.")
        except Exception as e:
            self.is_opened = False
            print(f"[app.py] Excepción al inicializar cámara: {e}")

    def _update_loop(self):
        while self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                # Espejar la imagen horizontalmente para efecto de espejo natural
                frame = cv2.flip(frame, 1)
                with self.lock:
                    self.latest_frame = frame
            else:
                time.sleep(0.02)

    def read(self) -> Optional[np.ndarray]:
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None

    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class LSMInterpreterApp:
    """
    Controlador principal de la interfaz gráfica y la lógica de detección de LSM.
    """
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Intérprete LSM en Tiempo Real - Lengua de Señas Mexicana")
        self.root.geometry("1180x780")
        self.root.minsize(1000, 680)

        # Aplicar paleta de colores moderna
        self.theme = config.UI_THEME
        self.root.configure(bg=self.theme["bg_main"])

        # Inicializar subsistemas
        print("[app.py] Iniciando subsistemas...")
        self.tts = TTSEngine()
        self.predictor = SignModelPredictor(config.MODEL_PATH, config.LABELS)
        self.landmark_extractor = HandLandmarkExtractor(
            task_path=config.HAND_LANDMARKER_TASK,
            min_detection_confidence=config.MP_MIN_HAND_DETECTION_CONFIDENCE,
            min_presence_confidence=config.MP_MIN_HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MP_MIN_TRACKING_CONFIDENCE,
            preprocess_mode=config.DEFAULT_PREPROCESS_MODE
        )
        self.video_stream = VideoCaptureThread(
            config.CAMERA_INDEX, config.CAMERA_WIDTH, config.CAMERA_HEIGHT
        )

        # Variables de estado de reconocimiento
        self.confidence_threshold = tk.DoubleVar(value=config.DEFAULT_CONFIDENCE_THRESHOLD)
        self.stability_frames_target = tk.IntVar(value=config.DEFAULT_STABILITY_FRAMES)
        self.auto_capture_enabled = tk.BooleanVar(value=config.DEFAULT_AUTO_CAPTURE)
        self.preprocess_mode_var = tk.StringVar(value=config.DEFAULT_PREPROCESS_MODE)

        self.current_letter: Optional[str] = None
        self.current_confidence: float = 0.0
        self.consecutive_stable_frames: int = 0
        self.missing_frames_count: int = 0
        self.is_posture_stable: bool = False
        self.last_auto_capture_time: float = 0.0

        # Métricas de FPS
        self.fps = 0.0
        self.frame_count = 0
        self.last_fps_time = time.time()

        # Construir Interfaz
        self._build_ui()
        self._bind_keyboard_shortcuts()

        # Iniciar ciclo de refresco de video
        self._refresh_video_loop()

        # Manejador de cierre de ventana
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ==========================================================================
    # CONSTRUCCIÓN DE LA INTERFAZ (UI)
    # ==========================================================================
    def _build_ui(self):
        # 1. Contenedor Superior (Título y badges de estado)
        header_frame = tk.Frame(self.root, bg=self.theme["bg_main"], pady=8, padx=16)
        header_frame.pack(fill=tk.X)

        title_lbl = tk.Label(
            header_frame,
            text="🤟 Intérprete LSM - Tiempo Real",
            font=("Helvetica", 18, "bold"),
            fg=self.theme["fg_text"],
            bg=self.theme["bg_main"]
        )
        title_lbl.pack(side=tk.LEFT)

        # Badges informativos de dependencias
        status_box = tk.Frame(header_frame, bg=self.theme["bg_main"])
        status_box.pack(side=tk.RIGHT)

        keras_color = self.theme["success"] if (KERAS_AVAILABLE and self.predictor.is_loaded) else self.theme["warning"]
        keras_text = f"Modelo: {os.path.basename(self.predictor.model_path)}" if self.predictor.is_loaded else "Modelo: No cargado (Simulación)"
        self.badge_model = tk.Label(
            status_box, text=f" ● {keras_text} ",
            font=("Helvetica", 9, "bold"), fg=self.theme["fg_text"], bg=keras_color, padx=6, pady=2
        )
        self.badge_model.pack(side=tk.LEFT, padx=4)

        mp_ready = MEDIAPIPE_AVAILABLE and self.landmark_extractor.is_ready
        mp_color = self.theme["success"] if mp_ready else self.theme["danger"]
        if not MEDIAPIPE_AVAILABLE:
            mp_text = "MediaPipe: Falta instalar"
        elif self.landmark_extractor.is_ready:
            mp_text = "MediaPipe: OK (.task)" if self.landmark_extractor.engine_type == "tasks_api" else "MediaPipe: OK"
        else:
            mp_text = "MediaPipe: Error al cargar"
        self.badge_mp = tk.Label(
            status_box, text=f" ● {mp_text} ",
            font=("Helvetica", 9, "bold"), fg=self.theme["fg_text"], bg=mp_color, padx=6, pady=2
        )
        self.badge_mp.pack(side=tk.LEFT, padx=4)

        # 2. Contenedor Principal (Panel Dividido Izquierda / Derecha)
        main_content = tk.Frame(self.root, bg=self.theme["bg_main"], padx=14, pady=6)
        main_content.pack(fill=tk.BOTH, expand=True)

        # ------------------ PANEL IZQUIERDO: VIDEO Y DETECCIÓN ------------------
        left_panel = tk.Frame(main_content, bg=self.theme["bg_card"], bd=1, relief=tk.SOLID)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        # Canvas para video en vivo
        self.video_canvas = tk.Canvas(
            left_panel, width=640, height=480,
            bg=self.theme["bg_card_alt"], highlightthickness=0
        )
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Card de estado de detección y estabilidad
        detection_card = tk.Frame(left_panel, bg=self.theme["bg_card_alt"], padx=12, pady=10)
        detection_card.pack(fill=tk.X, padx=8, pady=(0, 8))

        # Fila 1: Letra actual y porcentaje de confianza
        det_row1 = tk.Frame(detection_card, bg=self.theme["bg_card_alt"])
        det_row1.pack(fill=tk.X)

        self.lbl_letter_badge = tk.Label(
            det_row1, text="--",
            font=("Helvetica", 32, "bold"),
            fg=self.theme["fg_text"],
            bg=self.theme["border"],
            width=3, height=1
        )
        self.lbl_letter_badge.pack(side=tk.LEFT, padx=(0, 12))

        det_info = tk.Frame(det_row1, bg=self.theme["bg_card_alt"])
        det_info.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.lbl_detected_text = tk.Label(
            det_info, text="Detectando letra...",
            font=("Helvetica", 14, "bold"),
            fg=self.theme["fg_text"],
            bg=self.theme["bg_card_alt"],
            anchor="w"
        )
        self.lbl_detected_text.pack(fill=tk.X)

        self.lbl_confidence_val = tk.Label(
            det_info, text="Confianza: 0.0%",
            font=("Helvetica", 11),
            fg=self.theme["fg_muted"],
            bg=self.theme["bg_card_alt"],
            anchor="w"
        )
        self.lbl_confidence_val.pack(fill=tk.X)

        # Barra de progreso visual para la confianza
        self.progress_conf = ttk.Progressbar(det_info, orient="horizontal", mode="determinate", maximum=100)
        self.progress_conf.pack(fill=tk.X, pady=(4, 0))

        # Fila 2: Indicador visual de estabilidad
        det_row2 = tk.Frame(detection_card, bg=self.theme["bg_card_alt"], pady=8)
        det_row2.pack(fill=tk.X)

        self.lbl_stability_status = tk.Label(
            det_row2,
            text="⏳ Coloca la mano frente a la cámara...",
            font=("Helvetica", 11, "bold"),
            fg=self.theme["fg_text"],
            bg=self.theme["border"],
            padx=10, pady=6
        )
        self.lbl_stability_status.pack(fill=tk.X)

        # ------------------ PANEL DERECHO: TEXTO, CONTROLES Y AJUSTES ------------------
        right_panel = tk.Frame(main_content, bg=self.theme["bg_card"], bd=1, relief=tk.SOLID, width=460)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False)
        right_panel.pack_propagate(False)

        # SECCIÓN A: Área de Texto en Construcción
        text_section = tk.LabelFrame(
            right_panel, text=" 📝 Mensaje Traducido ",
            font=("Helvetica", 11, "bold"),
            fg=self.theme["fg_text"],
            bg=self.theme["bg_card"],
            padx=10, pady=8
        )
        text_section.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 6))

        # Área de texto grande
        self.txt_message = tk.Text(
            text_section,
            font=("Consolas", 18, "bold"),
            wrap=tk.WORD,
            height=6,
            bg=self.theme["bg_card_alt"],
            fg=self.theme["fg_text"],
            insertbackground=self.theme["accent_primary"],
            relief=tk.FLAT,
            padx=10, pady=10
        )
        self.txt_message.pack(fill=tk.BOTH, expand=True)

        # SECCIÓN B: Botones de Escritura Tipo Teclado
        btn_section = tk.LabelFrame(
            right_panel, text=" ⌨️ Controles de Escritura y Audio ",
            font=("Helvetica", 11, "bold"),
            fg=self.theme["fg_text"],
            bg=self.theme["bg_card"],
            padx=10, pady=8
        )
        btn_section.pack(fill=tk.X, padx=10, pady=6)

        # Botón Capturar Letra (Resaltado y condicionado a estabilidad)
        self.btn_capture = tk.Button(
            btn_section,
            text="📥 Capturar Letra (Enter / C)",
            font=("Helvetica", 12, "bold"),
            bg=self.theme["accent_primary"],
            fg=self.theme["fg_text"],
            activebackground=self.theme["accent_hover"],
            activeforeground=self.theme["fg_text"],
            cursor="hand2",
            relief=tk.FLAT,
            pady=8,
            state=tk.DISABLED,
            command=self.action_capture_letter
        )
        self.btn_capture.pack(fill=tk.X, pady=(0, 6))

        # Fila de botones secundarios: Espacio y Borrar
        row_keys = tk.Frame(btn_section, bg=self.theme["bg_card"])
        row_keys.pack(fill=tk.X, pady=(0, 6))

        self.btn_space = tk.Button(
            row_keys,
            text="␣ Espacio [Space]",
            font=("Helvetica", 10, "bold"),
            bg=self.theme["border"],
            fg=self.theme["fg_text"],
            cursor="hand2",
            relief=tk.FLAT,
            pady=6,
            command=self.action_space
        )
        self.btn_space.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_backspace = tk.Button(
            row_keys,
            text="⌫ Borrar [BackSpace]",
            font=("Helvetica", 10, "bold"),
            bg=self.theme["danger"],
            fg=self.theme["fg_text"],
            cursor="hand2",
            relief=tk.FLAT,
            pady=6,
            command=self.action_backspace
        )
        self.btn_backspace.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # Fila de acciones globales: Leer Todo y Limpiar Todo
        row_global = tk.Frame(btn_section, bg=self.theme["bg_card"])
        row_global.pack(fill=tk.X)

        self.btn_speak_all = tk.Button(
            row_global,
            text="🔊 Leer todo",
            font=("Helvetica", 10, "bold"),
            bg="#2563eb",
            fg=self.theme["fg_text"],
            cursor="hand2",
            relief=tk.FLAT,
            pady=6,
            command=self.action_speak_all
        )
        self.btn_speak_all.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_clear = tk.Button(
            row_global,
            text="🗑️ Limpiar todo",
            font=("Helvetica", 10, "bold"),
            bg="#475569",
            fg=self.theme["fg_text"],
            cursor="hand2",
            relief=tk.FLAT,
            pady=6,
            command=self.action_clear_all
        )
        self.btn_clear.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

        # SECCIÓN C: Panel de Parámetros y Ajustes para la Demostración
        settings_section = tk.LabelFrame(
            right_panel, text=" ⚙️ Ajustes en Vivo de Detección ",
            font=("Helvetica", 10, "bold"),
            fg=self.theme["fg_text"],
            bg=self.theme["bg_card"],
            padx=10, pady=6
        )
        settings_section.pack(fill=tk.X, padx=10, pady=(6, 10))

        # Control 1: Umbral de confianza
        f_conf = tk.Frame(settings_section, bg=self.theme["bg_card"])
        f_conf.pack(fill=tk.X, pady=2)
        lbl_conf_text = tk.Label(
            f_conf, text="Umbral Confianza:", font=("Helvetica", 9),
            fg=self.theme["fg_muted"], bg=self.theme["bg_card"]
        )
        lbl_conf_text.pack(side=tk.LEFT)
        self.lbl_conf_disp = tk.Label(
            f_conf, text=f"{int(self.confidence_threshold.get()*100)}%",
            font=("Helvetica", 9, "bold"), fg=self.theme["fg_text"], bg=self.theme["bg_card"]
        )
        self.lbl_conf_disp.pack(side=tk.RIGHT)

        slider_conf = ttk.Scale(
            settings_section,
            from_=0.30, to=0.95,
            variable=self.confidence_threshold,
            command=self._on_slider_conf_change
        )
        slider_conf.pack(fill=tk.X, pady=(0, 4))

        # Control 2: Frames de Estabilidad
        f_stab = tk.Frame(settings_section, bg=self.theme["bg_card"])
        f_stab.pack(fill=tk.X, pady=2)
        lbl_stab_text = tk.Label(
            f_stab, text="Frames Consecutivos (N):", font=("Helvetica", 9),
            fg=self.theme["fg_muted"], bg=self.theme["bg_card"]
        )
        lbl_stab_text.pack(side=tk.LEFT)
        self.lbl_stab_disp = tk.Label(
            f_stab, text=f"{self.stability_frames_target.get()} frames",
            font=("Helvetica", 9, "bold"), fg=self.theme["fg_text"], bg=self.theme["bg_card"]
        )
        self.lbl_stab_disp.pack(side=tk.RIGHT)

        slider_stab = ttk.Scale(
            settings_section,
            from_=1, to=20,
            variable=self.stability_frames_target,
            command=self._on_slider_stab_change
        )
        slider_stab.pack(fill=tk.X, pady=(0, 4))

        # Control 3: Modo de Normalización (Preprocesamiento)
        f_norm = tk.Frame(settings_section, bg=self.theme["bg_card"])
        f_norm.pack(fill=tk.X, pady=4)
        tk.Label(
            f_norm, text="Normalización:", font=("Helvetica", 9),
            fg=self.theme["fg_muted"], bg=self.theme["bg_card"]
        ) .pack(side=tk.LEFT)

        modes = ["relative_to_wrist", "scaled_relative", "raw", "min_max"]
        combo_norm = ttk.Combobox(
            f_norm, values=modes, textvariable=self.preprocess_mode_var,
            state="readonly", width=16
        )
        combo_norm.pack(side=tk.RIGHT)
        combo_norm.bind("<<ComboboxSelected>>", self._on_norm_mode_change)

        # Control 4: Checkbox Auto-Captura
        chk_auto = tk.Checkbutton(
            settings_section,
            text="Auto-capturar al estabilizar (Manos libres)",
            variable=self.auto_capture_enabled,
            font=("Helvetica", 9),
            fg=self.theme["fg_text"],
            bg=self.theme["bg_card"],
            selectcolor=self.theme["bg_card_alt"],
            activebackground=self.theme["bg_card"]
        )
        chk_auto.pack(anchor="w", pady=(2, 0))

        # 3. Barra de Estado Inferior
        status_bar = tk.Frame(self.root, bg=self.theme["bg_card_alt"], padx=14, pady=4)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

        self.lbl_status_fps = tk.Label(
            status_bar, text="FPS: --", font=("Helvetica", 8),
            fg=self.theme["fg_muted"], bg=self.theme["bg_card_alt"]
        )
        self.lbl_status_fps.pack(side=tk.LEFT, padx=(0, 15))

        self.lbl_status_labels = tk.Label(
            status_bar, text=f"Letras disponibles ({len(config.LABELS)}): {' '.join(config.LABELS)}",
            font=("Helvetica", 8), fg=self.theme["fg_muted"], bg=self.theme["bg_card_alt"]
        )
        self.lbl_status_labels.pack(side=tk.LEFT)

        lbl_hint = tk.Label(
            status_bar, text="Atajos: Enter/C = Capturar | Espacio = Pronunciar palabra | Backspace = Borrar",
            font=("Helvetica", 8, "italic"), fg=self.theme["fg_muted"], bg=self.theme["bg_card_alt"]
        )
        lbl_hint.pack(side=tk.RIGHT)

    def _on_slider_conf_change(self, val):
        self.lbl_conf_disp.config(text=f"{int(float(val)*100)}%")

    def _on_slider_stab_change(self, val):
        self.lbl_stab_disp.config(text=f"{int(float(val))} frames")

    def _on_norm_mode_change(self, event=None):
        new_mode = self.preprocess_mode_var.get()
        self.landmark_extractor.preprocess_mode = new_mode
        print(f"[app.py] Modo de normalización cambiado a: {new_mode}")

    # ==========================================================================
    # ATAJOS DE TECLADO
    # ==========================================================================
    def _bind_keyboard_shortcuts(self):
        self.root.bind("<Return>", lambda event: self.action_capture_letter())
        self.root.bind("<c>", lambda event: self.action_capture_letter())
        self.root.bind("<C>", lambda event: self.action_capture_letter())
        self.root.bind("<space>", lambda event: self.action_space())
        self.root.bind("<BackSpace>", lambda event: self.action_backspace())
        self.root.bind("<Control-l>", lambda event: self.action_clear_all())
        self.root.bind("<Control-L>", lambda event: self.action_clear_all())
        self.root.bind("<Escape>", lambda event: self.on_close())

    # ==========================================================================
    # BUCLE DE VIDEO Y PROCESAMIENTO
    # ==========================================================================
    def _refresh_video_loop(self):
        # 1. Obtener el fotograma actual de la cámara
        frame = self.video_stream.read()

        if frame is not None:
            # 2. Extracción de landmarks y dibujo de superposición
            processed_frame, feature_vec, raw_lms = self.landmark_extractor.process_frame(
                frame, draw_overlay=True
            )

            # 3. Predicción con el modelo
            detected_letter = None
            confidence = 0.0

            if feature_vec is not None and self.predictor.is_loaded:
                detected_letter, confidence, _ = self.predictor.predict(feature_vec)

            # 4. Actualizar lógica de estabilidad y umbral
            self._update_recognition_state(detected_letter, confidence)

            # 5. Dibujar en el canvas de Tkinter
            self._display_frame_on_canvas(processed_frame)

            # 6. Actualizar métricas FPS
            self.frame_count += 1
            now = time.time()
            if now - self.last_fps_time >= 1.0:
                self.fps = self.frame_count / (now - self.last_fps_time)
                self.frame_count = 0
                self.last_fps_time = now
                self.lbl_status_fps.config(text=f"FPS: {self.fps:.1f}")
        else:
            # Si no hay cámara activa, mostrar aviso en el canvas
            self._display_no_camera_message()

        # Próximo fotograma (~30 FPS = ~33ms)
        self.root.after(30, self._refresh_video_loop)

    def _update_recognition_state(self, letter: Optional[str], confidence: float):
        """Gestiona el umbral de confianza, la estabilidad de frames y actualiza la UI."""
        target_conf = self.confidence_threshold.get()
        target_stab = int(self.stability_frames_target.get())

        self.current_confidence = confidence

        # Verificar si cumple umbral mínimo de confianza
        meets_threshold = (letter is not None) and (confidence >= target_conf)

        if meets_threshold:
            self.missing_frames_count = 0
            if letter == self.current_letter:
                self.consecutive_stable_frames += 1
            else:
                self.current_letter = letter
                self.consecutive_stable_frames = 1
        else:
            self.missing_frames_count += 1
            if self.missing_frames_count > config.MAX_MISSING_FRAMES_TOLERANCE:
                self.consecutive_stable_frames = 0
                self.current_letter = None

        # Condición de estabilidad
        self.is_posture_stable = (
            meets_threshold and (self.consecutive_stable_frames >= target_stab)
        )

        # Actualizar indicadores visuales
        self._update_detection_ui(target_conf, target_stab)

        # Auto-captura si está activada
        if self.is_posture_stable and self.auto_capture_enabled.get():
            now = time.time()
            if now - self.last_auto_capture_time >= config.AUTO_CAPTURE_COOLDOWN_SEC:
                self.last_auto_capture_time = now
                self.action_capture_letter()

    def _update_detection_ui(self, target_conf: float, target_stab: int):
        """Actualiza etiquetas, colores de alerta y estado del botón de captura."""
        conf_pct = self.current_confidence * 100.0
        self.progress_conf["value"] = conf_pct

        if self.current_letter is not None:
            self.lbl_letter_badge.config(text=self.current_letter)
            self.lbl_detected_text.config(text=f"Letra detectada: {self.current_letter}")
            self.lbl_confidence_val.config(
                text=f"Confianza: {conf_pct:.1f}% (Mínimo: {int(target_conf*100)}%)"
            )
        else:
            self.lbl_letter_badge.config(text="--", bg=self.theme["border"])
            self.lbl_detected_text.config(text="Buscando mano en cuadro...")
            self.lbl_confidence_val.config(text=f"Confianza: 0.0% (Mínimo: {int(target_conf*100)}%)")

        # Estado visual de estabilidad
        if self.is_posture_stable:
            # ¡ESTABLE Y LISTA!
            self.lbl_letter_badge.config(bg=self.theme["success"], fg="#ffffff")
            self.lbl_stability_status.config(
                text=f"✅ ¡POSTURA ESTABLE! Letra [{self.current_letter}] lista para capturar",
                bg=self.theme["success"], fg="#ffffff"
            )
            self.btn_capture.config(
                state=tk.NORMAL, bg=self.theme["success"], activebackground="#059669"
            )
        elif self.consecutive_stable_frames > 0:
            # ESTABILIZANDO (En progreso)
            progress_ratio = min(self.consecutive_stable_frames / float(target_stab), 1.0)
            self.lbl_letter_badge.config(bg=self.theme["warning"], fg="#000000")
            self.lbl_stability_status.config(
                text=f"⏳ Estabilizando postura... ({self.consecutive_stable_frames}/{target_stab} frames)",
                bg=self.theme["warning"], fg="#000000"
            )
            self.btn_capture.config(
                state=tk.DISABLED, bg=self.theme["border"], activebackground=self.theme["border"]
            )
        else:
            # INESTABLE O SIN MANO
            self.lbl_letter_badge.config(bg=self.theme["border"], fg=self.theme["fg_text"])
            self.lbl_stability_status.config(
                text=f"⚠️ Mantén la seña fija frente a la cámara (requiere {target_stab} frames)",
                bg=self.theme["border"], fg=self.theme["fg_muted"]
            )
            self.btn_capture.config(
                state=tk.DISABLED, bg=self.theme["border"], activebackground=self.theme["border"]
            )

    def _display_frame_on_canvas(self, frame_bgr: np.ndarray):
        """Convierte y escala el frame de OpenCV para presentarlo en el Canvas de Tkinter."""
        canvas_w = self.video_canvas.winfo_width()
        canvas_h = self.video_canvas.winfo_height()

        if canvas_w < 50 or canvas_h < 50:
            canvas_w, canvas_h = 640, 480

        # Redimensionar conservando proporción
        h, w, _ = frame_bgr.shape
        scale = min(canvas_w / w, canvas_h / h)
        nw, nh = int(w * scale), int(h * scale)

        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        frame_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        img = Image.fromarray(frame_rgb)
        self.current_tk_image = ImageTk.PhotoImage(image=img)

        self.video_canvas.delete("all")
        # Centrar la imagen en el canvas
        pos_x = (canvas_w - nw) // 2
        pos_y = (canvas_h - nh) // 2
        self.video_canvas.create_image(pos_x, pos_y, anchor=tk.NW, image=self.current_tk_image)

    def _display_no_camera_message(self):
        """Muestra un mensaje claro en caso de que la cámara no esté accesible."""
        self.video_canvas.delete("all")
        canvas_w = max(self.video_canvas.winfo_width(), 640)
        canvas_h = max(self.video_canvas.winfo_height(), 480)

        self.video_canvas.create_text(
            canvas_w // 2, canvas_h // 2 - 20,
            text="📷 Cámara no disponible o no detectada",
            fill=self.theme["danger"],
            font=("Helvetica", 14, "bold")
        )
        self.video_canvas.create_text(
            canvas_w // 2, canvas_h // 2 + 15,
            text=f"Verifica la conexión o el índice de cámara en config.py (Actual: {config.CAMERA_INDEX})",
            fill=self.theme["fg_muted"],
            font=("Helvetica", 10)
        )

    # ==========================================================================
    # ACCIONES DE ESCRITURA Y AUDIO
    # ==========================================================================
    def action_capture_letter(self):
        """Captura la letra actual si cumple estabilidad y confianza, y reproduce su sonido."""
        if not self.is_posture_stable or not self.current_letter:
            return

        letter_to_insert = self.current_letter

        # 1. Insertar letra en el cuadro de texto
        self.txt_message.insert(tk.END, letter_to_insert)
        self.txt_message.see(tk.END)

        # 2. Reproducir audio TTS de la letra en segundo plano
        self.tts.speak_letter(letter_to_insert)

        # 3. Reiniciar estabilidad para evitar capturas accidentales repetidas inmediatas
        self.consecutive_stable_frames = 0
        self.is_posture_stable = False
        self._update_detection_ui(
            self.confidence_threshold.get(), int(self.stability_frames_target.get())
        )

    def action_space(self):
        """
        Inserta un espacio en el mensaje, extrae la última palabra completa
        escrita antes del espacio y la pronuncia en voz alta.
        """
        # Obtener todo el texto actual antes de agregar el espacio
        current_content = self.txt_message.get("1.0", tk.END).strip()

        # Insertar espacio en el área de texto
        self.txt_message.insert(tk.END, " ")
        self.txt_message.see(tk.END)

        if current_content:
            # Obtener la última palabra escrita
            words = current_content.split()
            if words:
                last_word = words[-1]
                # Reproducir la palabra completa con TTS
                self.tts.speak_word(last_word)

    def action_backspace(self):
        """Elimina el último carácter del área de texto."""
        current_content = self.txt_message.get("1.0", tk.END)
        # tk.END incluye un salto de línea implícito final
        if len(current_content) > 1:
            self.txt_message.delete("end-2c", "end-1c")

    def action_clear_all(self):
        """Limpia todo el texto formado."""
        self.txt_message.delete("1.0", tk.END)
        self.tts.stop()

    def action_speak_all(self):
        """Pronuncia en voz alta todo el texto actual."""
        full_text = self.txt_message.get("1.0", tk.END).strip()
        if full_text:
            self.tts.speak_text(full_text)
        else:
            self.tts.speak_text("No hay texto para leer.")

    # ==========================================================================
    # CIERRE DE LA APLICACIÓN
    # ==========================================================================
    def on_close(self):
        """Libera de forma ordenada los recursos de cámara, MediaPipe y TTS."""
        print("[app.py] Cerrando aplicación y liberando recursos...")
        try:
            self.video_stream.stop()
            self.landmark_extractor.close()
            self.tts.close()
        except Exception as e:
            print(f"[app.py] Error durante el cierre: {e}")
        self.root.destroy()


def main():
    root = tk.Tk()
    app = LSMInterpreterApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
