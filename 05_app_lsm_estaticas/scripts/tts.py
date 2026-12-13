"""
tts.py - Motor de síntesis de voz (Text-to-Speech) desacoplado y en segundo plano.
Utiliza pyttsx3 como opción principal offline con cola (Queue) en un hilo dedicado
para evitar cualquier congelamiento en la interfaz de usuario (Tkinter).
Incluye fallback automático (spd-say / consola) y mapeo fonético en español.
"""

import threading
import queue
import time
import subprocess
import shutil
from typing import Optional, Dict
from config import (
    SPANISH_LETTER_NAMES,
    TTS_SPEECH_RATE,
    TTS_VOLUME,
    TTS_LANGUAGE_HINTS
)

# Intentar importar pyttsx3
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    pyttsx3 = None
    PYTTSX3_AVAILABLE = False


class TTSEngine:
    """
    Gestor de audio TTS asíncrono con cola de tareas.
    Garantiza que la UI nunca sufra retrasos ni bloqueos durante la pronunciación.
    """

    def __init__(self, phonetic_map: Optional[Dict[str, str]] = None):
        self.phonetic_map = phonetic_map or SPANISH_LETTER_NAMES
        self._speech_queue: queue.Queue = queue.Queue()
        self._is_running = True
        self._is_speaking = False
        self._engine = None
        self._backend = "none"

        # Iniciar hilo de trabajo para el motor TTS
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def _init_pyttsx3(self) -> bool:
        """Inicializa pyttsx3 dentro del hilo del worker para máxima estabilidad."""
        if not PYTTSX3_AVAILABLE:
            return False

        try:
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", TTS_SPEECH_RATE)
            self._engine.setProperty("volume", TTS_VOLUME)

            # Buscar y asignar una voz en español si está disponible
            voices = self._engine.getProperty("voices")
            selected_voice = None
            if voices:
                for v in voices:
                    v_id = str(v.id).lower()
                    v_name = str(getattr(v, "name", "")).lower()
                    v_langs = [str(lang).lower() for lang in getattr(v, "languages", [])]
                    
                    if any(hint in v_id or hint in v_name or any(hint in l for l in v_langs) for hint in TTS_LANGUAGE_HINTS):
                        selected_voice = v.id
                        break

            if selected_voice:
                self._engine.setProperty("voice", selected_voice)

            self._backend = "pyttsx3"
            print("[tts.py] pyttsx3 inicializado correctamente con voz en español.")
            return True
        except Exception as e:
            print(f"[tts.py] Error al inicializar pyttsx3: {e}")
            self._engine = None
            return False

    def _worker_loop(self):
        """Bucle principal del hilo de audio. Procesa peticiones secuencialmente."""
        # 1. Intentar configurar pyttsx3
        has_pyttsx3 = self._init_pyttsx3()

        # 2. Si falló pyttsx3, verificar si spd-say (speech-dispatcher) está en el sistema
        if not has_pyttsx3:
            if shutil.which("spd-say"):
                self._backend = "spd-say"
                print("[tts.py] Usando fallback nativo Linux: spd-say (speech-dispatcher).")
            elif shutil.which("espeak"):
                self._backend = "espeak"
                print("[tts.py] Usando fallback nativo Linux: espeak.")
            else:
                self._backend = "log_only"
                print("[tts.py] AVISO: Ningún motor TTS detectado. Las lecturas se mostrarán en consola.")

        # 3. Escuchar la cola de pronunciación
        while self._is_running:
            try:
                # Esperar hasta 0.5s por una nueva petición para permitir salir limpiamente
                item = self._speech_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if item is None:  # Señal de detención
                break

            text_to_speak, is_literal = item
            if not text_to_speak or not text_to_speak.strip():
                self._speech_queue.task_done()
                continue

            self._is_speaking = True
            try:
                self._speak_now(text_to_speak)
            except Exception as e:
                print(f"[tts.py] Error al reproducir audio ('{text_to_speak}'): {e}")
            finally:
                self._is_speaking = False
                self._speech_queue.task_done()

    def _speak_now(self, text: str):
        """Envía el texto al backend disponible de forma segura."""
        if self._backend == "pyttsx3" and self._engine is not None:
            try:
                self._engine.say(text)
                self._engine.runAndWait()
                return
            except Exception as e:
                print(f"[tts.py] Fallo en ejecución de pyttsx3: {e}. Intentando fallback...")

        # Fallback 1: spd-say (común en Ubuntu / Debian)
        if shutil.which("spd-say"):
            try:
                subprocess.run(
                    ["spd-say", "-l", "es", "-r", "-10", text],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                return
            except Exception:
                pass

        # Fallback 2: espeak
        if shutil.which("espeak"):
            try:
                subprocess.run(
                    ["espeak", "-v", "es", text],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                return
            except Exception:
                pass

        # Fallback 3: Log en consola
        print(f"[Audio TTS]: {text}")

    # ==========================================================================
    # MÉTODOS PÚBLICOS
    # ==========================================================================
    def speak_letter(self, letter: str):
        """
        Pronuncia una sola letra en español con su nombre fonético claro
        (ej: 'B' -> 'Be', 'C' -> 'Ce', etc.).
        """
        clean_letter = letter.strip().upper()
        if not clean_letter:
            return

        phonetic = self.phonetic_map.get(clean_letter, clean_letter)
        self._speech_queue.put((phonetic, True))

    def speak_word(self, word: str):
        """Pronuncia una palabra completa (utilizado al pulsar Espacio)."""
        clean_word = word.strip()
        if clean_word:
            self._speech_queue.put((clean_word, False))

    def speak_text(self, text: str):
        """Pronuncia todo el texto acumulado (botón 'Leer todo')."""
        clean_text = text.strip()
        if clean_text:
            self._speech_queue.put((clean_text, False))

    def stop(self):
        """Limpia la cola de pendientes y detiene el audio actual."""
        with self._speech_queue.mutex:
            self._speech_queue.queue.clear()
        if self._backend == "pyttsx3" and self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass

    def close(self):
        """Termina el hilo de audio limpiamente."""
        self._is_running = False
        self._speech_queue.put(None)
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)
