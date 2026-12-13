"""
================================================================================
INTÉRPRETE DE LENGUA DE SEÑAS MEXICANA (LSM) EN TIEMPO REAL
Con Interfaz Gráfica, Escritura Tipo Teclado y Síntesis de Voz (TTS)
================================================================================

DESCRIPCIÓN GENERAL
-------------------
Esta aplicación de escritorio permite reconocer letras estáticas del abecedario
de Lengua de Señas Mexicana (LSM) en tiempo real a través de la cámara web.
Combina la detección de puntos clave (landmarks) de la mano mediante MediaPipe
con una red neuronal entrenada en TensorFlow/Keras (`static_letters.keras`),
permitiendo formar palabras y frases en pantalla con retroalimentación auditiva.

CARACTERÍSTICAS PRINCIPALES
---------------------------
1. Detección en tiempo real con filtro de estabilidad:
   - Extrae las 63 coordenadas (X, Y, Z de 21 landmarks) de la mano.
   - Evalúa el porcentaje de similitud frente a las clases entrenadas.
   - Solo habilita la captura cuando la confianza supera un umbral mínimo
     (por defecto 70%) y la seña se mantiene estable durante N predicciones
     consecutivas (por defecto 6), evitando falsos positivos al mover la mano.

2. Escritura tipo teclado en interfaz gráfica (Tkinter):
   - Captura de letra confirmada mediante botón o tecla `Enter`.
   - Inserción de espacio mediante botón o tecla `Espacio`.
   - Edición rápida con botones para borrar el último carácter (`Retroceso`) o
     limpiar todo el texto escrito.

3. Salida de audio / Síntesis de voz (TTS offline):
   - Pronuncia en voz alta cada letra al ser capturada.
   - Al insertar un espacio, detecta automáticamente la última palabra escrita
     y la pronuncia en voz alta.
   - Incluye un botón "Leer todo el texto" para reproducir el mensaje completo.
   - Ejecuta el audio en un hilo secundario (`threading`) para evitar que la
     cámara o la ventana se congelen durante la reproducción.

ESTRUCTURA DE ARCHIVOS REQUERIDA
--------------------------------
El script busca los archivos del modelo primero en la carpeta `../modelos/` y,
como alternativa, en el mismo directorio donde se encuentra el script:

    proyecto/
    ├── modelos/
    │   ├── hand_landmarker.task   # Modelo de MediaPipe para landmarks de mano
    │   ├── static_letters.keras   # Modelo Keras entrenado con las letras
    │   └── labels.txt             # Etiquetas de clases (una letra por línea)
    └── src/ (o carpeta actual)
        ├── app.py                 # Script principal de la aplicación
        └── readme.py              # Este archivo de documentación

REQUISITOS E INSTALACIÓN
------------------------
1. Dependencias de Python (instalar dentro de tu entorno virtual `venv`):
   pip install opencv-python mediapipe tensorflow pillow numpy pyttsx3

2. Requisito adicional para voz en Linux (Ubuntu / Linux Mint):
   sudo apt update && sudo apt install -y espeak-ng

EJECUCIÓN
---------
Desde la terminal, con el entorno virtual activado:
    python app.py

CONTROLES Y ATAJOS DE TECLADO
-----------------------------
- `Enter`      : Capturar la letra detectada actual (si cumple confianza y estabilidad).
- `Espacio`    : Insertar un espacio en el texto y pronunciar la última palabra.
- `Retroceso`  : Borrar el último carácter del cuadro de texto.
- Botón "Limpiar todo"        : Borra todo el contenido escrito.
- Botón "Leer todo el texto"  : Lee en voz alta todo el texto acumulado.

PARÁMETROS AJUSTABLES EN EL CÓDIGO
----------------------------------
Al inicio del script principal puedes personalizar el comportamiento:
- `CONFIDENCE_THRESHOLD`   : Porcentaje mínimo aceptable (ej. `0.70` = 70%).
- `STABLE_FRAMES_REQUIRED` : Número de predicciones seguidas iguales para validar.
- `INFER_EVERY_N_FRAMES`   : Frecuencia de inferencia (ej. `2` mejora fluidez FPS).
- `DRAW_LANDMARKS`         : `True` para dibujar puntos sobre la mano, `False` para
                             priorizar fluidez visual.
- `SPEAK_LETTERS`          : `True` / `False` para activar voz al capturar letra.
- `SPEAK_WORDS_ON_SPACE`   : `True` / `False` para leer la palabra al dar espacio.
- `SPEAK_LETTER_RATE` / `SPEAK_WORD_RATE` : Velocidad de lectura de voz (palabras/min).

LIMITACIONES CONOCIDAS
----------------------
- El reconocimiento cubre únicamente las letras estáticas incluidas durante el
  entrenamiento del modelo (`labels.txt`); letras dinámicas (con movimiento) o
  clases no entrenadas serán filtradas por el umbral de confianza.
- El desempeño de detección mejora con iluminación uniforme y fondo sin
  elementos que se confundan con la piel.
"""


def mostrar_ayuda() -> None:
    """Imprime en consola la documentación completa del proyecto."""
    print(__doc__)


if __name__ == "__main__":
    mostrar_ayuda()
