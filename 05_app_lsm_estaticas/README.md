# Intérprete LSM en Tiempo Real (Lengua de Señas Mexicana) 🤟

Aplicación de escritorio en Python para la **interpretación en tiempo real de señas estáticas del alfabeto de la Lengua de Señas Mexicana (LSM)** mediante la cámara web, permitiendo formar palabras y oraciones y reproducirlas con **síntesis de voz (TTS)** en español.

Desarrollada con **Tkinter**, **OpenCV**, **MediaPipe Tasks (`HandLandmarker`)**, **TensorFlow / Keras** y **pyttsx3**.

---

## 🎯 ¿Qué hace este programa?

1. **Captura de video en vivo**: Lee la señal de la cámara web en un hilo independiente para mantener la interfaz gráfica fluida (~30 FPS).
2. **Detección de mano y extracción de landmarks**: Usa **MediaPipe Tasks** (`models/hand_landmarker.task`) para detectar los **21 puntos clave** de la mano en coordenadas 3D `(x, y, z)` y dibujar su esqueleto en pantalla.
3. **Preprocesamiento configurable**: Convierte los 21 landmarks en un vector de **63 características** (`(1, 63)`), con soporte para los modos `raw`, `relative_to_wrist`, `scaled_relative` y `min_max` seleccionables en tiempo real.
4. **Clasificación con Red Neuronal**: Envía el vector al modelo entrenado en Keras (`models/static_letters.keras`) para predecir a cuál de las **21 letras estáticas** (`A, B, C, D, E, F, G, H, I, L, M, N, O, P, R, S, T, U, V, W, Y`) corresponde la seña y mostrar su porcentaje de confianza.
5. **Filtro de estabilidad y confianza**: Valida que la seña supere el umbral mínimo de confianza y se mantenga estable durante $N$ frames consecutivos antes de permitir la captura.
6. **Escritura tipo teclado y modo manos libres**: Permite capturar letras manualmente (botón o teclado), agregar espacios, borrar caracteres, limpiar todo o activar la **auto-captura** automática.
7. **Salida de voz en español (TTS) asíncrona**:
   - Al capturar una **letra**, pronuncia su nombre fonético en español (`A`, `Be`, `Ce`, etc.).
   - Al insertar un **Espacio**, toma automáticamente la última palabra completa escrita y la pronuncia en voz alta.
   - Con **Leer todo**, lee el mensaje completo acumulado sin congelar la cámara ni la interfaz.

---

## 📁 Estructura de la Carpeta (`05/`)

```text
05/
├── README.md                   # Documentación del proyecto
├── requirements.txt            # Dependencias de Python necesarias
├── .gitignore                  # Exclusión de entorno virtual y caché
├── models/
│   ├── hand_landmarker.task    # Modelo MediaPipe Tasks para detectar 21 landmarks de la mano
│   ├── static_letters.keras    # Red neuronal entrenada (MLP 63 -> 128 -> 64 -> 21 clases)
│   └── labels.txt              # Lista ordenada de las 21 letras disponibles
└── scripts/
    ├── app.py                  # Aplicación principal Tkinter, captura de video y controles
    ├── config.py               # Configuración central: rutas, etiquetas, umbrales, cámara y audio
    ├── landmarks.py            # Extracción con .task y preprocesamiento/normalización
    ├── model_runner.py         # Carga del modelo Keras e inferencia en tiempo real
    └── tts.py                  # Motor TTS asíncrono en segundo plano (pyttsx3 + spd-say/espeak)
```

---

## 🚀 Instalación y Ejecución

### 1. Requisitos del sistema (Linux Ubuntu / Debian)
Para la interfaz Tkinter y los motores de voz offline:
```bash
sudo apt update
sudo apt install -y python3-tk speech-dispatcher espeak libespeak1
```

### 2. Clonar el repositorio y crear el entorno virtual
```bash
git clone https://github.com/candnuib/Mexican_Sign_Language_-LSM-_interpreter.git
cd Mexican_Sign_Language_-LSM-_interpreter/05
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias de Python
```bash
pip install -r requirements.txt
```

### 4. Ejecutar la aplicación
Desde la carpeta `05/`:
```bash
python3 scripts/app.py
```

---

## ✨ Controles y Atajos de Teclado

### Indicadores visuales en pantalla
- 🟢 **Verde (Estable)**: La seña supera el umbral de confianza durante $N$ frames consecutivos y está lista para capturarse.
- 🟡 **Ámbar (Estabilizando)**: Seña válida en progreso; muestra el contador `K / N` frames.
- ⚪ **Gris (Inestable / Sin mano)**: Esperando mano frente a la cámara o por debajo del umbral mínimo.

### Controles de escritura y audio
| Acción | Botón en Pantalla | Atajo de Teclado | Comportamiento |
| :--- | :--- | :--- | :--- |
| **Capturar Letra** | `📥 Capturar Letra` | `Enter` o `C` | Disponible cuando la postura es estable. Agrega la letra y reproduce su fonética en español. |
| **Espacio** | `␣ Espacio` | `Espacio` | Inserta un espacio y **pronuncia la última palabra completa** escrita. |
| **Borrar Último** | `⌫ Borrar` | `Retroceso` (`BackSpace`) | Elimina el último carácter del mensaje. |
| **Leer Todo** | `🔊 Leer todo` | — | Lee en voz alta todo el mensaje acumulado. |
| **Limpiar Todo** | `🗑️ Limpiar todo` | `Ctrl` + `L` | Borra el texto actual y detiene el audio en curso. |
| **Salir** | Cerrar ventana | `Esc` | Libera cámara, MediaPipe y TTS y cierra la aplicación. |

### Ajustes en vivo desde la interfaz
- **Umbral de Confianza**: Deslizador entre **30% y 95%** (por defecto **50%**).
- **Frames Consecutivos ($N$)**: Deslizador entre **1 y 20 frames** (por defecto **5**).
- **Normalización**: Selector en vivo (`raw`, `relative_to_wrist`, `scaled_relative`, `min_max`; por defecto `raw`).
- **Auto-capturar**: Casilla para captura automática al estabilizar la seña.

---

## 🔧 Personalización

- **Etiquetas (`models/labels.txt` y `scripts/config.py`)**: Permite editar o reordenar las clases reconocidas por el modelo.
- **Preprocesamiento (`scripts/landmarks.py`)**: La función `preprocess_landmarks(landmarks, mode=...)` está desacoplada para ajustar la normalización al entrenamiento del modelo.
- **Cámara y modelo (`scripts/config.py`)**: Permite cambiar `CAMERA_INDEX`, resolución o el nombre del archivo `.keras` dentro de `models/`.
