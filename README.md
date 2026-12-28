# Detector de Pose para Monitoreo CCTV (`suicide-detection-cctv`)

Prototipo en Python basado en **MediaPipe Tasks (`PoseLandmarker`)** y **OpenCV** para estimar la pose corporal en videos locales o cámaras en tiempo real, calcular distancias y velocidades verticales normalizadas de las muñecas respecto a los hombros, disparar alertas visuales y sonoras sin bloquear la interfaz y registrar eventos en un archivo CSV.

## Características principales

- **Estimación de pose con MediaPipe Tasks:** usa `PoseLandmarker` en modo `VIDEO` con un archivo de modelo `.task` (por ejemplo, `pose_landmarker_lite.task`).
- **Normalización geométrica y dinámica:** calcula distancias y velocidades verticales normalizadas por la distancia entre hombros para reducir la sensibilidad a la estatura y a la distancia de la cámara.
- **Lógica de decisión temporal:** combina evaluación por frame (visibilidad mínima, proximidad muñeca–hombro y velocidad vertical) con una ventana deslizante (`ventana_segundos`), proporción mínima de frames positivos (`umbral_frames_positivos`) y tiempo de espera (`cooldown_segundos`).
- **Alertas visuales, sonoras y exportación CSV:** muestra un banner en pantalla, reproduce un sonido en un hilo secundario (`winsound.Beep` en Windows, con respaldo de campana en consola) y guarda los eventos detectados en `data/eventos.csv`.

## Estructura del proyecto

```text
suicide-detection-cctv/
├── config.yaml                 # Parámetros de detección, umbrales y alertas
├── detector_base.py            # Detector base de pose con visualización de landmarks
├── detector_video.py           # Detector con ventana deslizante, alertas y guardado CSV
├── detector.py                 # Lógica de decisión (umbrales, ventana temporal y cooldown)
├── features.py                 # Cálculo de velocidades verticales normalizadas
├── pose_landmarker_lite.task   # Modelo de pose de MediaPipe (no versionado)
├── requirements.txt            # Dependencias de Python
└── data/                       # Videos de prueba y eventos exportados (no versionado)
```

## Requisitos e instalación

1. **Crear y activar el entorno virtual (Windows PowerShell):**

   ```powershell
   python -m venv venv
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\venv\Scripts\Activate.ps1
   ```

2. **Instalar las dependencias:**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Descargar el modelo `pose_landmarker_lite.task` en la raíz del proyecto:**

   ```powershell
   Invoke-WebRequest -Uri "[https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task)" -OutFile "pose_landmarker_lite.task"
   ```

## Uso

### 1. Detector base (`detector_base.py`)

Ideal para comprobar la lectura de cámara o video, la detección de pose y las distancias normalizadas iniciales:

```powershell
# Con webcam (índice 0)
python detector_base.py --source 0 --model pose_landmarker_lite.task

# Con un archivo de video
python detector_base.py --source data/videos/prueba.mp4 --model pose_landmarker_lite.task
```

### 2. Detector con ventana temporal, alertas y CSV (`detector_video.py`)

Ejecuta la lógica de `Detector`, muestra el banner y el estado en pantalla, dispara el sonido de alerta y exporta los eventos al cerrar:

```powershell
# Con webcam en tiempo real
python detector_video.py --source 0 --model pose_landmarker_lite.task --config config.yaml

# Con video local
python detector_video.py --source data/videos/simulacion.mp4 --model pose_landmarker_lite.task --config config.yaml
```

Presiona **`q`** sobre la ventana de OpenCV para finalizar y guardar los eventos si `alertas.guardar_eventos` está habilitado.

## Configuración (`config.yaml`)

- **`deteccion`**:
  - `ventana_segundos`: duración en segundos de la ventana deslizante (por defecto `3.0`).
  - `fps_objetivo`: tasa de muestreo objetivo para el análisis de pose (por defecto `15`).
  - `umbral_frames_positivos`: proporción mínima de frames positivos dentro de la ventana para activar el estado `ALERTA` (por defecto `0.7`).
  - `cooldown_segundos`: intervalo mínimo entre alertas consecutivas (por defecto `30`).
- **`distancias`**:
  - `umbral_muneca_cuello`: distancia normalizada máxima muñeca–hombro para considerar proximidad (por defecto `0.35`).
  - `umbral_velocidad`: magnitud mínima de cambio vertical normalizado entre muestras (por defecto `0.02`).
  - `visibilidad_minima`: confianza mínima requerida en los landmarks clave (por defecto `0.5`).
- **`alertas`**:
  - `guardar_eventos`: define si se escribe el archivo CSV al terminar (por defecto `true`).
  - `ruta_eventos`: ruta de salida del registro de eventos (por defecto `"data/eventos.csv"`).
  - `sonido`: activa o desactiva la alerta sonora (por defecto `true`).
  - `frecuencia_hz`: frecuencia del tono en Hz (por defecto `1200`).
  - `duracion_ms`: duración del tono en milisegundos (por defecto `400`).
  - `duracion_banner_segundos`: tiempo visible del banner de alerta en pantalla (por defecto `4.0`).

## Notas

- Los archivos `venv/`, `__pycache__/`, `*.task` y el contenido de `data/` están excluidos del control de versiones mediante `.gitignore`.
- Este prototipo utiliza reglas geométricas y dinámicas iniciales pensadas para pruebas y calibración de umbrales; los falsos positivos por gestos cotidianos deben evaluarse y ajustarse durante las pruebas.
