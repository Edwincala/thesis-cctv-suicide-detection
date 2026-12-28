"""
detector_video.py
Detector inicial basado en distancias/dinámicas con alerta sonora y visual.

Uso:
    python detector_video.py --source data/videos/simulacion.mp4 --model pose_landmarker_lite.task
    python detector_video.py --source 0 --model pose_landmarker_lite.task
"""

import argparse
import csv
import os
import platform
import threading
import time
import cv2
import mediapipe as mp
import yaml
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from detector_base import (
    dibujar_esqueleto,
    extraer_landmarks,
    calcular_distancias,
)
from features import calcular_dinamicas
from detector import Detector

if platform.system() == "Windows":
    import winsound
else:
    winsound = None


def cargar_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _reproducir_beep(frecuencia_hz: int, duracion_ms: int):
    if winsound is None:
        print("\a", end="", flush=True)
        return
    try:
        winsound.Beep(int(frecuencia_hz), int(duracion_ms))
    except RuntimeError:
        pass


def disparar_alerta_sonora(cfg_alertas: dict):
    if not cfg_alertas.get("sonido", True):
        return
    freq = cfg_alertas.get("frecuencia_hz", 1200)
    dur = cfg_alertas.get("duracion_ms", 400)
    threading.Thread(
        target=_reproducir_beep,
        args=(freq, dur),
        daemon=True,
    ).start()


def dibujar_banner_alerta(frame, texto="ALERTA: PROXIMIDAD Y MOVIMIENTO DETECTADO"):
    h, w = frame.shape[:2]
    alto_banner = 50
    cv2.rectangle(frame, (0, 0), (w, alto_banner), (0, 0, 220), -1)
    cv2.putText(
        frame,
        texto,
        (15, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Ruta de video o índice de cámara (ej. 0)")
    parser.add_argument("--model", default="pose_landmarker_lite.task")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = cargar_config(args.config)
    cfg_alertas = cfg.get("alertas", {})
    detector = Detector(cfg)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir: {source}")
        return
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps_obj = cfg["deteccion"]["fps_objetivo"]
    intervalo = 1.0 / fps_obj
    duracion_banner = float(cfg_alertas.get("duracion_banner_segundos", 4.0))

    last_proc = 0.0
    frame_idx = 0
    last_ts_ms = -1
    alerta_hasta = 0.0

    eventos = []
    base_options = python.BaseOptions(model_asset_path=args.model)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    prev_lms = None

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            now = time.monotonic()
            if now - last_proc >= intervalo:
                last_proc = now

                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                ts_ms = int(pos_msec) if pos_msec and pos_msec > 0 else int((frame_idx / fps) * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, ts_ms)

                if result.pose_landmarks:
                    pose_lms = result.pose_landmarks[0]
                    dibujar_esqueleto(frame, pose_lms)
                    lms = extraer_landmarks(pose_lms)
                    dists = calcular_distancias(lms)
                    din = calcular_dinamicas(lms, prev_lms)
                    prev_lms = lms

                    if detector.update(dists, din, now=now):
                        alerta_hasta = now + duracion_banner
                        disparar_alerta_sonora(cfg_alertas)

                        ev = {
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "frame": frame_idx,
                            "d_l_wrist_neck": round(dists["d_l_wrist_neck"], 3),
                            "d_r_wrist_neck": round(dists["d_r_wrist_neck"], 3),
                            "vis_min": round(dists["vis_min"], 2),
                            "vel_l": round(din["vel_l"], 3),
                            "vel_r": round(din["vel_r"], 3),
                        }
                        eventos.append(ev)
                        print(f"[ALERTA] frame={frame_idx} {ev}")

            mostrar_alerta = (now < alerta_hasta) or (detector.estado == "ALERTA")
            if mostrar_alerta:
                dibujar_banner_alerta(frame)
                y_estado = 75
            else:
                y_estado = 30

            color = (0, 0, 255) if mostrar_alerta else (0, 255, 0)
            cv2.putText(
                frame,
                f"ESTADO: {detector.estado}  (q para salir)",
                (10, y_estado),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
            )

            cv2.imshow("Detector - Alertas", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    if cfg_alertas.get("guardar_eventos", False) and eventos:
        ruta = cfg_alertas.get("ruta_eventos", "data/eventos.csv")
        carpeta = os.path.dirname(ruta)
        if carpeta:
            os.makedirs(carpeta, exist_ok=True)
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(eventos[0].keys()))
            writer.writeheader()
            writer.writerows(eventos)
        print(f"[INFO] {len(eventos)} eventos guardados en {ruta}")


if __name__ == "__main__":
    main()