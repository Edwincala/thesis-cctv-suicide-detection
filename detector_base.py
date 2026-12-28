"""
detector_base.py
Detector mínimo de pose con MediaPipe Tasks (PoseLandmarker) para el proyecto
de detección de intentos de suicidio por ahorcamiento.

Uso:
    python detector_base.py --source data/videos/prueba.mp4 --model pose_landmarker_lite.task
    python detector_base.py --source 0 --model pose_landmarker_lite.task
"""

import argparse
import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

IDX_NOSE = 0
IDX_L_SHOULDER = 11
IDX_R_SHOULDER = 12
IDX_L_ELBOW = 13
IDX_R_ELBOW = 14
IDX_L_WRIST = 15
IDX_R_WRIST = 16

POSE_CONNECTIONS = [
    (IDX_NOSE, IDX_L_SHOULDER),
    (IDX_NOSE, IDX_R_SHOULDER),
    (IDX_L_SHOULDER, IDX_R_SHOULDER),
    (IDX_L_SHOULDER, IDX_L_ELBOW),
    (IDX_L_ELBOW, IDX_L_WRIST),
    (IDX_R_SHOULDER, IDX_R_ELBOW),
    (IDX_R_ELBOW, IDX_R_WRIST),
]


def distancia(p1, p2):
    """Distancia euclidiana 2D entre dos landmarks (x, y)."""
    return float(np.linalg.norm(np.array(p1[:2]) - np.array(p2[:2])))


def extraer_landmarks(landmarks):
    """Convierte una lista de NormalizedLandmark a tuplas (x, y, z, vis)."""
    return [
        (lm.x, lm.y, lm.z, lm.visibility if lm.visibility is not None else 0.0)
        for lm in landmarks
    ]


def calcular_distancias(lms):
    """
    Calcula distancias normalizadas por la distancia entre hombros.
    La normalización hace que el sistema sea invariante a estatura
    y (parcialmente) a la distancia de la persona a la cámara.
    """
    if lms is None or len(lms) <= IDX_R_WRIST:
        return None

    escala = distancia(lms[IDX_L_SHOULDER], lms[IDX_R_SHOULDER]) + 1e-6

    d_l_wrist_neck = distancia(lms[IDX_L_WRIST], lms[IDX_L_SHOULDER]) / escala
    d_r_wrist_neck = distancia(lms[IDX_R_WRIST], lms[IDX_R_SHOULDER]) / escala

    d_l_wrist_sh = distancia(lms[IDX_L_WRIST], lms[IDX_L_SHOULDER]) / escala
    d_r_wrist_sh = distancia(lms[IDX_R_WRIST], lms[IDX_R_SHOULDER]) / escala

    vis_min = min(
        lms[IDX_L_WRIST][3],
        lms[IDX_R_WRIST][3],
        lms[IDX_L_SHOULDER][3],
        lms[IDX_R_SHOULDER][3],
    )

    return {
        "d_l_wrist_neck": d_l_wrist_neck,
        "d_r_wrist_neck": d_r_wrist_neck,
        "d_l_wrist_sh": d_l_wrist_sh,
        "d_r_wrist_sh": d_r_wrist_sh,
        "vis_min": vis_min,
    }


def dibujar_esqueleto(frame, landmarks):
    """Dibuja puntos y conexiones clave en píxeles sobre el frame BGR."""
    h, w = frame.shape[:2]
    pts = {}
    for idx, lm in enumerate(landmarks):
        px_x = int(lm.x * w)
        px_y = int(lm.y * h)
        pts[idx] = (px_x, px_y)
        if idx in (IDX_NOSE, IDX_L_SHOULDER, IDX_R_SHOULDER, IDX_L_ELBOW, IDX_R_ELBOW, IDX_L_WRIST, IDX_R_WRIST):
            cv2.circle(frame, (px_x, px_y), 5, (0, 255, 255), -1)

    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Ruta de video o índice de webcam")
    parser.add_argument(
        "--model",
        default="pose_landmarker_lite.task",
        help="Ruta al archivo .task de PoseLandmarker",
    )
    args = parser.parse_args()

    is_webcam = args.source.isdigit()
    source = int(args.source) if is_webcam else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la fuente: {source}")
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    base_options = python.BaseOptions(model_asset_path=args.model)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    frame_idx = 0
    last_timestamp_ms = -1
    start_time = time.monotonic()

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if is_webcam:
                timestamp_ms = int((time.monotonic() - start_time) * 1000)
            else:
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                if pos_msec and pos_msec > 0:
                    timestamp_ms = int(pos_msec)
                else:
                    timestamp_ms = int((frame_idx / fps) * 1000)

            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms
            frame_idx += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                pose_lms = result.pose_landmarks[0]
                dibujar_esqueleto(frame, pose_lms)

                lms = extraer_landmarks(pose_lms)
                dists = calcular_distancias(lms)

                if dists:
                    texto = (
                        f"W-L_neck: {dists['d_l_wrist_neck']:.2f}  "
                        f"W-R_neck: {dists['d_r_wrist_neck']:.2f}  "
                        f"vis: {dists['vis_min']:.2f}"
                    )
                    cv2.putText(
                        frame,
                        texto,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                    )

                    print(
                        f"L_wrist_neck={dists['d_l_wrist_neck']:.3f} "
                        f"R_wrist_neck={dists['d_r_wrist_neck']:.3f} "
                        f"vis={dists['vis_min']:.2f}"
                    )

            cv2.imshow("Detector base - MediaPipe Pose", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# python C:\suicide-detection-cctv\detector_video.py --source 0 --model C:\suicide-detection-cctv\pose_landmarker_lite.task --config C:\suicide-detection-cctv\config.yaml