"""
features.py
Cálculo de características dinámicas (velocidad de muñecas) a partir
de los landmarks de MediaPipe Pose.
"""

import numpy as np
from detector_base import IDX_L_WRIST, IDX_R_WRIST, IDX_L_SHOULDER, IDX_R_SHOULDER, distancia


def velocidad_vertical(lms_actual, lms_prev, idx_wrist, idx_shoulder):
    """
    Velocidad vertical de la muñeca normalizada por la distancia entre hombros.
    Retorna (lms_actual[idx_wrist].y - lms_prev[idx_wrist].y) / escala.
    Signo: en imagen, y crece hacia abajo -> valor negativo = mano subiendo,
    valor positivo = mano bajando.
    """
    if lms_prev is None:
        return 0.0
    escala = distancia(lms_actual[idx_shoulder], lms_actual[IDX_R_SHOULDER if idx_shoulder == IDX_L_SHOULDER else IDX_L_SHOULDER]) + 1e-6
    return (lms_actual[idx_wrist][1] - lms_prev[idx_wrist][1]) / escala


def calcular_dinamicas(lms_actual, lms_prev):
    """Devuelve velocidades verticales de ambas muñecas."""
    if lms_actual is None or lms_prev is None:
        return {"vel_l": 0.0, "vel_r": 0.0}
    return {
        "vel_l": velocidad_vertical(lms_actual, lms_prev, IDX_L_WRIST, IDX_L_SHOULDER),
        "vel_r": velocidad_vertical(lms_actual, lms_prev, IDX_R_WRIST, IDX_R_SHOULDER),
    }