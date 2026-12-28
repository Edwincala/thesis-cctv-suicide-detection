"""
detector.py
Lógica de decisión: umbrales por frame + ventana temporal deslizante + cooldown.
"""

import time
from collections import deque


class Detector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ventana = deque()
        self.ultima_alerta = 0.0
        self.estado = "NORMAL"

    def es_frame_positivo(self, dists, din):
        """Evalúa un frame individual contra los umbrales."""
        if dists is None or din is None:
            return False
        d = self.cfg["distancias"]

        if dists["vis_min"] < d["visibilidad_minima"]:
            return False

        cerca_cuello = (
            dists["d_l_wrist_neck"] < d["umbral_muneca_cuello"]
            or dists["d_r_wrist_neck"] < d["umbral_muneca_cuello"]
        )

        movimiento = (
            abs(din["vel_l"]) > d["umbral_velocidad"]
            or abs(din["vel_r"]) > d["umbral_velocidad"]
        )

        return cerca_cuello and movimiento

    def update(self, dists, din, now=None):
        """
        Actualiza la ventana y devuelve True si se debe disparar alerta.
        """
        now = now if now is not None else time.time()
        positivo = self.es_frame_positivo(dists, din)
        self.ventana.append((now, positivo))

        # Purgar frames fuera de la ventana
        t0 = now - self.cfg["deteccion"]["ventana_segundos"]
        while self.ventana and self.ventana[0][0] < t0:
            self.ventana.popleft()

        if not self.ventana:
            self.estado = "NORMAL"
            return False

        ratio = sum(1 for _, p in self.ventana if p) / len(self.ventana)
        if ratio >= self.cfg["deteccion"]["umbral_frames_positivos"]:
            self.estado = "ALERTA"
            if now - self.ultima_alerta >= self.cfg["deteccion"]["cooldown_segundos"]:
                self.ultima_alerta = now
                return True
        else:
            self.estado = "NORMAL"
        return False