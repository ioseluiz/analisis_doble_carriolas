# -*- coding: utf-8 -*-
"""
Módulo para calcular las propiedades de una sección C simple con atiesadores.
Basado en el código original de calculadora_carriolas.py
"""

import numpy as np


class SingleCSection:
    """
    Calcula las propiedades de una sección C individual con atiesadores.
    Utiliza el método de la línea media (lineal).
    Las propiedades Ix, Iy, etc., son sobre el centroide de la C simple.
    """

    def __init__(self, h, b, d, t):
        """
        Inicializa la sección C simple.
        :param h: peralte (alma) [in]
        :param b: ancho de ala (flange) [in]
        :param d: atiesador (lip) [in]
        :param t: espesor [in]
        """
        self.h = h
        self.b = b
        self.d = d
        self.t = t

    def calculate_properties(self):
        """
        Calcula todas las propiedades geométricas de la sección C simple.
        Basado en el cálculo original.
        """
        try:
            # 1. Área
            A_total = (self.h + 2 * self.b + 2 * self.d) * self.t
            Af = (self.b + self.d) * self.t

            # 2. Centroide (x_bar, y_bar)
            # y_bar está en el centro por simetría
            y_bar = self.h / 2.0
            # x_bar se mide desde el alma (web)
            x_bar = (self.b**2 + 2 * self.b * self.d) / (
                self.h + 2 * self.b + 2 * self.d
            )

            # 3. Inercia (Ix, Iy) - (Sobre el Centroide de la C simple)

            # Inercia en X (Ix)
            Ix_alma = (self.t * self.h**3) / 12
            Ix_alas = 2 * (
                (self.b * self.t**3) / 12 + (self.b * self.t) * (self.h / 2.0) ** 2
            )
            Ix_atiesadores = 2 * (
                (self.t * self.d**3) / 12
                + (self.d * self.t) * ((self.h - self.d) / 2.0) ** 2
            )
            Ix = Ix_alma + Ix_alas + Ix_atiesadores
            # Nota: El cálculo original tenía una leve simplificación en Ix_alas
            # (b*t)*(h/2)**2 vs (b*t**3)/12 + (b*t)*(h/2)**2.
            # Usaré el más preciso, aunque la diferencia es mínima.
            Ix_alas_preciso = 2 * (
                (self.b * self.t**3) / 12 + (self.b * self.t) * (self.h / 2.0) ** 2
            )
            Ix = Ix_alma + Ix_alas_preciso + Ix_atiesadores

            # Inercia en Y (Iy)
            # Iy sobre el origen (alma)
            Iy_alma_origen = (self.h * self.t**3) / 12
            Iy_alas_origen = 2 * (
                (self.t * self.b**3) / 12 + (self.b * self.t) * (self.b / 2.0) ** 2
            )
            Iy_atiesadores_origen = 2 * (
                (self.d * self.t**3) / 12 + (self.d * self.t) * (self.b) ** 2
            )
            Iy_origen = Iy_alma_origen + Iy_alas_origen + Iy_atiesadores_origen
            # Iy sobre el centroide de la C simple
            Iy = Iy_origen - A_total * (x_bar) ** 2

            # 4. Módulo Elástico (Sx, Sy)
            Sx = Ix / (self.h / 2.0)
            fibra_lejana_x = max(x_bar, self.b - x_bar)
            Sy = Iy / fibra_lejana_x

            # 5. Radios de Giro (rx, ry)
            rx = np.sqrt(Ix / A_total)
            ry = np.sqrt(Iy / A_total)

            # 6. Constante de Torsión (J) - Para la sección C abierta
            J = (1.0 / 3.0) * (self.h + 2 * self.b + 2 * self.d) * (self.t**3)

            # 7. Centro de Cortante (m, x_o) - Para la C simple
            m_num = (self.t * self.h**2) * (
                (self.b**2 / 4.0) + (self.d * self.b / 2.0) - (self.d**2 / 6.0)
            )
            m = m_num / Ix
            x_o = m - x_bar

            # 8. Constante de Alabeo (Cw) - Para la C simple
            Iy_web = Iy + A_total * (x_bar) ** 2
            t_d3_b2 = self.t * (self.d**3) * (self.b**2)
            t_h2_b3 = self.t * (self.h**2) * (self.b**3)
            t_b_d2_h2 = self.t * self.b * (self.d**2) * (self.h**2)
            t_d3_b_h = self.t * (self.d**3) * self.b * self.h
            Cw_web = (
                (Iy_web * m**2)
                + (t_d3_b2 / 4.0)
                + (t_h2_b3 / 12.0)
                + (t_b_d2_h2 / 4.0)
                - (t_d3_b_h / 3.0)
            )
            omega_web = ((self.b**2 * self.h**2 * self.t) / 8.0) + (
                (self.d * self.b * self.h * self.t * (self.h - self.d)) / 4.0
            )
            Cw = Cw_web - 2 * x_bar * omega_web + (x_bar**2) * Iy_web

            # 9. Radio de Giro Polar (ro)
            ro = np.sqrt(rx**2 + ry**2 + x_o**2)

            return {
                "h": self.h,
                "b": self.b,
                "d": self.d,
                "t": self.t,
                "A_total": A_total,
                "Af": Af,
                "x_bar": x_bar,
                "y_bar": y_bar,
                "Ix": Ix,
                "Iy": Iy,
                "Sx": Sx,
                "Sy": Sy,
                "rx": rx,
                "ry": ry,
                "J_open": J,  # J para sección abierta
                "x_o_open": x_o,  # x_o para sección abierta
                "m_open": m,
                "Cw_open": Cw,  # Cw para sección abierta
                "ro_open": ro,
            }

        except Exception as e:
            print(f"Error en cálculo de propiedades de C simple: {e}")
            return None
