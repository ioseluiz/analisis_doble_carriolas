# -*- coding: utf-8 -*-
"""
Módulo para calcular las propiedades de una sección de Tubo (Caja)
formada por dos perfiles C simples.
VERSIÓN CORREGIDA
"""

import numpy as np
from .seccion_c_simple import SingleCSection


class DoubleCBoxSection:
    """
    Calcula las propiedades de una sección de caja (tubo) formada por
    dos perfiles C idénticos soldados por las puntas de sus alas (flanges).

    Se asume que la caja tiene un alto 'h' y un ancho '2*b'.
    Los atiesadores 'd' quedan hacia adentro, encontrándose en el centro.

    Esta sección es doblemente simétrica.
    """

    def __init__(self, h, b, d, t):
        """
        Inicializa la sección de caja.
        Los parámetros son los de UN SOLO perfil C.
        :param h: peralte total de la caja (alma del C) [in]
        :param b: ancho de ala (flange) de UN C [in]
        :param d: atiesador (lip) [in]
        :param t: espesor [in]
        """
        self.h = h
        self.b = b  # Ancho de ala de un solo C
        self.d = d
        self.t = t

        # Ancho total de la caja
        self.w_box = 2 * self.b

        # Usamos la clase SingleCSection para obtener las propiedades base
        self.c_section = SingleCSection(h, b, d, t)
        self.props_1c = self.c_section.calculate_properties()

        if self.props_1c is None:
            raise ValueError(
                "No se pudieron calcular las propiedades de la C simple base."
            )

    def calculate_properties(self):
        """
        Calcula las propiedades de la sección de caja doblemente simétrica.
        """
        if self.props_1c is None:
            return None

        p1 = self.props_1c  # Propiedades de una C

        # Dimensiones de la caja
        h_box = self.h
        w_box = self.w_box  # w_box = 2 * b

        # 1. Área
        A_total = 2 * p1["A_total"]

        # 2. Centroide (x_bar, y_bar)
        # Por simetría, el centroide está en el centro geométrico.
        x_bar = w_box / 2.0  # (es decir, x_bar = b)
        y_bar = h_box / 2.0

        # 3. Inercia (Ix, Iy) - Sobre el centroide de la caja

        # Ix: Eje horizontal. Es simplemente 2x la inercia de una C.
        Ix = 2 * p1["Ix"]

        # Iy: Eje vertical. Usamos Teorema de Ejes Paralelos.
        # El centro de la caja está en x = b.
        # El centroide de la C1 (izquierda, alma en x=0) está en p1["x_bar"].
        # Distancia del centroide de C1 al centro de la caja:
        dist_c_a_centro = x_bar - p1["x_bar"]  # (b - p1["x_bar"])

        # Iy = 2 * (Iy_propia + Area * dist_al_cuadrado)
        Iy = 2 * (p1["Iy"] + p1["A_total"] * (dist_c_a_centro**2))

        # 4. Módulo Elástico (Sx, Sy)
        Sx = Ix / (h_box / 2.0)
        Sy = Iy / (w_box / 2.0)  # (Iy / b)

        # 5. Radios de Giro (rx, ry)
        rx = np.sqrt(Ix / A_total)
        ry = np.sqrt(Iy / A_total)

        # 6. Constante de Torsión (J)
        # Para una sección cerrada (tubo), usamos la fórmula de Bredt-Batho.
        A_m = (h_box - self.t) * (w_box - self.t)  # Área media encerrada
        perimeter_m = 2 * (h_box - self.t) + 2 * (w_box - self.t)
        if self.t > 1e-9:
            J = (4 * A_m**2 * self.t) / perimeter_m
        else:
            J = 0.0

        # 7. Centro de Cortante (x_o)
        # Por simetría, el centro de cortante está en el centroide.
        x_o = 0.0

        # 8. Constante de Alabeo (Cw)
        # Para una sección cerrada doblemente simétrica, Cw = 0.
        Cw = 0.0

        # 9. Radio de Giro Polar (ro)
        # x_o es 0
        ro = np.sqrt(rx**2 + ry**2)

        return {
            "h": self.h,
            "b": self.b,
            "d": self.d,
            "t": self.t,
            "w_box": w_box,  # Ancho total de la caja (2*b)
            "A_total": A_total,
            "x_bar": x_bar,  # Centroide de la caja (en b)
            "y_bar": y_bar,  # Centroide de la caja (en h/2)
            "Ix": Ix,
            "Iy": Iy,
            "Sx": Sx,
            "Sy": Sy,
            "rx": rx,
            "ry": ry,
            "J": J,  # J para sección CERRADA
            "x_o": x_o,  # x_o es 0
            "Cw": Cw,  # Cw es 0
            "ro": ro,
        }
