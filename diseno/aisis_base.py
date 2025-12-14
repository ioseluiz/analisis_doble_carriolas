# -*- coding: utf-8 -*-
"""
Clase base para el diseño AISI S100-16.
Contiene la lógica compartida (ej. Pandeo Local) y constantes.
"""

import numpy as np


class AISI_S100_Base:
    """
    Clase base con métodos comunes de AISI S100-16.
    """

    def __init__(self, E_ksi=29500.0, mu=0.3):
        self.E = E_ksi
        self.mu = mu
        self.G = E_ksi / (2.0 * (1.0 + mu))

        # Factores LRFD (Cap. B)
        self.phi_b = 0.90  # Flexión
        self.phi_v = 0.90  # Cortante

    def _get_effective_width(self, w_flat, t, f_c, k):
        """
        Calcula el ancho efectivo (rho * w) según AISI S100 F.3.1.
        :param w_flat: Ancho plano del elemento
        :param t: Espesor
        :param f_c: Estrés en el elemento (usamos F_y)
        :param k: Coeficiente de pandeo
        """
        if w_flat / t <= 1e-6:
            return w_flat, 1.0

        # (Eq. F.3.1-4)
        f_cr = (k * (np.pi**2) * self.E) / (
            12.0 * (1.0 - self.mu**2) * (w_flat / t) ** 2
        )

        if f_cr <= 1e-6:
            # Evita división por cero, retorna ancho inefectivo
            return 0.0, 0.0

        # (Eq. F.3.1-3)
        lambda_p = np.sqrt(f_c / f_cr)

        rho = 1.0

        # (Eq. F.3.1-2)
        if lambda_p <= 0.673:
            rho = 1.0
        else:
            rho = (1.0 - 0.22 / lambda_p) / lambda_p

        if rho > 1.0:
            rho = 1.0

        # Retorna (ancho_efectivo, factor_rho)
        return rho * w_flat, rho
