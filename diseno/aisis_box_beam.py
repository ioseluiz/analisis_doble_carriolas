# -*- coding: utf-8 -*-
"""
Módulo de diseño LRFD para la sección de Viga de Caja (Tubo)
según AISI S100-16.
"""

import numpy as np
from .aisis_base import AISI_S100_Base


class AISI_S100_LRFD_Box(AISI_S100_Base):
    """
    Calcula la capacidad LRFD de la sección de caja (tubo).
    Se enfoca en Fluencia (F.4.1), Pandeo Local (F.3.1) y Cortante (H.2).
    LTB (F.2) no gobierna para secciones cerradas doblemente simétricas.
    """

    def __init__(self, E_ksi=29500.0, mu=0.3):
        super().__init__(E_ksi, mu)

    def _calculate_effective_section_properties_X(self, props, F_y):
        """
        Calcula S_x_eff para Pandeo Local en Eje Fuerte (F.3.1).
        Aproximación para la sección de caja.
        """
        h, b, d, t = props["h"], props["b"], props["d"], props["t"]

        # 1. Calcular anchos efectivos (rho * w)

        # Ala (Flange) 'b': Elemento Atiesado (SE), k=4.0
        b_e, rho_f = self._get_effective_width(b, t, F_y, 4.0)

        # Alma (Web) 'h': Elemento Atiesado (SE) en flexión, k=23.9
        # Usamos la aproximación de la parte comprimida (h/2)
        h_c_e, rho_w = self._get_effective_width(h / 2.0, t, F_y, 23.9)

        # Atiesador (Lip) 'd': Elemento No Atiesado (SUE), k=0.43
        d_e, rho_l = self._get_effective_width(d, t, F_y, 0.43)

        # 2. Calcular Inercia Efectiva (I_x_eff)
        # Restamos la inercia de las partes "inefectivas" de la I_x total

        I_x_gross = props["Ix"]

        # Parte inefectiva de las 2 alas (flanges)
        A_f_ineff = (b - b_e) * t
        I_f_ineff = 2.0 * (A_f_ineff * (h / 2.0) ** 2)  # 2 alas (arriba y abajo)

        # Parte inefectiva de las 2 almas (webs)
        # (Inercia de la porción comprimida faltante, aprox. Eq. F.3.1-6)
        A_w_ineff = (h / 2.0 - h_c_e) * t
        # Aprox. de la inercia de esa área faltante (conservador)
        I_w_ineff = 2.0 * (A_w_ineff * (h / 2.0 * 0.75) ** 2)  # Aprox.
        # Una mejor aprox: Inercia de un triángulo de compresión
        # I_w_ineff = 2.0 * ( (t * (h/2.0 - h_c_e)**3) / 3.0 ) # Eq. F.3.1-6 (modificada)
        # Usemos la del código original (C-Section)
        I_w_ineff = 2.0 * (
            (t * (h / 2.0 - h_c_e) ** 3) / 12.0 + A_w_ineff * (0.0) ** 2
        )  # Simplificado
        # Usemos la del código original, pero para 2 almas
        I_w_ineff_original = (t * (h / 2.0 - h_c_e) ** 3) / 12 + A_w_ineff * (
            0.0
        ) ** 2  # (Mala aprox)

        # Re-simplifiquemos: S_x_eff = S_x_gross * min(rho_f, rho_w)
        # Esta es la más simple y conservadora
        rho_min_x = min(rho_f, rho_w)
        S_x_eff = props["Sx"] * rho_min_x
        M_ne_x = S_x_eff * F_y

        # Mantengamos la estructura del reporte
        return {
            "M_ne_x": M_ne_x,
            "S_x_eff": S_x_eff,
            "rho_f_x": rho_f,
            "rho_w_x": rho_w,
            "rho_l_x": rho_l,  # Se calcula pero no se usa en esta aprox.
        }

    def _calculate_flexural_capacity_Y(self, props, F_y):
        """
        Calcula Mn para el Eje Débil (My) (F.3.2).
        """
        h, b, d, t = props["h"], props["b"], props["d"], props["t"]

        M_y_yield = props["Sy"] * F_y

        # Para flexión en Y:
        # Almas 'h' están en compresión (k=4.0)
        # Alas 'b' están en flexión (k=23.9)

        h_e, rho_w_y = self._get_effective_width(h, t, F_y, 4.0)
        b_c_e, rho_f_y = self._get_effective_width(b / 2.0, t, F_y, 23.9)

        rho_min_y = min(rho_w_y, rho_f_y)
        S_y_eff = props["Sy"] * rho_min_y
        M_ne_y = S_y_eff * F_y

        M_n_ltb_y = float("inf")  # No aplica
        M_ny = min(M_y_yield, M_ne_y, M_n_ltb_y)

        return {
            "M_ny": M_ny,
            "M_y_yield": M_y_yield,
            "M_ne_y": M_ne_y,
            "rho_w_y": rho_w_y,
            "rho_f_y": rho_f_y,
            "nota_ltb_y": "No aplica (Sección cerrada)",
        }

    def _calculate_shear_capacity(self, h_flat, t, F_y, k_v=5.34, num_webs=1):
        """
        Calcula la capacidad de cortante nominal (Vn) (H.2).
        h_flat: Ancho plano del alma (ej. 'h' o 'b')
        num_webs: Número de almas que resisten (ej. 2 para la caja)
        """
        A_w_panel = h_flat * t
        A_w_total = num_webs * A_w_panel

        limit_1 = 2.24 * np.sqrt((self.E * k_v) / F_y)
        limit_2 = 3.14 * np.sqrt((self.E * k_v) / F_y)
        h_t_ratio = h_flat / t
        V_n = 0.0

        if h_t_ratio <= 1e-6:
            return 0.0

        if h_t_ratio <= limit_1:
            V_n_panel = 0.6 * F_y * A_w_panel
        elif h_t_ratio <= limit_2:
            V_n_panel = 0.6 * F_y * A_w_panel * (limit_1 / h_t_ratio)
        else:
            F_v_cr = ((np.pi**2) * self.E * k_v) / (
                12.0 * (1.0 - self.mu**2) * (h_t_ratio) ** 2
            )
            V_n_panel = F_v_cr * A_w_panel

        V_n = num_webs * V_n_panel
        return V_n

    def calculate_capacities(self, props, inputs):
        """
        Orquesta todos los cálculos de capacidad para la viga de caja.
        """
        F_y = inputs["fy"]
        results = {}

        # --- 1. Capacidad a Flexión (Eje Fuerte, Mx) ---

        # 1a. Fluencia (F.4.1)
        M_y_x = props["Sx"] * F_y
        results["M_y_x"] = M_y_x

        # 1b. Pandeo Local (F.3.1)
        lb_results_x = self._calculate_effective_section_properties_X(props, F_y)
        results.update(lb_results_x)  # Añade M_ne_x, S_x_eff, rhos

        # 1c. Pandeo Torsional-Lateral (LTB)
        M_n_ltb_x = float("inf")  # No gobierna para sección cerrada
        results["M_n_ltb_x"] = M_n_ltb_x
        results["nota_ltb_x"] = "LTB no aplica (Sección cerrada doble simetría)."
        results["Cb_calc"] = 1.0  # No relevante
        results["L_u_in_calc"] = 0.0  # No relevante

        # 1d. Pandeo Distorsional (G) - Omitido
        results["nota_dist"] = "Pandeo Distorsional (G) NO CALCULADO."

        # Capacidad Nominal Mx
        M_nx = min(M_y_x, results["M_ne_x"], results["M_n_ltb_x"])
        results["phi_Mnx"] = self.phi_b * M_nx

        # --- 2. Capacidad a Flexión (Eje Débil, My) ---
        lb_results_y = self._calculate_flexural_capacity_Y(props, F_y)
        results.update(lb_results_y)
        results["phi_Mny"] = self.phi_b * lb_results_y["M_ny"]

        # --- 3. Capacidad a Cortante (Eje Fuerte, Vy) ---
        # Resisten 2 almas 'h' (k_v=5.34 por defecto para SE)
        # (Ignoramos los atiesadores 'd' para ser conservadores)
        V_ny = self._calculate_shear_capacity(
            props["h"], props["t"], F_y, k_v=5.34, num_webs=2
        )
        results["V_ny"] = V_ny
        results["phi_Vny"] = self.phi_v * V_ny

        # --- 4. Capacidad a Cortante (Eje Débil, Vx) ---
        # Resisten 2 alas 'b' (k_v=5.34 por defecto para SE)
        V_nx = self._calculate_shear_capacity(
            props["b"], props["t"], F_y, k_v=5.34, num_webs=2
        )
        results["V_nx"] = V_nx
        results["phi_Vnx"] = self.phi_v * V_nx

        return results
