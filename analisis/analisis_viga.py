# -*- coding: utf-8 -*-
"""
Módulo para el análisis de viga (demandas).
Basado en SimpleBeamAnalysis del código original.
"""

import numpy as np

# --- Constantes de Conversión (Importadas del original) ---
M_TO_IN = 39.3701
KG_TO_KIP = 0.00220462
KG_M_TO_KIP_IN = KG_TO_KIP / M_TO_IN  # 5.5997e-5


class BeamAnalysis:
    """
    Calcula las demandas (factorizadas) y deflexiones (servicio)
    para una viga simplemente apoyada.

    Adaptado de SimpleBeamAnalysis.
    Para el caso de viga horizontal, 'angle_deg' debe ser 0.
    """

    def __init__(self, span_m, spacing_m, cm_area, cv_area, angle_deg, bracing_type):
        """
        Inicializa el análisis.
        :param span_m: Claro de la viga (m)
        :param spacing_m: Ancho tributario / espaciamiento (m)
        :param cm_area: Carga muerta de área (kg/m^2)
        :param cv_area: Carga viva de área (kg/m^2)
        :param angle_deg: Ángulo de inclinación (0 para viga horizontal)
        :param bracing_type: Tipo de arriostramiento ('L/1', 'L/2', etc.)
        """
        self.span_m = span_m
        self.spacing_m = spacing_m
        self.cm_area = cm_area
        self.cv_area = cv_area
        self.angle_deg = angle_deg
        self.bracing_type = bracing_type

        self.L_in = 0.0
        self.angle_rad = 0.0
        self.w_x_factored = 0.0
        self.w_y_factored = 0.0
        self.w_x_service = 0.0
        self.w_y_service = 0.0

        self._convert_and_decompose_loads()

    def _convert_and_decompose_loads(self):
        """Convierte cargas de kg/m^2 a kips/in (lineal) y descompone."""
        self.L_in = self.span_m * M_TO_IN
        self.angle_rad = np.radians(self.angle_deg)

        # Cargas lineales (kg/m)
        w_cm_linear = self.cm_area * self.spacing_m
        w_cv_linear = self.cv_area * self.spacing_m

        # Cargas Factorizadas (LRFD 1.2D + 1.6L)
        w_factored_kg_m = (1.2 * w_cm_linear) + (1.6 * w_cv_linear)
        w_total_factored_k_in = w_factored_kg_m * KG_M_TO_KIP_IN
        # Descomposición (si angle_deg=0, w_y=0)
        self.w_x_factored = w_total_factored_k_in * np.cos(self.angle_rad)
        self.w_y_factored = w_total_factored_k_in * np.sin(self.angle_rad)

        # Cargas de Servicio (1.0D + 1.0L)
        w_service_kg_m = w_cm_linear + w_cv_linear
        w_total_service_k_in = w_service_kg_m * KG_M_TO_KIP_IN
        # Descomposición (si angle_deg=0, w_y=0)
        self.w_x_service = w_total_service_k_in * np.cos(self.angle_rad)
        self.w_y_service = w_total_service_k_in * np.sin(self.angle_rad)

    def _run_beam_calcs_factored(self, w, L):
        """Viga simple, carga uniforme"""
        M_max_u = (w * L**2) / 8.0
        V_max_u = (w * L) / 2.0
        return M_max_u, V_max_u

    def _run_beam_calcs_service(self, w, L, E, I):
        """Viga simple, carga uniforme"""
        if E is None or I is None or E < 1e-9 or I < 1e-9:
            return 0.0
        delta_max = (5.0 * w * L**4) / (384.0 * E * I)
        return delta_max

    def calculate_analysis(self, Ix, Iy, E_ksi):
        """
        Calcula las demandas máximas y deflexiones.
        :param Ix: Inercia de la sección (eje X)
        :param Iy: Inercia de la sección (eje Y)
        :param E_ksi: Módulo de elasticidad (ksi)
        """
        L_total_in = self.L_in

        # --- Eje X (Fuerte) ---
        # Siempre se asume simplemente apoyado sobre el claro total 'L_total_in'
        Mx_u, Vy_u = self._run_beam_calcs_factored(self.w_x_factored, L_total_in)
        delta_x = self._run_beam_calcs_service(self.w_x_service, L_total_in, E_ksi, Ix)

        # --- Eje Y (Débil) ---
        # El análisis depende del arriostramiento
        L_seg_y = L_total_in
        My_u, Vx_u, delta_y = 0.0, 0.0, 0.0

        # Si no hay carga lateral (angle_deg=0), todo esto será 0.
        # Pero mantenemos la lógica por si acaso se añade una w_y.
        if self.bracing_type == "L/1 (Sin Arriostrar)":
            L_seg_y = L_total_in
            My_u, Vx_u = self._run_beam_calcs_factored(self.w_y_factored, L_seg_y)
            delta_y = self._run_beam_calcs_service(self.w_y_service, L_seg_y, E_ksi, Iy)

        elif self.bracing_type == "L/2":
            L_seg_y = L_total_in / 2.0
            My_u = (self.w_y_factored * L_seg_y**2) / 8.0
            Vx_u = (5.0 / 8.0) * self.w_y_factored * L_seg_y
            delta_y = (self.w_y_service * L_seg_y**4) / (185.0 * E_ksi * Iy)

        elif self.bracing_type == "L/3":
            L_seg_y = L_total_in / 3.0
            My_u = 0.1 * self.w_y_factored * L_seg_y**2
            Vx_u = 0.6 * self.w_y_factored * L_seg_y
            delta_y = (0.0069 * self.w_y_service * L_seg_y**4) / (E_ksi * Iy)

        elif self.bracing_type == "L/4":
            L_seg_y = L_total_in / 4.0
            My_u = 0.107 * self.w_y_factored * L_seg_y**2
            Vx_u = 0.607 * self.w_y_factored * L_seg_y
            delta_y = (0.0065 * self.w_y_service * L_seg_y**4) / (E_ksi * Iy)

        elif self.bracing_type == "Continuo":
            L_seg_y = 0.0
            My_u, Vx_u, delta_y = 0.0, 0.0, 0.0

        delta_total = np.sqrt(delta_x**2 + delta_y**2)

        return {
            "L_in": L_total_in,
            "L_seg_y": L_seg_y,
            "w_x_factored": self.w_x_factored,
            "w_y_factored": self.w_y_factored,
            "w_x_service": self.w_x_service,
            "w_y_service": self.w_y_service,
            "Mx_u": Mx_u,
            "Vy_u": Vy_u,
            "My_u": My_u,
            "Vx_u": Vx_u,
            "delta_x": delta_x,
            "delta_y": delta_y,
            "delta_total": delta_total,
        }

    def get_diagram_data(self, w_factored, w_service, L, E, I, num_points=101):
        """Genera datos para los diagramas de viga simple."""

        # --- CORRECCIÓN ---
        # Definir x_array PRIMERO para que esté disponible para todos los cálculos
        x_array = np.linspace(0, L, num_points)

        # Calcular V y M
        V_array = w_factored * (L / 2.0 - x_array)
        M_array = w_factored * (L * x_array / 2.0 - x_array**2 / 2.0)

        # Calcular delta
        if E is None or I is None or E < 1e-9 or I < 1e-9:
            delta_array = np.zeros(num_points)
        else:
            # Ahora 'x_array' ya existe y puede ser usado aquí
            delta_array = (w_service * x_array / (24.0 * E * I)) * (
                L**3 - 2.0 * L * x_array**2 + x_array**3
            )

        return x_array, V_array, M_array, delta_array
