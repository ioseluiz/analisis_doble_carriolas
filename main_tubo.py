# -*- coding: utf-8 -*-
"""
Calculadora de Viga de Tubo (Doble C) - LRFD AISI S100-16
Interfaz principal de la aplicación.
"""

import sys
import numpy as np
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QComboBox,
    QPushButton,
    QTextEdit,
    QSizePolicy,
    QFormLayout,
    QDialog,
    QDialogButtonBox,
    QScrollArea,
    QTabWidget,
    QFileDialog,
)
from PyQt5.QtGui import QFont, QDoubleValidator, QIcon
from PyQt5.QtCore import Qt, QLocale
from PyQt5.QtPrintSupport import QPrinter

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch

# --- Importar los módulos de lógica ---
try:
    from secciones.seccion_doble_c_tubo import DoubleCBoxSection
    from analisis.analisis_viga import BeamAnalysis
    from diseno.aisis_box_beam import AISI_S100_LRFD_Box
except ImportError as e:
    print(
        f"Error: No se pudieron importar los módulos. Asegúrate de que los archivos están en las carpetas 'secciones', 'analisis' y 'diseno'.\n{e}"
    )
    sys.exit(1)

# --- Clase de Canvas de Matplotlib (Adaptada) ---


class MatplotlibCanvas(FigureCanvas):
    """
    Widget de Matplotlib para incrustar en PyQt5.
    """

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.updateGeometry()

    def plot_box_section(self, h, b_c, d_c):
        """
        Dibuja la sección de caja (tubo)
        h = altura
        b_c = ancho de ala de UN C (la caja mide 2*b_c)
        d_c = atiesador
        """
        self.fig.clear()
        self.axes = self.fig.add_subplot(111)

        h2 = h / 2.0
        w_box = 2 * b_c

        line_props = dict(color="blue", lw=2)

        # C1 (Izquierda)
        self.axes.plot([0, 0], [-h2, h2], **line_props)  # Alma 1
        self.axes.plot([0, b_c], [h2, h2], **line_props)  # Ala sup 1
        self.axes.plot([0, b_c], [-h2, -h2], **line_props)  # Ala inf 1
        self.axes.plot([b_c, b_c], [h2, h2 - d_c], **line_props)  # Atiesador sup 1
        self.axes.plot([b_c, b_c], [-h2, -h2 + d_c], **line_props)  # Atiesador inf 1

        # C2 (Derecha)
        self.axes.plot([w_box, w_box], [-h2, h2], **line_props)  # Alma 2
        self.axes.plot([w_box, b_c], [h2, h2], **line_props)  # Ala sup 2
        self.axes.plot([w_box, b_c], [-h2, -h2], **line_props)  # Ala inf 2
        self.axes.plot([b_c, b_c], [h2, h2 - d_c], **line_props)  # Atiesador sup 2
        self.axes.plot([b_c, b_c], [-h2, -h2 + d_c], **line_props)  # Atiesador inf 2

        self.axes.grid(True, linestyle="--", alpha=0.6)
        self.axes.set_aspect("equal")

        # Dimensiones
        padding = max(h, w_box) * 0.15
        # h
        self.axes.text(
            -padding, 0, f"h = {h:.2f}", va="center", ha="right", color="darkred"
        )
        # b_total
        self.axes.text(
            b_c,
            h2 + padding,
            f"Ancho Total = {w_box:.2f}",
            va="bottom",
            ha="center",
            color="darkred",
        )

        self.axes.set_title("Esquema de la Sección de Tubo (Línea Media)")
        self.fig.tight_layout()
        self.draw()

    def plot_plan_view(self, span_m, spacing_m):
        """Dibuja la vista en planta (vigas y espaciamiento)"""
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        num_beams = 4
        beam_width = span_m * 0.01  # Ancho visual

        for i in range(num_beams):
            y_pos = i * spacing_m
            beam = Rectangle(
                (0, y_pos - beam_width / 2.0),
                span_m,
                beam_width,
                color="gray",
                alpha=0.7,
            )
            ax.add_patch(beam)
            ax.text(
                span_m / 2.0,
                y_pos,
                f"Viga {i + 1}",
                va="center",
                ha="center",
                fontsize=9,
                color="black",
            )

        # Acotación de espaciamiento
        dim_x = span_m * 0.2
        y1 = spacing_m
        y2 = 2 * spacing_m
        ax.plot([dim_x, dim_x], [y1, y2], "k-")
        ax.plot([dim_x - span_m * 0.02, dim_x + span_m * 0.02], [y1, y1], "k-")
        ax.plot([dim_x - span_m * 0.02, dim_x + span_m * 0.02], [y2, y2], "k-")
        ax.text(
            dim_x,
            (y1 + y2) / 2.0,
            f" S = {spacing_m:.2f} m",
            ha="left",
            va="center",
            rotation=90,
            color="darkred",
        )

        ax.set_xlabel("Longitud (m)")
        ax.set_ylabel("Espaciamiento (m)")
        ax.set_title("Esquema - Vista en Planta")
        ax.set_aspect("equal")
        ax.grid(True, linestyle="--", alpha=0.5)
        self.fig.tight_layout()
        self.draw()

    def plot_elevation_view(self, span_m, h_section_in):
        """Dibuja la vista en elevación (viga y claro)"""
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        h_vis = span_m * 0.05  # Altura visual en m

        # Viga
        beam = Rectangle((0, 0), span_m, h_vis, color="gray", alpha=0.7)
        ax.add_patch(beam)

        # Apoyos
        support_size = span_m * 0.03
        ax.plot(
            [0, support_size, support_size * 2.0, 0],
            [0, -support_size, 0, 0],
            "k-",
            lw=1.5,
        )  # Pin
        ax.plot(
            [span_m, span_m - support_size, span_m - support_size * 2.0, span_m],
            [0, -support_size, 0, 0],
            "k-",
            lw=1.5,
        )  # Roller

        # Cota de claro
        dim_y = -support_size * 2.0
        ax.plot([0, span_m], [dim_y, dim_y], "k-")
        ax.plot([0, 0], [0, dim_y], "k:")
        ax.plot([span_m, span_m], [0, dim_y], "k:")
        ax.text(
            span_m / 2.0,
            dim_y,
            f"L = {span_m:.2f} m",
            ha="center",
            va="top",
            color="darkred",
        )

        ax.text(
            span_m / 2.0,
            h_vis / 2.0,
            f"Viga (h={h_section_in:.2f} in)",
            ha="center",
            va="center",
            color="black",
        )

        ax.set_title("Esquema - Vista en Elevación")
        ax.set_yticks([])
        ax.set_xlabel("Longitud (m)")
        ax.set_aspect("equal")
        ax.autoscale_view()
        self.fig.tight_layout()
        self.draw()

    def plot_diagrams(self, x_data, v_data, m_data, d_data, axis_label):
        """Dibuja los diagramas de V, M, y Deflexión (del original)"""
        self.fig.clear()
        ax1 = self.fig.add_subplot(311)
        ax1.plot(x_data, v_data, "r-")
        ax1.fill_between(x_data, v_data, color="red", alpha=0.2)
        ax1.set_title(f"Fuerza Cortante (V_u) - Eje {axis_label.upper()}")
        ax1.set_ylabel("Cortante (kips)")
        ax1.grid(True)
        ax2 = self.fig.add_subplot(312)
        ax2.plot(x_data, m_data, "g-")
        ax2.fill_between(x_data, m_data, color="green", alpha=0.2)
        ax2.set_title(f"Momento Flector (M_u) - Eje {axis_label.upper()}")
        ax2.set_ylabel("Momento (kip-in)")
        ax2.grid(True)
        ax3 = self.fig.add_subplot(313)
        ax3.plot(x_data, d_data, "b-")
        ax3.fill_between(x_data, d_data, color="blue", alpha=0.2)
        ax3.set_title(f"Deflexión (Servicio) - Eje {axis_label.upper()}")
        ax3.set_ylabel("Deflexión (in)")
        ax3.set_xlabel("Longitud de la viga (in)")
        ax3.grid(True)
        ax3.invert_yaxis()
        self.fig.tight_layout()
        self.draw()


# --- Clase de Diálogo de Reporte (Sin cambios) ---


class ReportDialog(QDialog):
    """
    Ventana de diálogo para mostrar el reporte de cálculo.
    (Copiada del original)
    """

    def __init__(self, report_html, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Reporte de Cálculo - Viga de Tubo")
        self.setModal(True)
        self.setMinimumSize(700, 750)
        layout = QVBoxLayout(self)
        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)

        self.text_edit = QTextEdit(self)
        self.text_edit.setReadOnly(True)
        self.text_edit.setHtml(report_html)

        scroll_area.setWidget(self.text_edit)
        layout.addWidget(scroll_area)

        self.button_box = QDialogButtonBox()
        pdf_button = self.button_box.addButton(
            "Exportar a PDF", QDialogButtonBox.ActionRole
        )
        self.button_box.addButton(QDialogButtonBox.Close)
        self.button_box.rejected.connect(self.reject)
        pdf_button.clicked.connect(self.export_to_pdf)
        layout.addWidget(self.button_box)

    def export_to_pdf(self):
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Exportar Reporte a PDF", "", "Archivos PDF (*.pdf)"
        )
        if file_name:
            if not file_name.endswith(".pdf"):
                file_name += ".pdf"
            printer = QPrinter(QPrinter.HighResolution)
            printer.setOutputFormat(QPrinter.PdfFormat)
            printer.setOutputFileName(file_name)
            self.text_edit.print_(printer)


# --- Clase de Aplicación Principal (Adaptada) ---


class App(QMainWindow):
    """
    Aplicación principal de la calculadora de Viga de Tubo.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Calculadora de Viga de Tubo (Doble C) - AISI S100-16")
        self.setGeometry(100, 100, 1200, 800)
        self.setWindowIcon(QIcon())

        self.locale = QLocale(QLocale.English, QLocale.UnitedStates)
        self.materiales = {"ASTM A653 Grado 33": 33.0, "ASTM A653 Grado 50": 50.0}
        self.calibres = {
            "16": 0.0598,
            "18": 0.0478,
            "14": 0.0747,
            "12": 0.1046,
            "10": 0.1345,
        }
        self.E_ksi = 29500.0
        self.deflection_limits = {"L/180": 180.0, "L/240": 240.0, "L/360": 360.0}

        self.current_inputs = {}
        self.current_properties = {}
        self.current_analysis_results = {}
        self.current_lrfd_results = {}

        # Instanciar el analizador LRFD para Viga de Caja
        self.lrfd_analyzer = AISI_S100_LRFD_Box(E_ksi=self.E_ksi)
        self.init_ui()

    def init_ui(self):
        main_widget = QWidget()
        main_layout = QHBoxLayout(main_widget)
        self.setCentralWidget(main_widget)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setMaximumWidth(400)

        # --- FASE 1: GEOMETRÍA ---
        inputs_group_f1 = QWidget()
        inputs_layout_f1 = QFormLayout(inputs_group_f1)
        inputs_layout_f1.setSpacing(10)

        self.title_font = QFont()
        self.title_font.setBold(True)
        self.title_font.setPointSize(11)

        self.validator = QDoubleValidator()
        self.validator.setLocale(self.locale)
        self.validator.setNotation(QDoubleValidator.StandardNotation)

        self.f1_label = QLabel("--- Geometría de Perfil C (Individual) ---")
        self.f1_label.setFont(self.title_font)
        inputs_layout_f1.addRow(self.f1_label)

        self.h_input = QLineEdit("8")
        self.h_input.setValidator(self.validator)
        inputs_layout_f1.addRow(QLabel("Altura, h (in):"), self.h_input)

        self.b_input = QLineEdit("2.5")
        self.b_input.setValidator(self.validator)
        inputs_layout_f1.addRow(QLabel("Ancho Ala, b (in):"), self.b_input)

        self.d_input = QLineEdit("0.75")
        self.d_input.setValidator(self.validator)
        inputs_layout_f1.addRow(QLabel("Atiesador, d (in):"), self.d_input)

        self.mat_label = QLabel("--- Material ---")
        self.mat_label.setFont(self.title_font)
        inputs_layout_f1.addRow(self.mat_label)

        self.mat_combo = QComboBox()
        self.mat_combo.addItems(self.materiales.keys())
        inputs_layout_f1.addRow(QLabel("Material:"), self.mat_combo)

        self.fy_label = QLabel(
            f"{self.materiales[self.mat_combo.currentText()]:.1f} ksi"
        )
        inputs_layout_f1.addRow(QLabel("Fy:"), self.fy_label)

        self.e_label = QLabel(f"{self.E_ksi:.0f} ksi")
        inputs_layout_f1.addRow(QLabel("E:"), self.e_label)

        self.geo_label = QLabel("--- Geometría ---")
        self.geo_label.setFont(self.title_font)
        inputs_layout_f1.addRow(self.geo_label)

        self.cal_combo = QComboBox()
        self.cal_combo.addItems(self.calibres.keys())
        self.cal_combo.setCurrentText("16")
        inputs_layout_f1.addRow(QLabel("Calibre:"), self.cal_combo)

        self.t_label = QLabel(f"{self.calibres[self.cal_combo.currentText()]:.4f} in")
        inputs_layout_f1.addRow(QLabel("Espesor, t:"), self.t_label)

        left_layout.addWidget(inputs_group_f1)

        # --- FASE 2: CARGAS ---
        inputs_group_f2 = QWidget()
        inputs_layout_f2 = QFormLayout(inputs_group_f2)
        inputs_layout_f2.setSpacing(10)

        self.f2_label = QLabel("--- Cargas y Análisis ---")
        self.f2_label.setFont(self.title_font)
        inputs_layout_f2.addRow(self.f2_label)

        self.span_input = QLineEdit("6.0")
        self.span_input.setValidator(self.validator)
        inputs_layout_f2.addRow(QLabel("Claro / Luz (m):"), self.span_input)

        self.bracing_combo = QComboBox()
        self.bracing_combo.addItems(
            ["L/1 (Sin Arriostrar)", "L/2", "L/3", "L/4", "Continuo"]
        )
        self.bracing_combo.setCurrentText("L/2")
        inputs_layout_f2.addRow(
            QLabel("Arriostramiento (Eje Débil Y):"), self.bracing_combo
        )

        self.spacing_input = QLineEdit("1.5")
        self.spacing_input.setValidator(self.validator)
        inputs_layout_f2.addRow(QLabel("Espaciamiento (m):"), self.spacing_input)

        self.deflection_limit_combo = QComboBox()
        self.deflection_limit_combo.addItems(self.deflection_limits.keys())
        self.deflection_limit_combo.setCurrentText("L/240")
        inputs_layout_f2.addRow(
            QLabel("Límite Deflexión (Serv.):"), self.deflection_limit_combo
        )

        self.cm_input = QLineEdit("15.0")
        self.cm_input.setValidator(self.validator)
        inputs_layout_f2.addRow(QLabel("Carga Muerta (kg/m2):"), self.cm_input)

        self.cv_input = QLineEdit("40.0")
        self.cv_input.setValidator(self.validator)
        inputs_layout_f2.addRow(QLabel("Carga Viva (kg/m2):"), self.cv_input)

        # --- CAMBIO: Se elimina el ángulo de entrada ---
        # self.angle_input = ...

        left_layout.addWidget(inputs_group_f2)

        # --- BOTONES Y RESULTADOS ---
        button_layout = QHBoxLayout()
        self.calc_button = QPushButton("1. Calcular y Dibujar")
        self.calc_button.setStyleSheet("padding: 8px; font-size: 14px;")
        self.report_button = QPushButton("2. Generar Reporte")
        self.report_button.setStyleSheet("padding: 8px; font-size: 14px;")
        self.report_button.setEnabled(False)

        button_layout.addWidget(self.calc_button)
        button_layout.addWidget(self.report_button)
        left_layout.addLayout(button_layout)

        results_label = QLabel("Resultados")
        results_label.setFont(self.title_font)
        left_layout.addWidget(results_label)

        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(QFont("Courier New", 10))
        self.results_text.setText("--- Ingrese los datos y presione 'Calcular' ---")
        left_layout.addWidget(self.results_text)

        main_layout.addWidget(left_panel)

        # --- PESTAÑAS DE GRÁFICOS (Adaptadas) ---
        self.tab_widget = QTabWidget()
        self.plot_canvas_section = MatplotlibCanvas()
        self.plot_canvas_plan = MatplotlibCanvas()
        self.plot_canvas_elevation = MatplotlibCanvas()
        self.plot_canvas_diagrams_x = MatplotlibCanvas()
        self.plot_canvas_diagrams_y = MatplotlibCanvas()

        self.tab_widget.addTab(self.plot_canvas_section, "Esquema Sección")
        self.tab_widget.addTab(self.plot_canvas_plan, "Vista en Planta")
        self.tab_widget.addTab(self.plot_canvas_elevation, "Vista en Elevación")
        self.tab_widget.addTab(self.plot_canvas_diagrams_x, "Análisis Eje X (Fuerte)")
        self.tab_widget.addTab(self.plot_canvas_diagrams_y, "Análisis Eje Y (Débil)")

        main_layout.addWidget(self.tab_widget)

        # --- CONEXIONES ---
        self.mat_combo.currentTextChanged.connect(self.update_material)
        self.cal_combo.currentTextChanged.connect(self.update_calibre)
        self.calc_button.clicked.connect(self.run_calculation)
        self.report_button.clicked.connect(self.generate_report)

        self.run_calculation()

    def str_to_float(self, text):
        val, _ = self.locale.toDouble(text)
        return val

    def update_material(self):
        material = self.mat_combo.currentText()
        fy = self.materiales.get(material, 0.0)
        self.fy_label.setText(f"{fy:.1f} ksi")

    def update_calibre(self):
        calibre = self.cal_combo.currentText()
        t = self.calibres.get(calibre, 0.0)
        self.t_label.setText(f"{t:.4f} in")

    def validate_inputs(self):
        try:
            h = self.str_to_float(self.h_input.text())
            b = self.str_to_float(self.b_input.text())
            d = self.str_to_float(self.d_input.text())
            material = self.mat_combo.currentText()
            calibre = self.cal_combo.currentText()
            fy = self.materiales[material]
            t = self.calibres[calibre]
            span_m = self.str_to_float(self.span_input.text())
            spacing_m = self.str_to_float(self.spacing_input.text())
            cm_area = self.str_to_float(self.cm_input.text())
            cv_area = self.str_to_float(self.cv_input.text())

            # --- CAMBIO: Ángulo es 0 ---
            angle_deg = 0.0

            bracing_type = self.bracing_combo.currentText()
            deflection_limit = self.deflection_limit_combo.currentText()

            if h <= 0 or b <= 0 or d < 0 or t <= 0 or span_m <= 0 or spacing_m <= 0:
                raise ValueError(
                    "Dimensiones, claro y espaciamiento deben ser positivos."
                )

            self.current_inputs = {
                "h": h,
                "b": b,
                "d": d,
                "t": t,
                "material": material,
                "calibre": calibre,
                "fy": fy,
                "E": self.E_ksi,
                "span_m": span_m,
                "spacing_m": spacing_m,
                "cm_area": cm_area,
                "cv_area": cv_area,
                "angle_deg": angle_deg,  # Hardcoded
                "bracing_type": bracing_type,
                "deflection_limit": deflection_limit,
            }
            return self.current_inputs

        except Exception as e:
            self.results_text.setText(f"Error en los datos de entrada:\n{e}")
            self.report_button.setEnabled(False)
            return None

    def run_calculation(self):
        inputs = self.validate_inputs()
        if inputs is None:
            return

        try:
            # --- FASE 1: CÁLCULO DE PROPIEDADES ---
            section = DoubleCBoxSection(
                inputs["h"], inputs["b"], inputs["d"], inputs["t"]
            )
            properties = section.calculate_properties()
            if properties is None:
                raise Exception(
                    "Error en Fase 1: No se pudieron calcular las propiedades."
                )
            self.current_properties = properties
            p = properties

            results_str_f1 = (
                f"--- Propiedades (Viga de Tubo) ---\n"
                f"Ancho Total (w_box): {p['w_box']:10.4f} in\n"
                f"Área Total (A):     {p['A_total']:10.4f} in^2\n"
                f"Inercia (Ix):       {p['Ix']:10.4f} in^4\n"
                f"Inercia (Iy):       {p['Iy']:10.4f} in^4\n"
                f"Módulo Elás. (Sx):  {p['Sx']:10.4f} in^3\n"
                f"Módulo Elás. (Sy):  {p['Sy']:10.4f} in^3\n"
                f"Radio Giro (rx):    {p['rx']:10.4f} in\n"
                f"Radio Giro (ry):    {p['ry']:10.4f} in\n"
                f"Const. Torsión (J): {p['J']:10.6f} in^4 (Cerrada)\n"
                f"Const. Alabeo (Cw): {p['Cw']:10.4f} in^6\n"
            )

            # --- FASE 2: ANÁLISIS ESTRUCTURAL (DEMANDA) ---
            analyzer = BeamAnalysis(
                inputs["span_m"],
                inputs["spacing_m"],
                inputs["cm_area"],
                inputs["cv_area"],
                inputs["angle_deg"],  # Siempre 0
                inputs["bracing_type"],
            )
            analysis_results = analyzer.calculate_analysis(
                p["Ix"], p["Iy"], inputs["E"]
            )
            self.current_analysis_results = analysis_results
            a = analysis_results

            # --- FASE 3: DISEÑO LRFD (CAPACIDAD) ---
            inputs["L_total_in"] = a["L_in"]
            lrfd_results = self.lrfd_analyzer.calculate_capacities(p, inputs)
            self.current_lrfd_results = lrfd_results
            lrfd = lrfd_results

            # --- REVISIÓN DE DISEÑO ---
            limit_val = self.deflection_limits[inputs["deflection_limit"]]
            delta_allowable = a["L_in"] / limit_val
            delta_total = a["delta_total"]
            ratio_deflection = delta_total / delta_allowable
            status_deflection = "PASA" if ratio_deflection <= 1.0 else "FALLA"
            lrfd["status_deflection"] = (
                f"{status_deflection} (Ratio: {ratio_deflection:.3f})"
            )
            lrfd["delta_allowable"] = delta_allowable

            ratio_flex_x = a["Mx_u"] / lrfd["phi_Mnx"]
            status_flex_x = "PASA" if ratio_flex_x <= 1.0 else "FALLA"
            lrfd["status_flexion_x"] = f"{status_flex_x} (Ratio: {ratio_flex_x:.3f})"

            ratio_flex_y = 0.0
            if lrfd["phi_Mny"] > 1e-9:
                ratio_flex_y = a["My_u"] / lrfd["phi_Mny"]
            status_flex_y = "PASA" if ratio_flex_y <= 1.0 else "FALLA"
            if a["My_u"] < 1e-9:
                status_flex_y = "PASA"
                ratio_flex_y = 0.0
            lrfd["status_flexion_y"] = f"{status_flex_y} (Ratio: {ratio_flex_y:.3f})"

            ratio_shear_y = a["Vy_u"] / lrfd["phi_Vny"]
            status_shear_y = "PASA" if ratio_shear_y <= 1.0 else "FALLA"
            lrfd["status_cortante_y"] = f"{status_shear_y} (Ratio: {ratio_shear_y:.3f})"

            ratio_shear_x = 0.0
            if lrfd["phi_Vnx"] > 1e-9:
                ratio_shear_x = a["Vx_u"] / lrfd["phi_Vnx"]
            status_shear_x = "PASA" if ratio_shear_x <= 1.0 else "FALLA"
            if a["Vx_u"] < 1e-9:
                status_shear_x = "PASA"
                ratio_shear_x = 0.0
            lrfd["status_cortante_x"] = f"{status_shear_x} (Ratio: {ratio_shear_x:.3f})"

            # --- Actualizar UI ---
            results_str_f2 = (
                f"\n--- Análisis LRFD (Demandas) ---\n"
                f"Claro (L):          {a['L_in']:10.3f} in\n"
                f"Momento Último (Mx_u): {a['Mx_u']:9.3f} kip-in\n"
                f"Cortante Último (Vy_u):{a['Vy_u']:9.3f} kips\n"
                f"Momento Último (My_u): {a['My_u']:9.3f} kip-in\n"
                f"Cortante Último (Vx_u):{a['Vx_u']:9.3f} kips\n"
                f"\n--- Revisión de Servicio (Deflexión) ---\n"
                f"Deflexión Total ($\delta_t$): {a['delta_total']:8.4f} in\n"
                f"Deflexión Admisible: {delta_allowable:8.4f} in ({inputs['deflection_limit']})\n"
                f"ESTADO (Deflexión): {lrfd['status_deflection']}\n"
            )

            results_str_f3 = (
                f"\n--- Diseño LRFD (Capacidad) ---\n"
                f"--- Eje Fuerte (X) ---\n"
                f"Capacidad (phi_Mnx): {lrfd['phi_Mnx']:9.3f} kip-in\n"
                f"  Mn (fluencia):     {lrfd['M_y_x']:9.3f} kip-in\n"
                f"  Mn (p. local):     {lrfd['M_ne_x']:9.3f} kip-in\n"
                f"ESTADO (Flexión X):  {lrfd['status_flexion_x']}\n"
                f"Capacidad (phi_Vny): {lrfd['phi_Vny']:9.3f} kips\n"
                f"ESTADO (Cortante Y): {lrfd['status_cortante_y']}\n"
                f"--- Eje Débil (Y) ---\n"
                f"Capacidad (phi_Mny): {lrfd['phi_Mny']:9.3f} kip-in\n"
                f"ESTADO (Flexión Y):  {lrfd['status_flexion_y']}\n"
                f"Capacidad (phi_Vnx): {lrfd['phi_Vnx']:9.3f} kips\n"
                f"ESTADO (Cortante X): {lrfd['status_cortante_x']}\n"
                f"\n--- Notas (AISI S100-16) ---\n"
                f" * {lrfd['nota_ltb_x']}\n"
                f" * {lrfd['nota_dist']}\n"
            )

            self.results_text.setText(results_str_f1 + results_str_f2 + results_str_f3)

            # --- PLOTEO ---
            self.plot_canvas_section.plot_box_section(
                inputs["h"], inputs["b"], inputs["d"]
            )
            self.plot_canvas_plan.plot_plan_view(inputs["span_m"], inputs["spacing_m"])
            self.plot_canvas_elevation.plot_elevation_view(
                inputs["span_m"], inputs["h"]
            )

            # Ploteo Eje X
            data_x = analyzer.get_diagram_data(
                a["w_x_factored"], a["w_x_service"], a["L_in"], inputs["E"], p["Ix"]
            )
            self.plot_canvas_diagrams_x.plot_diagrams(
                data_x[0], data_x[1], data_x[2], data_x[3], "x"
            )

            # Ploteo Eje Y (con escalado)
            data_y_raw = analyzer.get_diagram_data(
                a["w_y_factored"], a["w_y_service"], a["L_seg_y"], inputs["E"], p["Iy"]
            )
            x_y, V_y_raw, M_y_raw, D_y_raw = data_y_raw

            max_V_raw = np.max(np.abs(V_y_raw))
            max_M_raw = np.max(np.abs(M_y_raw))
            max_D_raw = np.max(np.abs(D_y_raw))

            max_V_true = a["Vx_u"]
            max_M_true = a["My_u"]
            max_D_true = a["delta_y"]

            scale_V = (max_V_true / max_V_raw) if max_V_raw > 1e-9 else 0.0
            scale_M = (max_M_true / max_M_raw) if max_M_raw > 1e-9 else 0.0
            scale_D = (max_D_true / max_D_raw) if max_D_raw > 1e-9 else 0.0

            self.plot_canvas_diagrams_y.plot_diagrams(
                x_y,
                V_y_raw * scale_V,
                M_y_raw * scale_M,
                D_y_raw * scale_D,
                "y (por tramo)",
            )

            self.report_button.setEnabled(True)

        except Exception as e:
            self.results_text.setText(
                f"Error en el cálculo:\n{e}\n\n"
                "Asegúrese de que los módulos 'secciones', 'analisis' y 'diseno' están en el mismo directorio."
            )
            self.report_button.setEnabled(False)

    def generate_report(self):
        if not self.current_properties or not self.current_inputs:
            self.results_text.setText(
                "Calcule las propiedades antes de generar un reporte."
            )
            return

        i = self.current_inputs
        p = self.current_properties
        a = self.current_analysis_results
        lrfd = self.current_lrfd_results

        formula_style = "font-family: 'Courier New', monospace; background: #f4f4f4; color: #333; padding: 10px; border-radius: 5px; font-size: 0.9em; line-height: 1.5;"
        note_style = "font-family: 'Courier New', monospace; background: #fff8e1; color: #616161; padding: 10px; border-radius: 5px; font-size: 0.9em;"

        color_flex_x = "green" if "PASA" in lrfd["status_flexion_x"] else "red"
        color_flex_y = "green" if "PASA" in lrfd["status_flexion_y"] else "red"
        color_shear_x = "green" if "PASA" in lrfd["status_cortante_x"] else "red"
        color_shear_y = "green" if "PASA" in lrfd["status_cortante_y"] else "red"
        color_defl = "green" if "PASA" in lrfd["status_deflection"] else "red"

        report_html = f"""
<html><body style='font-family: sans-serif; line-height: 1.6;'>
<h2>Reporte de Cálculo de Viga de Tubo (Doble C)</h2>

<h3>1. Datos de Entrada (Geometría y Material)</h3>
<p>Valores para <b>un solo perfil C</b> que forma la caja:</p>
<table style="border-collapse: collapse; width: 95%; margin: 10px 0;">
    <tr><th style="border: 1px solid #ccc; padding: 6px;">Parámetro</th><th style="border: 1px solid #ccc; padding: 6px;">Valor</th><th style="border: 1px solid #ccc; padding: 6px;">Unidad</th></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Altura (h)</td><td style="border: 1px solid #ccc; padding: 6px;">{i["h"]:.3f}</td><td style="border: 1px solid #ccc; padding: 6px;">in</td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Ancho de Ala (b)</td><td style="border: 1px solid #ccc; padding: 6px;">{i["b"]:.3f}</td><td style="border: 1px solid #ccc; padding: 6px;">in</td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Atiesador (d)</td><td style="border: 1px solid #ccc; padding: 6px;">{i["d"]:.3f}</td><td style="border: 1px solid #ccc; padding: 6px;">in</td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Espesor (t)</td><td style="border: 1px solid #ccc; padding: 6px;">{i["t"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in</td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Límite de Fluencia (Fy)</td><td style="border: 1px solid #ccc; padding: 6px;">{i["fy"]:.1f}</td><td style="border: 1px solid #ccc; padding: 6px;">ksi</td></tr>
</table>

<h3>2. Propiedades Geométricas (Sección de Tubo)</h3>
<table style="border-collapse: collapse; width: 95%; margin: 10px 0;">
    <tr><th style="border: 1px solid #ccc; padding: 6px;">Propiedad</th><th style="border: 1px solid #ccc; padding: 6px;">Valor</th><th style="border: 1px solid #ccc; padding: 6px;">Unidad</th></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Ancho Total (w_box)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["w_box"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in</td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Área Total (A)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["A_total"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in<sup>2</sup></td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Inercia (Ix)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["Ix"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in<sup>4</sup></td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Inercia (Iy)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["Iy"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in<sup>4</sup></td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Módulo Elástico (Sx)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["Sx"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in<sup>3</sup></td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Módulo Elástico (Sy)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["Sy"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in<sup>3</sup></td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Radio de Giro (rx)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["rx"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in</td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Radio de Giro (ry)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["ry"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in</td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Const. de Torsión (J)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["J"]:.6f}</td><td style="border: 1px solid #ccc; padding: 6px;">in<sup>4</sup></td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Const. de Alabeo (Cw)</td><td style="border: 1px solid #ccc; padding: 6px;">{p["Cw"]:.4f}</td><td style="border: 1px solid #ccc; padding: 6px;">in<sup>6</sup></td></tr>
</table>

<h3>3. Análisis Estructural (Demandas)</h3>
<table style="border-collapse: collapse; width: 95%; margin: 10px 0;">
    <tr><th style="border: 1px solid #ccc; padding: 6px;">Parámetro</th><th style="border: 1px solid #ccc; padding: 6px;">Valor</th><th style="border: 1px solid #ccc; padding: 6px;">Unidad</th></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Claro / Luz (L)</td><td style="border: 1px solid #ccc; padding: 6px;">{i["span_m"]:.2f} m ({a["L_in"]:.2f} in)</td><td style="border: 1px solid #ccc; padding: 6px;">-</td></tr>
    <tr><td style="border: 1px solid #ccc; padding: 6px;">Arriostramiento (Eje Y)</td><td style="border: 1px solid #ccc; padding: 6px;">{i["bracing_type"]}</td><td style="border: 1px solid #ccc; padding: 6px;">-</td></tr>
</table>
<p style="{formula_style}">
    <strong>Demandas Factorizadas (1.2D + 1.6L):</strong><br>
    &nbsp; Momento Último (Mx_u): {a["Mx_u"]:.3f} kip-in<br>
    &nbsp; Cortante Último (Vy_u): {a["Vy_u"]:.3f} kips<br>
    &nbsp; Momento Último (My_u): {a["My_u"]:.3f} kip-in (Máx. en tramo arriostrado)<br>
    &nbsp; Cortante Último (Vx_u): {a["Vx_u"]:.3f} kips (Máx. en tramo arriostrado)<br>
    <br>
    <strong>Demandas de Servicio (1.0D + 1.0L):</strong><br>
    &nbsp; Deflexión Total ($\delta_t$): {a["delta_total"]:.4f} in
</p>
"""
        if lrfd:
            report_html += f"""
<h3>4. Revisión de Diseño LRFD (AISI S100-16)</h3>

<h4 style="margin-bottom: 5px;">Revisión de Servicio (SLS)</h4>
<table style="border-collapse: collapse; width: 95%; margin: 10px 0;">
    <tr><th style="border: 1px solid #ccc; padding: 6px;">Revisión</th><th style="border: 1px solid #ccc; padding: 6px;">Deflexión (Servicio)</th><th style="border: 1px solid #ccc; padding: 6px;">Límite Admisible</th><th style="border: 1px solid #ccc; padding: 6px;">Estado</th></tr>
    <tr>
        <td style="border: 1px solid #ccc; padding: 6px;">Deflexión Total ($\delta_t$)</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{a["delta_total"]:.4f} in</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{lrfd["delta_allowable"]:.4f} in ({i["deflection_limit"]})</td>
        <td style="border: 1px solid #ccc; padding: 6px; background: {color_defl}; color: white;"><b>{lrfd["status_deflection"]}</b></td>
    </tr>
</table>

<h4 style="margin-bottom: 5px;">Revisión de Resistencia (ULS)</h4>
<table style="border-collapse: collapse; width: 95%; margin: 10px 0;">
    <tr><th style="border: 1px solid #ccc; padding: 6px;">Revisión (Eje)</th><th style="border: 1px solid #ccc; padding: 6px;">Demanda (Última)</th><th style="border: 1px solid #ccc; padding: 6px;">Capacidad ($\phi N$)</th><th style="border: 1px solid #ccc; padding: 6px;">Estado</th></tr>
    <tr>
        <td style="border: 1px solid #ccc; padding: 6px;">Flexión (Mx)</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{a["Mx_u"]:.3f} kip-in</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{lrfd["phi_Mnx"]:.3f} kip-in</td>
        <td style="border: 1px solid #ccc; padding: 6px; background: {color_flex_x}; color: white;"><b>{lrfd["status_flexion_x"]}</b></td>
    </tr>
    <tr>
        <td style="border: 1px solid #ccc; padding: 6px;">Cortante (Vy)</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{a["Vy_u"]:.3f} kips</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{lrfd["phi_Vny"]:.3f} kips</td>
        <td style="border: 1px solid #ccc; padding: 6px; background: {color_shear_y}; color: white;"><b>{lrfd["status_cortante_y"]}</b></td>
    </tr>
    <tr>
        <td style="border: 1px solid #ccc; padding: 6px;">Flexión (My)</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{a["My_u"]:.3f} kip-in</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{lrfd["phi_Mny"]:.3f} kip-in</td>
        <td style="border: 1px solid #ccc; padding: 6px; background: {color_flex_y}; color: white;"><b>{lrfd["status_flexion_y"]}</b></td>
    </tr>
    <tr>
        <td style="border: 1px solid #ccc; padding: 6px;">Cortante (Vx)</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{a["Vx_u"]:.3f} kips</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{lrfd["phi_Vnx"]:.3f} kips</td>
        <td style="border: 1px solid #ccc; padding: 6px; background: {color_shear_x}; color: white;"><b>{lrfd["status_cortante_x"]}</b></td>
    </tr>
</table>

<h4 style="margin-bottom: 5px;">Detalle de Capacidad (Mx)</h4>
<table style="border-collapse: collapse; width: 95%; margin: 10px 0; font-size: 0.9em;">
    <tr><th style="border: 1px solid #ccc; padding: 6px;" colspan="3">Estados Límite (Capacidad Nominal, Mn)</th></tr>
    <tr>
        <td style="border: 1px solid #ccc; padding: 6px;">Fluencia (Yielding)</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{lrfd["M_y_x"]:.3f} kip-in</td>
        <td style="border: 1px solid #ccc; padding: 6px;">F.4.1</td>
    </tr>
    <tr>
        <td style="border: 1px solid #ccc; padding: 6px;">Pandeo Local (Local Buckling)</td>
        <td style="border: 1px solid #ccc; padding: 6px;">{lrfd["M_ne_x"]:.3f} kip-in</td>
        <td style="border: 1px solid #ccc; padding: 6px;">F.3.1</td>
    </tr>
    <tr>
        <td style="border: 1px solid #ccc; padding: 6px;">Pandeo Torsional-Lateral (LTB)</td>
        <td style="border: 1px solid #ccc; padding: 6px;">inf.</td>
        <td style="border: 1px solid #ccc; padding: 6px;">F.2 (No aplica)</td>
    </tr>
</table>

<h4 style="margin-bottom: 5px;">Notas de Cálculo (AISI S100-16)</h4>
<p style="{note_style}">
    <strong>Flexión Mx (Eje Fuerte):</strong><br>
    - {lrfd["nota_ltb_x"]}<br>
    - <strong>ADVERTENCIA:</strong> {lrfd["nota_dist"]} (Cap. G).<br>
    <br>
    <strong>Flexión My (Eje Débil):</strong><br>
    - {lrfd["nota_ltb_y"]}
</p>

<h3>5. Fórmulas Empleadas (AISI S100-16)</h3>
<p style="{formula_style}">
    <strong>Constante de Torsión (J) (Bredt-Batho):</strong><br>
    &nbsp; A_m = (h - t) * (w_box - t)<br>
    &nbsp; p_m = 2 * (h - t) + 2 * (w_box - t)<br>
    &nbsp; J = (4 * A_m² * t) / p_m<br>
    <br>
    <strong>Pandeo Local (Cap. F.3.1):</strong><br>
    &nbsp; &phi;_b = {self.lrfd_analyzer.phi_b}<br>
    &nbsp; f_cr = (k * &pi;² * E) / (12 * (1-&mu;²) * (w/t)²) (Eq. F.3.1-4)<br>
    &nbsp; &lambda;_p = sqrt(F_y / f_cr) (Eq. F.3.1-3)<br>
    &nbsp; &rho; = (1 - 0.22/&lambda;_p) / &lambda;_p (Si &lambda;_p > 0.673) (Eq. F.3.1-2)<br>
    &nbsp; M_ne = S_eff * F_y<br>
    <br>
    <strong>Capacidad a Cortante (Vn, Cap. H.2):</strong><br>
    &nbsp; &phi;_v = {self.lrfd_analyzer.phi_v}<br>
    &nbsp; V_n = 0.6 * F_y * A_w (Si h/t es esbelta, V_n se reduce)
</p>
"""

        report_html += "</body></html>"
        dialog = ReportDialog(report_html, self)
        dialog.exec_()


# --- Punto de Entrada de la Aplicación ---
if __name__ == "__main__":
    app = QApplication(sys.argv)

    # Intentar cargar un estilo oscuro, si no, usar Fusion
    try:
        import qdarkstyle

        app.setStyleSheet(qdarkstyle.load_stylesheet_pyqt5())
    except ImportError:
        app.setStyle("Fusion")
        pass

    main_window = App()
    main_window.show()
    sys.exit(app.exec_())
