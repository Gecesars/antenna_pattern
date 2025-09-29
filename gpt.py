# -*- coding: utf-8 -*-
"""
CTk PAT Converter — Arquivo | Array Vertical | Painéis Horizontais
Revisão:
- Layout mais legível: diagramas (esq.) + tabela (dir.) em TODAS as abas
- Export .PAT (Aba 1) corrigido:
  HRP: header 'Edited by gecesar', -180..+180 (passo 1), E/Emax, 0
  VRP: header 'Edited by gecesar', -90..+90 (passo 0.1), E/Emax, 0
- Abas 2/3: export .PAT composto e .PRN (atenuação dB positiva), somente nelas
- Exportar PDF com timbre: usa modelo.pdf (raiz do projeto) como fundo
  Conteúdo: diagramas, tabelas, métricas (HPBW, Diretividade, F/B, Ripple p2p, SLL, ângulo de pico etc.)
  Requer: reportlab, pypdf
"""

from __future__ import annotations

import os
import re
import io
import math
import csv
import time
import tempfile
import shutil
import datetime as dt
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from io import StringIO
from typing import List, Tuple, Optional, Dict

import numpy as np
import customtkinter as ctk
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# PDF deps (tratados em runtime)
_HAS_REPORTLAB = True
_HAS_PYPDF = True
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, PageBreak
    from reportlab.lib.enums import TA_LEFT
except Exception:
    _HAS_REPORTLAB = False

try:
    from pypdf import PdfReader, PdfWriter
    from pypdf._page import PageObject
except Exception:
    _HAS_PYPDF = False

# ----------------------------- Constantes ----------------------------- #
C0 = 299_792_458.0  # m/s
NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")

def _is_float(s: str) -> bool:
    return bool(NUM_RE.match(s.strip().replace(",", ".")))

# ----------------------------- Parsing ----------------------------- #
def parse_hfss_csv(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Leitura robusta de CSV/TSV do HFSS (4 colunas). Ignora header e 2 primeiras colunas.
    Retorna (theta_deg, E_over_Emax_linear).
    """
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    sample = text[:4096]
    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
    reader = csv.reader(StringIO(text), dialect)
    rows = list(reader)
    if not rows:
        raise ValueError("Arquivo vazio.")
    if any(ch.isalpha() for ch in "".join(rows[0])):
        rows = rows[1:]
    thetas: List[float] = []
    vals: List[float] = []
    for r in rows:
        if len(r) < 4:
            continue
        t_raw = r[2].strip().replace(",", ".")   # Theta [deg]
        v_raw = r[-1].strip().replace(",", ".")  # última coluna (E/Emax linear)
        if _is_float(t_raw) and _is_float(v_raw):
            t = float(t_raw); v = float(v_raw)
            if math.isfinite(t) and math.isfinite(v):
                thetas.append(t); vals.append(v)
    if not thetas:
        raise ValueError("Falha ao ler colunas Theta e valor (E/Emax) do CSV.")
    a = np.asarray(thetas, dtype=float)
    v = np.asarray(vals, dtype=float)
    order = np.argsort(a)
    return a[order], v[order]

def parse_generic_table(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback p/ TXT/TSV com 2+ números/linha; se 3+, ignora primeiro (índice)."""
    angles: List[float] = []
    vals: List[float] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            normalized = line.replace(",", ".")
            parts = re.split(r"[\t\s;,,]+", normalized)
            nums = [p for p in parts if _is_float(p)]
            if len(nums) < 2:
                continue
            if len(nums) >= 3:
                angle_deg = float(nums[1]); value = float(nums[2])
            else:
                angle_deg = float(nums[0]); value = float(nums[1])
            if math.isfinite(angle_deg) and math.isfinite(value):
                angles.append(angle_deg); vals.append(value)
    if not angles:
        raise ValueError("Nenhum dado numérico válido encontrado no arquivo.")
    a = np.asarray(angles, dtype=float)
    v = np.asarray(vals, dtype=float)
    order = np.argsort(a)
    return a[order], v[order]

def parse_auto(path: str) -> Tuple[np.ndarray, np.ndarray]:
    try:
        return parse_hfss_csv(path)
    except Exception:
        return parse_generic_table(path)

# ----------------------------- Reamostragem ----------------------------- #
def _normalize_linear(values: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return values
    if mode == "max":
        m = np.max(values) if values.size else 1.0
        return values / (m if m > 0 else 1.0)
    if mode == "rms":
        rms = float(np.sqrt(np.mean(values**2))) if values.size else 1.0
        return values / (rms if rms > 0 else 1.0)
    return values

def resample_vertical(angles_deg: np.ndarray, values: np.ndarray, norm: str = "none") -> Tuple[np.ndarray, np.ndarray]:
    tgt = np.round(np.arange(-90.0, 90.0 + 1e-9, 0.1), 1)  # -90..+90, passo 0.1
    mask = (angles_deg >= -90.0) & (angles_deg <= 90.0)
    if not np.any(mask):
        raise ValueError("Tabela vertical não cobre o intervalo [-90, 90] graus.")
    a = angles_deg[mask]; v = values[mask]
    a_u, idx = np.unique(a, return_inverse=True)
    v_acc = np.zeros_like(a_u); cnt = np.zeros_like(a_u)
    for i, vi in zip(idx, v):
        v_acc[i] += vi; cnt[i] += 1
    v_mean = v_acc / np.maximum(cnt, 1)
    v_tgt = np.interp(tgt, a_u, v_mean)
    v_tgt = _normalize_linear(v_tgt, norm)
    return tgt, v_tgt

def _wrap_to_180(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0

def resample_horizontal(angles_deg: np.ndarray, values: np.ndarray, norm: str = "none") -> Tuple[np.ndarray, np.ndarray]:
    a = _wrap_to_180(angles_deg); v = values.copy()
    order = np.argsort(a); a = a[order]; v = v[order]
    a_ext = np.concatenate([a, a[:1] + 360.0])
    v_ext = np.concatenate([v, v[:1]])
    tgt = np.arange(-180.0, 181.0, 1.0)          # -180..+180, passo 1
    t_adj = tgt.copy(); t_adj[t_adj < a_ext[0]] += 360.0
    v_tgt = np.interp(t_adj, a_ext, v_ext)
    v_tgt = _normalize_linear(v_tgt, norm)
    return tgt, v_tgt

# ----------------------------- Integração e Métricas ----------------------------- #
def simpson(y: np.ndarray, dx: float) -> float:
    n = len(y)
    if n < 2:
        return 0.0
    if n % 2 == 0:
        s = simpson(y[:-1], dx)
        s += 0.5 * dx * (y[-2] + y[-1])
        return s
    s = y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2])
    return s * dx / 3.0

def hpbw_deg(angles_deg: np.ndarray, e_lin: np.ndarray) -> float:
    if len(angles_deg) < 3:
        return float("nan")
    e = e_lin / (np.max(e_lin) if np.max(e_lin) > 0 else 1.0)
    thr = math.sqrt(0.5)  # -3 dB em amplitude
    i0 = int(np.argmax(e))
    aL = None; aR = None
    for i in range(i0, 0, -1):
        if e[i] >= thr and e[i-1] < thr:
            a1, a2 = angles_deg[i-1], angles_deg[i]
            y1, y2 = e[i-1], e[i]
            aL = a1 + (thr - y1) * (a2 - a1) / (y2 - y1)
            break
    for i in range(i0, len(e)-1):
        if e[i] >= thr and e[i+1] < thr:
            a1, a2 = angles_deg[i], angles_deg[i+1]
            y1, y2 = e[i], e[i+1]
            aR = a1 + (thr - y1) * (a2 - a1) / (y2 - y1)
            break
    if aL is None or aR is None:
        return float("nan")
    return float(aR - aL)

def directivity_2d_cut(angles_deg: np.ndarray, e_lin: np.ndarray, span_deg: float) -> float:
    e = e_lin / (np.max(e_lin) if np.max(e_lin) > 0 else 1.0)
    p = e * e
    ang_rad = np.deg2rad(angles_deg)
    if len(ang_rad) < 2:
        return float("nan")
    dx = float(ang_rad[1] - ang_rad[0])
    integral = simpson(p, dx)
    span_rad = math.radians(span_deg)
    if integral <= 0:
        return float("nan")
    return float(span_rad / integral)

def lin_to_db(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 1e-12)
    return 20.0 * np.log10(x)

def db_to_lin(db: np.ndarray) -> np.ndarray:
    return 10.0 ** (db / 20.0)

def front_to_back_db(hrp_angles_deg: np.ndarray, e_lin: np.ndarray, back_window_deg: float = 30.0) -> float:
    """F/B = 20log10(Emax/E_back_max). Assume Emax=1 após normalização."""
    a0 = (hrp_angles_deg + 360.0) % 360.0
    e = e_lin / (np.max(e_lin) if np.max(e_lin) > 0 else 1.0)
    # região traseira: 180 ± window
    mask = (a0 >= (180 - back_window_deg)) & (a0 <= (180 + back_window_deg))
    if not np.any(mask):
        return float("nan")
    e_back = np.max(e[mask])
    if e_back <= 0:
        return 100.0
    return max(0.0, -20.0 * math.log10(e_back))

def ripple_p2p_db_mainlobe(hrp_angles_deg: np.ndarray, e_lin: np.ndarray, thresh_db: float = -6.0) -> float:
    """Ripple p2p (dB) dentro do lobo principal (faixa conectada >= thresh_db ao redor do pico)."""
    e = e_lin / (np.max(e_lin) if np.max(e_lin) > 0 else 1.0)
    edb = lin_to_db(e)
    i0 = int(np.argmax(e))
    # varrer para esquerda/direita enquanto edb >= thresh
    L = i0
    while L > 0 and edb[L-1] >= thresh_db:
        L -= 1
    R = i0
    while R < len(edb)-1 and edb[R+1] >= thresh_db:
        R += 1
    sector = edb[L:R+1]
    if sector.size == 0:
        return float("nan")
    return float(np.max(sector) - np.min(sector))

def peak_angle_deg(angles_deg: np.ndarray, e_lin: np.ndarray) -> float:
    return float(angles_deg[int(np.argmax(e_lin))])

def sidelobe_level_db(hrp_angles_deg: np.ndarray, e_lin: np.ndarray, mainlobe_thresh_db: float = -6.0) -> float:
    """Maior pico fora do lobo principal, em dB (valor negativo)."""
    e = e_lin / (np.max(e_lin) if np.max(e_lin) > 0 else 1.0)
    edb = lin_to_db(e)
    i0 = int(np.argmax(e))
    L = i0
    while L > 0 and edb[L-1] >= mainlobe_thresh_db:
        L -= 1
    R = i0
    while R < len(edb)-1 and edb[R+1] >= mainlobe_thresh_db:
        R += 1
    outside = np.concatenate([edb[:L], edb[R+1:]]) if (L > 0 or R < len(edb)-1) else np.array([])
    if outside.size == 0:
        return float("nan")
    return float(np.max(outside))  # número negativo (ex.: -13.2 dB)

# ----------------------------- Validação de Entrada ----------------------------- #
def validate_float(P):
    if P == "" or P == "-" or P == "+":
        return True
    try:
        float(P)
        return True
    except ValueError:
        return False

def validate_int(P):
    if P == "":
        return True
    try:
        int(P)
        return True
    except ValueError:
        return False

# ----------------------------- Helpers de exportação — Aba 1 ----------------------------- #
def write_pat_hrp_tab1(path: str, angles_deg: np.ndarray, values: np.ndarray) -> None:
    """
    HRP (Aba 1) — header 'Edited by gecesar' e -180..+180 (passo 1), E/Emax, 0.
    """
    tgt = np.arange(-180, 181, 1)
    a = angles_deg; v = values
    # a já é -180..+180 (resample_horizontal); manter
    v_tgt = np.interp(tgt, a, v, left=v[0], right=v[-1])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("Edited by gecesar\n")
        f.write("98\n")
        f.write("1\n")
        f.write("0 0 0 1 0\n")
        f.write("voltage\n")
        for ang, val in zip(tgt, v_tgt):
            f.write(f"{int(ang)}\t{val:.4f}\t{0}\n")

def write_pat_vrp_tab1(path: str, angles_deg: np.ndarray, values: np.ndarray) -> None:
    """
    VRP (Aba 1) — header 'Edited by gecesar' e -90..+90 (passo 0.1), E/Emax, 0.
    """
    tgt = np.round(np.arange(-90.0, 90.0 + 1e-9, 0.1), 1)
    v_tgt = np.interp(tgt, angles_deg, values, left=values[0], right=values[-1])
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("Edited by gecesar\n")
        f.write("98\n")
        f.write("1\n")
        f.write("0 0 0 1 0\n")
        f.write("voltage\n")
        for ang, val in zip(tgt, v_tgt):
            f.write(f"{ang:.1f}\t{val:.4f}\t{0}\n")

# ----------------------------- Helpers de exportação — Abas 2/3 ----------------------------- #
def write_pat_array_tabs23(path: str,
                           description: str,
                           gain: float,
                           num_elems: int,
                           angles_0_359: np.ndarray,
                           values_0_359: np.ndarray,
                           vertical_tail_angles: Optional[np.ndarray] = None,
                           vertical_tail_values: Optional[np.ndarray] = None) -> None:
    """
    PAT composto (abas 2/3), valores lineares:
    'By IFTX', <ganho>, <num_elementos>
    0..359
    356..359
    999
    1, 91
    269,
    0..-90 (1°)
    """
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"'{description}', {gain:.2f}, {num_elems}\n")
        for ang in range(360):
            val = float(np.interp(ang, angles_0_359, values_0_359))
            f.write(f"{ang}, {val:.4f}\n")
        for ang in [356, 357, 358, 359]:
            val = float(np.interp(ang, angles_0_359, values_0_359))
            f.write(f"{ang}, {val:.4f}\n")
        f.write("999\n")
        f.write("1, 91\n")
        f.write("269,\n")
        if vertical_tail_angles is not None and vertical_tail_values is not None:
            for ang in range(0, -91, -1):
                v = float(np.interp(ang, vertical_tail_angles, vertical_tail_values))
                f.write(f"{ang:.1f}, {v:.4f}\n")
        else:
            for ang in range(0, -91, -1):
                f.write(f"{ang:.1f}, {1.0 if ang==0 else 0.0:.4f}\n")

def write_prn_tabs23(path: str,
                     name: str,
                     make: str,
                     frequency: float,
                     freq_unit: str,
                     h_width: float,
                     v_width: float,
                     front_to_back: float,
                     gain: float,
                     h_angles_0_359: np.ndarray,
                     h_vals_linear_0_359: np.ndarray,
                     v_angles_0_359: np.ndarray,
                     v_vals_linear_0_359: np.ndarray) -> None:
    """PRN: HORIZONTAL/ VERTICAL 360, atenuação dB positiva."""
    def lin_to_att_db(x: float) -> float:
        if x <= 0:
            return 100.0
        att = -20.0 * math.log10(x)
        return max(0.0, att)

    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"NAME {name}\n")
        f.write(f"MAKE {make}\n")
        f.write(f"FREQUENCY {frequency:.2f} {freq_unit}\n")
        f.write(f"H_WIDTH {h_width:.2f}\n")
        f.write(f"V_WIDTH {v_width:.2f}\n")
        f.write(f"FRONT_TO_BACK {front_to_back:.2f}\n")
        f.write(f"GAIN {gain:.2f} dBi\n")
        f.write("TILT MECHANICAL\n")
        f.write("HORIZONTAL 360\n")
        for ang in range(360):
            v = float(np.interp(ang, h_angles_0_359, h_vals_linear_0_359))
            f.write(f"{ang}\t{lin_to_att_db(v):.4f}\n")
        f.write("VERTICAL 360\n")
        for ang in range(360):
            v = float(np.interp(ang, v_angles_0_359, v_vals_linear_0_359))
            f.write(f"{ang}\t{lin_to_att_db(v):.4f}\n")

# ----------------------------- GUI ----------------------------- #
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class PATConverterApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("PAT Converter — Arquivo | Array Vertical | Painéis Horizontais")
        self.geometry("1500x920")

        # Estado global (aba 1)
        self.base_name_var = tk.StringVar(value="xxx")
        self.author_var    = tk.StringVar(value="gecesar")
        self.norm_mode_var = tk.StringVar(value="none")   # none, max, rms
        self.output_dir: Optional[str] = None

        # Dados carregados (aba 1)
        self.v_angles = None; self.v_vals = None  # VRP elemento
        self.h_angles = None; self.h_vals = None  # HRP elemento

        # Resultados compostos (abas 2/3)
        self.vert_angles = None
        self.vert_values = None
        self.horz_angles = None
        self.horz_values = None

        # Métricas (preenchidas ao calcular)
        self.metrics_vert: Dict[str, float] = {}
        self.metrics_horz: Dict[str, float] = {}

        # Tabs
        self.tabs = ctk.CTkTabview(self)
        self.tabs.pack(fill=ctk.BOTH, expand=True, padx=10, pady=10)

        self.tab_file = self.tabs.add("Arquivo")
        self.tab_vert = self.tabs.add("Composição Vertical")
        self.tab_horz = self.tabs.add("Composição Horizontal")

        self._build_tab_file()
        self._build_tab_vertical()
        self._build_tab_horizontal()

        self.status = ctk.CTkLabel(self, text="Pronto.")
        self.status.pack(side=ctk.BOTTOM, fill=ctk.X, padx=12, pady=8)

    # ---------- util: Grid/Tree ----------
    def _make_table(self, parent, columns=("Ângulo", "Valor")) -> ttk.Treeview:
        style = ttk.Style(parent)
        style.theme_use("clam")
        style.configure("Treeview", background="#1e1e1e", fieldbackground="#1e1e1e",
                        foreground="#e0e0e0", rowheight=22)
        style.configure("Treeview.Heading", background="#2a2a2a", foreground="#e0e0e0")

        tree = ttk.Treeview(parent, columns=columns, show="headings", selectmode="browse")
        for col, width in zip(columns, (100, 120)):
            tree.heading(col, text=col)
            tree.column(col, width=width, anchor="center", stretch=True)
        vsb = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True)
        vsb.pack(side=ctk.RIGHT, fill=ctk.Y)
        return tree

    def _update_table(self, tree: ttk.Treeview, angles: np.ndarray, values: np.ndarray, max_rows: int = 100000):
        tree.delete(*tree.get_children())
        if angles is None or values is None:
            return
        n = min(len(angles), max_rows)
        for i in range(n):
            tree.insert("", "end", values=(f"{angles[i]:.1f}", f"{values[i]:.4f}"))

    # ==================== ABA 1 — ARQUIVO ==================== #
    def _build_tab_file(self):
        top = ctk.CTkFrame(self.tab_file)
        top.pack(side=ctk.TOP, fill=ctk.X, padx=8, pady=8)

        ctk.CTkLabel(top, text="Base name:").pack(side=ctk.LEFT, padx=(6, 3))
        ctk.CTkEntry(top, textvariable=self.base_name_var, width=140).pack(side=ctk.LEFT)

        ctk.CTkLabel(top, text="Author:").pack(side=ctk.LEFT, padx=(14, 3))
        ctk.CTkEntry(top, textvariable=self.author_var, width=140).pack(side=ctk.LEFT)

        ctk.CTkLabel(top, text="Normalize:").pack(side=ctk.LEFT, padx=(14, 3))
        ctk.CTkOptionMenu(top, variable=self.norm_mode_var, values=["none", "max", "rms"]).pack(side=ctk.LEFT)

        ctk.CTkButton(top, text="Output dir…", command=self.choose_output_dir).pack(side=ctk.LEFT, padx=(14, 4))

        # Botões
        btns = ctk.CTkFrame(top)
        btns.pack(side=ctk.LEFT, padx=(20, 0))
        ctk.CTkButton(btns, text="Export .PAT (HRP/VRP Aba 1)", command=self.export_tab1_pats,
                      fg_color="#22aa66", width=210).pack(side=ctk.LEFT, padx=4)
        ctk.CTkButton(btns, text="Exportar PDF (relatório)", command=self.export_pdf_report,
                      fg_color="#2277cc", width=180).pack(side=ctk.LEFT, padx=4)

        # Loaders
        loaders = ctk.CTkFrame(self.tab_file)
        loaders.pack(side=ctk.TOP, fill=ctk.X, padx=8, pady=(0, 8))
        ctk.CTkButton(loaders, text="Carregar VRP (CSV/TXT)…", command=self.load_vertical).pack(side=ctk.LEFT, padx=6)
        ctk.CTkButton(loaders, text="Carregar HRP (CSV/TXT)…", command=self.load_horizontal).pack(side=ctk.LEFT, padx=6)
        ctk.CTkButton(loaders, text="Limpar", command=self.clear_all).pack(side=ctk.LEFT, padx=6)

        # Área (dois blocos lado a lado). Em cada bloco: plot (esq) + tabela (dir)
        area = ctk.CTkFrame(self.tab_file)
        area.pack(side=ctk.TOP, fill=ctk.BOTH, expand=True, padx=8, pady=8)

        # --- Vertical block ---
        v_block = ctk.CTkFrame(area)
        v_block.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=6, pady=6)

        v_row = ctk.CTkFrame(v_block)
        v_row.pack(fill=ctk.BOTH, expand=True)

        v_plot_container = ctk.CTkFrame(v_row)
        v_plot_container.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=(0, 6))

        self.fig_v1 = Figure(figsize=(6.0, 4.0), dpi=100)
        self.ax_v1 = self.fig_v1.add_subplot(111)
        self.ax_v1.set_title("Vertical (VRP) — planar")
        self.ax_v1.set_xlabel("Theta [deg]")
        self.ax_v1.set_ylabel("E/Emax (linear)")
        self.ax_v1.grid(True, alpha=0.3)
        self.canvas_v1 = FigureCanvasTkAgg(self.fig_v1, master=v_plot_container)
        self.canvas_v1.get_tk_widget().pack(fill=ctk.BOTH, expand=True)

        v_table_container = ctk.CTkFrame(v_row, width=320)
        v_table_container.pack(side=ctk.LEFT, fill=ctk.BOTH, padx=(6, 0))
        ctk.CTkLabel(v_table_container, text="VRP (reamostrado p/ exportação)").pack(anchor="w", padx=4, pady=2)
        self.table_vrp_tab1 = self._make_table(v_table_container)

        # --- Horizontal block ---
        h_block = ctk.CTkFrame(area)
        h_block.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=6, pady=6)

        h_row = ctk.CTkFrame(h_block)
        h_row.pack(fill=ctk.BOTH, expand=True)

        h_plot_container = ctk.CTkFrame(h_row)
        h_plot_container.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=(0, 6))

        self.fig_h1 = Figure(figsize=(6.0, 4.0), dpi=100)
        self.ax_h1 = self.fig_h1.add_subplot(111, projection="polar")
        self.ax_h1.set_title("Horizontal (HRP) — polar")
        self.ax_h1.grid(True, alpha=0.3)
        self.canvas_h1 = FigureCanvasTkAgg(self.fig_h1, master=h_plot_container)
        self.canvas_h1.get_tk_widget().pack(fill=ctk.BOTH, expand=True)

        h_table_container = ctk.CTkFrame(h_row, width=320)
        h_table_container.pack(side=ctk.LEFT, fill=ctk.BOTH, padx=(6, 0))
        ctk.CTkLabel(h_table_container, text="HRP (reamostrado p/ exportação)").pack(anchor="w", padx=4, pady=2)
        self.table_hrp_tab1 = self._make_table(h_table_container)

        # Metadados PRN (usados nas abas 2/3)
        prn_meta_frame = ctk.CTkFrame(self.tab_file)
        prn_meta_frame.pack(side=ctk.TOP, fill=ctk.X, padx=8, pady=8)
        ctk.CTkLabel(prn_meta_frame, text="Metadados para .PRN", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        meta_grid = ctk.CTkFrame(prn_meta_frame); meta_grid.pack(fill=ctk.X, padx=8, pady=4)

        row1 = ctk.CTkFrame(meta_grid); row1.pack(fill=ctk.X, pady=2)
        ctk.CTkLabel(row1, text="Nome:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_name = ctk.CTkEntry(row1, width=150); self.prn_name.pack(side=ctk.LEFT, padx=4); self.prn_name.insert(0, "ANTENA_FM")
        ctk.CTkLabel(row1, text="Fabricante:", width=90).pack(side=ctk.LEFT, padx=4)
        self.prn_make = ctk.CTkEntry(row1, width=150); self.prn_make.pack(side=ctk.LEFT, padx=4); self.prn_make.insert(0, "EFTX")

        row2 = ctk.CTkFrame(meta_grid); row2.pack(fill=ctk.X, pady=2)
        ctk.CTkLabel(row2, text="Frequência:", width=90).pack(side=ctk.LEFT, padx=4)
        self.prn_freq = ctk.CTkEntry(row2, width=80); self.prn_freq.pack(side=ctk.LEFT, padx=4); self.prn_freq.insert(0, "99.50")
        self.prn_freq_unit = ctk.CTkOptionMenu(row2, values=["MHz", "GHz"], width=70); self.prn_freq_unit.pack(side=ctk.LEFT, padx=4)
        ctk.CTkLabel(row2, text="Ganho (dBi):", width=90).pack(side=ctk.LEFT, padx=4)
        self.prn_gain = ctk.CTkEntry(row2, width=80); self.prn_gain.pack(side=ctk.LEFT, padx=4); self.prn_gain.insert(0, "2.77")

        row3 = ctk.CTkFrame(meta_grid); row3.pack(fill=ctk.X, pady=2)
        ctk.CTkLabel(row3, text="H_WIDTH:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_h_width = ctk.CTkEntry(row3, width=80); self.prn_h_width.pack(side=ctk.LEFT, padx=4); self.prn_h_width.insert(0, "65.0")
        ctk.CTkLabel(row3, text="V_WIDTH:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_v_width = ctk.CTkEntry(row3, width=80); self.prn_v_width.pack(side=ctk.LEFT, padx=4); self.prn_v_width.insert(0, "45.0")
        ctk.CTkLabel(row3, text="F/B Ratio:", width=90).pack(side=ctk.LEFT, padx=4)
        self.prn_fb_ratio = ctk.CTkEntry(row3, width=80); self.prn_fb_ratio.pack(side=ctk.LEFT, padx=4); self.prn_fb_ratio.insert(0, "25.0")

    def choose_output_dir(self):
        d = filedialog.askdirectory(title="Escolha a pasta de saída")
        if d:
            self.output_dir = d
            self._set_status(f"Output dir: {d}")

    def load_vertical(self):
        path = filedialog.askopenfilename(title="Selecione VRP (CSV/TXT)",
                                          filetypes=[('CSV/TXT', '*.csv *.tsv *.txt *.dat *.*')])
        if not path:
            return
        try:
            a, v = parse_auto(path)
            self.v_angles, self.v_vals = a, v
            self._plot_vertical_file(a, v)
            self._set_status(f"VRP carregado ({len(a)} amostras): {os.path.basename(path)}")
            ang_v, val_v = resample_vertical(a, v, norm=self.norm_mode_var.get())
            self._update_table(self.table_vrp_tab1, ang_v, val_v)
        except Exception as e:
            messagebox.showerror("Erro ao carregar VRP", str(e))

    def load_horizontal(self):
        path = filedialog.askopenfilename(title="Selecione HRP (CSV/TXT)",
                                          filetypes=[('CSV/TXT', '*.csv *.tsv *.txt *.dat *.*')])
        if not path:
            return
        try:
            a, v = parse_auto(path)
            self.h_angles, self.h_vals = a, v
            self._plot_horizontal_file(a, v)
            self._set_status(f"HRP carregado ({len(a)} amostras): {os.path.basename(path)}")
            ang_h, val_h = resample_horizontal(a, v, norm=self.norm_mode_var.get())
            self._update_table(self.table_hrp_tab1, ang_h, val_h)
        except Exception as e:
            messagebox.showerror("Erro ao carregar HRP", str(e))

    def clear_all(self):
        self.v_angles = self.v_vals = None
        self.h_angles = self.h_vals = None
        self.ax_v1.cla(); self.ax_v1.set_title("Vertical (VRP) — planar"); self.ax_v1.set_xlabel("Theta [deg]"); self.ax_v1.set_ylabel("E/Emax (linear)"); self.ax_v1.grid(True, alpha=0.3); self.canvas_v1.draw()
        self.ax_h1.cla(); self.ax_h1 = self.fig_h1.add_subplot(111, projection="polar"); self.ax_h1.set_title("Horizontal (HRP) — polar"); self.ax_h1.grid(True, alpha=0.3); self.canvas_h1.draw()
        self._update_table(self.table_vrp_tab1, np.array([]), np.array([]))
        self._update_table(self.table_hrp_tab1, np.array([]), np.array([]))
        self._set_status("Limpo.")

    def export_tab1_pats(self):
        """Exporta arquivos .PAT (HRP/VRP) no formato da Aba 1."""
        base = self.base_name_var.get().strip() or "xxx"
        norm = self.norm_mode_var.get()
        out_dir = self.output_dir or os.getcwd()

        if self.h_angles is not None:
            ang_h, val_h = resample_horizontal(self.h_angles, self.h_vals, norm=norm)
            path_h = os.path.join(out_dir, f"{base}_HRP.pat")
            write_pat_hrp_tab1(path_h, ang_h, val_h)
            self._set_status(f"HRP .PAT exportado: {path_h}")
        else:
            messagebox.showwarning("HRP ausente", "Carregue o HRP (Aba Arquivo).")

        if self.v_angles is not None:
            ang_v, val_v = resample_vertical(self.v_angles, self.v_vals, norm=norm)
            path_v = os.path.join(out_dir, f"{base}_VRP.pat")
            write_pat_vrp_tab1(path_v, ang_v, val_v)
            self._set_status(f"VRP .PAT exportado: {path_v}")
        else:
            messagebox.showwarning("VRP ausente", "Carregue o VRP (Aba Arquivo).")

    def _plot_vertical_file(self, angles: np.ndarray, values: np.ndarray):
        self.ax_v1.cla()
        self.ax_v1.set_title("Vertical (VRP) — planar")
        self.ax_v1.set_xlabel("Theta [deg]")
        self.ax_v1.set_ylabel("E/Emax (linear)")
        self.ax_v1.grid(True, alpha=0.3)
        self.ax_v1.plot(angles, values, linewidth=1.2)
        self.ax_v1.set_xlim([-90, 90])
        self.canvas_v1.draw()

    def _plot_horizontal_file(self, angles: np.ndarray, values: np.ndarray):
        self.ax_h1.cla(); self.ax_h1 = self.fig_h1.add_subplot(111, projection="polar")
        self.ax_h1.set_title("Horizontal (HRP) — polar")
        self.ax_h1.grid(True, alpha=0.3)
        ang_wrapped = (angles + 360.0) % 360.0
        theta = np.deg2rad(ang_wrapped)
        self.ax_h1.plot(theta, values, linewidth=1.1)
        self.canvas_h1.draw()

    # ==================== ABA 2 — COMPOSIÇÃO VERTICAL ==================== #
    def _build_tab_vertical(self):
        main_frame = ctk.CTkFrame(self.tab_vert)
        main_frame.pack(fill=ctk.BOTH, expand=True, padx=8, pady=8)

        # Entrada (esq.) e área (dir.) com plot (esq) + tabela (dir)
        input_frame = ctk.CTkFrame(main_frame)
        input_frame.pack(side=ctk.LEFT, fill=ctk.Y, padx=(0, 8), pady=8)

        right_area = ctk.CTkFrame(main_frame)
        right_area.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=8, pady=8)

        plot_container = ctk.CTkFrame(right_area)
        plot_container.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=(0, 8))

        table_container = ctk.CTkFrame(right_area, width=360)
        table_container.pack(side=ctk.LEFT, fill=ctk.BOTH)

        ctk.CTkLabel(table_container, text="VRP Composto (exportação)").pack(anchor="w", padx=4, pady=2)
        self.table_vrp_tab2 = self._make_table(table_container)

        ctk.CTkLabel(input_frame, text="Parâmetros do Array Vertical", font=ctk.CTkFont(weight="bold")).pack(pady=(8, 12))

        vcmd_float = (self.register(validate_float), '%P')
        vcmd_int = (self.register(validate_int), '%P')

        self.vert_N      = tk.StringVar(value="4")
        self.vert_freq   = tk.StringVar(value="0.9")
        self.vert_funit  = tk.StringVar(value="GHz")
        self.vert_beta   = tk.StringVar(value="0.0")
        self.vert_level  = tk.StringVar(value="1.0")
        self.vert_space  = tk.StringVar(value="0.5")
        self.vert_norm   = tk.StringVar(value="max")

        self.vert_desc   = tk.StringVar(value="By IFTX")
        self.vert_gain   = tk.StringVar(value="0.0")
        self.vert_step   = tk.StringVar(value="1")
        self.vert_num_antennas = tk.StringVar(value="4")

        def create_param_row(parent, label, variable, values=None, width=120, validate=None):
            row = ctk.CTkFrame(parent); row.pack(fill=ctk.X, padx=8, pady=4)
            ctk.CTkLabel(row, text=label, width=110).pack(side=ctk.LEFT)
            if values:
                widget = ctk.CTkOptionMenu(row, variable=variable, values=values, width=width)
            else:
                if validate == "float":
                    widget = ctk.CTkEntry(row, textvariable=variable, width=width, validate="key", validatecommand=vcmd_float)
                elif validate == "int":
                    widget = ctk.CTkEntry(row, textvariable=variable, width=width, validate="key", validatecommand=vcmd_int)
                else:
                    widget = ctk.CTkEntry(row, textvariable=variable, width=width)
            widget.pack(side=ctk.RIGHT, padx=(8, 0))
            return widget

        create_param_row(input_frame, "N antenas:", self.vert_N, validate="int")

        freq_row = ctk.CTkFrame(input_frame); freq_row.pack(fill=ctk.X, padx=8, pady=4)
        ctk.CTkLabel(freq_row, text="Frequência:", width=110).pack(side=ctk.LEFT)
        ctk.CTkEntry(freq_row, textvariable=self.vert_freq, width=80, validate="key", validatecommand=vcmd_float).pack(side=ctk.LEFT, padx=(8, 4))
        ctk.CTkOptionMenu(freq_row, variable=self.vert_funit, values=["Hz","kHz","MHz","GHz"], width=70).pack(side=ctk.LEFT)

        create_param_row(input_frame, "β [deg/elem]:", self.vert_beta, validate="float")
        create_param_row(input_frame, "Nível (amp.):", self.vert_level, validate="float")
        create_param_row(input_frame, "Esp. d [m]:", self.vert_space, validate="float")
        create_param_row(input_frame, "Normalizar:", self.vert_norm, ["none","max","rms"])

        export_frame = ctk.CTkFrame(input_frame); export_frame.pack(fill=ctk.X, padx=8, pady=12)
        ctk.CTkLabel(export_frame, text="Exportação", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        create_param_row(export_frame, "Descrição:", self.vert_desc)
        create_param_row(export_frame, "Ganho [dB]:", self.vert_gain, validate="float")
        create_param_row(export_frame, "Nº Antenas:", self.vert_num_antennas, validate="int")
        create_param_row(export_frame, "Passo [deg]:", self.vert_step, ["1","2","3","4","5"])

        btn_frame = ctk.CTkFrame(input_frame); btn_frame.pack(fill=ctk.X, padx=8, pady=12)
        ctk.CTkButton(btn_frame, text="Calcular VRP", command=self.compute_vertical_array, fg_color="#2277cc").pack(side=ctk.TOP, fill=ctk.X, pady=2)

        export_btn_frame = ctk.CTkFrame(btn_frame); export_btn_frame.pack(fill=ctk.X, pady=2)
        ctk.CTkButton(export_btn_frame, text="Export .PAT", command=self.export_vertical_array_pat, fg_color="#22aa66", width=100).pack(side=ctk.LEFT, padx=2)
        ctk.CTkButton(export_btn_frame, text="Export .PRN", command=self.export_vertical_array_prn, fg_color="#aa6622", width=100).pack(side=ctk.LEFT, padx=2)

        # Métricas
        metrics_frame = ctk.CTkFrame(input_frame); metrics_frame.pack(fill=ctk.X, padx=8, pady=8)
        ctk.CTkLabel(metrics_frame, text="Métricas", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        self.vert_peak = tk.StringVar(value="Pico: —")
        self.vert_hpbw = tk.StringVar(value="HPBW: —")
        self.vert_d2d  = tk.StringVar(value="D₂D: —")
        self.vert_peakang = tk.StringVar(value="Ângulo de pico: —")

        ctk.CTkLabel(metrics_frame, textvariable=self.vert_peak, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.vert_hpbw, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.vert_d2d, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.vert_peakang, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)

        # Plot
        self.fig_v2 = Figure(figsize=(7.8, 5.8), dpi=100)
        self.ax_v2  = self.fig_v2.add_subplot(111)
        self.ax_v2.set_title("VRP Composto - Array Vertical")
        self.ax_v2.set_xlabel("Theta [deg]")
        self.ax_v2.set_ylabel("E/Emax (linear)")
        self.ax_v2.grid(True, alpha=0.3)
        self.canvas_v2 = FigureCanvasTkAgg(self.fig_v2, master=plot_container)
        self.canvas_v2.get_tk_widget().pack(fill=ctk.BOTH, expand=True, padx=4, pady=4)

    def _freq_to_hz(self, val: float, unit: str) -> float:
        unit = unit.lower()
        if unit == "hz":  return val
        if unit == "khz": return val * 1e3
        if unit == "mhz": return val * 1e6
        if unit == "ghz": return val * 1e9
        return val

    def _get_float_value(self, var: tk.StringVar, default: float = 0.0) -> float:
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return default

    def _get_int_value(self, var: tk.StringVar, default: int = 0) -> int:
        try:
            return int(var.get())
        except (ValueError, tk.TclError):
            return default

    def compute_vertical_array(self):
        if self.v_angles is None or self.v_vals is None:
            messagebox.showwarning("Dados faltando", "Carregue o VRP na aba Arquivo antes.")
            return
        try:
            base_angles, base_vals = resample_vertical(self.v_angles, self.v_vals, norm=self.vert_norm.get())

            N   = self._get_int_value(self.vert_N, 4)
            freq_val = self._get_float_value(self.vert_freq, 0.9)
            f_hz = self._freq_to_hz(freq_val, self.vert_funit.get())
            lam = C0 / max(f_hz, 1.0)
            k   = 2.0 * math.pi / lam
            beta = math.radians(self._get_float_value(self.vert_beta, 0.0))
            d    = self._get_float_value(self.vert_space, 0.5)
            w    = self._get_float_value(self.vert_level, 1.0)

            th_rad = np.deg2rad(base_angles)
            psi = k * d * np.sin(th_rad) + beta
            n = np.arange(N, dtype=float).reshape(-1,1)
            af = np.sum(w * np.exp(1j * (n * psi)), axis=0)
            af_mag = np.abs(af)

            E_comp = base_vals * af_mag
            if np.max(E_comp) > 0:
                E_comp = E_comp / np.max(E_comp)

            # Métricas
            peak = float(np.max(E_comp))
            hpbw = hpbw_deg(base_angles, E_comp)
            d2d  = directivity_2d_cut(base_angles, E_comp, span_deg=180.0)
            d2d_db = 10.0 * math.log10(d2d) if d2d > 0 else float("nan")
            p_ang = peak_angle_deg(base_angles, E_comp)

            # Plot
            self.ax_v2.cla()
            self.ax_v2.set_title("VRP Composto - Array Vertical")
            self.ax_v2.set_xlabel("Theta [deg]"); self.ax_v2.set_ylabel("E/Emax (linear)")
            self.ax_v2.grid(True, alpha=0.3)
            self.ax_v2.plot(base_angles, E_comp, linewidth=1.5)
            self.ax_v2.set_xlim([-90, 90]); self.ax_v2.set_ylim([0, 1.1])
            self.canvas_v2.draw()

            # Labels, buffers, métricas
            self.vert_peak.set(f"Pico: {peak:.3f}")
            self.vert_hpbw.set(f"HPBW: {hpbw:.2f}°" if math.isfinite(hpbw) else "HPBW: —")
            d2d_text = f"D₂D: {d2d:.3f} ({d2d_db:.2f} dB)" if math.isfinite(d2d) else "D₂D: —"
            self.vert_d2d.set(d2d_text)
            self.vert_peakang.set(f"Ângulo de pico: {p_ang:.1f}°")
            self.vert_angles = base_angles
            self.vert_values = E_comp
            self.metrics_vert = {
                "peak": peak,
                "hpbw": hpbw,
                "d2d": d2d,
                "d2d_db": d2d_db,
                "peak_angle": p_ang,
            }

            self._update_table(self.table_vrp_tab2, base_angles, E_comp)

        except Exception as e:
            messagebox.showerror("Erro (Vertical)", str(e))

    def export_vertical_array_pat(self):
        if self.vert_angles is None or self.vert_values is None:
            messagebox.showwarning("Nada para exportar", "Execute o cálculo da composição vertical primeiro.")
            return
        base = self.base_name_var.get().strip() or "xxx"
        out_dir = self.output_dir or os.getcwd()
        description = self.vert_desc.get() or "By IFTX"
        gain = self._get_float_value(self.vert_gain, 0.0)
        num_antennas = self._get_int_value(self.vert_num_antennas, 4)

        # Mapear VRP composto (-90..+90) para 0..359:
        vrp0_180_angles = np.arange(0, 181, 1, dtype=float)
        vrp0_180_vals = np.interp(vrp0_180_angles, self.vert_angles + 90.0, self.vert_values,
                                  left=self.vert_values[0], right=self.vert_values[-1])
        vrp180_359_angles = np.arange(181, 360, 1, dtype=float)
        mirror_angles = 360.0 - vrp180_359_angles
        vrp180_359_vals = np.interp(mirror_angles, vrp0_180_angles, vrp0_180_vals)
        ang_0_359 = np.concatenate([vrp0_180_angles, vrp180_359_angles])
        val_0_359 = np.concatenate([vrp0_180_vals, vrp180_359_vals])

        path_v = os.path.join(out_dir, f"{base}_VRP_composto.pat")
        write_pat_array_tabs23(path_v, description, gain, num_antennas,
                               ang_0_359, val_0_359,
                               vertical_tail_angles=self.vert_angles,
                               vertical_tail_values=self.vert_values)
        self._set_status(f"VRP composto .PAT exportado: {path_v}")

    def export_vertical_array_prn(self):
        if self.vert_angles is None or self.vert_values is None:
            messagebox.showwarning("VRP faltando", "Calcule a composição vertical (Aba 2) antes.")
            return
        if self.horz_angles is None or self.horz_values is None:
            messagebox.showwarning("HRP faltando", "Calcule a composição horizontal (Aba 3) antes.")
            return
        try:
            name = self.prn_name.get().strip() or "ANTENA_FM"
            make = self.prn_make.get().strip() or "EFTX"
            freq = float(self.prn_freq.get() or "99.50")
            freq_unit = self.prn_freq_unit.get()
            gain = float(self.prn_gain.get() or "2.77")
            h_width = float(self.prn_h_width.get() or "65.0")
            v_width = float(self.prn_v_width.get() or "45.0")
            fb_ratio = float(self.prn_fb_ratio.get() or "25.0")

            ang0_359 = np.arange(0, 360, 1, dtype=float)
            hrp_vals = np.interp(ang0_359, (self.horz_angles + 360.0) % 360.0, self.horz_values, period=360)

            vrp0_180_vals = np.interp(np.arange(0, 181, 1, dtype=float),
                                      self.vert_angles + 90.0, self.vert_values,
                                      left=self.vert_values[0], right=self.vert_values[-1])
            vrp180_359_vals = vrp0_180_vals[1:-1][::-1]
            vrp_vals = np.concatenate([vrp0_180_vals, vrp180_359_vals])

            file_path = filedialog.asksaveasfilename(defaultextension=".prn",
                                                     filetypes=[("PRN files", "*.prn"), ("All files", "*.*")],
                                                     title="Salvar arquivo .PRN")
            if not file_path:
                return

            write_prn_tabs23(file_path, name, make, freq, freq_unit, h_width, v_width, fb_ratio, gain,
                             ang0_359, hrp_vals, ang0_359, vrp_vals)
            self._set_status(f"Arquivo .PRN exportado: {file_path}")
        except Exception as e:
            messagebox.showerror("Erro ao exportar .PRN", str(e))

    # ==================== ABA 3 — COMPOSIÇÃO HORIZONTAL ==================== #
    def _build_tab_horizontal(self):
        main_frame = ctk.CTkFrame(self.tab_horz)
        main_frame.pack(fill=ctk.BOTH, expand=True, padx=8, pady=8)

        input_frame = ctk.CTkFrame(main_frame)
        input_frame.pack(side=ctk.LEFT, fill=ctk.Y, padx=(0, 8), pady=8)

        right_area = ctk.CTkFrame(main_frame)
        right_area.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=8, pady=8)

        plot_container = ctk.CTkFrame(right_area)
        plot_container.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=(0, 8))

        table_container = ctk.CTkFrame(right_area, width=360)
        table_container.pack(side=ctk.LEFT, fill=ctk.BOTH)
        ctk.CTkLabel(table_container, text="HRP Composto (exportação)").pack(anchor="w", padx=4, pady=2)
        self.table_hrp_tab3 = self._make_table(table_container)

        ctk.CTkLabel(input_frame, text="Parâmetros do Array Horizontal", font=ctk.CTkFont(weight="bold")).pack(pady=(8, 12))

        vcmd_float = (self.register(validate_float), '%P')
        vcmd_int = (self.register(validate_int), '%P')

        self.horz_N       = tk.StringVar(value="4")
        self.horz_beta    = tk.StringVar(value="0.0")
        self.horz_level   = tk.StringVar(value="1.0")
        self.horz_spacing = tk.StringVar(value="2.0")
        self.horz_stepdeg = tk.StringVar(value="90.0")
        self.horz_freq    = tk.StringVar(value="0.9")
        self.horz_funit   = tk.StringVar(value="GHz")
        self.horz_norm    = tk.StringVar(value="max")

        self.horz_desc   = tk.StringVar(value="By IFTX")
        self.horz_gain   = tk.StringVar(value="0.0")
        self.horz_step   = tk.StringVar(value="1")
        self.horz_num_antennas = tk.StringVar(value="4")

        def create_param_row(parent, label, variable, values=None, width=120, validate=None):
            row = ctk.CTkFrame(parent); row.pack(fill=ctk.X, padx=8, pady=4)
            ctk.CTkLabel(row, text=label, width=110).pack(side=ctk.LEFT)
            if values:
                widget = ctk.CTkOptionMenu(row, variable=variable, values=values, width=width)
            else:
                if validate == "float":
                    widget = ctk.CTkEntry(row, textvariable=variable, width=width, validate="key", validatecommand=vcmd_float)
                elif validate == "int":
                    widget = ctk.CTkEntry(row, textvariable=variable, width=width, validate="key", validatecommand=vcmd_int)
                else:
                    widget = ctk.CTkEntry(row, textvariable=variable, width=width)
            widget.pack(side=ctk.RIGHT, padx=(8, 0))
            return widget

        create_param_row(input_frame, "N painéis:", self.horz_N, validate="int")

        freq_row = ctk.CTkFrame(input_frame); freq_row.pack(fill=ctk.X, padx=8, pady=4)
        ctk.CTkLabel(freq_row, text="Frequência:", width=110).pack(side=ctk.LEFT)
        ctk.CTkEntry(freq_row, textvariable=self.horz_freq, width=80, validate="key", validatecommand=vcmd_float).pack(side=ctk.LEFT, padx=(8, 4))
        ctk.CTkOptionMenu(freq_row, variable=self.horz_funit, values=["Hz","kHz","MHz","GHz"], width=70).pack(side=ctk.LEFT)

        create_param_row(input_frame, "β [deg/painel]:", self.horz_beta, validate="float")
        create_param_row(input_frame, "Nível (amp.):", self.horz_level, validate="float")
        create_param_row(input_frame, "Esp. s [m]:", self.horz_spacing, validate="float")
        create_param_row(input_frame, "Δφ [deg]:", self.horz_stepdeg, validate="float")
        create_param_row(input_frame, "Normalizar:", self.horz_norm, ["none","max","rms"])

        export_frame = ctk.CTkFrame(input_frame); export_frame.pack(fill=ctk.X, padx=8, pady=12)
        ctk.CTkLabel(export_frame, text="Exportação", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        create_param_row(export_frame, "Descrição:", self.horz_desc)
        create_param_row(export_frame, "Ganho [dB]:", self.horz_gain, validate="float")
        create_param_row(export_frame, "Nº Antenas:", self.horz_num_antennas, validate="int")
        create_param_row(export_frame, "Passo [deg]:", self.horz_step, ["1","2","3","4","5"])

        btn_frame = ctk.CTkFrame(input_frame); btn_frame.pack(fill=ctk.X, padx=8, pady=12)
        ctk.CTkButton(btn_frame, text="Calcular HRP", command=self.compute_horizontal_panels, fg_color="#2277cc").pack(side=ctk.TOP, fill=ctk.X, pady=2)

        export_btn_frame = ctk.CTkFrame(btn_frame); export_btn_frame.pack(fill=ctk.X, pady=2)
        ctk.CTkButton(export_btn_frame, text="Export .PAT", command=self.export_horizontal_array_pat, fg_color="#22aa66", width=100).pack(side=ctk.LEFT, padx=2)
        ctk.CTkButton(export_btn_frame, text="Export .PRN", command=self.export_horizontal_array_prn, fg_color="#aa6622", width=100).pack(side=ctk.LEFT, padx=2)

        # Métricas
        metrics_frame = ctk.CTkFrame(input_frame); metrics_frame.pack(fill=ctk.X, padx=8, pady=8)
        ctk.CTkLabel(metrics_frame, text="Métricas", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        self.horz_peak = tk.StringVar(value="Pico: —")
        self.horz_hpbw = tk.StringVar(value="HPBW: —")
        self.horz_d2d  = tk.StringVar(value="D₂D: —")
        self.horz_fb   = tk.StringVar(value="F/B: —")
        self.horz_ripple = tk.StringVar(value="Ripple p2p: —")
        self.horz_sll  = tk.StringVar(value="SLL (máx fora): —")
        self.horz_peakang = tk.StringVar(value="Ângulo de pico: —")

        for var in [self.horz_peak, self.horz_hpbw, self.horz_d2d, self.horz_fb, self.horz_ripple, self.horz_sll, self.horz_peakang]:
            ctk.CTkLabel(metrics_frame, textvariable=var, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)

        # Plot - POLAR
        self.fig_h2 = Figure(figsize=(7.8, 5.8), dpi=100)
        self.ax_h2  = self.fig_h2.add_subplot(111, projection='polar')
        self.ax_h2.set_title("HRP Composto - Array Horizontal", pad=20)
        self.ax_h2.grid(True, alpha=0.3)
        self.canvas_h2 = FigureCanvasTkAgg(self.fig_h2, master=plot_container)
        self.canvas_h2.get_tk_widget().pack(fill=ctk.BOTH, expand=True, padx=4, pady=4)

    def compute_horizontal_panels(self):
        if self.h_angles is None or self.h_vals is None:
            messagebox.showwarning("Dados faltando", "Carregue o HRP na aba Arquivo antes.")
            return
        try:
            base_angles, base_vals = resample_horizontal(self.h_angles, self.h_vals, norm=self.horz_norm.get())

            N   = self._get_int_value(self.horz_N, 4)
            beta_deg = self._get_float_value(self.horz_beta, 0.0)
            w    = self._get_float_value(self.horz_level, 1.0)
            s    = self._get_float_value(self.horz_spacing, 2.0)
            dphi_deg = self._get_float_value(self.horz_stepdeg, 90.0)

            f_hz = self._freq_to_hz(self._get_float_value(self.horz_freq, 0.9), self.horz_funit.get())
            lam = C0 / max(f_hz, 1.0)
            k   = 2.0 * math.pi / lam

            alpha_m_deg = np.arange(N) * dphi_deg
            alpha_m_rad = np.deg2rad(alpha_m_deg)
            R = s / (2 * np.sin(np.pi / N)) if N > 1 else 0.0

            E_comp = np.zeros(len(base_angles), dtype=complex)
            phi_rad = np.deg2rad(base_angles)

            for i in range(len(base_angles)):
                phi = phi_rad[i]
                u_x = np.cos(phi); u_y = np.sin(phi)
                E_total = 0.0 + 0.0j
                for m in range(N):
                    x_m = R * np.cos(alpha_m_rad[m]); y_m = R * np.sin(alpha_m_rad[m])
                    delta_r = x_m * u_x + y_m * u_y
                    phase_geom = k * delta_r
                    phase_excit = np.deg2rad(m * beta_deg)
                    rel_angle_deg = (base_angles[i] - alpha_m_deg[m]) % 360
                    if rel_angle_deg > 180:
                        rel_angle_deg -= 360
                    E_elem = np.interp(rel_angle_deg, base_angles, base_vals)
                    E_total += w * E_elem * np.exp(1j * (phase_geom + phase_excit))
                E_comp[i] = E_total

            E_comp_mag = np.abs(E_comp)
            if np.max(E_comp_mag) > 0:
                E_comp_mag = E_comp_mag / np.max(E_comp_mag)

            # Métricas
            peak = float(np.max(E_comp_mag))
            hpbw = hpbw_deg(base_angles, E_comp_mag)
            d2d  = directivity_2d_cut(base_angles, E_comp_mag, span_deg=360.0)
            d2d_db = 10.0 * math.log10(d2d) if d2d > 0 else float("nan")
            fb = front_to_back_db(base_angles, E_comp_mag, back_window_deg=30.0)
            ripple = ripple_p2p_db_mainlobe(base_angles, E_comp_mag, thresh_db=-6.0)
            sll = sidelobe_level_db(base_angles, E_comp_mag, mainlobe_thresh_db=-6.0)
            p_ang = peak_angle_deg(base_angles, E_comp_mag)

            # Plot POLAR
            self.ax_h2.cla()
            self.ax_h2 = self.fig_h2.add_subplot(111, projection='polar')
            self.ax_h2.set_title("HRP Composto - Array Horizontal", pad=20)
            self.ax_h2.grid(True, alpha=0.3)
            theta_plot = np.deg2rad(base_angles)
            theta_plot = (theta_plot + np.pi/2) % (2*np.pi)
            self.ax_h2.plot(theta_plot, E_comp_mag, linewidth=1.5)
            self.ax_h2.set_theta_zero_location('N'); self.ax_h2.set_theta_direction(-1)
            self.canvas_h2.draw()

            # Labels, buffers, métricas
            self.horz_peak.set(f"Pico: {peak:.3f}")
            self.horz_hpbw.set(f"HPBW: {hpbw:.2f}°" if math.isfinite(hpbw) else "HPBW: —")
            d2d_text = f"D₂D: {d2d:.3f} ({d2d_db:.2f} dB)" if math.isfinite(d2d) else "D₂D: —"
            self.horz_d2d.set(d2d_text)
            self.horz_fb.set(f"F/B: {fb:.2f} dB" if math.isfinite(fb) else "F/B: —")
            self.horz_ripple.set(f"Ripple p2p: {ripple:.2f} dB" if math.isfinite(ripple) else "Ripple p2p: —")
            self.horz_sll.set(f"SLL (máx fora): {sll:.2f} dB" if math.isfinite(sll) else "SLL: —")
            self.horz_peakang.set(f"Ângulo de pico: {p_ang:.1f}°")
            self.horz_angles = base_angles
            self.horz_values = E_comp_mag
            self.metrics_horz = {
                "peak": peak, "hpbw": hpbw, "d2d": d2d, "d2d_db": d2d_db,
                "fb_db": fb, "ripple_db": ripple, "sll_db": sll, "peak_angle": p_ang,
            }

            self._update_table(self.table_hrp_tab3, base_angles, E_comp_mag)

        except Exception as e:
            messagebox.showerror("Erro (Horizontal)", str(e))

    def export_horizontal_array_pat(self):
        if self.horz_angles is None or self.horz_values is None:
            messagebox.showwarning("Nada para exportar", "Execute o cálculo da composição horizontal primeiro.")
            return
        base = self.base_name_var.get().strip() or "xxx"
        out_dir = self.output_dir or os.getcwd()
        description = self.horz_desc.get() or "By IFTX"
        gain = self._get_float_value(self.horz_gain, 0.0)
        num_antennas = self._get_int_value(self.horz_num_antennas, 4)

        ang0_359 = np.arange(0, 360, 1, dtype=float)
        vals0_359 = np.interp(ang0_359, (self.horz_angles + 360.0) % 360.0, self.horz_values, period=360)

        vtail_angles = self.vert_angles if self.vert_angles is not None else None
        vtail_values = self.vert_values if self.vert_values is not None else None

        path_h = os.path.join(out_dir, f"{base}_HRP_composto.pat")
        write_pat_array_tabs23(path_h, description, gain, num_antennas,
                               ang0_359, vals0_359,
                               vertical_tail_angles=vtail_angles,
                               vertical_tail_values=vtail_values)
        self._set_status(f"HRP composto .PAT exportado: {path_h}")

    def export_horizontal_array_prn(self):
        if self.horz_angles is None or self.horz_values is None:
            messagebox.showwarning("HRP faltando", "Calcule a composição horizontal (Aba 3) antes.")
            return
        if self.vert_angles is None or self.vert_values is None:
            messagebox.showwarning("VRP faltando", "Calcule a composição vertical (Aba 2) antes.")
            return
        try:
            name = self.prn_name.get().strip() or "ANTENA_FM"
            make = self.prn_make.get().strip() or "EFTX"
            freq = float(self.prn_freq.get() or "99.50")
            freq_unit = self.prn_freq_unit.get()
            gain = float(self.prn_gain.get() or "2.77")
            h_width = float(self.prn_h_width.get() or "65.0")
            v_width = float(self.prn_v_width.get() or "45.0")
            fb_ratio = float(self.prn_fb_ratio.get() or "25.0")

            ang0_359 = np.arange(0, 360, 1, dtype=float)
            hrp_vals = np.interp(ang0_359, (self.horz_angles + 360.0) % 360.0, self.horz_values, period=360)

            vrp0_180_vals = np.interp(np.arange(0, 181, 1, dtype=float),
                                      self.vert_angles + 90.0, self.vert_values,
                                      left=self.vert_values[0], right=self.vert_values[-1])
            vrp180_359_vals = vrp0_180_vals[1:-1][::-1]
            vrp_vals = np.concatenate([vrp0_180_vals, vrp180_359_vals])

            file_path = filedialog.asksaveasfilename(defaultextension=".prn",
                                                     filetypes=[("PRN files", "*.prn"), ("All files", "*.*")],
                                                     title="Salvar arquivo .PRN")
            if not file_path:
                return

            write_prn_tabs23(file_path, name, make, freq, freq_unit, h_width, v_width, fb_ratio, gain,
                             ang0_359, hrp_vals, ang0_359, vrp_vals)
            self._set_status(f"Arquivo .PRN exportado: {file_path}")
        except Exception as e:
            messagebox.showerror("Erro ao exportar .PRN", str(e))

    # ==================== Export PDF ==================== #
    def export_pdf_report(self):
        if not _HAS_REPORTLAB:
            messagebox.showerror("Dependência ausente", "Instale o pacote 'reportlab' (pip install reportlab).")
            return
        if not _HAS_PYPDF:
            messagebox.showerror("Dependência ausente", "Instale o pacote 'pypdf' (pip install pypdf).")
            return

        out_dir = self.output_dir or os.getcwd()
        base = self.base_name_var.get().strip() or "xxx"
        default_path = os.path.join(out_dir, f"{base}_relatorio.pdf")
        save_path = filedialog.asksaveasfilename(defaultextension=".pdf",
                                                 filetypes=[("PDF", "*.pdf")],
                                                 initialfile=os.path.basename(default_path),
                                                 title="Salvar relatório PDF")
        if not save_path:
            return

        # Determinar tamanho da página: se houver modelo.pdf, usar o tamanho dele
        modelo_path = os.path.join(os.getcwd(), "modelo.pdf")
        page_size = A4
        modelo_reader = None
        if os.path.isfile(modelo_path):
            try:
                modelo_reader = PdfReader(modelo_path)
                page0 = modelo_reader.pages[0]
                w = float(page0.mediabox.width)
                h = float(page0.mediabox.height)
                page_size = (w, h)
            except Exception:
                modelo_reader = None

        # Preparar figuras como PNG temporárias
        tmpdir = tempfile.mkdtemp(prefix="pat_report_")
        imgs = {}
        try:
            def save_fig(fig: Figure, name: str):
                p = os.path.join(tmpdir, name)
                fig.savefig(p, dpi=180, bbox_inches="tight")
                imgs[name] = p

            # Salvar se existentes
            if self.fig_v1:
                save_fig(self.fig_v1, "vrp_element.png")
            if self.fig_h1:
                save_fig(self.fig_h1, "hrp_element.png")
            if self.vert_angles is not None:
                save_fig(self.fig_v2, "vrp_comp.png")
            if self.horz_angles is not None:
                save_fig(self.fig_h2, "hrp_comp.png")

            # Gerar PDF de conteúdo (sem timbre) com ReportLab
            content_pdf = os.path.join(tmpdir, "content.pdf")
            doc = SimpleDocTemplate(content_pdf, pagesize=page_size,
                                    leftMargin=18*mm, rightMargin=18*mm,
                                    topMargin=18*mm, bottomMargin=15*mm)
            styles = getSampleStyleSheet()
            styles["Normal"].alignment = TA_LEFT
            story: List = []

            # Cabeçalho
            title = f"Relatório de Padrões — {base}"
            meta1 = f"Autor: {self.author_var.get().strip() or '-'}"
            meta2 = f"Normalização: {self.norm_mode_var.get()}"
            meta3 = f"Gerado em: {dt.datetime.now().strftime('%d/%m/%Y %H:%M:%S')}"
            story += [Paragraph(f"<b>{title}</b>", styles["Title"]),
                      Spacer(1, 6),
                      Paragraph(meta1 + " &nbsp; &nbsp; " + meta2 + " &nbsp; &nbsp; " + meta3, styles["Normal"]),
                      Spacer(1, 8)]

            # BLOCO DIAGRAMAS (elemento + compostos)
            diag_row: List = []
            if "vrp_element.png" in imgs:
                diag_row.append(RLImage(imgs["vrp_element.png"], width=95*mm, preserveAspectRatio=True, mask='auto'))
            if "hrp_element.png" in imgs:
                diag_row.append(RLImage(imgs["hrp_element.png"], width=95*mm, preserveAspectRatio=True, mask='auto'))
            if diag_row:
                t = Table([[d] for d in diag_row], colWidths=[100*mm])
                t.setStyle(TableStyle([("ALIGN", (0,0), (-1,-1), "CENTER")]))
                story += [Paragraph("<b>Diagramas do elemento</b>", styles["Heading2"]), t, Spacer(1, 6)]

            comp_row: List = []
            if "vrp_comp.png" in imgs:
                comp_row.append(RLImage(imgs["vrp_comp.png"], width=95*mm, preserveAspectRatio=True, mask='auto'))
            if "hrp_comp.png" in imgs:
                comp_row.append(RLImage(imgs["hrp_comp.png"], width=95*mm, preserveAspectRatio=True, mask='auto'))
            if comp_row:
                t = Table([[d] for d in comp_row], colWidths=[100*mm])
                t.setStyle(TableStyle([("ALIGN", (0,0), (-1,-1), "CENTER")]))
                story += [Paragraph("<b>Diagramas compostos</b>", styles["Heading2"]), t, Spacer(1, 8)]

            # MÉTRICAS (se disponíveis)
            metrics_data = [["Parâmetro", "Valor"]]
            # Metadados PRN
            metrics_data += [
                ["Ganho (metadado)", f"{self._get_float_value(self.prn_gain, 0.0):.2f} dBi"],
                ["H_WIDTH (metadado)", f"{self._get_float_value(self.prn_h_width, 0.0):.2f} °"],
                ["V_WIDTH (metadado)", f"{self._get_float_value(self.prn_v_width, 0.0):.2f} °"],
                ["F/B (metadado)", f"{self._get_float_value(self.prn_fb_ratio, 0.0):.2f} dB"],
            ]
            # Vert
            if self.vert_angles is not None:
                mv = self.metrics_vert
                metrics_data += [
                    ["VRP — Pico (linear)", f"{mv.get('peak', float('nan')):.3f}"],
                    ["VRP — Ângulo de Pico", f"{mv.get('peak_angle', float('nan')):.1f} °"],
                    ["VRP — HPBW", f"{mv.get('hpbw', float('nan')):.2f} °"],
                    ["VRP — Diretividade 2D", f"{mv.get('d2d', float('nan')):.3f} ( {mv.get('d2d_db', float('nan')):.2f} dB )"],
                ]
            # Horz
            if self.horz_angles is not None:
                mh = self.metrics_horz
                metrics_data += [
                    ["HRP — Pico (linear)", f"{mh.get('peak', float('nan')):.3f}"],
                    ["HRP — Ângulo de Pico", f"{mh.get('peak_angle', float('nan')):.1f} °"],
                    ["HRP — HPBW", f"{mh.get('hpbw', float('nan')):.2f} °"],
                    ["HRP — Diretividade 2D", f"{mh.get('d2d', float('nan')):.3f} ( {mh.get('d2d_db', float('nan')):.2f} dB )"],
                    ["HRP — F/B (calculado)", f"{mh.get('fb_db', float('nan')):.2f} dB"],
                    ["HRP — Ripple p2p (mainlobe)", f"{mh.get('ripple_db', float('nan')):.2f} dB"],
                    ["HRP — SLL máx fora", f"{mh.get('sll_db', float('nan')):.2f} dB"],
                ]
            t = Table(metrics_data, hAlign="LEFT", colWidths=[70*mm, 80*mm])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#333333")),
                ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                ("GRID", (0,0), (-1,-1), 0.25, colors.gray),
                ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                ("ALIGN", (0,0), (-1,-1), "LEFT"),
            ]))
            story += [Paragraph("<b>Métricas</b>", styles["Heading2"]), t, Spacer(1, 8)]

            # Tabelas de dados (todas as séries disponíveis)
            def series_to_rows(angles: np.ndarray, vals: np.ndarray, title: str):
                story.append(Paragraph(f"<b>{title}</b>", styles["Heading3"]))
                rows = [["Ângulo [deg]", "E/Emax (lin)", "dB (rel)"]]
                edb = lin_to_db(np.maximum(vals, 1e-12))
                for a, v, d in zip(angles, vals, edb):
                    rows.append([f"{a:.1f}", f"{v:.4f}", f"{d:.2f}"])
                # paginar em blocos
                chunk = 45  # linhas por página visualmente agradáveis
                for i in range(0, len(rows), chunk):
                    part = rows[i:i+chunk]
                    t = Table(part, hAlign="LEFT", colWidths=[40*mm, 40*mm, 40*mm])
                    t.setStyle(TableStyle([
                        ("GRID", (0,0), (-1,-1), 0.25, colors.gray),
                        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#222222")),
                        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                    ]))
                    story.append(t)
                    story.append(Spacer(1, 6))
                story.append(Spacer(1, 6))

            # Elemento reamostrado (Aba 1)
            if self.v_angles is not None:
                ang_v, val_v = resample_vertical(self.v_angles, self.v_vals, self.norm_mode_var.get())
                series_to_rows(ang_v, val_v, "VRP (Elemento, -90..+90, 0.1°)")
            if self.h_angles is not None:
                ang_h, val_h = resample_horizontal(self.h_angles, self.h_vals, self.norm_mode_var.get())
                series_to_rows(ang_h, val_h, "HRP (Elemento, -180..+180, 1°)")

            # Compostos (Abas 2/3)
            if self.vert_angles is not None:
                series_to_rows(self.vert_angles, self.vert_values, "VRP Composto (-90..+90)")
            if self.horz_angles is not None:
                series_to_rows(self.horz_angles, self.horz_values, "HRP Composto (-180..+180)")

            doc.build(story)

            # Se houver modelo.pdf, sobrepor como fundo
            if modelo_reader is not None:
                content_reader = PdfReader(content_pdf)
                writer = PdfWriter()
                for p in content_reader.pages:
                    base_page = modelo_reader.pages[0]
                    # criar página em branco com tamanho do modelo e mesclar
                    new_page = PageObject.create_blank_page(width=base_page.mediabox.width,
                                                            height=base_page.mediabox.height)
                    new_page.merge_page(base_page)  # fundo
                    new_page.merge_page(p)          # conteúdo
                    writer.add_page(new_page)
                with open(save_path, "wb") as f:
                    writer.write(f)
            else:
                shutil.copyfile(content_pdf, save_path)

            self._set_status(f"Relatório PDF exportado: {save_path}")

        except Exception as e:
            messagebox.showerror("Erro no PDF", str(e))
        finally:
            try:
                shutil.rmtree(tmpdir, ignore_errors=True)
            except Exception:
                pass

    # ----------------------------- Misc ----------------------------- #
    def _set_status(self, text: str):
        self.status.configure(text=text)

if __name__ == "__main__":
    app = PATConverterApp()
    app.mainloop()
