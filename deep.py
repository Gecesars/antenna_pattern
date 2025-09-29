# -*- coding: utf-8 -*-
"""
CTk PAT Converter — Arquivo | Array Vertical | Painéis Horizontais
"""

from __future__ import annotations

import os
import re
import math
import csv
import tempfile
import tkinter as tk
from io import StringIO
from tkinter import filedialog, messagebox
from typing import List, Tuple, Optional
from datetime import datetime

import numpy as np
import customtkinter as ctk
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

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
    # Se a primeira linha tiver letras, é header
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
            t = float(t_raw)
            v = float(v_raw)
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
    """Tenta HFSS CSV; se falhar, parse genérico."""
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
    tgt = np.round(np.arange(-90.0, 90.0 + 1e-9, 0.1), 1)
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
    tgt = np.arange(-180.0, 181.0, 1.0)
    t_adj = tgt.copy(); t_adj[t_adj < a_ext[0]] += 360.0
    v_tgt = np.interp(t_adj, a_ext, v_ext)
    v_tgt = _normalize_linear(v_tgt, norm)
    return tgt, v_tgt

# ----------------------------- Integração e Métricas ----------------------------- #
def simpson(y: np.ndarray, dx: float) -> float:
    """Simpson composta p/ passo uniforme (ajuste de último intervalo se n par)."""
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
    """HPBW pelo cruzamento em -3 dB: |E|=sqrt(0.5)."""
    if len(angles_deg) < 3:
        return float("nan")
    e = e_lin / (np.max(e_lin) if np.max(e_lin) > 0 else 1.0)
    thr = math.sqrt(0.5)
    i0 = int(np.argmax(e))
    aL = None; aR = None
    # esquerda
    for i in range(i0, 0, -1):
        if e[i] >= thr and e[i-1] < thr:
            a1, a2 = angles_deg[i-1], angles_deg[i]
            y1, y2 = e[i-1], e[i]
            aL = a1 + (thr - y1) * (a2 - a1) / (y2 - y1)
            break
    # direita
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
    """Diretividade 2D do corte: D₂D = span_rad / ∫ P dθ, com P = (E/Emax)² e θ em rad."""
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

def calculate_front_to_back(angles_deg: np.ndarray, e_lin: np.ndarray) -> float:
    """Calcula relação Frente-Costa (F/B) em dB"""
    if len(angles_deg) < 3:
        return float("nan")
    
    e_db = 20 * np.log10(np.maximum(e_lin, 1e-10))
    
    # Lobo principal (frente): -30 a +30 graus
    front_mask = (angles_deg >= -30) & (angles_deg <= 30)
    if not np.any(front_mask):
        front_max = np.max(e_db)
    else:
        front_max = np.max(e_db[front_mask])
    
    # Lobo traseiro (costa): 150 a 210 graus
    back_mask = (angles_deg >= 150) | (angles_deg <= -150)
    if not np.any(back_mask):
        return float("nan")
    
    back_max = np.max(e_db[back_mask])
    
    return float(front_max - back_max)

def calculate_ripple(angles_deg: np.ndarray, e_lin: np.ndarray) -> float:
    """Calcula ripple (pico-a-pico) no lóbulo principal em dB"""
    if len(angles_deg) < 3:
        return float("nan")
    
    e_db = 20 * np.log10(np.maximum(e_lin, 1e-10))
    
    # Lobo principal: -30 a +30 graus
    main_lobe_mask = (angles_deg >= -30) & (angles_deg <= 30)
    if not np.any(main_lobe_mask):
        return float("nan")
    
    main_lobe_values = e_db[main_lobe_mask]
    ripple = np.max(main_lobe_values) - np.min(main_lobe_values)
    
    return float(ripple)

# ----------------------------- Validação de Entrada ----------------------------- #
def validate_float(P):
    """Validação para campos de entrada numéricos"""
    if P == "" or P == "-" or P == "+":
        return True
    try:
        float(P)
        return True
    except ValueError:
        return False

def validate_int(P):
    """Validação para campos de entrada inteiros"""
    if P == "":
        return True
    try:
        int(P)
        return True
    except ValueError:
        return False

# ----------------------------- Helpers de exportação PAT ----------------------------- #
def write_pat_vertical_old_format(path: str, author: str, angles: np.ndarray, values: np.ndarray) -> None:
    """Escreve arquivo PAT no formato antigo para diagrama vertical (-90 a 90)"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"Edited by {author}\n")
        f.write("98\n")
        f.write("1\n")
        f.write("0 0 0 1 0\n")
        f.write("voltage\n")
        for ang, val in zip(angles, values):
            f.write(f"{ang:.1f}\t{val:.4f}\t0\n")

def write_pat_horizontal_old_format(path: str, author: str, angles: np.ndarray, values: np.ndarray) -> None:
    """Escreve arquivo PAT no formato antigo para diagrama horizontal (-180 a 180)"""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"Edited by {author}\n")
        f.write("98\n")
        f.write("1\n")
        f.write("0 0 0 1 0\n")
        f.write("voltage\n")
        for ang, val in zip(angles, values):
            f.write(f"{ang:.0f}\t{val:.4f}\t0\n")

def write_pat_vertical_new_format(path: str, description: str, gain: float, num_antennas: int, 
                                angles: np.ndarray, values: np.ndarray) -> None:
    """Escreve arquivo PAT no novo formato para diagrama vertical (abas 2 e 3)"""
    # Converter para dB (valores positivos)
    values_db = 20 * np.log10(np.maximum(values, 1e-10))
    
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        # Cabeçalho
        f.write(f"'{description}', {gain:.2f}, {num_antennas}\n")
        
        # Dados horizontais de 0 a 359 graus
        for angle in range(360):
            # Para ângulos > 180, converter para -180~180 para lookup
            if angle > 180:
                lookup_angle = angle - 360
            else:
                lookup_angle = angle
            
            # Interpolar valor - usando linear por padrão
            if angles[0] <= lookup_angle <= angles[-1]:
                # Interpolação direta se dentro do range
                value = np.interp(lookup_angle, angles, values_db)
            else:
                # Para ângulos fora do range, usar o valor mais próximo
                if lookup_angle < angles[0]:
                    value = values_db[0]
                else:
                    value = values_db[-1]
            
            f.write(f"{angle}, {value:.4f}\n")
        
        # Seção vertical
        f.write("999\n")
        f.write("1, 91\n")
        f.write("269,\n")
        
        # Dados verticais de 0 a -90 graus
        v_angles = np.arange(0, -91, -1)
        for ang in v_angles:
            # Interpolar valor do diagrama vertical
            if angles[0] <= ang <= angles[-1]:
                value = np.interp(ang, angles, values)
            else:
                if ang < angles[0]:
                    value = values[0]
                else:
                    value = values[-1]
            f.write(f"{ang:.1f}, {value:.4f}\n")

def write_pat_horizontal_new_format(path: str, description: str, gain: float, num_antennas: int,
                                  angles: np.ndarray, values: np.ndarray) -> None:
    """Escreve arquivo PAT no novo formato para diagrama horizontal (abas 2 e 3)"""
    # Converter para dB (valores positivos)
    values_db = 20 * np.log10(np.maximum(values, 1e-10))
    
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        # Cabeçalho
        f.write(f"'{description}', {gain:.2f}, {num_antennas}\n")
        
        # Dados horizontais de 0 a 359 graus
        # Converter ângulos de entrada para 0-360
        source_angles = (angles + 360) % 360
        order = np.argsort(source_angles)
        source_angles_sorted = source_angles[order]
        source_values_sorted = values_db[order]
        
        for angle in range(360):
            value = np.interp(angle, source_angles_sorted, source_values_sorted, period=360)
            f.write(f"{angle}, {value:.4f}\n")
        
        # Seção vertical
        f.write("999\n")
        f.write("1, 91\n")
        f.write("269,\n")
        
        # Dados verticais de 0 a -90 graus (usando valores padrão)
        v_angles = np.arange(0, -91, -1)
        # Valores padrão decrescentes - pode ser ajustado conforme necessidade
        base_value = 1.0
        for i, ang in enumerate(v_angles):
            value = base_value * (1.0 - i/90)  # Decaimento linear
            f.write(f"{ang:.1f}, {value:.4f}\n")

# ----------------------------- Helpers de exportação PRN ----------------------------- #
def write_prn_file(path: str, name: str, make: str, frequency: float, freq_unit: str,
                  h_width: float, v_width: float, front_to_back: float, gain: float,
                  h_angles: np.ndarray, h_values: np.ndarray,
                  v_angles: np.ndarray, v_values: np.ndarray) -> None:
    """Escreve arquivo PRN no formato especificado"""
    # Converter para dB (valores positivos)
    h_values_db = 20 * np.log10(np.maximum(h_values, 1e-10))
    v_values_db = 20 * np.log10(np.maximum(v_values, 1e-10))
    
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        # Cabeçalho
        f.write(f"NAME {name}\n")
        f.write(f"MAKE {make}\n")
        f.write(f"FREQUENCY {frequency:.2f} {freq_unit}\n")
        f.write(f"H_WIDTH {h_width:.2f}\n")
        f.write(f"V_WIDTH {v_width:.2f}\n")
        f.write(f"FRONT_TO_BACK {front_to_back:.2f}\n")
        f.write(f"GAIN {gain:.2f} dBi\n")
        f.write("TILT MECHANICAL\n")
        
        # Dados horizontais
        f.write("HORIZONTAL 360\n")
        for angle in range(360):
            # Converter ângulo para lookup no range -180~180
            if angle > 180:
                lookup_angle = angle - 360
            else:
                lookup_angle = angle
            
            # Interpolar valor
            value = np.interp(lookup_angle, h_angles, h_values_db)
            f.write(f"{angle}\t{value:.4f}\n")
        
        # Dados verticais
        f.write("VERTICAL 360\n")
        for angle in range(360):
            # Mapear 0-360 para -90~90
            lookup_angle = (angle * 180 / 360) - 90
            
            # Interpolar valor
            value = np.interp(lookup_angle, v_angles, v_values_db)
            f.write(f"{angle}\t{value:.4f}\n")

# ----------------------------- Exportação PDF ----------------------------- #
def export_to_pdf(filename: str, data: dict):
    """Exporta dados para PDF formatado profissionalmente"""
    c = canvas.Canvas(filename, pagesize=A4)
    width, height = A4
    
    # Tenta carregar modelo se existir
    model_path = "modelo.pdf"
    has_model = os.path.exists(model_path)
    
    # Página 1 - Capa/Características
    if has_model:
        c.drawImage(model_path, 0, 0, width=width, height=height)
    else:
        # Capa simples se não houver modelo
        c.setFont("Helvetica-Bold", 24)
        c.drawString(100, height - 150, "RELATÓRIO DE ANTENA")
        c.setFont("Helvetica", 12)
        c.drawString(100, height - 180, f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    
    # Informações da Antena
    c.setFont("Helvetica-Bold", 14)
    c.drawString(100, height - 250, "CARACTERÍSTICAS DA ANTENA")
    
    c.setFont("Helvetica", 10)
    y_pos = height - 280
    characteristics = [
        f"Nome: {data.get('name', 'N/A')}",
        f"Fabricante: {data.get('make', 'N/A')}",
        f"Frequência: {data.get('frequency', 'N/A')} {data.get('frequency_unit', 'MHz')}",
        f"Ganho: {data.get('gain', 'N/A')} dBi",
        f"Largura de Feixe Horizontal: {data.get('h_width', 'N/A')}°",
        f"Largura de Feixe Vertical: {data.get('v_width', 'N/A')}°",
        f"Relação Frente-Costa: {data.get('front_to_back', 'N/A')} dB",
        f"Diretividade: {data.get('directivity', 'N/A')} dBi",
        f"Ripple: {data.get('ripple', 'N/A')} dB",
        f"HPBW Horizontal: {data.get('hpbw_h', 'N/A')}°",
        f"HPBW Vertical: {data.get('hpbw_v', 'N/A')}°"
    ]
    
    for char in characteristics:
        c.drawString(120, y_pos, char)
        y_pos -= 20
    
    # Parâmetros do Array se disponíveis
    if 'array_params' in data:
        y_pos -= 30
        c.setFont("Helvetica-Bold", 12)
        c.drawString(100, y_pos, "PARÂMETROS DO ARRAY")
        c.setFont("Helvetica", 10)
        y_pos -= 20
        
        array_params = [
            f"Número de Elementos: {data['array_params'].get('num_elements', 'N/A')}",
            f"Espaçamento: {data['array_params'].get('spacing', 'N/A')} m",
            f"Fase Progressiva: {data['array_params'].get('beta', 'N/A')}°",
            f"Amplitude: {data['array_params'].get('amplitude', 'N/A')}"
        ]
        
        for param in array_params:
            c.drawString(120, y_pos, param)
            y_pos -= 20
    
    c.showPage()
    
    # Página 2 - Diagramas
    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, height - 100, "DIAGRAMAS DE RADIAÇÃO")
    
    # Diagrama Horizontal
    if 'horizontal_plot' in data:
        c.drawImage(data['horizontal_plot'], 50, height - 350, width=250, height=200)
        c.setFont("Helvetica", 10)
        c.drawString(50, height - 370, "Diagrama Horizontal")
    
    # Diagrama Vertical
    if 'vertical_plot' in data:
        c.drawImage(data['vertical_plot'], 50, height - 600, width=250, height=200)
        c.setFont("Helvetica", 10)
        c.drawString(50, height - 620, "Diagrama Vertical")
    
    # Tabela de dados resumida
    c.setFont("Helvetica-Bold", 12)
    c.drawString(320, height - 100, "DADOS RESUMIDOS")
    
    if 'horizontal_data' in data:
        c.setFont("Helvetica", 8)
        h_data = data['horizontal_data']
        y_pos = height - 130
        c.drawString(320, y_pos, "Horizontal - Ângulos Principais:")
        y_pos -= 15
        
        main_angles = [-180, -90, 0, 90, 180]
        for angle in main_angles:
            if angle in h_data['angles']:
                idx = np.where(h_data['angles'] == angle)[0][0]
                value = h_data['values'][idx]
                value_db = 20 * math.log10(max(value, 1e-10))
                c.drawString(340, y_pos, f"{angle}°: {value_db:.2f} dB")
                y_pos -= 12
    
    if 'vertical_data' in data:
        c.setFont("Helvetica", 8)
        v_data = data['vertical_data']
        y_pos = height - 250
        c.drawString(320, y_pos, "Vertical - Ângulos Principais:")
        y_pos -= 15
        
        main_angles = [-90, -45, 0, 45, 90]
        for angle in main_angles:
            if angle in v_data['angles']:
                idx = np.where(v_data['angles'] == angle)[0][0]
                value = v_data['values'][idx]
                value_db = 20 * math.log10(max(value, 1e-10))
                c.drawString(340, y_pos, f"{angle}°: {value_db:.2f} dB")
                y_pos -= 12
    
    c.showPage()
    
    # Página 3 - Tabelas Detalhadas
    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, height - 100, "TABELAS DE DADOS COMPLETAS")
    
    # Tabela Horizontal
    if 'horizontal_data' in data:
        c.setFont("Helvetica-Bold", 12)
        c.drawString(100, height - 130, "DIAGRAMA HORIZONTAL")
        c.setFont("Helvetica", 8)
        
        h_data = data['horizontal_data']
        y_pos = height - 150
        c.drawString(50, y_pos, "Ângulo [°]")
        c.drawString(120, y_pos, "E/Emax [linear]")
        c.drawString(200, y_pos, "Atenuação [dB]")
        y_pos -= 12
        
        # Mostrar amostras a cada 30 graus
        for i in range(0, len(h_data['angles']), 30):
            angle = h_data['angles'][i]
            value = h_data['values'][i]
            value_db = 20 * math.log10(max(value, 1e-10))
            c.drawString(50, y_pos, f"{angle:.0f}")
            c.drawString(120, y_pos, f"{value:.4f}")
            c.drawString(200, y_pos, f"{value_db:.2f}")
            y_pos -= 12
    
    # Tabela Vertical
    if 'vertical_data' in data:
        c.setFont("Helvetica-Bold", 12)
        c.drawString(100, height - 350, "DIAGRAMA VERTICAL")
        c.setFont("Helvetica", 8)
        
        v_data = data['vertical_data']
        y_pos = height - 370
        c.drawString(50, y_pos, "Ângulo [°]")
        c.drawString(120, y_pos, "E/Emax [linear]")
        c.drawString(200, y_pos, "Atenuação [dB]")
        y_pos -= 12
        
        # Mostrar amostras a cada 15 graus
        for i in range(0, len(v_data['angles']), 150):  # 150 índices = ~15 graus
            angle = v_data['angles'][i]
            value = v_data['values'][i]
            value_db = 20 * math.log10(max(value, 1e-10))
            c.drawString(50, y_pos, f"{angle:.1f}")
            c.drawString(120, y_pos, f"{value:.4f}")
            c.drawString(200, y_pos, f"{value_db:.2f}")
            y_pos -= 12
    
    c.save()

# ----------------------------- GUI ----------------------------- #
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class PATConverterApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("PAT Converter — Arquivo | Array Vertical | Painéis Horizontais")
        self.geometry("1400x950")

        # Estado global (aba 1)
        self.base_name_var = tk.StringVar(value="xxx")
        self.author_var    = tk.StringVar(value="gecesar")
        self.norm_mode_var = tk.StringVar(value="none")   # none, max, rms
        self.output_dir: Optional[str] = None

        # Dados carregados (aba 1)
        self.v_angles = None; self.v_vals = None
        self.h_angles = None; self.h_vals = None

        # Tabview (3 abas)
        self.tabs = ctk.CTkTabview(self)
        self.tabs.pack(fill=ctk.BOTH, expand=True, padx=10, pady=10)

        self.tab_file = self.tabs.add("Arquivo")
        self.tab_vert = self.tabs.add("Composição Vertical")
        self.tab_horz = self.tabs.add("Composição Horizontal")

        self._build_tab_file()
        self._build_tab_vertical()
        self._build_tab_horizontal()

        # Status
        self.status = ctk.CTkLabel(self, text="Pronto.")
        self.status.pack(side=ctk.BOTTOM, fill=ctk.X, padx=12, pady=8)

    # ==================== ABA 1 — ARQUIVO ==================== #
    def _build_tab_file(self):
        # Frame superior com controles
        top_frame = ctk.CTkFrame(self.tab_file)
        top_frame.pack(side=ctk.TOP, fill=ctk.X, padx=8, pady=8)

        # Controles básicos
        controls_left = ctk.CTkFrame(top_frame)
        controls_left.pack(side=ctk.LEFT, fill=ctk.X, expand=True, padx=5, pady=5)
        
        ctk.CTkLabel(controls_left, text="Base name:").pack(side=ctk.LEFT, padx=(6, 3))
        ctk.CTkEntry(controls_left, textvariable=self.base_name_var, width=140).pack(side=ctk.LEFT, padx=(0, 15))

        ctk.CTkLabel(controls_left, text="Author:").pack(side=ctk.LEFT, padx=(0, 3))
        ctk.CTkEntry(controls_left, textvariable=self.author_var, width=140).pack(side=ctk.LEFT, padx=(0, 15))

        ctk.CTkLabel(controls_left, text="Normalize:").pack(side=ctk.LEFT, padx=(0, 3))
        ctk.CTkOptionMenu(controls_left, variable=self.norm_mode_var, values=["none", "max", "rms"]).pack(side=ctk.LEFT, padx=(0, 15))

        ctk.CTkButton(controls_left, text="Output dir…", command=self.choose_output_dir).pack(side=ctk.LEFT, padx=(0, 15))

        # Botões de ação
        controls_right = ctk.CTkFrame(top_frame)
        controls_right.pack(side=ctk.RIGHT, fill=ctk.X, padx=5, pady=5)

        ctk.CTkButton(controls_right, text="Export .PAT", command=self.export_all_pat, 
                     fg_color="#22aa66", width=100).pack(side=ctk.LEFT, padx=5)
        ctk.CTkButton(controls_right, text="Export .PRN", command=self.export_all_prn, 
                     fg_color="#aa6622", width=100).pack(side=ctk.LEFT, padx=5)
        ctk.CTkButton(controls_right, text="Export PDF", command=self.export_pdf, 
                     fg_color="#aa2222", width=100).pack(side=ctk.LEFT, padx=5)

        # Botões de carregamento
        loaders = ctk.CTkFrame(self.tab_file)
        loaders.pack(side=ctk.TOP, fill=ctk.X, padx=8, pady=(0, 8))
        
        ctk.CTkButton(loaders, text="Carregar VRP (CSV/TXT)…", command=self.load_vertical,
                     fg_color="#2b5b84", hover_color="#1e4161").pack(side=ctk.LEFT, padx=6)
        ctk.CTkButton(loaders, text="Carregar HRP (CSV/TXT)…", command=self.load_horizontal,
                     fg_color="#2b5b84", hover_color="#1e4161").pack(side=ctk.LEFT, padx=6)
        ctk.CTkButton(loaders, text="Limpar", command=self.clear_all,
                     fg_color="#7d2b2b", hover_color="#5a1f1f").pack(side=ctk.LEFT, padx=6)

        # Frame principal para gráficos e tabelas
        main_content = ctk.CTkFrame(self.tab_file)
        main_content.pack(side=ctk.TOP, fill=ctk.BOTH, expand=True, padx=8, pady=8)

        # Frame para gráficos (superior)
        plots_frame = ctk.CTkFrame(main_content)
        plots_frame.pack(side=ctk.TOP, fill=ctk.BOTH, expand=True, padx=5, pady=5)

        # Gráfico vertical
        v_plot_frame = ctk.CTkFrame(plots_frame)
        v_plot_frame.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=5, pady=5)
        
        ctk.CTkLabel(v_plot_frame, text="Diagrama Vertical (VRP)", 
                    font=ctk.CTkFont(weight="bold")).pack(pady=5)
        
        self.fig_v1 = Figure(figsize=(5, 4), dpi=100)
        self.ax_v1 = self.fig_v1.add_subplot(111)
        self.ax_v1.set_title("Vertical (VRP) — Planar")
        self.ax_v1.set_xlabel("Theta [deg]")
        self.ax_v1.set_ylabel("E/Emax (linear)")
        self.ax_v1.grid(True, alpha=0.3)
        self.canvas_v1 = FigureCanvasTkAgg(self.fig_v1, master=v_plot_frame)
        self.canvas_v1.get_tk_widget().pack(fill=ctk.BOTH, expand=True, padx=5, pady=5)

        # Gráfico horizontal
        h_plot_frame = ctk.CTkFrame(plots_frame)
        h_plot_frame.pack(side=ctk.RIGHT, fill=ctk.BOTH, expand=True, padx=5, pady=5)
        
        ctk.CTkLabel(h_plot_frame, text="Diagrama Horizontal (HRP)", 
                    font=ctk.CTkFont(weight="bold")).pack(pady=5)
        
        self.fig_h1 = Figure(figsize=(5, 4), dpi=100)
        self.ax_h1 = self.fig_h1.add_subplot(111, projection="polar")
        self.ax_h1.set_title("Horizontal (HRP) — Polar")
        self.ax_h1.grid(True, alpha=0.3)
        self.canvas_h1 = FigureCanvasTkAgg(self.fig_h1, master=h_plot_frame)
        self.canvas_h1.get_tk_widget().pack(fill=ctk.BOTH, expand=True, padx=5, pady=5)

        # Frame para tabelas (inferior)
        tables_frame = ctk.CTkFrame(main_content)
        tables_frame.pack(side=ctk.BOTTOM, fill=ctk.BOTH, expand=True, padx=5, pady=5)

        # Tabela vertical
        v_table_frame = ctk.CTkFrame(tables_frame)
        v_table_frame.pack(side=ctk.LEFT, fill=ctk.BOTH, expand=True, padx=5, pady=5)
        
        ctk.CTkLabel(v_table_frame, text="Tabela de Dados - Vertical", 
                    font=ctk.CTkFont(weight="bold")).pack(pady=5)
        
        self.v_table = ctk.CTkTextbox(v_table_frame, height=120)
        self.v_table.pack(fill=ctk.BOTH, expand=True, padx=5, pady=5)

        # Tabela horizontal
        h_table_frame = ctk.CTkFrame(tables_frame)
        h_table_frame.pack(side=ctk.RIGHT, fill=ctk.BOTH, expand=True, padx=5, pady=5)
        
        ctk.CTkLabel(h_table_frame, text="Tabela de Dados - Horizontal", 
                    font=ctk.CTkFont(weight="bold")).pack(pady=5)
        
        self.h_table = ctk.CTkTextbox(h_table_frame, height=120)
        self.h_table.pack(fill=ctk.BOTH, expand=True, padx=5, pady=5)

        # Seção de metadados para PRN
        prn_meta_frame = ctk.CTkFrame(self.tab_file)
        prn_meta_frame.pack(side=ctk.BOTTOM, fill=ctk.X, padx=8, pady=8)
        
        ctk.CTkLabel(prn_meta_frame, text="Metadados para .PRN", 
                    font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        
        meta_grid = ctk.CTkFrame(prn_meta_frame)
        meta_grid.pack(fill=ctk.X, padx=8, pady=4)
        
        # Linha 1
        row1 = ctk.CTkFrame(meta_grid)
        row1.pack(fill=ctk.X, pady=2)
        ctk.CTkLabel(row1, text="Nome:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_name = ctk.CTkEntry(row1, width=150)
        self.prn_name.pack(side=ctk.LEFT, padx=4)
        self.prn_name.insert(0, "ANTENA_FM")
        
        ctk.CTkLabel(row1, text="Fabricante:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_make = ctk.CTkEntry(row1, width=150)
        self.prn_make.pack(side=ctk.LEFT, padx=4)
        self.prn_make.insert(0, "RFS")
        
        # Linha 2
        row2 = ctk.CTkFrame(meta_grid)
        row2.pack(fill=ctk.X, pady=2)
        ctk.CTkLabel(row2, text="Frequência:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_freq = ctk.CTkEntry(row2, width=80)
        self.prn_freq.pack(side=ctk.LEFT, padx=4)
        self.prn_freq.insert(0, "99.50")
        
        self.prn_freq_unit = ctk.CTkOptionMenu(row2, values=["MHz", "GHz"], width=70)
        self.prn_freq_unit.pack(side=ctk.LEFT, padx=4)
        
        ctk.CTkLabel(row2, text="Ganho (dBi):", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_gain = ctk.CTkEntry(row2, width=80)
        self.prn_gain.pack(side=ctk.LEFT, padx=4)
        self.prn_gain.insert(0, "2.77")
        
        # Linha 3
        row3 = ctk.CTkFrame(meta_grid)
        row3.pack(fill=ctk.X, pady=2)
        ctk.CTkLabel(row3, text="H_WIDTH:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_h_width = ctk.CTkEntry(row3, width=80)
        self.prn_h_width.pack(side=ctk.LEFT, padx=4)
        self.prn_h_width.insert(0, "65.0")
        
        ctk.CTkLabel(row3, text="V_WIDTH:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_v_width = ctk.CTkEntry(row3, width=80)
        self.prn_v_width.pack(side=ctk.LEFT, padx=4)
        self.prn_v_width.insert(0, "45.0")
        
        ctk.CTkLabel(row3, text="F/B Ratio:", width=80).pack(side=ctk.LEFT, padx=4)
        self.prn_fb_ratio = ctk.CTkEntry(row3, width=80)
        self.prn_fb_ratio.pack(side=ctk.LEFT, padx=4)
        self.prn_fb_ratio.insert(0, "25.0")

    def choose_output_dir(self):
        d = filedialog.askdirectory(title="Escolha a pasta de saída para .pat")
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
        except Exception as e:
            messagebox.showerror("Erro ao carregar HRP", str(e))

    def clear_all(self):
        self.v_angles = self.v_vals = None
        self.h_angles = self.h_vals = None
        self.ax_v1.cla(); self.ax_v1.set_title("Vertical (VRP) — Planar"); self.ax_v1.set_xlabel("Theta [deg]"); self.ax_v1.set_ylabel("E/Emax (linear)"); self.ax_v1.grid(True, alpha=0.3); self.canvas_v1.draw()
        self.ax_h1.cla(); self.ax_h1 = self.fig_h1.add_subplot(111, projection="polar"); self.ax_h1.set_title("Horizontal (HRP) — Polar"); self.ax_h1.grid(True, alpha=0.3); self.canvas_h1.draw()
        self.v_table.delete("1.0", tk.END)
        self.h_table.delete("1.0", tk.END)
        self._set_status("Limpo.")

    def export_all_pat(self):
        """Exporta arquivos .PAT para VRP e HRP no formato antigo"""
        base = self.base_name_var.get().strip() or "xxx"
        author = self.author_var.get().strip() or "gecesar"
        norm = self.norm_mode_var.get()
        out_dir = self.output_dir or os.getcwd()

        if self.v_angles is not None:
            ang_v, val_v = resample_vertical(self.v_angles, self.v_vals, norm=norm)
            path_v = os.path.join(out_dir, f"{base}_VRP.pat")
            write_pat_vertical_old_format(path_v, author, ang_v, val_v)
            self._set_status(f"VRP .PAT exportado: {path_v}")

        if self.h_angles is not None:
            ang_h, val_h = resample_horizontal(self.h_angles, self.h_vals, norm=norm)
            path_h = os.path.join(out_dir, f"{base}_HRP.pat")
            write_pat_horizontal_old_format(path_h, author, ang_h, val_h)
            self._set_status(f"HRP .PAT exportado: {path_h}")

    def export_all_prn(self):
        """Exporta arquivo .PRN combinando VRP e HRP"""
        if self.v_angles is None or self.h_angles is None:
            messagebox.showwarning("Dados incompletos", "Carregue ambos VRP e HRP para exportar .PRN")
            return
            
        try:
            # Coletar metadados
            name = self.prn_name.get().strip() or "ANTENA_FM"
            make = self.prn_make.get().strip() or "RFS"
            freq = float(self.prn_freq.get() or "99.50")
            freq_unit = self.prn_freq_unit.get()
            gain = float(self.prn_gain.get() or "2.77")
            h_width = float(self.prn_h_width.get() or "65.0")
            v_width = float(self.prn_v_width.get() or "45.0")
            fb_ratio = float(self.prn_fb_ratio.get() or "25.0")
            
            # Reamostrar dados
            v_angles, v_vals = resample_vertical(self.v_angles, self.v_vals, self.norm_mode_var.get())
            h_angles, h_vals = resample_horizontal(self.h_angles, self.h_vals, self.norm_mode_var.get())
            
            # Pedir local para salvar
            file_path = filedialog.asksaveasfilename(
                defaultextension=".prn",
                filetypes=[("PRN files", "*.prn"), ("All files", "*.*")],
                title="Salvar arquivo .PRN"
            )
            
            if not file_path:
                return
                
            # Escrever arquivo
            write_prn_file(file_path, name, make, freq, freq_unit, h_width, v_width, 
                          fb_ratio, gain, h_angles, h_vals, v_angles, v_vals)
            
            self._set_status(f"Arquivo .PRN exportado: {file_path}")
            
        except Exception as e:
            messagebox.showerror("Erro ao exportar .PRN", str(e))

    def export_pdf(self):
        """Exporta relatório completo em PDF"""
        if self.v_angles is None and self.h_angles is None:
            messagebox.showwarning("Dados insuficientes", "Carregue pelo menos um diagrama para exportar PDF")
            return
            
        try:
            # Preparar dados para PDF
            pdf_data = {}
            
            # Metadados básicos
            pdf_data['name'] = self.prn_name.get().strip()
            pdf_data['make'] = self.prn_make.get().strip()
            pdf_data['frequency'] = self.prn_freq.get().strip()
            pdf_data['frequency_unit'] = self.prn_freq_unit.get()
            pdf_data['gain'] = self.prn_gain.get().strip()
            pdf_data['h_width'] = self.prn_h_width.get().strip()
            pdf_data['v_width'] = self.prn_v_width.get().strip()
            pdf_data['front_to_back'] = self.prn_fb_ratio.get().strip()
            
            # Calcular métricas se dados disponíveis
            if self.h_angles is not None:
                h_angles, h_vals = resample_horizontal(self.h_angles, self.h_vals, self.norm_mode_var.get())
                pdf_data['hpbw_h'] = f"{hpbw_deg(h_angles, h_vals):.2f}"
                pdf_data['ripple'] = f"{calculate_ripple(h_angles, h_vals):.2f}"
                pdf_data['front_to_back'] = f"{calculate_front_to_back(h_angles, h_vals):.2f}"
                
                # Diretividade horizontal
                d2d_h = directivity_2d_cut(h_angles, h_vals, 360.0)
                pdf_data['directivity'] = f"{10.0 * math.log10(d2d_h) if d2d_h > 0 else 0:.2f}"
                
                pdf_data['horizontal_data'] = {
                    'angles': h_angles,
                    'values': h_vals
                }
                
                # Salvar gráfico horizontal temporariamente
                temp_h_plot = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                self.fig_h1.savefig(temp_h_plot.name, dpi=150, bbox_inches='tight')
                pdf_data['horizontal_plot'] = temp_h_plot.name
            
            if self.v_angles is not None:
                v_angles, v_vals = resample_vertical(self.v_angles, self.v_vals, self.norm_mode_var.get())
                pdf_data['hpbw_v'] = f"{hpbw_deg(v_angles, v_vals):.2f}"
                
                pdf_data['vertical_data'] = {
                    'angles': v_angles,
                    'values': v_vals
                }
                
                # Salvar gráfico vertical temporariamente
                temp_v_plot = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                self.fig_v1.savefig(temp_v_plot.name, dpi=150, bbox_inches='tight')
                pdf_data['vertical_plot'] = temp_v_plot.name
            
            # Pedir local para salvar
            file_path = filedialog.asksaveasfilename(
                defaultextension=".pdf",
                filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
                title="Salvar relatório PDF"
            )
            
            if not file_path:
                # Limpar arquivos temporários
                if 'horizontal_plot' in pdf_data:
                    os.unlink(pdf_data['horizontal_plot'])
                if 'vertical_plot' in pdf_data:
                    os.unlink(pdf_data['vertical_plot'])
                return
                
            # Gerar PDF
            export_to_pdf(file_path, pdf_data)
            
            # Limpar arquivos temporários
            if 'horizontal_plot' in pdf_data:
                os.unlink(pdf_data['horizontal_plot'])
            if 'vertical_plot' in pdf_data:
                os.unlink(pdf_data['vertical_plot'])
            
            self._set_status(f"Relatório PDF exportado: {file_path}")
            
        except Exception as e:
            messagebox.showerror("Erro ao exportar PDF", str(e))

    def _plot_vertical_file(self, angles: np.ndarray, values: np.ndarray):
        self.ax_v1.cla()
        self.ax_v1.set_title("Vertical (VRP) — Planar")
        self.ax_v1.set_xlabel("Theta [deg]")
        self.ax_v1.set_ylabel("E/Emax (linear)")
        self.ax_v1.grid(True, alpha=0.3)
        self.ax_v1.plot(angles, values, linewidth=1.2, color='blue')
        self.ax_v1.set_xlim([-90, 90])
        self.canvas_v1.draw()
        
        # Atualizar tabela
        self._update_vertical_table(angles, values)

    def _plot_horizontal_file(self, angles: np.ndarray, values: np.ndarray):
        self.ax_h1.cla()
        self.ax_h1 = self.fig_h1.add_subplot(111, projection="polar")
        self.ax_h1.set_title("Horizontal (HRP) — Polar")
        self.ax_h1.grid(True, alpha=0.3)
        ang_wrapped = (angles + 360.0) % 360.0
        theta = np.deg2rad(ang_wrapped)
        self.ax_h1.plot(theta, values, linewidth=1.1, color='red')
        self.ax_h1.set_theta_zero_location('N')
        self.ax_h1.set_theta_direction(-1)
        self.canvas_h1.draw()
        
        # Atualizar tabela
        self._update_horizontal_table(angles, values)

    def _update_vertical_table(self, angles: np.ndarray, values: np.ndarray):
        """Atualiza tabela de dados vertical"""
        self.v_table.delete("1.0", tk.END)
        
        # Mostrar amostras reduzidas para caber na tabela
        step = max(1, len(angles) // 15)  # Mostrar ~15 amostras
        self.v_table.insert(tk.END, "Ângulo [°]\tValor Linear\tAtenuação [dB]\n")
        self.v_table.insert(tk.END, "--------------------------------------------------\n")
        
        for i in range(0, len(angles), step):
            ang = angles[i]
            val = values[i]
            val_db = 20 * math.log10(max(val, 1e-10))
            self.v_table.insert(tk.END, f"{ang:7.1f}\t{val:10.4f}\t{val_db:12.2f}\n")

    def _update_horizontal_table(self, angles: np.ndarray, values: np.ndarray):
        """Atualiza tabela de dados horizontal"""
        self.h_table.delete("1.0", tk.END)
        
        # Mostrar amostras reduzidas para caber na tabela
        step = max(1, len(angles) // 15)  # Mostrar ~15 amostras
        self.h_table.insert(tk.END, "Ângulo [°]\tValor Linear\tAtenuação [dB]\n")
        self.h_table.insert(tk.END, "--------------------------------------------------\n")
        
        for i in range(0, len(angles), step):
            ang = angles[i]
            val = values[i]
            val_db = 20 * math.log10(max(val, 1e-10))
            self.h_table.insert(tk.END, f"{ang:7.0f}\t{val:10.4f}\t{val_db:12.2f}\n")

    # ==================== ABA 2 — COMPOSIÇÃO VERTICAL ==================== #
    def _build_tab_vertical(self):
        # Frame principal
        main_frame = ctk.CTkFrame(self.tab_vert)
        main_frame.pack(fill=ctk.BOTH, expand=True, padx=8, pady=8)
        
        # Frame de entrada à esquerda
        input_frame = ctk.CTkFrame(main_frame)
        input_frame.pack(side=ctk.LEFT, fill=ctk.Y, padx=(0, 8), pady=8)
        
        # Frame do gráfico à direita
        plot_frame = ctk.CTkFrame(main_frame)
        plot_frame.pack(side=ctk.RIGHT, fill=ctk.BOTH, expand=True, padx=8, pady=8)

        # Título
        ctk.CTkLabel(input_frame, text="Parâmetros do Array Vertical", 
                    font=ctk.CTkFont(weight="bold", size=16)).pack(pady=(8, 15))

        # Validação para campos numéricos
        vcmd_float = (self.register(validate_float), '%P')
        vcmd_int = (self.register(validate_int), '%P')

        # Parâmetros organizados verticalmente
        self.vert_N      = tk.StringVar(value="4")
        self.vert_freq   = tk.StringVar(value="0.9")
        self.vert_funit  = tk.StringVar(value="GHz")
        self.vert_beta   = tk.StringVar(value="0.0")
        self.vert_level  = tk.StringVar(value="1.0")
        self.vert_space  = tk.StringVar(value="0.5")
        self.vert_norm   = tk.StringVar(value="max")

        # Parâmetros de exportação
        self.vert_desc   = tk.StringVar(value="Array Vertical")
        self.vert_gain   = tk.StringVar(value="0.0")
        self.vert_num_antennas = tk.StringVar(value="4")

        def create_param_row(parent, label, variable, values=None, width=120, validate=None):
            row = ctk.CTkFrame(parent)
            row.pack(fill=ctk.X, padx=8, pady=6)
            ctk.CTkLabel(row, text=label, width=120).pack(side=ctk.LEFT)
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
        
        freq_row = ctk.CTkFrame(input_frame)
        freq_row.pack(fill=ctk.X, padx=8, pady=6)
        ctk.CTkLabel(freq_row, text="Frequência:", width=120).pack(side=ctk.LEFT)
        ctk.CTkEntry(freq_row, textvariable=self.vert_freq, width=80, validate="key", 
                    validatecommand=vcmd_float).pack(side=ctk.LEFT, padx=(8, 4))
        ctk.CTkOptionMenu(freq_row, variable=self.vert_funit, values=["Hz","kHz","MHz","GHz"], width=70).pack(side=ctk.LEFT)
        
        create_param_row(input_frame, "β [deg/elem]:", self.vert_beta, validate="float")
        create_param_row(input_frame, "Nível (amp.):", self.vert_level, validate="float")
        create_param_row(input_frame, "Esp. d [m]:", self.vert_space, validate="float")
        create_param_row(input_frame, "Normalizar:", self.vert_norm, ["none","max","rms"])

        # Seção de exportação
        export_frame = ctk.CTkFrame(input_frame)
        export_frame.pack(fill=ctk.X, padx=8, pady=12)
        ctk.CTkLabel(export_frame, text="Exportação", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        
        create_param_row(export_frame, "Descrição:", self.vert_desc)
        create_param_row(export_frame, "Ganho [dB]:", self.vert_gain, validate="float")
        create_param_row(export_frame, "Nº Antenas:", self.vert_num_antennas, validate="int")

        # Botões de ação
        btn_frame = ctk.CTkFrame(input_frame)
        btn_frame.pack(fill=ctk.X, padx=8, pady=12)
        
        ctk.CTkButton(btn_frame, text="Calcular VRP", command=self.compute_vertical_array, 
                     fg_color="#2b5b84", hover_color="#1e4161", height=35).pack(side=ctk.TOP, fill=ctk.X, pady=2)
        
        export_btn_frame = ctk.CTkFrame(btn_frame)
        export_btn_frame.pack(fill=ctk.X, pady=2)
        ctk.CTkButton(export_btn_frame, text="Export .PAT", command=self.export_vertical_array_pat, 
                     fg_color="#22aa66", hover_color="#1a7a4d", width=100, height=30).pack(side=ctk.LEFT, padx=2)
        ctk.CTkButton(export_btn_frame, text="Export .PRN", command=self.export_vertical_array_prn, 
                     fg_color="#aa6622", hover_color="#7a4a1a", width=100, height=30).pack(side=ctk.LEFT, padx=2)
        ctk.CTkButton(export_btn_frame, text="Export PDF", command=self.export_vertical_pdf, 
                     fg_color="#aa2222", hover_color="#7a1a1a", width=100, height=30).pack(side=ctk.LEFT, padx=2)

        # Métricas
        metrics_frame = ctk.CTkFrame(input_frame)
        metrics_frame.pack(fill=ctk.X, padx=8, pady=8)
        ctk.CTkLabel(metrics_frame, text="Métricas do Array", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        
        self.vert_peak = tk.StringVar(value="Pico: —")
        self.vert_hpbw = tk.StringVar(value="HPBW: —")
        self.vert_d2d  = tk.StringVar(value="D₂D: —")
        self.vert_fb   = tk.StringVar(value="F/B: —")
        
        ctk.CTkLabel(metrics_frame, textvariable=self.vert_peak, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.vert_hpbw, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.vert_d2d, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.vert_fb, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)

        # Plot
        plot_container = ctk.CTkFrame(plot_frame)
        plot_container.pack(fill=ctk.BOTH, expand=True, padx=8, pady=8)
        
        ctk.CTkLabel(plot_container, text="VRP Composto - Array Vertical", 
                    font=ctk.CTkFont(weight="bold", size=14)).pack(pady=5)
        
        self.fig_v2 = Figure(figsize=(8, 6), dpi=100)
        self.ax_v2  = self.fig_v2.add_subplot(111)
        self.ax_v2.set_title("VRP Composto - Array Vertical")
        self.ax_v2.set_xlabel("Theta [deg]")
        self.ax_v2.set_ylabel("E/Emax (linear)")
        self.ax_v2.grid(True, alpha=0.3)
        self.canvas_v2 = FigureCanvasTkAgg(self.fig_v2, master=plot_container)
        self.canvas_v2.get_tk_widget().pack(fill=ctk.BOTH, expand=True, padx=8, pady=8)

        # buffers de resultado
        self.vert_angles = None
        self.vert_values = None

    def _freq_to_hz(self, val: float, unit: str) -> float:
        unit = unit.lower()
        if unit == "hz":  return val
        if unit == "khz": return val * 1e3
        if unit == "mhz": return val * 1e6
        if unit == "ghz": return val * 1e9
        return val

    def _get_float_value(self, var: tk.StringVar, default: float = 0.0) -> float:
        """Obtém valor float de StringVar com tratamento de erro"""
        try:
            return float(var.get())
        except (ValueError, tk.TclError):
            return default

    def _get_int_value(self, var: tk.StringVar, default: int = 0) -> int:
        """Obtém valor int de StringVar com tratamento de erro"""
        try:
            return int(var.get())
        except (ValueError, tk.TclError):
            return default

    def compute_vertical_array(self):
        if self.v_angles is None or self.v_vals is None:
            messagebox.showwarning("Dados faltando", "Carregue o VRP na aba Arquivo antes.")
            return
        try:
            # Reamostra o elemento (VRP) na grade alvo
            base_angles, base_vals = resample_vertical(self.v_angles, self.v_vals, norm=self.vert_norm.get())

            # Parâmetros com tratamento de erro
            N   = self._get_int_value(self.vert_N, 4)
            freq_val = self._get_float_value(self.vert_freq, 0.9)
            f_hz = self._freq_to_hz(freq_val, self.vert_funit.get())
            lam = C0 / max(f_hz, 1.0)
            k   = 2.0 * math.pi / lam
            beta = math.radians(self._get_float_value(self.vert_beta, 0.0))
            d    = self._get_float_value(self.vert_space, 0.5)
            w    = self._get_float_value(self.vert_level, 1.0)

            # Array factor: AF(θ) = Σ_{n=0..N-1} w·e^{j·n (k d sinθ + β)}
            th_rad = np.deg2rad(base_angles)
            psi = k * d * np.sin(th_rad) + beta
            n = np.arange(N, dtype=float).reshape(-1,1)    # (N,1)
            af = np.sum(w * np.exp(1j * (n * psi)), axis=0)  # (len(theta),)
            af_mag = np.abs(af)

            # Composição com padrão do elemento
            E_comp = base_vals * af_mag
            if np.max(E_comp) > 0:
                E_comp = E_comp / np.max(E_comp)

            # Métricas
            peak = float(np.max(E_comp))
            hpbw = hpbw_deg(base_angles, E_comp)
            d2d  = directivity_2d_cut(base_angles, E_comp, span_deg=180.0)
            d2d_db = 10.0 * math.log10(d2d) if d2d > 0 else float("nan")
            fb_ratio = calculate_front_to_back(base_angles, E_comp)

            # Plot
            self.ax_v2.cla()
            self.ax_v2.set_title("VRP Composto - Array Vertical")
            self.ax_v2.set_xlabel("Theta [deg]")
            self.ax_v2.set_ylabel("E/Emax (linear)")
            self.ax_v2.grid(True, alpha=0.3)
            self.ax_v2.plot(base_angles, E_comp, linewidth=1.5, color='blue')
            self.ax_v2.set_xlim([-90, 90])
            self.ax_v2.set_ylim([0, 1.1])
            self.canvas_v2.draw()

            # Atualiza labels e buffers
            self.vert_peak.set(f"Pico: {peak:.3f}")
            self.vert_hpbw.set(f"HPBW: {hpbw:.2f}°" if math.isfinite(hpbw) else "HPBW: —")
            d2d_text = f"D₂D: {d2d:.3f} ({d2d_db:.2f} dB)" if math.isfinite(d2d) else "D₂D: —"
            self.vert_d2d.set(d2d_text)
            fb_text = f"F/B: {fb_ratio:.2f} dB" if math.isfinite(fb_ratio) else "F/B: —"
            self.vert_fb.set(fb_text)
            self.vert_angles = base_angles
            self.vert_values = E_comp

        except Exception as e:
            messagebox.showerror("Erro (Vertical)", str(e))

    def export_vertical_array_pat(self):
        if self.vert_angles is None or self.vert_values is None:
            messagebox.showwarning("Nada para exportar", "Execute o cálculo da composição vertical primeiro.")
            return
        base = self.base_name_var.get().strip() or "xxx"
        out_dir = self.output_dir or os.getcwd()
        
        description = self.vert_desc.get() or f"{base}_VRP_composto"
        gain = self._get_float_value(self.vert_gain, 0.0)
        num_antennas = self._get_int_value(self.vert_num_antennas, 4)
        
        path_v = os.path.join(out_dir, f"{base}_VRP_composto.pat")
        write_pat_vertical_new_format(path_v, description, gain, num_antennas, 
                                    self.vert_angles, self.vert_values)
        self._set_status(f"VRP composto .PAT exportado: {path_v}")

    def export_vertical_array_prn(self):
        if self.vert_angles is None or self.vert_values is None:
            messagebox.showwarning("Nada para exportar", "Execute o cálculo da composição vertical primeiro.")
            return
            
        if self.h_angles is None or self.h_vals is None:
            messagebox.showwarning("Dados incompletos", "Para exportar .PRN é necessário ter o HRP carregado na aba Arquivo.")
            return
            
        try:
            # Coletar metadados
            name = self.prn_name.get().strip() or "ANTENA_FM"
            make = self.prn_make.get().strip() or "RFS"
            freq = float(self.prn_freq.get() or "99.50")
            freq_unit = self.prn_freq_unit.get()
            gain = float(self.prn_gain.get() or "2.77")
            h_width = float(self.prn_h_width.get() or "65.0")
            v_width = float(self.prn_v_width.get() or "45.0")
            fb_ratio = float(self.prn_fb_ratio.get() or "25.0")
            
            # Reamostrar dados horizontais (usando dados da aba Arquivo)
            h_angles, h_vals = resample_horizontal(self.h_angles, self.h_vals, self.norm_mode_var.get())
            
            # Pedir local para salvar
            file_path = filedialog.asksaveasfilename(
                defaultextension=".prn",
                filetypes=[("PRN files", "*.prn"), ("All files", "*.*")],
                title="Salvar arquivo .PRN"
            )
            
            if not file_path:
                return
                
            # Escrever arquivo
            write_prn_file(file_path, name, make, freq, freq_unit, h_width, v_width, 
                          fb_ratio, gain, h_angles, h_vals, self.vert_angles, self.vert_values)
            
            self._set_status(f"Arquivo .PRN exportado: {file_path}")
            
        except Exception as e:
            messagebox.showerror("Erro ao exportar .PRN", str(e))

    def export_vertical_pdf(self):
        """Exporta relatório PDF para array vertical"""
        if self.vert_angles is None or self.vert_values is None:
            messagebox.showwarning("Nada para exportar", "Execute o cálculo da composição vertical primeiro.")
            return
            
        try:
            # Preparar dados para PDF
            pdf_data = {}
            
            # Metadados básicos
            pdf_data['name'] = self.prn_name.get().strip()
            pdf_data['make'] = self.prn_make.get().strip()
            pdf_data['frequency'] = self.prn_freq.get().strip()
            pdf_data['frequency_unit'] = self.prn_freq_unit.get()
            pdf_data['gain'] = self.vert_gain.get().strip()
            
            # Parâmetros do array
            pdf_data['array_params'] = {
                'num_elements': self.vert_N.get(),
                'spacing': self.vert_space.get(),
                'beta': self.vert_beta.get(),
                'amplitude': self.vert_level.get()
            }
            
            # Métricas calculadas
            hpbw = hpbw_deg(self.vert_angles, self.vert_values)
            d2d = directivity_2d_cut(self.vert_angles, self.vert_values, 180.0)
            d2d_db = 10.0 * math.log10(d2d) if d2d > 0 else 0
            fb_ratio = calculate_front_to_back(self.vert_angles, self.vert_values)
            
            pdf_data['h_width'] = f"{hpbw:.2f}"
            pdf_data['v_width'] = f"{hpbw:.2f}"
            pdf_data['front_to_back'] = f"{fb_ratio:.2f}"
            pdf_data['directivity'] = f"{d2d_db:.2f}"
            pdf_data['hpbw_v'] = f"{hpbw:.2f}"
            
            pdf_data['vertical_data'] = {
                'angles': self.vert_angles,
                'values': self.vert_values
            }
            
            # Salvar gráfico vertical temporariamente
            temp_v_plot = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            self.fig_v2.savefig(temp_v_plot.name, dpi=150, bbox_inches='tight')
            pdf_data['vertical_plot'] = temp_v_plot.name
            
            # Se disponível, adicionar horizontal também
            if self.h_angles is not None:
                h_angles, h_vals = resample_horizontal(self.h_angles, self.h_vals, self.norm_mode_var.get())
                pdf_data['horizontal_data'] = {
                    'angles': h_angles,
                    'values': h_vals
                }
                
                # Salvar gráfico horizontal temporariamente
                temp_h_plot = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                self.fig_h1.savefig(temp_h_plot.name, dpi=150, bbox_inches='tight')
                pdf_data['horizontal_plot'] = temp_h_plot.name
            
            # Pedir local para salvar
            file_path = filedialog.asksaveasfilename(
                defaultextension=".pdf",
                filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
                title="Salvar relatório PDF - Array Vertical"
            )
            
            if not file_path:
                # Limpar arquivos temporários
                if 'vertical_plot' in pdf_data:
                    os.unlink(pdf_data['vertical_plot'])
                if 'horizontal_plot' in pdf_data:
                    os.unlink(pdf_data['horizontal_plot'])
                return
                
            # Gerar PDF
            export_to_pdf(file_path, pdf_data)
            
            # Limpar arquivos temporários
            if 'vertical_plot' in pdf_data:
                os.unlink(pdf_data['vertical_plot'])
            if 'horizontal_plot' in pdf_data:
                os.unlink(pdf_data['horizontal_plot'])
            
            self._set_status(f"Relatório PDF (Vertical) exportado: {file_path}")
            
        except Exception as e:
            messagebox.showerror("Erro ao exportar PDF", str(e))

    # ==================== ABA 3 — COMPOSIÇÃO HORIZONTAL ==================== #
    def _build_tab_horizontal(self):
        # Frame principal
        main_frame = ctk.CTkFrame(self.tab_horz)
        main_frame.pack(fill=ctk.BOTH, expand=True, padx=8, pady=8)
        
        # Frame de entrada à esquerda
        input_frame = ctk.CTkFrame(main_frame)
        input_frame.pack(side=ctk.LEFT, fill=ctk.Y, padx=(0, 8), pady=8)
        
        # Frame do gráfico à direita
        plot_frame = ctk.CTkFrame(main_frame)
        plot_frame.pack(side=ctk.RIGHT, fill=ctk.BOTH, expand=True, padx=8, pady=8)

        # Título
        ctk.CTkLabel(input_frame, text="Parâmetros do Array Horizontal", 
                    font=ctk.CTkFont(weight="bold", size=16)).pack(pady=(8, 15))

        # Validação para campos numéricos
        vcmd_float = (self.register(validate_float), '%P')
        vcmd_int = (self.register(validate_int), '%P')

        # Parâmetros organizados verticalmente
        self.horz_N       = tk.StringVar(value="4")
        self.horz_beta    = tk.StringVar(value="0.0")
        self.horz_level   = tk.StringVar(value="1.0")
        self.horz_spacing = tk.StringVar(value="2.0")
        self.horz_stepdeg = tk.StringVar(value="90.0")
        self.horz_freq    = tk.StringVar(value="0.9")
        self.horz_funit   = tk.StringVar(value="GHz")
        self.horz_norm    = tk.StringVar(value="max")

        # Parâmetros de exportação
        self.horz_desc   = tk.StringVar(value="Array Horizontal")
        self.horz_gain   = tk.StringVar(value="0.0")
        self.horz_num_antennas = tk.StringVar(value="4")

        def create_param_row(parent, label, variable, values=None, width=120, validate=None):
            row = ctk.CTkFrame(parent)
            row.pack(fill=ctk.X, padx=8, pady=6)
            ctk.CTkLabel(row, text=label, width=120).pack(side=ctk.LEFT)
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
        
        freq_row = ctk.CTkFrame(input_frame)
        freq_row.pack(fill=ctk.X, padx=8, pady=6)
        ctk.CTkLabel(freq_row, text="Frequência:", width=120).pack(side=ctk.LEFT)
        ctk.CTkEntry(freq_row, textvariable=self.horz_freq, width=80, validate="key", 
                    validatecommand=vcmd_float).pack(side=ctk.LEFT, padx=(8, 4))
        ctk.CTkOptionMenu(freq_row, variable=self.horz_funit, values=["Hz","kHz","MHz","GHz"], width=70).pack(side=ctk.LEFT)
        
        create_param_row(input_frame, "β [deg/painel]:", self.horz_beta, validate="float")
        create_param_row(input_frame, "Nível (amp.):", self.horz_level, validate="float")
        create_param_row(input_frame, "Esp. s [m]:", self.horz_spacing, validate="float")
        create_param_row(input_frame, "Δφ [deg]:", self.horz_stepdeg, validate="float")
        create_param_row(input_frame, "Normalizar:", self.horz_norm, ["none","max","rms"])

        # Seção de exportação
        export_frame = ctk.CTkFrame(input_frame)
        export_frame.pack(fill=ctk.X, padx=8, pady=12)
        ctk.CTkLabel(export_frame, text="Exportação", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        
        create_param_row(export_frame, "Descrição:", self.horz_desc)
        create_param_row(export_frame, "Ganho [dB]:", self.horz_gain, validate="float")
        create_param_row(export_frame, "Nº Antenas:", self.horz_num_antennas, validate="int")

        # Botões de ação
        btn_frame = ctk.CTkFrame(input_frame)
        btn_frame.pack(fill=ctk.X, padx=8, pady=12)
        
        ctk.CTkButton(btn_frame, text="Calcular HRP", command=self.compute_horizontal_panels, 
                     fg_color="#2b5b84", hover_color="#1e4161", height=35).pack(side=ctk.TOP, fill=ctk.X, pady=2)
        
        export_btn_frame = ctk.CTkFrame(btn_frame)
        export_btn_frame.pack(fill=ctk.X, pady=2)
        ctk.CTkButton(export_btn_frame, text="Export .PAT", command=self.export_horizontal_array_pat, 
                     fg_color="#22aa66", hover_color="#1a7a4d", width=100, height=30).pack(side=ctk.LEFT, padx=2)
        ctk.CTkButton(export_btn_frame, text="Export .PRN", command=self.export_horizontal_array_prn, 
                     fg_color="#aa6622", hover_color="#7a4a1a", width=100, height=30).pack(side=ctk.LEFT, padx=2)
        ctk.CTkButton(export_btn_frame, text="Export PDF", command=self.export_horizontal_pdf, 
                     fg_color="#aa2222", hover_color="#7a1a1a", width=100, height=30).pack(side=ctk.LEFT, padx=2)

        # Métricas
        metrics_frame = ctk.CTkFrame(input_frame)
        metrics_frame.pack(fill=ctk.X, padx=8, pady=8)
        ctk.CTkLabel(metrics_frame, text="Métricas do Array", font=ctk.CTkFont(weight="bold")).pack(pady=(4, 8))
        
        self.horz_peak = tk.StringVar(value="Pico: —")
        self.horz_hpbw = tk.StringVar(value="HPBW: —")
        self.horz_d2d  = tk.StringVar(value="D₂D: —")
        self.horz_fb   = tk.StringVar(value="F/B: —")
        self.horz_ripple = tk.StringVar(value="Ripple: —")
        
        ctk.CTkLabel(metrics_frame, textvariable=self.horz_peak, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.horz_hpbw, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.horz_d2d, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.horz_fb, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)
        ctk.CTkLabel(metrics_frame, textvariable=self.horz_ripple, font=ctk.CTkFont(size=12)).pack(anchor="w", pady=2)

        # Plot - EM POLAR
        plot_container = ctk.CTkFrame(plot_frame)
        plot_container.pack(fill=ctk.BOTH, expand=True, padx=8, pady=8)
        
        ctk.CTkLabel(plot_container, text="HRP Composto - Array Horizontal", 
                    font=ctk.CTkFont(weight="bold", size=14)).pack(pady=5)
        
        self.fig_h2 = Figure(figsize=(8, 6), dpi=100)
        self.ax_h2  = self.fig_h2.add_subplot(111, projection='polar')
        self.ax_h2.set_title("HRP Composto - Array Horizontal", pad=20)
        self.ax_h2.grid(True, alpha=0.3)
        self.canvas_h2 = FigureCanvasTkAgg(self.fig_h2, master=plot_container)
        self.canvas_h2.get_tk_widget().pack(fill=ctk.BOTH, expand=True, padx=8, pady=8)

        # buffers
        self.horz_angles = None
        self.horz_values = None

    def compute_horizontal_panels(self):
        if self.h_angles is None or self.h_vals is None:
            messagebox.showwarning("Dados faltando", "Carregue o HRP na aba Arquivo antes.")
            return
        try:
            # Reamostra o elemento (HRP) na grade alvo
            base_angles, base_vals = resample_horizontal(self.h_angles, self.h_vals, norm=self.horz_norm.get())

            # Parâmetros com tratamento de erro
            N   = self._get_int_value(self.horz_N, 4)
            beta_deg = self._get_float_value(self.horz_beta, 0.0)
            w    = self._get_float_value(self.horz_level, 1.0)
            s    = self._get_float_value(self.horz_spacing, 2.0)
            dphi_deg = self._get_float_value(self.horz_stepdeg, 90.0)

            f_hz = self._freq_to_hz(self._get_float_value(self.horz_freq, 0.9), self.horz_funit.get())
            lam = C0 / max(f_hz, 1.0)
            k   = 2.0 * math.pi / lam

            # CÁLCULO CORRETO: Posições dos painéis em um polígono regular no plano horizontal
            alpha_m_deg = np.arange(N) * dphi_deg
            alpha_m_rad = np.deg2rad(alpha_m_deg)
            
            # Raio do polígono para que a distância entre painéis adjacentes seja s
            if N > 1:
                R = s / (2 * np.sin(np.pi / N))
            else:
                R = 0

            # Inicializar o campo composto
            E_comp = np.zeros(len(base_angles), dtype=complex)

            # Para cada ângulo de observação phi (azimute)
            phi_rad = np.deg2rad(base_angles)
            
            for i in range(len(base_angles)):
                phi = phi_rad[i]
                E_total = 0.0 + 0.0j
                
                # Para cada painel no array
                for m in range(N):
                    # Posição do painel m
                    x_m = R * np.cos(alpha_m_rad[m])
                    y_m = R * np.sin(alpha_m_rad[m])
                    
                    # Vetor de direção de observação
                    u_x = np.cos(phi)
                    u_y = np.sin(phi)
                    
                    # Diferença de caminho para o painel m
                    delta_r = x_m * u_x + y_m * u_y
                    
                    # Fase devido à diferença de caminho
                    phase_geom = k * delta_r
                    
                    # Fase progressiva (excitação)
                    phase_excit = np.deg2rad(m * beta_deg)
                    
                    # Ângulo relativo entre a direção de observação e a orientação do painel
                    rel_angle_deg = (base_angles[i] - alpha_m_deg[m]) % 360
                    if rel_angle_deg > 180:
                        rel_angle_deg -= 360
                    
                    # Diagrama do elemento na direção relativa
                    E_elem = np.interp(rel_angle_deg, base_angles, base_vals)
                    
                    # Contribuição complexa do painel m
                    E_total += w * E_elem * np.exp(1j * (phase_geom + phase_excit))
                
                E_comp[i] = E_total

            # Tomar magnitude e normalizar
            E_comp_mag = np.abs(E_comp)
            if np.max(E_comp_mag) > 0:
                E_comp_mag = E_comp_mag / np.max(E_comp_mag)

            # Métricas
            peak = float(np.max(E_comp_mag))
            hpbw = hpbw_deg(base_angles, E_comp_mag)
            d2d  = directivity_2d_cut(base_angles, E_comp_mag, span_deg=360.0)
            d2d_db = 10.0 * math.log10(d2d) if d2d > 0 else float("nan")
            fb_ratio = calculate_front_to_back(base_angles, E_comp_mag)
            ripple = calculate_ripple(base_angles, E_comp_mag)

            # Plot POLAR
            self.ax_h2.cla()
            self.ax_h2 = self.fig_h2.add_subplot(111, projection='polar')
            self.ax_h2.set_title("HRP Composto - Array Horizontal", pad=20)
            self.ax_h2.grid(True, alpha=0.3)
            
            # Converter ângulos para radianos e ajustar para plot polar (0° no topo)
            theta_plot = np.deg2rad(base_angles)
            theta_plot = (theta_plot + np.pi/2) % (2*np.pi)
            
            self.ax_h2.plot(theta_plot, E_comp_mag, linewidth=1.5, color='red')
            self.ax_h2.set_theta_zero_location('N')
            self.ax_h2.set_theta_direction(-1)
            self.canvas_h2.draw()

            # Atualiza labels e buffers
            self.horz_peak.set(f"Pico: {peak:.3f}")
            self.horz_hpbw.set(f"HPBW: {hpbw:.2f}°" if math.isfinite(hpbw) else "HPBW: —")
            d2d_text = f"D₂D: {d2d:.3f} ({d2d_db:.2f} dB)" if math.isfinite(d2d) else "D₂D: —"
            self.horz_d2d.set(d2d_text)
            fb_text = f"F/B: {fb_ratio:.2f} dB" if math.isfinite(fb_ratio) else "F/B: —"
            self.horz_fb.set(fb_text)
            ripple_text = f"Ripple: {ripple:.2f} dB" if math.isfinite(ripple) else "Ripple: —"
            self.horz_ripple.set(ripple_text)
            self.horz_angles = base_angles
            self.horz_values = E_comp_mag

        except Exception as e:
            messagebox.showerror("Erro (Horizontal)", str(e))

    def export_horizontal_array_pat(self):
        if self.horz_angles is None or self.horz_values is None:
            messagebox.showwarning("Nada para exportar", "Execute o cálculo da composição horizontal primeiro.")
            return
        base = self.base_name_var.get().strip() or "xxx"
        out_dir = self.output_dir or os.getcwd()
        
        description = self.horz_desc.get() or f"{base}_HRP_composto"
        gain = self._get_float_value(self.horz_gain, 0.0)
        num_antennas = self._get_int_value(self.horz_num_antennas, 4)
        
        path_h = os.path.join(out_dir, f"{base}_HRP_composto.pat")
        write_pat_horizontal_new_format(path_h, description, gain, num_antennas,
                                      self.horz_angles, self.horz_values)
        self._set_status(f"HRP composto .PAT exportado: {path_h}")

    def export_horizontal_array_prn(self):
        if self.horz_angles is None or self.horz_values is None:
            messagebox.showwarning("Nada para exportar", "Execute o cálculo da composição horizontal primeiro.")
            return
            
        if self.v_angles is None or self.v_vals is None:
            messagebox.showwarning("Dados incompletos", "Para exportar .PRN é necessário ter o VRP carregado na aba Arquivo.")
            return
            
        try:
            # Coletar metadados
            name = self.prn_name.get().strip() or "ANTENA_FM"
            make = self.prn_make.get().strip() or "RFS"
            freq = float(self.prn_freq.get() or "99.50")
            freq_unit = self.prn_freq_unit.get()
            gain = float(self.prn_gain.get() or "2.77")
            h_width = float(self.prn_h_width.get() or "65.0")
            v_width = float(self.prn_v_width.get() or "45.0")
            fb_ratio = float(self.prn_fb_ratio.get() or "25.0")
            
            # Reamostrar dados verticais (usando dados da aba Arquivo)
            v_angles, v_vals = resample_vertical(self.v_angles, self.v_vals, self.norm_mode_var.get())
            
            # Pedir local para salvar
            file_path = filedialog.asksaveasfilename(
                defaultextension=".prn",
                filetypes=[("PRN files", "*.prn"), ("All files", "*.*")],
                title="Salvar arquivo .PRN"
            )
            
            if not file_path:
                return
                
            # Escrever arquivo
            write_prn_file(file_path, name, make, freq, freq_unit, h_width, v_width, 
                          fb_ratio, gain, self.horz_angles, self.horz_values, v_angles, v_vals)
            
            self._set_status(f"Arquivo .PRN exportado: {file_path}")
            
        except Exception as e:
            messagebox.showerror("Erro ao exportar .PRN", str(e))

    def export_horizontal_pdf(self):
        """Exporta relatório PDF para array horizontal"""
        if self.horz_angles is None or self.horz_values is None:
            messagebox.showwarning("Nada para exportar", "Execute o cálculo da composição horizontal primeiro.")
            return
            
        try:
            # Preparar dados para PDF
            pdf_data = {}
            
            # Metadados básicos
            pdf_data['name'] = self.prn_name.get().strip()
            pdf_data['make'] = self.prn_make.get().strip()
            pdf_data['frequency'] = self.prn_freq.get().strip()
            pdf_data['frequency_unit'] = self.prn_freq_unit.get()
            pdf_data['gain'] = self.horz_gain.get().strip()
            
            # Parâmetros do array
            pdf_data['array_params'] = {
                'num_elements': self.horz_N.get(),
                'spacing': self.horz_spacing.get(),
                'beta': self.horz_beta.get(),
                'amplitude': self.horz_level.get()
            }
            
            # Métricas calculadas
            hpbw = hpbw_deg(self.horz_angles, self.horz_values)
            d2d = directivity_2d_cut(self.horz_angles, self.horz_values, 360.0)
            d2d_db = 10.0 * math.log10(d2d) if d2d > 0 else 0
            fb_ratio = calculate_front_to_back(self.horz_angles, self.horz_values)
            ripple = calculate_ripple(self.horz_angles, self.horz_values)
            
            pdf_data['h_width'] = f"{hpbw:.2f}"
            pdf_data['v_width'] = f"{hpbw:.2f}"
            pdf_data['front_to_back'] = f"{fb_ratio:.2f}"
            pdf_data['directivity'] = f"{d2d_db:.2f}"
            pdf_data['ripple'] = f"{ripple:.2f}"
            pdf_data['hpbw_h'] = f"{hpbw:.2f}"
            
            pdf_data['horizontal_data'] = {
                'angles': self.horz_angles,
                'values': self.horz_values
            }
            
            # Salvar gráfico horizontal temporariamente
            temp_h_plot = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            self.fig_h2.savefig(temp_h_plot.name, dpi=150, bbox_inches='tight')
            pdf_data['horizontal_plot'] = temp_h_plot.name
            
            # Se disponível, adicionar vertical também
            if self.v_angles is not None:
                v_angles, v_vals = resample_vertical(self.v_angles, self.v_vals, self.norm_mode_var.get())
                pdf_data['vertical_data'] = {
                    'angles': v_angles,
                    'values': v_vals
                }
                
                # Salvar gráfico vertical temporariamente
                temp_v_plot = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                self.fig_v1.savefig(temp_v_plot.name, dpi=150, bbox_inches='tight')
                pdf_data['vertical_plot'] = temp_v_plot.name
            
            # Pedir local para salvar
            file_path = filedialog.asksaveasfilename(
                defaultextension=".pdf",
                filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
                title="Salvar relatório PDF - Array Horizontal"
            )
            
            if not file_path:
                # Limpar arquivos temporários
                if 'horizontal_plot' in pdf_data:
                    os.unlink(pdf_data['horizontal_plot'])
                if 'vertical_plot' in pdf_data:
                    os.unlink(pdf_data['vertical_plot'])
                return
                
            # Gerar PDF
            export_to_pdf(file_path, pdf_data)
            
            # Limpar arquivos temporários
            if 'horizontal_plot' in pdf_data:
                os.unlink(pdf_data['horizontal_plot'])
            if 'vertical_plot' in pdf_data:
                os.unlink(pdf_data['vertical_plot'])
            
            self._set_status(f"Relatório PDF (Horizontal) exportado: {file_path}")
            
        except Exception as e:
            messagebox.showerror("Erro ao exportar PDF", str(e))

    # ----------------------------- Misc ----------------------------- #
    def _set_status(self, text: str):
        self.status.configure(text=text)

if __name__ == "__main__":
    app = PATConverterApp()
    app.mainloop()