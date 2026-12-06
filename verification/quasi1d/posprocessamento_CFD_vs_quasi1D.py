# -*- coding: utf-8 -*-
"""
VERIFICAÇÃO INTERNA DO SOLVER:
Euler 2D plano vs solução quasi-1D isentrópica
================================================

Versão 2 — média transversal rigorosa por quadratura na seção.

Esta versão substitui a média aritmética de células em uma faixa axial por:
    1) média geométrica de seção:
         <phi>_A(x) = (1/A) ∫_A phi dA
       Para o solver 2D plano, por unidade de profundidade:
         <phi>_A(x) = (1/H) ∫_{-h}^{h} phi(x,y) dy

    2) média ponderada por fluxo de massa:
         <phi>_m(x) =
         [∫_A rho u_n phi dA] / [∫_A rho u_n dA]
       Para a seção normal ao eixo x, u_n = u.

Os valores cell-centered do CFD são interpolados para uma linha transversal
em cada estação x e integrados numericamente pela regra trapezoidal.

A média geométrica de seção é a comparação principal com o modelo quasi-1D.
A média por fluxo de massa é salva como diagnóstico complementar, útil
especialmente para variáveis transportadas pelo escoamento.

Referências conceituais:
- LeVeque, R. J. Finite Volume Methods for Hyperbolic Problems. Cambridge, 2002:
  modelos quasi-1D decorrem da redução dimensional de leis de conservação
  em canais/bocais com área variável.
- Yadigaroglu, G.; Hewitt, G. F. Introduction to Multiphase Flow,
  Springer, 2018, Sec. 1.6.1: média de seção <f> = (1/A)∫_A f dA.
- ANSYS CFD-Post Reference Guide: area average e mass-flow average são
  operadores distintos; mass-flow averaging pondera pelo fluxo de massa.

Autor do pós-processamento: gerado para o TCC do solver de tubeira.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

CAMPO_PATTERN = "*campo_final*.csv"
LINHA_PATTERN = "*linha_y0*.csv"

OUTPUT_DIR = BASE_DIR / "verificacao_quasi1D_media_secao_v2"
OUTPUT_DIR.mkdir(exist_ok=True)

# --------------------- Geometria planar linearizada ---------------------------
# NACA RM E54H25, nozzle de 11°50' incluídos -> semiângulo 5°55'
D_GARGANTA = 6.05 * 0.0254
D_SAIDA = 7.86 * 0.0254
R_GARGANTA = 0.5 * D_GARGANTA
R_SAIDA = 0.5 * D_SAIDA
THETA_DEG = 5.0 + 55.0 / 60.0
THETA = math.radians(THETA_DEG)
L_DIVERGENTE = (R_SAIDA - R_GARGANTA) / math.tan(THETA)

# --------------------------- Gás perfeito -------------------------------------
gamma = 1.4
R = 287.0

# Condição ESTÁTICA imposta na entrada do solver
T_in = 249.76392595291696
P_in = 127334.42173019028
rho_in = 1.7763731956808069
u_in = 317.10559139492193

M_in = u_in / math.sqrt(gamma * R * T_in)

# Grandezas de estagnação equivalentes recuperadas da condição de entrada
Tt = T_in * (1.0 + 0.5 * (gamma - 1.0) * M_in**2)
Pt = P_in * (1.0 + 0.5 * (gamma - 1.0) * M_in**2) ** (gamma / (gamma - 1.0))

# Resolução do pós-processamento
N_1D = 500
N_STATIONS = 120
N_Y = 401

# Para evitar amostrar exatamente sobre a parede, onde não existem centroides.
WALL_INSET = 2.0e-3  # 0.2% da meia-altura

# =============================================================================
# UTILIDADES
# =============================================================================

def find_latest(pattern):
    files = list(BASE_DIR.rglob(pattern))
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo encontrado para padrão: {pattern}")
    return max(files, key=lambda p: p.stat().st_mtime)


def area_mach(M, g=gamma):
    """Relação isentrópica A/A* = f(M)."""
    return (1.0 / M) * (
        (2.0 / (g + 1.0)) *
        (1.0 + 0.5 * (g - 1.0) * M**2)
    ) ** ((g + 1.0) / (2.0 * (g - 1.0)))


def mach_from_area_supersonic(A_ratio):
    """Resolve o ramo supersônico da relação área–Mach."""
    if A_ratio <= 1.0 + 1e-12:
        return 1.0
    return brentq(
        lambda M: area_mach(M) - A_ratio,
        1.0 + 1e-9,
        20.0
    )


def half_height(x):
    return R_GARGANTA + x * math.tan(THETA)


def area_ratio_planar(x):
    """
    Em 2D plano por unidade de profundidade:
        A = H * 1
    logo:
        A/A* = H/H* = h/h*
    """
    return half_height(x) / R_GARGANTA


def quasi1d_solution(x):
    Ar = np.array([area_ratio_planar(float(xi)) for xi in x])
    M = np.array([mach_from_area_supersonic(ai) for ai in Ar])

    fac = 1.0 + 0.5 * (gamma - 1.0) * M**2

    T = Tt / fac
    p = Pt / fac ** (gamma / (gamma - 1.0))
    rho = p / (R * T)
    a = np.sqrt(gamma * R * T)
    V = M * a

    return pd.DataFrame({
        "x": x,
        "A_Astar": Ar,
        "Mach_1D": M,
        "p_1D": p,
        "T_1D": T,
        "rho_1D": rho,
        "V_1D": V,
    })


def normalized_errors(ref, num):
    ref = np.asarray(ref, dtype=float)
    num = np.asarray(num, dtype=float)

    ok = np.isfinite(ref) & np.isfinite(num)
    ref = ref[ok]
    num = num[ok]

    if len(ref) == 0:
        return np.nan, np.nan, np.nan

    diff = num - ref

    e1 = np.sum(np.abs(diff)) / max(np.sum(np.abs(ref)), 1e-300)
    e2 = np.sqrt(
        np.sum(diff**2) /
        max(np.sum(ref**2), 1e-300)
    )

    denom = np.maximum(np.abs(ref), 1e-14)
    einf = np.max(np.abs(diff) / denom)

    return e1, e2, einf


# =============================================================================
# INTERPOLADORES CFD
# =============================================================================

def build_interpolators(df):
    """
    Constrói interpolação linear 2D a partir dos centroides das células.
    Um interpolador nearest é mantido apenas como fallback para poucos pontos
    que caiam fora do casco convexo dos centroides próximo às paredes.
    """
    pts = df[["x", "y"]].to_numpy(float)

    fields = {
        "Mach": "Mach",
        "p": "p",
        "T": "T",
        "rho": "rho",
        "V": "speed",
        "u": "u",
    }

    interps = {}

    for key, col in fields.items():
        if col not in df.columns:
            continue

        vals = df[col].to_numpy(float)
        interps[key] = {
            "linear": LinearNDInterpolator(pts, vals, fill_value=np.nan),
            "nearest": NearestNDInterpolator(pts, vals),
        }

    return interps


def eval_interp(bundle, x, y):
    xx = np.full_like(y, float(x), dtype=float)
    q = np.asarray(bundle["linear"](xx, y), dtype=float)

    bad = ~np.isfinite(q)
    if np.any(bad):
        q[bad] = np.asarray(
            bundle["nearest"](xx[bad], y[bad]),
            dtype=float
        )

    return q


# =============================================================================
# MÉDIAS TRANSVERSAIS
# =============================================================================

def cross_section_averages(interps, x_stations):
    """
    Calcula duas médias em cada seção x = constante.

    (A) Média geométrica/area-weighted:
        phi_A = (1/H) integral(phi dy)

    (B) Média por fluxo de massa:
        phi_m = integral(rho*u*phi dy) / integral(rho*u dy)

    Para geometria 2D plana com profundidade unitária, dA = dy.
    """

    rows = []

    required_for_mass = all(k in interps for k in ("rho", "u"))

    for xc in x_stations:
        h = half_height(float(xc))
        y_lim = h * (1.0 - WALL_INSET)
        y = np.linspace(-y_lim, y_lim, N_Y)

        profiles = {}
        for key, bundle in interps.items():
            profiles[key] = eval_interp(bundle, xc, y)

        H_sampled = y[-1] - y[0]

        row = {
            "x": xc,
            "H": 2.0 * h,
            "H_sampled": H_sampled,
            "A_Astar": area_ratio_planar(float(xc)),
        }

        # Média geométrica da seção
        for key, phi in profiles.items():
            row[f"{key}_area"] = np.trapz(phi, y) / H_sampled

        # Média por fluxo de massa
        if required_for_mass:
            mdot_density = profiles["rho"] * profiles["u"]
            mdot_per_depth = np.trapz(mdot_density, y)

            row["mdot_per_depth"] = mdot_per_depth

            if abs(mdot_per_depth) > 1e-14:
                for key, phi in profiles.items():
                    row[f"{key}_mass"] = (
                        np.trapz(mdot_density * phi, y) /
                        mdot_per_depth
                    )
            else:
                for key in profiles:
                    row[f"{key}_mass"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# LINHA CENTRAL
# =============================================================================

def interpolate_axis(df_line, x_common):
    out = {"x": x_common}

    mapping = {
        "Mach": ["Mach", "M"],
        "p": ["p", "P", "pressure"],
        "T": ["T", "temperature"],
        "rho": ["rho", "density"],
        "V": ["speed", "V", "velocity"],
    }

    for key, choices in mapping.items():
        col = next((c for c in choices if c in df_line.columns), None)
        if col is None:
            continue

        xs = df_line["x"].to_numpy(float)
        ys = df_line[col].to_numpy(float)

        idx = np.argsort(xs)
        out[key] = np.interp(x_common, xs[idx], ys[idx])

    return pd.DataFrame(out)


# =============================================================================
# PLOTS
# =============================================================================

def plot_compare(x, ref, axis, area_avg, mass_avg, ylabel, title, filename):
    plt.figure(figsize=(9, 5.5))

    plt.plot(x, ref, linewidth=2.2, label="Quasi-1D isentrópico")

    if axis is not None:
        plt.plot(x, axis, linewidth=1.6, label="CFD - eixo")

    if area_avg is not None:
        plt.plot(
            x, area_avg, linewidth=1.8,
            label="CFD - média geométrica de seção"
        )

    if mass_avg is not None:
        plt.plot(
            x, mass_avg, linewidth=1.4, linestyle="--",
            label="CFD - média por fluxo de massa"
        )

    plt.xlabel("x [m]")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.30)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=240)
    plt.close()


# =============================================================================
# LEITURA DOS RESULTADOS CFD
# =============================================================================

campo_file = find_latest(CAMPO_PATTERN)
linha_file = find_latest(LINHA_PATTERN)

print(f"Campo final selecionado: {campo_file}")
print(f"Linha central selecionada: {linha_file}")

campo = pd.read_csv(campo_file)
linha = pd.read_csv(linha_file)

for req in ("x", "y", "rho", "u", "p", "T", "Mach"):
    if req not in campo.columns:
        raise ValueError(f"Campo final não contém a coluna obrigatória: {req}")

if "x" not in linha.columns:
    raise ValueError("linha_y0.csv precisa conter coluna 'x'.")

interps = build_interpolators(campo)

# =============================================================================
# SOLUÇÃO QUASI-1D
# =============================================================================

x_1d = np.linspace(0.0, L_DIVERGENTE, N_1D)
q1d = quasi1d_solution(x_1d)
q1d.to_csv(OUTPUT_DIR / "solucao_quasi1D.csv", index=False)

# Gráficos 1D vs A/A*
plots_aa = [
    ("Mach_1D", "Mach", "quasi1D_Mach_vs_A_Astar.png"),
    ("p_1D", "Pressão [Pa]", "quasi1D_p_vs_A_Astar.png"),
    ("T_1D", "Temperatura [K]", "quasi1D_T_vs_A_Astar.png"),
    ("rho_1D", "Densidade [kg/m³]", "quasi1D_rho_vs_A_Astar.png"),
    ("V_1D", "Velocidade [m/s]", "quasi1D_V_vs_A_Astar.png"),
]

for col, ylabel, fname in plots_aa:
    plt.figure(figsize=(8, 5))
    plt.plot(q1d["A_Astar"], q1d[col], linewidth=2.2)
    plt.xlabel(r"$A/A^*$ (2D plano: $H/H^*$)")
    plt.ylabel(ylabel)
    plt.title(f"Solução quasi-1D isentrópica - {ylabel} vs razão de área")
    plt.grid(True, alpha=0.30)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / fname, dpi=240)
    plt.close()

# =============================================================================
# ESTAÇÕES COMUNS
# =============================================================================

x_min = max(0.0, float(linha["x"].min()), float(campo["x"].min()))
x_max = min(
    L_DIVERGENTE,
    float(linha["x"].max()),
    float(campo["x"].max())
)

x_common = np.linspace(x_min, x_max, N_STATIONS)

qcmp = quasi1d_solution(x_common)
axis = interpolate_axis(linha, x_common)
section = cross_section_averages(interps, x_common)

section.to_csv(
    OUTPUT_DIR / "medias_transversais_CFD.csv",
    index=False
)

comparison = pd.DataFrame({
    "x": x_common,
    "A_Astar": qcmp["A_Astar"].to_numpy(),
})

# =============================================================================
# COMPARAÇÕES E ERROS
# =============================================================================

variables = {
    "Mach": ("Mach_1D", "Mach", "Mach", "Mach"),
    "p": ("p_1D", "p", "Pressão [Pa]", "Pressão"),
    "T": ("T_1D", "T", "Temperatura [K]", "Temperatura"),
    "rho": ("rho_1D", "rho", "Densidade [kg/m³]", "Densidade"),
    "V": ("V_1D", "V", "Velocidade [m/s]", "Velocidade"),
}

error_rows = []
exit_rows = []

for var, (refcol, key, ylabel, title) in variables.items():

    ref = qcmp[refcol].to_numpy(float)

    axis_arr = (
        axis[key].to_numpy(float)
        if key in axis.columns else None
    )

    area_col = f"{key}_area"
    mass_col = f"{key}_mass"

    area_arr = (
        section[area_col].to_numpy(float)
        if area_col in section.columns else None
    )

    mass_arr = (
        section[mass_col].to_numpy(float)
        if mass_col in section.columns else None
    )

    comparison[f"{var}_1D"] = ref

    datasets = [
        ("CFD_eixo_vs_1D", "eixo", axis_arr),
        ("CFD_media_area_vs_1D", "media_area", area_arr),
        ("CFD_media_massa_vs_1D", "media_massa", mass_arr),
    ]

    for label, suffix, arr in datasets:
        if arr is None:
            continue

        comparison[f"{var}_{suffix}"] = arr

        e1, e2, einf = normalized_errors(ref, arr)

        error_rows.append({
            "variavel": var,
            "comparacao": label,
            "L1_rel": e1,
            "L2_rel": e2,
            "Linf_rel": einf,
            "erro_saida_rel": (
                abs(arr[-1] - ref[-1]) /
                max(abs(ref[-1]), 1e-300)
            ),
        })

    exit_rows.append({
        "grandeza": var,
        "quasi1D_saida": ref[-1],
        "CFD_eixo_saida": axis_arr[-1] if axis_arr is not None else np.nan,
        "CFD_media_area_saida": area_arr[-1] if area_arr is not None else np.nan,
        "CFD_media_massa_saida": mass_arr[-1] if mass_arr is not None else np.nan,
        "erro_eixo_rel": (
            abs(axis_arr[-1] - ref[-1]) / abs(ref[-1])
            if axis_arr is not None else np.nan
        ),
        "erro_media_area_rel": (
            abs(area_arr[-1] - ref[-1]) / abs(ref[-1])
            if area_arr is not None else np.nan
        ),
        "erro_media_massa_rel": (
            abs(mass_arr[-1] - ref[-1]) / abs(ref[-1])
            if mass_arr is not None else np.nan
        ),
    })

    plot_compare(
        x_common,
        ref,
        axis_arr,
        area_arr,
        mass_arr,
        ylabel,
        f"{title}: CFD 2D plano vs quasi-1D",
        f"{var}_vs_x_comparacao_v2.png"
    )

comparison.to_csv(
    OUTPUT_DIR / "comparacao_CFD_quasi1D_v2.csv",
    index=False
)

errors_df = pd.DataFrame(error_rows)
errors_df.to_csv(
    OUTPUT_DIR / "erros_CFD_quasi1D_v2.csv",
    index=False
)

exit_df = pd.DataFrame(exit_rows)
exit_df.to_csv(
    OUTPUT_DIR / "tabela_saida_quasi1D_CFD_v2.csv",
    index=False
)

# =============================================================================
# CHECAGEM DA VAZÃO MÁSSICA POR UNIDADE DE PROFUNDIDADE
# =============================================================================

if "mdot_per_depth" in section.columns:
    md = section["mdot_per_depth"].to_numpy(float)

    md_mean = np.mean(md)
    md_rel_span = (
        (np.max(md) - np.min(md)) /
        max(abs(md_mean), 1e-300)
    )

    pd.DataFrame([{
        "mdot_per_depth_mean": md_mean,
        "mdot_per_depth_min": np.min(md),
        "mdot_per_depth_max": np.max(md),
        "relative_span": md_rel_span,
    }]).to_csv(
        OUTPUT_DIR / "checagem_mdot_secional.csv",
        index=False
    )

# =============================================================================
# RESUMO
# =============================================================================

print("\n================ RESUMO =================")
print(f"M_in calculado               = {M_in:.8f}")
print(f"Tt                            = {Tt:.6f} K")
print(f"Pt                            = {Pt:.6f} Pa")
print(f"L divergente                  = {L_DIVERGENTE:.9f} m")
print(f"Ae/A* plano                   = {area_ratio_planar(L_DIVERGENTE):.9f}")
print(f"Mach quasi-1D na saída        = {q1d['Mach_1D'].iloc[-1]:.8f}")
print(f"Número de estações            = {N_STATIONS}")
print(f"Pontos de quadratura em y     = {N_Y}")

print("\nTabela de saída:")
print(exit_df.to_string(index=False))

print("\nErros normalizados:")
print(errors_df.to_string(index=False))

print(f"\nResultados salvos em:\n{OUTPUT_DIR}")
