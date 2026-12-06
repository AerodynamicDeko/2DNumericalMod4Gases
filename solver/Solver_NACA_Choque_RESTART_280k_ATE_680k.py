# CONTINUACAO: RESTART DO CAMPO CFD ACUMULADO DE 280.000 ITERACOES.
# O campo CSV salvo ao fim de 280.000 iteracoes (16.996 celulas) e a condicao inicial.
# Nao reconstroi choque quasi-1D nem reinicia o campo uniforme.
# A malha Excel deve ser IDENTICA a da simulacao original; sem fallback.
# MUSCL completo desde a primeira iteracao adicional, CFL fixo conservador.
# Checkpoints periodicos e monitor de posicao da onda no eixo central.
# A posicao 1D nao participa do algoritmo evolutivo, apenas da comparacao.

"""
EXEMPLO COMPLEMENTAR PARA ANEXO DO TCC — CHOQUE INTERNO POR CONTRAPRESSAO.

Modelo: Euler 2D planar; volumes finitos cell-centered; malha triangular,
HLLC com fallback HLL-Davis, reconstrução MUSCL / Venkatakrishnan e RK2.
O código preserva as equações e o núcleo do solver original.

Caso físico: trecho divergente linearizado da NACA RM E54H25, com
p_t=35 psia, T_t=80 degF e M_in=1.001. A contrapressão é DEDUZIDA
através de área-Mach + choque normal + escoamento subsônico a jusante,
para um choque de REFERÊNCIA em x_s/L=0.60.

REINICIO A PARTIR DO CAMPO CFD: o arquivo campo_final.csv contem o
estado calculado nas primeiras 280.000 iteracoes. O campo é mapeado pelos
centroides da MESMA malha, reconstruindo as variaveis conservativas. A
referencia 1D é usada SOMENTE para definir p_back e comparar a posicao. A pressão é imposta desde o início
para permitir a propagação de compressões a partir da saída inicialmente
supersônica. Após estabelecer saída subsônica, o contorno de pressão
corresponde à condição característica usual. As paredes são de slip.

AVISO: o perfil 1D de referência é planar (A/A*=H/H*) e não corresponde
a uma validação quantitativa da tubeira axisimétrica experimental.
"""

import math
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree
import matplotlib.pyplot as plt

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    # Mantém o mesmo algoritmo em ambientes sem Numba; apenas a execução fica
    # muito mais lenta. Isso permite validar e depurar o arquivo antes de
    # instalar a aceleração opcional.
    NUMBA_AVAILABLE = False

    def njit(*decorator_args, **decorator_kwargs):
        if (
            len(decorator_args) == 1
            and callable(decorator_args[0])
            and not decorator_kwargs
        ):
            return decorator_args[0]

        def decorator(function):
            return function

        return decorator

# Referências que orientam as decisões numéricas desta versão:
# - Hirsch (2007), Numerical Computation of Internal and External Flows, v. 1,
#   §§11.4 e recomendações da p. 644 (características, CFL e início robusto).
# - Venkatakrishnan (1995), JCP 118, 120-130, doi:10.1006/jcph.1995.1084
#   (não linearidade dos limitadores e convergência estacionária).
# - Gottlieb, Shu e Tadmor (2001), SIAM Review 43, 89-112,
#   doi:10.1137/S003614450036757X (SSPRK(2,2)).
# - Davis (1988), SIAM J. Sci. Stat. Comput. 9, 445-473,
#   doi:10.1137/0909030 (estimativas de ondas usadas no fallback HLL).

# =============================================================================
# CONFIGURAÇÃO DO CASO
# =============================================================================

# Malha NACA RM E54H25: preferir a nuvem refinada original. Se o arquivo
# não existir, pode-se usar automaticamente uma malha plana didática com a
# MESMA geometria nominal, mas resolução diferente (não é estudo de malha).
# Excel em milímetros com X, Y na primeira e segunda colunas.
EXCEL_PATH = r"pontos_malha_NACA RM E54H25 2.xlsx"
GEOMETRY_SCALE = 1.0e-3
MESH_STUDY_LABEL = "choque_por_contrapressao_anexo"
# No restart e PROIBIDO substituir a planilha original por malha didatica.
GENERATE_FALLBACK_MESH = False  # OBRIGATORIO: reinicio deve usar malha exata.
FALLBACK_AXIAL_N = 71
FALLBACK_TRANSVERSE_N = 31

# Posição de choque APENAS na referência teórica que calcula a contrapressão.
# NÃO é usada na inicialização do campo CFD.
SHOCK_X_OVER_L = 0.60
# None = calcular p_back pela posição acima; número em Pa = sobrepor.
SHOCK_PBACK_OVERRIDE_PA = None

# Geometria linearizada do trecho divergente NACA RM E54H25 (unidades SI).
X_GARGANTA_M = 0.0
DIAMETRO_GARGANTA_M = 6.05 * 0.0254
DIAMETRO_SAIDA_M = 7.86 * 0.0254
RAIO_GARGANTA_M = 0.5 * DIAMETRO_GARGANTA_M
RAIO_SAIDA_M = 0.5 * DIAMETRO_SAIDA_M
SEMIANGULO_DIVERGENTE_GRAUS = 5.0 + 55.0 / 60.0
SEMIANGULO_DIVERGENTE_RAD = math.radians(SEMIANGULO_DIVERGENTE_GRAUS)
COMPRIMENTO_DIVERGENTE_M = (
    (RAIO_SAIDA_M - RAIO_GARGANTA_M) / math.tan(SEMIANGULO_DIVERGENTE_RAD)
)
X_SAIDA_M = X_GARGANTA_M + COMPRIMENTO_DIVERGENTE_M
GEOMETRY_FILTER_TOL_M = 1.0e-9

# Pasta distinta para não sobrescrever o caso isentrópico principal do TCC.
CASE_NAME = "NACA_RM_E54H25_CHOQUE_RESTART_280K_A_680K"
OUTPUT_DIR = "resultados_NACA_RM_E54H25_CHOQUE_RESTART_280K_A_680K"
SAVE_PLOTS = True
SHOW_PLOTS = False
CENTERLINE_Y = 0.0
CENTERLINE_TOL = 3.0e-3  # mesma faixa física de +/- 3 mm usada no caso-base

# Campo do fim das 280.000 iteracoes, fornecido junto com este script.
# Coloque-o ao lado do .py ou indique um caminho via --restart.
RESTART_FIELD_CSV = "NACA_RM_E54H25_CHOQUE_RESTART_120K_campo_final.csv"
RESTART_SEARCH_PATTERNS = ()
RESTART_REQUIRED = True
RESTART_COORD_TOL_M = 1.0e-8  # 10 nanometros para centroides em SI
RESTART_ITERATION_OFFSET = 280000  # total de iteracoes concluido antes deste run
CHECKPOINT_EVERY = 10000  # sempre salvo APOS o passo RK2 aceito
CHECKPOINT_KEEP_EVERY = 50000  # arquivos historicos adicionais (ou zero para desligar)
SHOCK_MONITOR_INTERVAL = 1000  # diagnostico do gradiente dp/dx na faixa central
SHOCK_MONITOR_Y_BAND_M = 0.006  # |y| < 6 mm; media transversal local
HISTORY_EVERY = 20  # registro completo a cada 20 iteracoes, conserva memoria


# A nuvem original é usada somente para os pontos internos. As quatro fronteiras
# do trapézio são reconstruídas exatamente, evitando que o recorte por f(x)
# produza uma envoltória convexa serrilhada ou apenas poucas faces de saída.
REBUILD_EXACT_BOUNDARY = True
BOUNDARY_TARGET_SPACING_M = None  # None: mediana da distância ao vizinho mais próximo
BOUNDARY_CLEARANCE_FACTOR = 0.45
BOUNDARY_MIN_POINTS_WALL = 40
BOUNDARY_MIN_POINTS_INLET = 24
BOUNDARY_MIN_POINTS_OUTLET = 32
POINT_MERGE_TOL_M = 1.0e-10

# Proteções geométricas já existentes no código original (não são uma
# validação quantitativa do choque).
MESH_MIN_QUALITY_WARN = 5.0e-2
MESH_MIN_QUALITY_ABORT = 1.0e-4
MESH_MIN_ANGLE_WARN_DEG = 3.0
MESH_MIN_ANGLE_ABORT_DEG = 0.05
MESH_MIN_AREA_RATIO_ABORT = 1.0e-7
BOUNDARY_LENGTH_REL_TOL = 5.0e-3

# -----------------------------------------------------------------------------
# Configuração do exemplo: a notação T0/P0 abaixo é LEGADA e corresponde às
# condições ESTÁTICAS da entrada, e não às propriedades de estagnação.
# A contrapressão é calculada no main() a partir de SHOCK_X_OVER_L.
# -----------------------------------------------------------------------------
SIM_PARAMS = {
    "T0": 249.76392595291696,       # K, temperatura estática na entrada
    "P0": 127334.42173019028,      # Pa, pressão estática na entrada
    "rho0": 1.7763731956808069,    # kg/m^3
    "u0": 317.10559139492193,      # m/s, M=1.001
    "v0": 0.0,
    "gamma": 1.4,
    "P_out": 177595.0,               # Pa, substituída por cálculo 1D no main

    "initialization_mode": "uniform",  # so fallback inativo; sobrescrito por restart
    "initialization_wall_aligned": False,
    "supersonic_inflow_direct_flux": True,
    "direct_slip_wall_flux": True,

    # A saída começa supersônica (campo uniforme de M=1.001).
    # Forçar pressão estática durante o transiente permite que uma compressão
    # seja gerada na saída. Não é uma BC característica supersônica clássica;
    # depois da transição para saída subsônica, a BC é fisicamente admissível.
    "outlet_pressure_mode": "pressure",
    "require_supersonic_outlet": False,
    "outlet_min_normal_mach": 1.0,  # apenas para legendas legadas

    # Solucao carregada ja esta em beta=1; nao reiniciar a rampa MUSCL.
    "spatial_order": "muscl",
    "phase1_min_iters": 10000,
    "phase1_max_iters": 60000,
    "phase1_res_drop": 0.15,
    "phase1_stable_window": 500,
    "phase1_dU_tol": 2.0e-4,
    "phase1_mass_tol": 0.03,
    "ramp_force_start_after_max": False,
    "muscl_ramp_iters": 6000,
    "muscl_ramp_mode": "fixed",
    "muscl_boundary_order": "first",
    "riemann_fallback": "hll_davis",
    "shock_fix_pratio": 1.30,
    "limiter_kappa": 0.5,
    "freeze_limiter": False,

    "CFL0": 0.025,            # um pouco menor que o 0.030 do run anterior
    "CFLmax": 0.025,
    "CFLmax_first": 0.025,
    "CFLmax_muscl": 0.025,    # CFL fixo no run principal; nao aumentar durante choque migratorio
    "CFL_ramp": 1.0,          # constante; --cfl0/--cflmax podem alterar ao executar
    "max_iter": 400000,     # iteracoes ADICIONAIS; teto acumulado = 680000
    "eps_res": 1.0e-5,
    "eps_mass_balance": 1.0e-3,
    "eps_delta_U": 1.0e-8,
    "safety_rho_frac": 0.02,
    "safety_p_frac": 0.02,
    "max_cfl_retries": 12,
    "cfl_min_scale": 1.0e-5,
    "log_interval": 2000,
    "checkpoint_every": CHECKPOINT_EVERY,
    "checkpoint_keep_every": CHECKPOINT_KEEP_EVERY,
    "shock_monitor_interval": SHOCK_MONITOR_INTERVAL,
    "shock_monitor_y_band_m": SHOCK_MONITOR_Y_BAND_M,
    "history_every": HISTORY_EVERY,
    "restart_global_offset": RESTART_ITERATION_OFFSET,
    "ramp_allow_reverse_outflow": False,
    "continuation_restart_beta": 0.0,
    "continuation_restart_beta_step": None,
}

R_GAS = 287.0
RHO_FLOOR = 1.0e-8
P_FLOOR = 1.0e-8
SMALL = 1.0e-14

BC_INFLOW = 1
BC_OUTFLOW = 2
BC_WALL = 3
BC_INTERNAL = 0

SPATIAL_FIRST = 1
SPATIAL_MUSCL = 2
SPATIAL_MUSCL_RAMP = 3
SPATIAL_TWO_PHASE = 3  # alias: primeira ordem + continuação MUSCL

OUTLET_EXTRAPOLATE = 0
OUTLET_PRESSURE_SUBSONIC_ONLY = 1
OUTLET_PRESSURE_ALWAYS = 2


def resolve_spatial_order(params):
    order = str(params.get("spatial_order", "first")).strip().lower()
    if order in ("1", "first", "first_order", "primeira", "primeira_ordem"):
        return SPATIAL_FIRST
    if order in ("2", "second", "second_order", "muscl", "segunda", "segunda_ordem"):
        return SPATIAL_MUSCL
    if order in ("ramp", "muscl_ramp", "muscl-ramp", "adaptive", "muscl_adaptive", "segunda_rampa",
                 "two_phase", "two-phase", "duas_fases", "fases"):
        return SPATIAL_MUSCL_RAMP
    raise ValueError(
        "spatial_order deve ser 'first', 'muscl' ou 'two_phase'. "
        f"Valor recebido: {params.get('spatial_order')!r}"
    )


def resolve_muscl_ramp_mode(params):
    mode = str(params.get("muscl_ramp_mode", "staged")).strip().lower()
    if mode in ("fixed", "fixa", "by_iter", "iteration", "iter"):
        return "fixed"
    if mode in (
        "staged", "stage", "stages", "por_estagios", "por_estágios",
        # Compatibilidade: a antiga opção adaptive agora usa o controlador
        # seguro por estágios; a rampa contínua foi removida.
        "adaptive", "adapt", "adaptiva", "auto", "automatic",
    ):
        return "staged"
    raise ValueError(
        "muscl_ramp_mode deve ser 'fixed' ou 'staged'. "
        f"Valor recebido: {params.get('muscl_ramp_mode')!r}"
    )


def clamp01(x):
    return max(0.0, min(1.0, float(x)))


def smoothstep01(x):
    s = clamp01(x)
    return s * s * (3.0 - 2.0 * s)


def beta_muscl_fixed_by_iteration(it, params):
    first_iters = max(0, int(params.get("first_order_iters", 0)))
    ramp_iters = max(1, int(params.get("muscl_ramp_iters", 1)))
    if it < first_iters:
        return 0.0, "first", "fixed:first"
    if it < first_iters + ramp_iters:
        s = (it - first_iters) / float(ramp_iters)
        return smoothstep01(s), "ramping", "fixed:ramping"
    return 1.0, "full", "fixed:full"


def initialize_beta_muscl(spatial_order, params):
    if spatial_order == SPATIAL_FIRST:
        return 0.0, "first", "first_order"
    if spatial_order == SPATIAL_MUSCL:
        return 1.0, "full", "muscl_pure"
    mode = resolve_muscl_ramp_mode(params)
    if mode == "fixed":
        return beta_muscl_fixed_by_iteration(0, params)
    return 0.0, "first", "staged:first"


def continuation_trend_ratio(samples, window):
    """Razão entre medianas de duas janelas consecutivas do resíduo."""
    window = max(1, int(window))
    if len(samples) < 2 * window:
        return math.inf
    old = float(np.median(np.asarray(samples[-2 * window:-window], dtype=float)))
    recent = float(np.median(np.asarray(samples[-window:], dtype=float)))
    if not math.isfinite(old) or old <= 1.0e-300 or not math.isfinite(recent):
        return math.inf
    return recent / old


def resolve_outlet_pressure_mode(params):
    """
    Resolve a condição de saída.

    Para a validação isentrópica, use extrapolate e exija Mach normal > 1.
    Para um caso cujo estado estacionário tenha saída subsônica, use pressure.
    subsonic_only é útil apenas quando o transiente já contém a região subsônica;
    ele não cria sozinho um choque a partir de uma solução toda supersônica.
    """
    mode = params.get("outlet_pressure_mode", "subsonic_only")
    mode = str(mode).strip().lower()
    if mode in ("extrapolate", "supersonic", "none", "zero_gradient"):
        return OUTLET_EXTRAPOLATE
    if mode in ("subsonic_only", "pressure_subsonic", "p_subsonic", "back_pressure", "backpressure"):
        return OUTLET_PRESSURE_SUBSONIC_ONLY
    if mode in ("always", "force", "p_always", "pressure", "subsonic_pressure", "back_pressure_always"):
        # Impõe P_out na saída SEMPRE (pressure outlet subsônico clássico). Use quando
        # você ESPERA escoamento subsônico na saída no estacionário, por exemplo um
        # choque normal dentro da seção divergente. Partindo de campo supersônico, é o
        # que nucleia o choque: a pressão imposta gera a onda de compressão que sobe e
        # se íngreme até o choque, e a saída atrás dele fica subsônica, tornando a
        # imposição consistente. NÃO use se a solução física for supersônica na saída.
        return OUTLET_PRESSURE_ALWAYS
    raise ValueError(
        "outlet_pressure_mode deve ser 'subsonic_only', 'pressure' ou 'extrapolate'. "
        f"Valor recebido: {params.get('outlet_pressure_mode')!r}"
    )


def resolve_muscl_boundary_order(params):
    mode = str(params.get("muscl_boundary_order", "first")).strip().lower()
    if mode in ("first", "first_order", "primeira", "primeira_ordem", "boundary_first"):
        return 1
    if mode in ("muscl", "second", "second_order", "segunda", "segunda_ordem"):
        return 0
    raise ValueError(
        "muscl_boundary_order deve ser 'first' ou 'muscl'. "
        f"Valor recebido: {params.get('muscl_boundary_order')!r}"
    )


def resolve_riemann_fallback(params):
    mode = str(params.get("riemann_fallback", "hll_davis")).strip().lower()
    if mode in ("hll_davis", "hll-davis", "davis", "hll", "hlle"):
        # "hlle" é aceito somente por compatibilidade com arquivos antigos.
        # O fluxo implementado abaixo usa velocidades de Davis, não de Einfeldt.
        return 1
    if mode in ("none", "off", "hllc_only"):
        return 0
    raise ValueError(
        "riemann_fallback deve ser 'hll_davis' ou 'none'. "
        f"Valor recebido: {params.get('riemann_fallback')!r}"
    )

def f(x):
    """Meia-altura da tubeira: parede superior y = f(x), com x e y em metros."""
    x_arr = np.asarray(x, dtype=float)
    y_limite = RAIO_GARGANTA_M + (
        x_arr - X_GARGANTA_M
    ) * math.tan(SEMIANGULO_DIVERGENTE_RAD)
    if y_limite.ndim == 0:
        return float(y_limite)
    return y_limite


def remover_pontos_duplicados(pontos, tol=POINT_MERGE_TOL_M):
    """Remove duplicatas geométricas sem deslocar as coordenadas originais."""
    pontos = np.asarray(pontos, dtype=float)
    if pontos.size == 0:
        return pontos.reshape(0, 2)
    tol = max(float(tol), 1.0e-15)
    keys = np.rint(pontos / tol).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return pontos[np.sort(first)]


def estimar_espacamento_pontos(pontos):
    """Mediana robusta da distância de cada ponto ao vizinho mais próximo."""
    pontos = remover_pontos_duplicados(pontos)
    if len(pontos) < 2:
        return COMPRIMENTO_DIVERGENTE_M / 50.0
    tree = cKDTree(pontos)
    dist, _ = tree.query(pontos, k=2)
    nn = np.asarray(dist[:, 1], dtype=float)
    nn = nn[np.isfinite(nn) & (nn > POINT_MERGE_TOL_M)]
    if nn.size == 0:
        return COMPRIMENTO_DIVERGENTE_M / 50.0
    return float(np.median(nn))


def reconstruir_contorno_exato(pontos_internos, target_spacing=None):
    """
    Reconstrói as quatro arestas do trapézio com pontos exatos.

    Pontos da nuvem muito próximos da fronteira são removidos antes da inclusão
    do novo contorno. Isso evita triângulos microscópicos entre uma parede
    aproximada e a parede analítica y=+-f(x).
    """
    pontos_internos = remover_pontos_duplicados(pontos_internos)
    h_auto = estimar_espacamento_pontos(pontos_internos)
    h = h_auto if target_spacing is None else float(target_spacing)
    if not math.isfinite(h) or h <= POINT_MERGE_TOL_M:
        raise ValueError(f"Espaçamento de contorno inválido: {h!r} m.")

    clearance = max(BOUNDARY_CLEARANCE_FACTOR * h, 10.0 * POINT_MERGE_TOL_M)
    x = pontos_internos[:, 0]
    y = pontos_internos[:, 1]
    distancia_parede = f(x) - np.abs(y)
    mascara_interior = (
        (x > X_GARGANTA_M + clearance)
        & (x < X_SAIDA_M - clearance)
        & (distancia_parede > clearance)
    )
    interior = pontos_internos[mascara_interior]

    n_wall = max(BOUNDARY_MIN_POINTS_WALL, int(math.ceil(COMPRIMENTO_DIVERGENTE_M / h)) + 1)
    n_in = max(BOUNDARY_MIN_POINTS_INLET, int(math.ceil(DIAMETRO_GARGANTA_M / h)) + 1)
    n_out = max(BOUNDARY_MIN_POINTS_OUTLET, int(math.ceil(DIAMETRO_SAIDA_M / h)) + 1)

    xw = np.linspace(X_GARGANTA_M, X_SAIDA_M, n_wall)
    parede_sup = np.column_stack((xw, f(xw)))
    parede_inf = np.column_stack((xw, -f(xw)))
    entrada = np.column_stack((
        np.full(max(n_in - 2, 0), X_GARGANTA_M),
        np.linspace(-RAIO_GARGANTA_M, RAIO_GARGANTA_M, n_in)[1:-1],
    ))
    saida = np.column_stack((
        np.full(max(n_out - 2, 0), X_SAIDA_M),
        np.linspace(-RAIO_SAIDA_M, RAIO_SAIDA_M, n_out)[1:-1],
    ))

    pontos = remover_pontos_duplicados(
        np.vstack((interior, parede_sup, parede_inf, entrada, saida))
    )
    print(
        "Contorno analítico reconstruído: "
        f"h_alvo={h:.3e} m, interior={len(interior)}, "
        f"parede={n_wall} pontos/lado, entrada={n_in}, saída={n_out}."
    )
    return pontos


def carregar_pontos_excel(caminho_excel, escala_geometrica=1.0):
    df = pd.read_excel(caminho_excel, engine="openpyxl")
    if df.shape[1] < 2:
        raise ValueError("O arquivo de malha deve conter pelo menos duas colunas: x e y.")
    xy = df.iloc[:, :2].apply(pd.to_numeric, errors="coerce").dropna()
    pontos = xy.values.astype(float) * escala_geometrica
    pontos = pontos[np.all(np.isfinite(pontos), axis=1)]
    pontos = remover_pontos_duplicados(pontos)

    # Limita a nuvem ao trapézio -f(x) <= y <= f(x), entre garganta e saída.
    # Esta etapa altera somente a geometria de entrada; a matemática do solver
    # (Euler, HLLC, MUSCL e RK2) permanece inalterada.
    x = pontos[:, 0]
    y = pontos[:, 1]
    y_limite = f(x)
    mascara = (
        (x >= X_GARGANTA_M - GEOMETRY_FILTER_TOL_M)
        & (x <= X_SAIDA_M + GEOMETRY_FILTER_TOL_M)
        & (np.abs(y) <= y_limite + GEOMETRY_FILTER_TOL_M)
    )
    pontos_limitados = pontos[mascara]

    if len(pontos_limitados) < 3:
        raise ValueError(
            "A função f(x) deixou menos de três pontos dentro da tubeira. "
            "Confira se o Excel está em mm e se GEOMETRY_SCALE = 1e-3."
        )
    if len(pontos_limitados) != len(pontos):
        print(
            f"f(x): {len(pontos) - len(pontos_limitados)} ponto(s) externo(s) "
            "ao trapézio foram removidos."
        )
    if REBUILD_EXACT_BOUNDARY:
        pontos_limitados = reconstruir_contorno_exato(
            pontos_limitados, BOUNDARY_TARGET_SPACING_M
        )
    return pontos_limitados

###############################################################################
# 2) Malha, células e faces únicas
###############################################################################
def gerar_pontos_malha_didatica(nx=FALLBACK_AXIAL_N, ny=FALLBACK_TRANSVERSE_N):
    """Malha plana determinística, apenas quando o Excel original não existe."""
    xs = np.linspace(X_GARGANTA_M, X_SAIDA_M, nx)
    etas = np.linspace(-1.0, 1.0, ny)
    return np.array([[x, eta * f(x)] for x in xs for eta in etas], dtype=float)


def gerar_malha_delaunay(pontos):
    tri = Delaunay(pontos)
    usados = np.unique(tri.simplices.ravel())
    if usados.size != len(pontos):
        faltantes = len(pontos) - usados.size
        raise ValueError(
            f"A triangulação omitiu {faltantes} ponto(s), geralmente por duplicação "
            "ou colinearidade numérica. Ajuste POINT_MERGE_TOL_M."
        )
    return tri.simplices, tri


def montar_celulas(pontos, triangulos):
    num_cel = len(triangulos)
    centroides = np.zeros((num_cel, 2), dtype=np.float64)
    areas = np.zeros(num_cel, dtype=np.float64)
    normals = np.zeros((num_cel, 3, 2), dtype=np.float64)       # vetor normal de magnitude |face|
    face_centers = np.zeros((num_cel, 3, 2), dtype=np.float64)
    face_lengths = np.zeros((num_cel, 3), dtype=np.float64)
    quality = np.zeros(num_cel, dtype=np.float64)
    min_angle_deg = np.zeros(num_cel, dtype=np.float64)
    edge_ratio = np.zeros(num_cel, dtype=np.float64)
    neighbor = np.full((num_cel, 3), -1, dtype=np.int64)
    face_vertex_ids = np.zeros((num_cel, 3, 2), dtype=np.int64)

    for i in range(num_cel):
        v0, v1, v2 = triangulos[i]
        verts = np.array([v0, v1, v2], dtype=np.int64)
        xy = pontos[verts]

        x0, y0 = xy[0]
        x1, y1 = xy[1]
        x2, y2 = xy[2]

        centroides[i] = np.mean(xy, axis=0)
        areas[i] = abs(x0 * (y1 - y2) + x1 * (y2 - y0) + x2 * (y0 - y1)) / 2.0
        if areas[i] <= SMALL:
            raise ValueError(f"Célula degenerada detectada: índice {i}, área={areas[i]:.3e}")

        l01 = math.hypot(xy[1, 0] - xy[0, 0], xy[1, 1] - xy[0, 1])
        l12 = math.hypot(xy[2, 0] - xy[1, 0], xy[2, 1] - xy[1, 1])
        l20 = math.hypot(xy[0, 0] - xy[2, 0], xy[0, 1] - xy[2, 1])
        lengths = (l01, l12, l20)
        lmin = max(min(lengths), SMALL)
        lmax = max(lengths)
        edge_ratio[i] = lmax / lmin
        quality[i] = 4.0 * math.sqrt(3.0) * areas[i] / max(
            l01 * l01 + l12 * l12 + l20 * l20, SMALL
        )
        angles = []
        for a, b, c in ((l01, l20, l12), (l01, l12, l20), (l12, l20, l01)):
            cosine = (a * a + b * b - c * c) / max(2.0 * a * b, SMALL)
            cosine = max(-1.0, min(1.0, cosine))
            angles.append(math.degrees(math.acos(cosine)))
        min_angle_deg[i] = min(angles)

        local_edges = [(0, 1), (1, 2), (2, 0)]
        for k, (ia, ib) in enumerate(local_edges):
            va = verts[ia]
            vb = verts[ib]
            face_vertex_ids[i, k, 0] = min(va, vb)
            face_vertex_ids[i, k, 1] = max(va, vb)

            xa, ya = pontos[va]
            xb, yb = pontos[vb]
            face_centers[i, k] = [(xa + xb) / 2.0, (ya + yb) / 2.0]

            ex = xb - xa
            ey = yb - ya
            nx = -ey
            ny = ex
            length = math.hypot(nx, ny)
            if length <= SMALL:
                raise ValueError(f"Face degenerada na célula {i}, face {k}.")

            dxf = face_centers[i, k, 0] - centroides[i, 0]
            dyf = face_centers[i, k, 1] - centroides[i, 1]
            if nx * dxf + ny * dyf < 0.0:
                nx, ny = -nx, -ny

            normals[i, k] = [nx, ny]
            face_lengths[i, k] = length

    edge_map = {}
    for i in range(num_cel):
        for k in range(3):
            edge = tuple(face_vertex_ids[i, k])
            edge_map.setdefault(edge, []).append((i, k))

    for edge, infos in edge_map.items():
        if len(infos) == 2:
            (i1, k1), (i2, k2) = infos
            neighbor[i1, k1] = i2
            neighbor[i2, k2] = i1
        elif len(infos) > 2:
            raise ValueError(f"Aresta não-manifold detectada: {edge}, células={infos}")

    return {
        "centroides": centroides,
        "areas": areas,
        "normals": normals,
        "neighbor": neighbor,
        "face_centers": face_centers,
        "face_lengths": face_lengths,
        "face_vertex_ids": face_vertex_ids,
        "quality": quality,
        "min_angle_deg": min_angle_deg,
        "edge_ratio": edge_ratio,
    }


def estimate_boundary_tolerance(celulas, min_x, max_x):
    # A tolerância identifica um plano geométrico, não uma faixa de células.
    # A versão antiga usava 25% do tamanho da face e podia rotular trechos das
    # paredes como entrada/saída.
    Lx = max(max_x - min_x, SMALL)
    return max(GEOMETRY_FILTER_TOL_M, 1.0e-10 * Lx, 100.0 * np.finfo(float).eps * Lx)


def classify_boundary_edge_code(edge, pontos, min_x, max_x, tol_x):
    """Classifica a aresta somente se AMBOS os vértices pertencem ao plano."""
    xa = float(pontos[int(edge[0]), 0])
    xb = float(pontos[int(edge[1]), 0])
    if abs(xa - min_x) <= tol_x and abs(xb - min_x) <= tol_x:
        return BC_INFLOW
    if abs(xa - max_x) <= tol_x and abs(xb - max_x) <= tol_x:
        return BC_OUTFLOW
    return BC_WALL


def montar_faces_unicas(celulas, pontos, min_x, max_x, tol_x):
    """
    Monta uma lista de faces únicas. Faces internas são processadas uma única vez,
    preservando conservação por pares: R_owner -= F, R_neighbor += F.
    """
    neighbor = celulas["neighbor"]
    normals = celulas["normals"]
    face_centers = celulas["face_centers"]
    face_vertex_ids = celulas["face_vertex_ids"]

    owners = []
    owner_face = []
    neighs = []
    neigh_face = []
    normals_out = []
    centers = []
    bc_codes = []
    processed_edges = set()

    num_cel = neighbor.shape[0]
    for i in range(num_cel):
        for k in range(3):
            edge = tuple(face_vertex_ids[i, k])
            if edge in processed_edges:
                continue
            processed_edges.add(edge)

            j = int(neighbor[i, k])
            owners.append(i)
            owner_face.append(k)
            neighs.append(j)
            normals_out.append(normals[i, k].copy())
            centers.append(face_centers[i, k].copy())

            if j != -1:
                k_j = -1
                for kk in range(3):
                    if int(neighbor[j, kk]) == i:
                        k_j = kk
                        break
                if k_j < 0:
                    raise ValueError(
                        f"Conectividade inconsistente entre as células {i} e {j}."
                    )
                neigh_face.append(k_j)
                bc_codes.append(BC_INTERNAL)
            else:
                neigh_face.append(-1)
                bc_codes.append(
                    classify_boundary_edge_code(edge, pontos, min_x, max_x, tol_x)
                )

    return {
        "owner": np.asarray(owners, dtype=np.int64),
        "owner_face": np.asarray(owner_face, dtype=np.int64),
        "neighbor": np.asarray(neighs, dtype=np.int64),
        "neighbor_face": np.asarray(neigh_face, dtype=np.int64),
        "normal": np.asarray(normals_out, dtype=np.float64),
        "center": np.asarray(centers, dtype=np.float64),
        "bc_code": np.asarray(bc_codes, dtype=np.int64),
    }


def validar_qualidade_malha(celulas):
    areas = np.asarray(celulas["areas"], dtype=float)
    quality = np.asarray(celulas["quality"], dtype=float)
    angles = np.asarray(celulas["min_angle_deg"], dtype=float)
    area_ratio = float(np.min(areas) / max(np.median(areas), SMALL))
    domain_area_expected = 0.5 * COMPRIMENTO_DIVERGENTE_M * (
        DIAMETRO_GARGANTA_M + DIAMETRO_SAIDA_M
    )
    domain_area = float(np.sum(areas))
    domain_area_rel_error = abs(domain_area - domain_area_expected) / max(
        domain_area_expected, SMALL
    )
    report = {
        "cells": int(len(areas)),
        "area_min": float(np.min(areas)),
        "area_median": float(np.median(areas)),
        "area_max": float(np.max(areas)),
        "area_min_over_median": area_ratio,
        "quality_min": float(np.min(quality)),
        "quality_mean": float(np.mean(quality)),
        "min_angle_deg": float(np.min(angles)),
        "edge_ratio_max": float(np.max(celulas["edge_ratio"])),
        "domain_area": domain_area,
        "domain_area_expected": domain_area_expected,
        "domain_area_rel_error": domain_area_rel_error,
    }
    if (
        report["quality_min"] < MESH_MIN_QUALITY_ABORT
        or report["min_angle_deg"] < MESH_MIN_ANGLE_ABORT_DEG
        or area_ratio < MESH_MIN_AREA_RATIO_ABORT
    ):
        raise ValueError(
            "Malha praticamente degenerada: "
            f"quality_min={report['quality_min']:.3e}, "
            f"angulo_min={report['min_angle_deg']:.3e} deg, "
            f"Amin/Amed={area_ratio:.3e}. Corrija a nuvem de pontos antes de simular."
        )
    if domain_area_rel_error > BOUNDARY_LENGTH_REL_TOL:
        raise ValueError(
            "A soma das áreas não corresponde ao trapézio analítico: "
            f"A={domain_area:.9e} m², esperado={domain_area_expected:.9e} m², "
            f"erro={domain_area_rel_error:.3e}."
        )
    if (
        report["quality_min"] < MESH_MIN_QUALITY_WARN
        or report["min_angle_deg"] < MESH_MIN_ANGLE_WARN_DEG
    ):
        print(
            "AVISO de qualidade da malha: "
            f"quality_min={report['quality_min']:.3e}, "
            f"angulo_min={report['min_angle_deg']:.3f} deg."
        )
    return report


def validar_contorno_discreto(faces):
    bc = faces["bc_code"]
    lengths = np.linalg.norm(faces["normal"], axis=1)
    boundary = faces["neighbor"] < 0
    expected = {
        BC_INFLOW: DIAMETRO_GARGANTA_M,
        BC_OUTFLOW: DIAMETRO_SAIDA_M,
        BC_WALL: 2.0 * math.hypot(COMPRIMENTO_DIVERGENTE_M, RAIO_SAIDA_M - RAIO_GARGANTA_M),
    }
    names = {BC_INFLOW: "entrada", BC_OUTFLOW: "saida", BC_WALL: "paredes"}
    report = {}
    for code, target in expected.items():
        mask = boundary & (bc == code)
        measured = float(np.sum(lengths[mask]))
        count = int(np.sum(mask))
        rel = abs(measured - target) / max(target, SMALL)
        report[f"{names[code]}_faces"] = count
        report[f"{names[code]}_length"] = measured
        report[f"{names[code]}_length_rel_error"] = rel
        if count == 0 or rel > BOUNDARY_LENGTH_REL_TOL:
            raise ValueError(
                f"Contorno discreto incorreto em {names[code]}: faces={count}, "
                f"comprimento={measured:.9e} m, esperado={target:.9e} m, erro={rel:.3e}."
            )

    closure = np.sum(faces["normal"][boundary], axis=0)
    perimeter = float(np.sum(lengths[boundary]))
    closure_rel = float(np.linalg.norm(closure) / max(perimeter, SMALL))
    report["boundary_normal_closure_rel"] = closure_rel
    if closure_rel > 1.0e-10:
        raise ValueError(
            f"As normais do contorno não fecham: ||sum(n L)||/perímetro={closure_rel:.3e}."
        )
    return report

###############################################################################
# 3) Conversões e fluxo físico (escalares Numba)
###############################################################################
@njit(cache=True)
def primitive_to_conserv_scalar(rho, u, v, p, gamma):
    rho = max(rho, RHO_FLOOR)
    p = max(p, P_FLOOR)
    E = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    return rho, rho * u, rho * v, E


@njit(cache=True)
def conserv_to_primitive_scalar(U0, U1, U2, U3, gamma):
    rho = max(U0, RHO_FLOOR)
    u = U1 / rho
    v = U2 / rho
    kinetic = 0.5 * rho * (u * u + v * v)
    p = (gamma - 1.0) * (U3 - kinetic)
    return rho, u, v, p


@njit(cache=True)
def primitive_to_conserv(W, gamma):
    U = np.empty(4, dtype=np.float64)
    U[0], U[1], U[2], U[3] = primitive_to_conserv_scalar(W[0], W[1], W[2], W[3], gamma)
    return U


@njit(cache=True)
def primitive_is_admissible_scalar(rho, u, v, p):
    return (
        rho > RHO_FLOOR and p > P_FLOOR and
        math.isfinite(rho) and math.isfinite(u) and math.isfinite(v) and math.isfinite(p)
    )


@njit(cache=True)
def flux_fisico_scalar(U0, U1, U2, U3, nxu, nyu, gamma):
    rho, u, v, p = conserv_to_primitive_scalar(U0, U1, U2, U3, gamma)
    p = max(p, P_FLOOR)
    un = u * nxu + v * nyu
    F0 = rho * un
    F1 = rho * u * un + p * nxu
    F2 = rho * v * un + p * nyu
    F3 = (U3 + p) * un
    return F0, F1, F2, F3

###############################################################################
# 4) Primitivas, admissibilidade, passo local
###############################################################################
@njit(cache=True)
def compute_primitives_all_numba(U, gamma):
    n = U.shape[0]
    W = np.empty_like(U)
    for i in range(n):
        rho, u, v, p = conserv_to_primitive_scalar(U[i, 0], U[i, 1], U[i, 2], U[i, 3], gamma)
        W[i, 0] = rho
        W[i, 1] = u
        W[i, 2] = v
        W[i, 3] = p
    return W


def compute_primitives_all(U, gamma):
    return compute_primitives_all_numba(U, gamma)


@njit(cache=True)
def enforce_admissibility_numba(U, gamma):
    Uc = U.copy()
    for i in range(Uc.shape[0]):
        # Inspeciona rho bruto ANTES de conserv_to_primitive_scalar: essa rotina
        # aplica um piso para uso seguro do fluxo e, na versão anterior, ocultava
        # densidades conservativas negativas do verificador de admissibilidade.
        rho_raw = Uc[i, 0]
        if not math.isfinite(rho_raw) or rho_raw <= RHO_FLOOR:
            rho = RHO_FLOOR
            u = 0.0
            v = 0.0
            p = P_FLOOR
        else:
            rho = rho_raw
            u = Uc[i, 1] / rho
            v = Uc[i, 2] / rho
            if not math.isfinite(u):
                u = 0.0
            if not math.isfinite(v):
                v = 0.0
            kinetic = 0.5 * rho * (u * u + v * v)
            p = (gamma - 1.0) * (Uc[i, 3] - kinetic)
        if not math.isfinite(p) or p < P_FLOOR:
            p = P_FLOOR
        Uc[i, 0], Uc[i, 1], Uc[i, 2], Uc[i, 3] = primitive_to_conserv_scalar(rho, u, v, p, gamma)
    return Uc


@njit(cache=True)
def compute_local_timestep_numba(U, areas, normals, gamma, cfl):
    n = U.shape[0]
    dt_cell = np.empty(n, dtype=np.float64)
    for i in range(n):
        rho, u, v, p = conserv_to_primitive_scalar(U[i, 0], U[i, 1], U[i, 2], U[i, 3], gamma)
        rho = max(rho, RHO_FLOOR)
        p = max(p, P_FLOOR)
        a = math.sqrt(gamma * p / rho)
        spectral_sum = 0.0
        for k in range(3):
            nx = normals[i, k, 0]
            ny = normals[i, k, 1]
            mag = math.hypot(nx, ny)
            if mag < SMALL:
                continue
            un = u * nx / mag + v * ny / mag
            spectral_sum += (abs(un) + a) * mag
        dt_cell[i] = cfl * areas[i] / max(spectral_sum, SMALL)
    return dt_cell

###############################################################################
# 5) Gradientes LSQ e limitador de Venkatakrishnan escalonado
###############################################################################
def precomputar_lsq(celulas, triangulos):
    """
    Pré-computa coeficientes C_ij para o gradiente LSQ ponderado
        grad(Q)_i = sum_j C_ij * (Q_j - Q_i)
    sobre o estêncil de vizinhos por VÉRTICE: todas as células que compartilham ao
    menos um nó com i. Em malha triangular esse estêncil é bem mais robusto e melhor
    condicionado que o de vizinhos por face (3 pontos), o que reduz o ruído de
    gradiente e o chatter de limitador que estraga a convergência do MUSCL. Mantém o
    custo do LSQ fora do laço temporal.
    """
    centroids = celulas["centroides"]
    num_cel = centroids.shape[0]

    # Mapa nó -> células incidentes.
    node2cells = {}
    for i in range(num_cel):
        for vid in triangulos[i]:
            node2cells.setdefault(int(vid), []).append(i)

    # Estêncil por vértice de cada célula e largura máxima.
    stencils = []
    max_neigh = 0
    for i in range(num_cel):
        neigh_set = set()
        for vid in triangulos[i]:
            for c in node2cells[int(vid)]:
                if c != i:
                    neigh_set.add(c)
        js = sorted(neigh_set)
        stencils.append(js)
        if len(js) > max_neigh:
            max_neigh = len(js)

    max_neigh = max(max_neigh, 1)
    lsq_neigh = np.full((num_cel, max_neigh), -1, dtype=np.int64)
    lsq_coef = np.zeros((num_cel, max_neigh, 2), dtype=np.float64)

    for i in range(num_cel):
        js = stencils[i]
        if len(js) < 2:
            continue

        M = np.zeros((2, 2), dtype=np.float64)
        rhs_vectors = []
        kept = []
        for j in js:
            dx = centroids[j, 0] - centroids[i, 0]
            dy = centroids[j, 1] - centroids[i, 1]
            d2 = dx * dx + dy * dy
            if d2 <= 1.0e-30:
                continue
            w = 1.0 / d2
            M[0, 0] += w * dx * dx
            M[0, 1] += w * dx * dy
            M[1, 0] += w * dy * dx
            M[1, 1] += w * dy * dy
            rhs_vectors.append(np.array([w * dx, w * dy], dtype=np.float64))
            kept.append(j)

        if len(kept) < 2:
            continue

        det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
        if abs(det) > 1.0e-30:
            invM = np.linalg.inv(M)
        else:
            invM = np.linalg.pinv(M)

        for m, j in enumerate(kept):
            if m >= max_neigh:
                break
            lsq_neigh[i, m] = j
            lsq_coef[i, m, :] = invM @ rhs_vectors[m]

    return lsq_neigh, lsq_coef


@njit(cache=True)
def compute_gradients_lsq_numba(Q, lsq_neigh, lsq_coef):
    n = Q.shape[0]
    grad = np.zeros((n, 4, 2), dtype=np.float64)
    for i in range(n):
        for m in range(lsq_neigh.shape[1]):
            j = lsq_neigh[i, m]
            if j < 0:
                continue
            cx = lsq_coef[i, m, 0]
            cy = lsq_coef[i, m, 1]
            for q in range(4):
                dQ = Q[j, q] - Q[i, q]
                grad[i, q, 0] += cx * dQ
                grad[i, q, 1] += cy * dQ
    return grad


@njit(cache=True)
def compute_venkat_theta_numba(Q, grad, neighbor, face_centers, centroids, areas,
                               kappa, qref, inv_Lref):
    """
    Fator do limitador theta[i,q] em [0,1] pela forma suave de Venkatakrishnan,
    aplicada sobre variáveis ADIMENSIONALIZADAS por qref[q] e h/Lref. Isso torna
    eps2 consistente entre rho, u, v, p e remove o chaveamento que estagna o resíduo.
    """
    n = Q.shape[0]
    theta = np.ones((n, 4), dtype=np.float64)
    for i in range(n):
        hn = math.sqrt(max(areas[i], 1.0e-30)) * inv_Lref
        base = kappa * hn
        eps2 = base * base * base
        if eps2 < 1.0e-30:
            eps2 = 1.0e-30
        for q in range(4):
            inv_qr = 1.0 / qref[q]
            Qi = Q[i, q]
            Qmax = Qi
            Qmin = Qi
            for k in range(3):
                j = neighbor[i, k]
                if j >= 0:
                    Qj = Q[j, q]
                    if Qj > Qmax:
                        Qmax = Qj
                    if Qj < Qmin:
                        Qmin = Qj
            th = 1.0
            for k in range(3):
                dx = face_centers[i, k, 0] - centroids[i, 0]
                dy = face_centers[i, k, 1] - centroids[i, 1]
                dq = (grad[i, q, 0] * dx + grad[i, q, 1] * dy) * inv_qr
                if dq > 0.0:
                    dl = (Qmax - Qi) * inv_qr
                    phi = ((dl * dl + eps2) + 2.0 * dq * dl) / (dl * dl + 2.0 * dq * dq + dq * dl + eps2)
                elif dq < 0.0:
                    dl = (Qmin - Qi) * inv_qr
                    phi = ((dl * dl + eps2) + 2.0 * dq * dl) / (dl * dl + 2.0 * dq * dq + dq * dl + eps2)
                else:
                    phi = 1.0
                if phi < 0.0:
                    phi = 0.0
                if phi > 1.0:
                    phi = 1.0
                if phi < th:
                    th = phi
            theta[i, q] = th
    return theta

###############################################################################
# 6) HLLC escalar para Euler 2D, com fallback HLL-Davis
###############################################################################
@njit(cache=True)
def hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma):
    """Fluxo HLL de duas ondas com estimativas de velocidade de Davis."""
    mag_n = math.hypot(nx, ny)
    if mag_n < SMALL:
        return 0.0, 0.0, 0.0, 0.0
    nxu = nx / mag_n
    nyu = ny / mag_n

    rhoL = max(rhoL, RHO_FLOOR)
    rhoR = max(rhoR, RHO_FLOOR)
    pL = max(pL, P_FLOOR)
    pR = max(pR, P_FLOOR)

    UL0, UL1, UL2, UL3 = primitive_to_conserv_scalar(rhoL, uL, vL, pL, gamma)
    UR0, UR1, UR2, UR3 = primitive_to_conserv_scalar(rhoR, uR, vR, pR, gamma)

    unL = uL * nxu + vL * nyu
    unR = uR * nxu + vR * nyu
    aL = math.sqrt(gamma * pL / rhoL)
    aR = math.sqrt(gamma * pR / rhoR)

    SL = min(unL - aL, unR - aR)
    SR = max(unL + aL, unR + aR)

    FL0, FL1, FL2, FL3 = flux_fisico_scalar(UL0, UL1, UL2, UL3, nxu, nyu, gamma)
    FR0, FR1, FR2, FR3 = flux_fisico_scalar(UR0, UR1, UR2, UR3, nxu, nyu, gamma)

    if SL >= 0.0:
        return FL0 * mag_n, FL1 * mag_n, FL2 * mag_n, FL3 * mag_n
    if SR <= 0.0:
        return FR0 * mag_n, FR1 * mag_n, FR2 * mag_n, FR3 * mag_n

    denom = SR - SL
    if abs(denom) < SMALL:
        # Rusanov local como limite degenerado do HLL.
        smax = max(abs(unL) + aL, abs(unR) + aR)
        H0 = 0.5 * (FL0 + FR0) - 0.5 * smax * (UR0 - UL0)
        H1 = 0.5 * (FL1 + FR1) - 0.5 * smax * (UR1 - UL1)
        H2 = 0.5 * (FL2 + FR2) - 0.5 * smax * (UR2 - UL2)
        H3 = 0.5 * (FL3 + FR3) - 0.5 * smax * (UR3 - UL3)
    else:
        inv = 1.0 / denom
        H0 = (SR * FL0 - SL * FR0 + SL * SR * (UR0 - UL0)) * inv
        H1 = (SR * FL1 - SL * FR1 + SL * SR * (UR1 - UL1)) * inv
        H2 = (SR * FL2 - SL * FR2 + SL * SR * (UR2 - UL2)) * inv
        H3 = (SR * FL3 - SL * FR3 + SL * SR * (UR3 - UL3)) * inv
    return H0 * mag_n, H1 * mag_n, H2 * mag_n, H3 * mag_n


@njit(cache=True)
def hllc_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma, use_hll_fallback,
                          shock_pratio):
    mag_n = math.hypot(nx, ny)
    if mag_n < SMALL:
        return 0.0, 0.0, 0.0, 0.0
    nxu = nx / mag_n
    nyu = ny / mag_n

    rhoL = max(rhoL, RHO_FLOOR)
    rhoR = max(rhoR, RHO_FLOOR)
    pL = max(pL, P_FLOOR)
    pR = max(pR, P_FLOOR)

    # Shock-fix: dentro de um choque forte (salto de pressão grande na face), o
    # HLLC é suscetível a ruído transversal e carbúnculo em malha não estruturada.
    # Aí o fluxo cai localmente para HLL-Davis, que é mais dissipativo,
    # eliminando o modo transversal sem afetar regiões lisas. shock_pratio <= 1
    # desliga o shock-fix.
    if shock_pratio > 1.0:
        if pL > pR:
            if pL > shock_pratio * pR:
                return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)
        else:
            if pR > shock_pratio * pL:
                return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)

    UL0, UL1, UL2, UL3 = primitive_to_conserv_scalar(rhoL, uL, vL, pL, gamma)
    UR0, UR1, UR2, UR3 = primitive_to_conserv_scalar(rhoR, uR, vR, pR, gamma)

    unL = uL * nxu + vL * nyu
    unR = uR * nxu + vR * nyu
    aL = math.sqrt(gamma * pL / rhoL)
    aR = math.sqrt(gamma * pR / rhoR)

    SL = min(unL - aL, unR - aR)
    SR = max(unL + aL, unR + aR)

    FL0, FL1, FL2, FL3 = flux_fisico_scalar(UL0, UL1, UL2, UL3, nxu, nyu, gamma)
    FR0, FR1, FR2, FR3 = flux_fisico_scalar(UR0, UR1, UR2, UR3, nxu, nyu, gamma)

    if SL >= 0.0:
        return FL0 * mag_n, FL1 * mag_n, FL2 * mag_n, FL3 * mag_n
    if SR <= 0.0:
        return FR0 * mag_n, FR1 * mag_n, FR2 * mag_n, FR3 * mag_n

    denom = rhoL * (SL - unL) - rhoR * (SR - unR)
    if abs(denom) < SMALL or abs(SR - SL) < SMALL:
        return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)

    SM = (pR - pL + rhoL * unL * (SL - unL) - rhoR * unR * (SR - unR)) / denom
    pStarL = pL + rhoL * (SL - unL) * (SM - unL)
    pStarR = pR + rhoR * (SR - unR) * (SM - unR)

    # Se o estado intermediário HLLC é não admissível, cai localmente para HLL-Davis.
    if use_hll_fallback == 1:
        if (not math.isfinite(SM)) or (not math.isfinite(pStarL)) or (not math.isfinite(pStarR)):
            return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)
        if pStarL <= P_FLOOR or pStarR <= P_FLOOR:
            return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)

    pStar = max(0.5 * (pStarL + pStarR), P_FLOOR)

    denL = SL - SM
    denR = SR - SM
    # Esses denominadores pertencem às relações de Rankine-Hugoniot. Somar
    # SMALL altera a relação quando o denominador é negativo e não evita de
    # forma matematicamente controlada o caso degenerado. Nesse caso o HLL é o
    # limite seguro, independentemente da opção de diagnóstico do usuário.
    if abs(denL) < SMALL or abs(denR) < SMALL:
        return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)

    rhoStarL = rhoL * (SL - unL) / denL
    rhoStarR = rhoR * (SR - unR) / denR

    if use_hll_fallback == 1:
        if (not math.isfinite(rhoStarL)) or (not math.isfinite(rhoStarR)):
            return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)
        if rhoStarL <= RHO_FLOOR or rhoStarR <= RHO_FLOOR:
            return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)

    rhoStarL = max(rhoStarL, RHO_FLOOR)
    rhoStarR = max(rhoStarR, RHO_FLOOR)

    utL = -uL * nyu + vL * nxu
    utR = -uR * nyu + vR * nxu

    uStarL = SM * nxu - utL * nyu
    vStarL = SM * nyu + utL * nxu
    uStarR = SM * nxu - utR * nyu
    vStarR = SM * nyu + utR * nxu

    EStarL = ((SL - unL) * UL3 - pL * unL + pStar * SM) / denL
    EStarR = ((SR - unR) * UR3 - pR * unR + pStar * SM) / denR

    if use_hll_fallback == 1:
        if (not math.isfinite(EStarL)) or (not math.isfinite(EStarR)):
            return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)
        kineticL = 0.5 * rhoStarL * (uStarL * uStarL + vStarL * vStarL)
        kineticR = 0.5 * rhoStarR * (uStarR * uStarR + vStarR * vStarR)
        pCheckL = (gamma - 1.0) * (EStarL - kineticL)
        pCheckR = (gamma - 1.0) * (EStarR - kineticR)
        if pCheckL <= P_FLOOR or pCheckR <= P_FLOOR:
            return hll_davis_flux_prim_scalar(rhoL, uL, vL, pL, rhoR, uR, vR, pR, nx, ny, gamma)

    ULs0 = rhoStarL
    ULs1 = rhoStarL * uStarL
    ULs2 = rhoStarL * vStarL
    ULs3 = EStarL
    URs0 = rhoStarR
    URs1 = rhoStarR * uStarR
    URs2 = rhoStarR * vStarR
    URs3 = EStarR

    if SM >= 0.0:
        F0 = FL0 + SL * (ULs0 - UL0)
        F1 = FL1 + SL * (ULs1 - UL1)
        F2 = FL2 + SL * (ULs2 - UL2)
        F3 = FL3 + SL * (ULs3 - UL3)
    else:
        F0 = FR0 + SR * (URs0 - UR0)
        F1 = FR1 + SR * (URs1 - UR1)
        F2 = FR2 + SR * (URs2 - UR2)
        F3 = FR3 + SR * (URs3 - UR3)
    return F0 * mag_n, F1 * mag_n, F2 * mag_n, F3 * mag_n

###############################################################################
# 7) Resíduo. Retorna também o campo theta para permitir congelamento.
###############################################################################
@njit(cache=True)
def build_residual_fast_numba(
    U, gamma, inflow_primitive, p_out, outlet_pressure_mode, direct_supersonic_inflow,
    direct_slip_wall_flux,
    beta_muscl, limiter_kappa,
    boundary_first_order, use_hll_fallback, shock_pratio,
    owner, neigh, bc_code, fnormal, fcenter,
    centroids, areas, neighbor_matrix, face_centers,
    lsq_neigh, lsq_coef, qref, inv_Lref,
    use_frozen_theta, theta_frozen
):
    n = U.shape[0]
    R = np.zeros_like(U)
    W = compute_primitives_all_numba(U, gamma)

    gradW = np.zeros((n, 4, 2), dtype=np.float64)
    if beta_muscl > 0.0:
        grad = compute_gradients_lsq_numba(W, lsq_neigh, lsq_coef)
        if use_frozen_theta == 1:
            theta = theta_frozen
        else:
            theta = compute_venkat_theta_numba(
                W, grad, neighbor_matrix, face_centers, centroids, areas,
                limiter_kappa, qref, inv_Lref
            )
        for i in range(n):
            for q in range(4):
                t = theta[i, q]
                gradW[i, q, 0] = grad[i, q, 0] * t
                gradW[i, q, 1] = grad[i, q, 1] * t
    else:
        theta = np.ones((n, 4), dtype=np.float64)

    fallback_count = 0
    count_in = 0
    count_out = 0
    count_wall = 0
    count_internal = 0
    count_reverse_out = 0
    count_outlet_pressure = 0
    count_outlet_supersonic = 0
    count_outlet_subsonic = 0
    min_outlet_normal_mach = math.inf
    mdot_in_b = 0.0
    mdot_out_b = 0.0

    for f in range(owner.shape[0]):
        i = owner[f]
        j = neigh[f]
        bc = bc_code[f]
        nx = fnormal[f, 0]
        ny = fnormal[f, 1]
        fx = fcenter[f, 0]
        fy = fcenter[f, 1]
        direct_inflow_face = False
        direct_wall_face = False

        # Sem células ghost no LSQ, a extrapolação MUSCL nas fronteiras não é
        # formalmente de segunda ordem. Por isso, por padrão, faces de contorno
        # usam o estado de célula na face interna.
        use_owner_reconstruction = True
        if j < 0 and boundary_first_order == 1:
            use_owner_reconstruction = False

        if use_owner_reconstruction and beta_muscl > 0.0:
            dix = fx - centroids[i, 0]
            diy = fy - centroids[i, 1]
            WL0 = W[i, 0] + beta_muscl * (gradW[i, 0, 0] * dix + gradW[i, 0, 1] * diy)
            WL1 = W[i, 1] + beta_muscl * (gradW[i, 1, 0] * dix + gradW[i, 1, 1] * diy)
            WL2 = W[i, 2] + beta_muscl * (gradW[i, 2, 0] * dix + gradW[i, 2, 1] * diy)
            WL3 = W[i, 3] + beta_muscl * (gradW[i, 3, 0] * dix + gradW[i, 3, 1] * diy)
        else:
            WL0 = W[i, 0]
            WL1 = W[i, 1]
            WL2 = W[i, 2]
            WL3 = W[i, 3]

        if not primitive_is_admissible_scalar(WL0, WL1, WL2, WL3):
            WL0 = W[i, 0]
            WL1 = W[i, 1]
            WL2 = W[i, 2]
            WL3 = W[i, 3]
            fallback_count += 1

        if j >= 0:
            if beta_muscl > 0.0:
                djx = fx - centroids[j, 0]
                djy = fy - centroids[j, 1]
                WR0 = W[j, 0] + beta_muscl * (gradW[j, 0, 0] * djx + gradW[j, 0, 1] * djy)
                WR1 = W[j, 1] + beta_muscl * (gradW[j, 1, 0] * djx + gradW[j, 1, 1] * djy)
                WR2 = W[j, 2] + beta_muscl * (gradW[j, 2, 0] * djx + gradW[j, 2, 1] * djy)
                WR3 = W[j, 3] + beta_muscl * (gradW[j, 3, 0] * djx + gradW[j, 3, 1] * djy)
            else:
                WR0 = W[j, 0]
                WR1 = W[j, 1]
                WR2 = W[j, 2]
                WR3 = W[j, 3]
            if not primitive_is_admissible_scalar(WR0, WR1, WR2, WR3):
                WR0 = W[j, 0]
                WR1 = W[j, 1]
                WR2 = W[j, 2]
                WR3 = W[j, 3]
                fallback_count += 1
            count_internal += 1
        else:
            mag = math.hypot(nx, ny)
            nxu = nx / max(mag, SMALL)
            nyu = ny / max(mag, SMALL)
            if bc == BC_INFLOW:
                WR0 = inflow_primitive[0]
                WR1 = inflow_primitive[1]
                WR2 = inflow_primitive[2]
                WR3 = inflow_primitive[3]
                direct_inflow_face = direct_supersonic_inflow == 1
                count_in += 1
            elif bc == BC_OUTFLOW:
                unL = WL1 * nxu + WL2 * nyu
                aL = math.sqrt(max(gamma * max(WL3, P_FLOOR) / max(WL0, RHO_FLOOR), 1.0e-30))
                normal_mach = unL / max(aL, SMALL)
                min_outlet_normal_mach = min(min_outlet_normal_mach, normal_mach)
                if normal_mach >= 1.0:
                    count_outlet_supersonic += 1
                else:
                    count_outlet_subsonic += 1

                WR0 = WL0
                WR1 = WL1
                WR2 = WL2

                if outlet_pressure_mode == OUTLET_EXTRAPOLATE:
                    WR3 = WL3
                elif outlet_pressure_mode == OUTLET_PRESSURE_ALWAYS:
                    # Pressure outlet: impõe P_out independentemente do Mach local.
                    # Correto quando a saída estacionária é subsônica (atrás do choque).
                    WR3 = max(p_out, P_FLOOR)
                    count_outlet_pressure += 1
                else:
                    # Contrapressão fisicamente consistente: se a saída é
                    # supersônica, nenhuma informação entra pela fronteira;
                    # caso contrário, especifica-se apenas a pressão estática.
                    if unL >= aL:
                        WR3 = WL3
                    else:
                        WR3 = max(p_out, P_FLOOR)
                        count_outlet_pressure += 1

                if unL < 0.0:
                    count_reverse_out += 1
                count_out += 1
            else:
                if direct_slip_wall_flux == 1:
                    # Fluxo exato de parede impermeável para Euler. A pressão é
                    # extrapolada da célula interna; massa e energia através da
                    # parede são identicamente nulas.
                    direct_wall_face = True
                    WR0 = WL0
                    WR1 = WL1
                    WR2 = WL2
                    WR3 = WL3
                else:
                    unL = WL1 * nxu + WL2 * nyu
                    WR0 = WL0
                    WR1 = WL1 - 2.0 * unL * nxu
                    WR2 = WL2 - 2.0 * unL * nyu
                    WR3 = WL3
                count_wall += 1

        if direct_wall_face:
            # fnormal já contém o comprimento da aresta; logo p*n fornece o
            # fluxo integrado diretamente, sem normalização adicional.
            F0 = 0.0
            F1 = max(WL3, P_FLOOR) * nx
            F2 = max(WL3, P_FLOOR) * ny
            F3 = 0.0
        elif direct_inflow_face:
            # Entrada supersônica: todas as características entram. Portanto o
            # fluxo da face é exatamente o fluxo físico do estado prescrito;
            # ele não pode depender do estado interno durante o transiente.
            mag = math.hypot(nx, ny)
            nxu = nx / max(mag, SMALL)
            nyu = ny / max(mag, SMALL)
            Ub0, Ub1, Ub2, Ub3 = primitive_to_conserv_scalar(
                WR0, WR1, WR2, WR3, gamma
            )
            F0, F1, F2, F3 = flux_fisico_scalar(
                Ub0, Ub1, Ub2, Ub3, nxu, nyu, gamma
            )
            F0 *= mag
            F1 *= mag
            F2 *= mag
            F3 *= mag
        else:
            F0, F1, F2, F3 = hllc_flux_prim_scalar(
                WL0, WL1, WL2, WL3, WR0, WR1, WR2, WR3, nx, ny, gamma,
                use_hll_fallback, shock_pratio
            )
        R[i, 0] -= F0
        R[i, 1] -= F1
        R[i, 2] -= F2
        R[i, 3] -= F3
        if j >= 0:
            R[j, 0] += F0
            R[j, 1] += F1
            R[j, 2] += F2
            R[j, 3] += F3
        else:
            if bc == BC_INFLOW:
                mdot_in_b += F0
            elif bc == BC_OUTFLOW:
                mdot_out_b += F0

    return (R, fallback_count, count_in, count_out, count_wall, count_internal,
            count_reverse_out, count_outlet_pressure, count_outlet_supersonic,
            count_outlet_subsonic, min_outlet_normal_mach,
            theta, mdot_in_b, mdot_out_b)


@njit(cache=True)
def rk2_update_fast_numba(U, R0, R1, dt_cell, areas):
    n = U.shape[0]
    Unew = np.empty_like(U)
    for i in range(n):
        fac = dt_cell[i] / areas[i]
        for q in range(4):
            Ustage_q = U[i, q] + fac * R0[i, q]
            Unew[i, q] = 0.5 * U[i, q] + 0.5 * (Ustage_q + fac * R1[i, q])
    return Unew


@njit(cache=True)
def compute_residual_components_numba(R, areas):
    n = R.shape[0]
    comp = np.zeros(4, dtype=np.float64)
    for i in range(n):
        invA = 1.0 / areas[i]
        for q in range(4):
            val = R[i, q] * invA
            comp[q] += val * val
    for q in range(4):
        comp[q] = math.sqrt(comp[q] / n)
    total = math.sqrt(comp[0]*comp[0] + comp[1]*comp[1] + comp[2]*comp[2] + comp[3]*comp[3])
    return total, comp


@njit(cache=True)
def compute_true_residual_l2_nondim_numba(R, areas, Uref, Lref, Vref):
    """
    Norma L2 absoluta adimensionalizada do resíduo conservativo verdadeiro.

    R é o resíduo de volume finito, isto é, a soma dos fluxos nas faces.
    R/area tem unidade de dU/dt. Multiplicamos por tref=Lref/Vref e
    dividimos por uma escala Uref[q] de cada variável conservativa.

    A integral discreta é ponderada pela área das células; assim, refinar uma
    região da malha não muda artificialmente o peso dessa região na norma.
    Essa é a medida usada como critério único de parada.
    """
    acc = 0.0
    total_area = 0.0
    tref = Lref / max(Vref, SMALL)
    for i in range(R.shape[0]):
        invA = 1.0 / areas[i]
        total_area += areas[i]
        for q in range(4):
            val = R[i, q] * invA
            val_nd = val * tref / max(Uref[q], SMALL)
            acc += areas[i] * val_nd * val_nd
    return math.sqrt(acc / max(4.0 * total_area, SMALL))


@njit(cache=True)
def compute_solution_delta_numba(U_old, U_new, Uref):
    """Variação RMS adimensional, equilibrada entre as quatro equações."""
    num = 0.0
    den = 0.0
    for i in range(U_old.shape[0]):
        for q in range(4):
            scale = max(Uref[q], SMALL)
            d = (U_new[i, q] - U_old[i, q]) / scale
            old = U_old[i, q] / scale
            num += d * d
            den += old * old
    return math.sqrt(num) / (math.sqrt(den) + 1.0e-300)


@njit(cache=True)
def compute_stats_numba(U, gamma):
    rho_min = 1.0e300
    rho_max = -1.0e300
    p_min = 1.0e300
    p_max = -1.0e300
    M_min = 1.0e300
    M_max = 0.0
    subsonic_cells = 0
    for i in range(U.shape[0]):
        rho, u, v, p = conserv_to_primitive_scalar(U[i, 0], U[i, 1], U[i, 2], U[i, 3], gamma)
        rho = max(rho, RHO_FLOOR)
        p = max(p, P_FLOOR)
        a = math.sqrt(gamma * p / rho)
        M = math.sqrt(u * u + v * v) / max(a, SMALL)
        if rho < rho_min:
            rho_min = rho
        if rho > rho_max:
            rho_max = rho
        if p < p_min:
            p_min = p
        if p > p_max:
            p_max = p
        if M < M_min:
            M_min = M
        if M > M_max:
            M_max = M
        if M < 1.0:
            subsonic_cells += 1
    return rho_min, rho_max, p_min, p_max, M_min, M_max, subsonic_cells


@njit(cache=True)
def compute_mass_balance_numba(U, owner, neigh, bc_code, fnormal, gamma):
    mdot_net = 0.0
    mdot_in = 0.0
    mdot_out = 0.0
    for f in range(owner.shape[0]):
        if neigh[f] != -1:
            continue
        i = owner[f]
        nx = fnormal[f, 0]
        ny = fnormal[f, 1]
        mag = math.hypot(nx, ny)
        if mag < SMALL:
            continue
        nxu = nx / mag
        nyu = ny / mag
        rho, u, v, p = conserv_to_primitive_scalar(U[i, 0], U[i, 1], U[i, 2], U[i, 3], gamma)
        flux_m = rho * (u * nxu + v * nyu) * mag
        mdot_net += flux_m
        if bc_code[f] == BC_INFLOW:
            mdot_in += flux_m
        elif bc_code[f] == BC_OUTFLOW:
            mdot_out += flux_m
    balance = abs(mdot_net) / max(abs(mdot_in), 1.0e-300)
    return mdot_in, mdot_out, mdot_net, balance


@njit(cache=True)
def count_unsafe_numba(U, gamma, rho_safe, p_safe):
    """
    Conta células com estado não finito ou abaixo de limiares de segurança
    (rho_safe, p_safe), que ficam bem acima dos pisos absolutos. Permite
    rejeitar um passo perigoso ANTES de grampear no piso, em vez de explodir.
    """
    n_unsafe = 0
    all_finite = True
    for i in range(U.shape[0]):
        rho = U[i, 0]
        if not math.isfinite(rho) or rho <= RHO_FLOOR:
            all_finite = False
            n_unsafe += 1
            continue
        u = U[i, 1] / rho
        v = U[i, 2] / rho
        kinetic = 0.5 * rho * (u * u + v * v)
        p = (gamma - 1.0) * (U[i, 3] - kinetic)
        if not (
            math.isfinite(u) and math.isfinite(v)
            and math.isfinite(U[i, 3]) and math.isfinite(p)
        ):
            all_finite = False
            n_unsafe += 1
        elif rho < rho_safe or p < p_safe:
            n_unsafe += 1
    return n_unsafe, all_finite

###############################################################################
# 8) Inicialização e parâmetros
###############################################################################
def inicializar_uniforme(num_cel, rho0, u0, v0, p0, gamma):
    U = np.zeros((num_cel, 4), dtype=np.float64)
    Uin = primitive_to_conserv(np.array([rho0, u0, v0, p0], dtype=np.float64), gamma)
    for i in range(num_cel):
        U[i] = Uin
    return U


def razao_area_mach(M, gamma):
    """Relação A/A* isentrópica quase-1D para gás perfeito."""
    M = float(M)
    if M <= 0.0:
        raise ValueError("Mach deve ser positivo na relação área-Mach.")
    expo = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    termo = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M * M)
    return (termo ** expo) / M


def mach_supersonico_da_razao_area(area_ratio, gamma):
    """Raiz supersônica da relação área-Mach por bisseção, sem dependência extra."""
    target = max(float(area_ratio), 1.0)
    if target <= 1.0 + 1.0e-14:
        return 1.0

    lo = 1.0
    hi = 2.0
    while razao_area_mach(hi, gamma) < target and hi < 100.0:
        hi *= 2.0
    if razao_area_mach(hi, gamma) < target:
        raise ValueError(f"Não foi possível inverter A/A*={target:.8g} no ramo supersônico.")

    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if razao_area_mach(mid, gamma) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mach_subsonico_da_razao_area(area_ratio, gamma):
    """Inversão da relação área–Mach no ramo 0<M<=1 (bisseção)."""
    target = float(area_ratio)
    if target < 1.0 - 1.0e-10:
        raise ValueError(f"A/A*={target:.9g} é incompatível com fluxo isentrópico.")
    if target <= 1.0 + 1.0e-12:
        return 1.0
    lo, hi = 1.0e-12, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if razao_area_mach(mid, gamma) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def prandtl_meyer_graus(M, gamma):
    """Ângulo de expansão isentrópica ν(M) em graus; não é equação de choque."""
    if M < 1.0:
        return math.nan
    s = math.sqrt(max(M * M - 1.0, 0.0))
    nu = math.sqrt((gamma + 1) / (gamma - 1)) * math.atan(
        math.sqrt((gamma - 1) / (gamma + 1)) * s
    ) - math.atan(s)
    return math.degrees(nu)


def calcular_referencia_choque(params, x_s_over_L):
    """
    Modelo quase-1D para choque normal na divergente PLANA.
    - antes do choque: relações isentrópicas e ramo supersônico;
    - no choque: Rankine–Hugoniot (p, rho e M);
    - após choque: ramo subsônico com perda de p_total, T_total constante;
    - saída: p_back calculada para uma posição escolhida do choque.

    ATENÇÃO: não se trata de previsão exata da posição do choque em Euler 2D.
    """
    gamma = float(params["gamma"])
    rho_in, p_in = float(params["rho0"]), float(params["P0"])
    vel_in = math.hypot(float(params["u0"]), float(params["v0"]))
    a_in = math.sqrt(gamma * p_in / rho_in)
    M_in = vel_in / a_in
    if not M_in > 1.0:
        raise ValueError("Entrada precisa ser supersônica para este exemplo.")
    if not 0.0 < x_s_over_L < 1.0:
        raise ValueError("SHOCK_X_OVER_L deve pertencer a (0,1).")
    x_in = float(params.get("min_x", X_GARGANTA_M))
    x_ex = float(params.get("max_x", X_SAIDA_M))
    xs = x_in + x_s_over_L * (x_ex - x_in)
    tau_in = 1.0 + 0.5 * (gamma - 1) * M_in**2
    Tt = float(params["T0"]) * tau_in
    pt1 = p_in * tau_in ** (gamma / (gamma - 1))
    Astar1 = f(x_in) / razao_area_mach(M_in, gamma)
    Ar1s = f(xs) / Astar1
    M1 = mach_supersonico_da_razao_area(Ar1s, gamma)
    tau1 = 1.0 + 0.5 * (gamma - 1) * M1 * M1
    p1 = pt1 / tau1 ** (gamma / (gamma - 1))
    T1 = Tt / tau1
    rho1 = p1 / (R_GAS * T1)

    # Relações de salto do choque normal, gás perfeito.
    p2_p1 = 1.0 + 2.0 * gamma / (gamma + 1) * (M1 * M1 - 1.0)
    rho2_rho1 = (gamma + 1) * M1 * M1 / ((gamma - 1) * M1 * M1 + 2.0)
    M2 = math.sqrt((1.0 + 0.5 * (gamma - 1) * M1 * M1)
                   / (gamma * M1 * M1 - 0.5 * (gamma - 1)))
    p2 = p1 * p2_p1
    rho2 = rho1 * rho2_rho1
    T2 = p2 / (R_GAS * rho2)
    tau2 = 1.0 + 0.5 * (gamma - 1) * M2 * M2
    pt2 = p2 * tau2 ** (gamma / (gamma - 1))
    Astar2 = f(xs) / razao_area_mach(M2, gamma)
    M_exit = mach_subsonico_da_razao_area(f(x_ex) / Astar2, gamma)
    tau_exit = 1.0 + 0.5 * (gamma - 1) * M_exit * M_exit
    p_back = pt2 / tau_exit ** (gamma / (gamma - 1))
    T_exit = Tt / tau_exit
    rho_exit = p_back / (R_GAS * T_exit)
    mdot_in = rho_in * vel_in * (2.0 * f(x_in))
    mdot_pre = rho1 * M1 * math.sqrt(gamma * R_GAS * T1) * (2.0 * f(xs))
    mdot_post = rho2 * M2 * math.sqrt(gamma * R_GAS * T2) * (2.0 * f(xs))
    mdot_exit = rho_exit * M_exit * math.sqrt(gamma * R_GAS * T_exit) * (2.0 * f(x_ex))
    p_exit_isen = pt1 / (
        (1 + 0.5 * (gamma - 1) * mach_supersonico_da_razao_area(f(x_ex) / Astar1, gamma) ** 2)
        ** (gamma / (gamma - 1))
    )
    return dict(
        x_s=xs, x_s_over_L=x_s_over_L, M_in=M_in, Tt=Tt, pt1=pt1,
        Astar1=Astar1, Astar2=Astar2, M1=M1, M2=M2,
        p1=p1, T1=T1, rho1=rho1, p2=p2, T2=T2, rho2=rho2,
        pt2=pt2, p_back=p_back, M_exit=M_exit, T_exit=T_exit,
        p_exit_isen=p_exit_isen, p2_p1=p2_p1, rho2_rho1=rho2_rho1,
        mdot_in_kg_s_m=mdot_in, mdot_pre_kg_s_m=mdot_pre,
        mdot_post_kg_s_m=mdot_post, mdot_exit_kg_s_m=mdot_exit,
        pt_ratio=pt2 / pt1,
        nu_1_deg=prandtl_meyer_graus(M1, gamma),
        nu_exit_isen_deg=prandtl_meyer_graus(
            mach_supersonico_da_razao_area(f(x_ex) / Astar1, gamma), gamma
        ),
    )


def estado_referencia_choque_em_x(x, params, ref):
    """Estado quase-1D [rho, u_módulo, p, Mach] na posição x."""
    gamma = float(params["gamma"])
    if x < ref["x_s"]:
        M = mach_supersonico_da_razao_area(f(x) / ref["Astar1"], gamma)
        pt = ref["pt1"]
    else:
        M = mach_subsonico_da_razao_area(f(x) / ref["Astar2"], gamma)
        pt = ref["pt2"]
    tau = 1.0 + 0.5 * (gamma - 1) * M * M
    T = ref["Tt"] / tau
    p = pt / tau ** (gamma / (gamma - 1))
    rho = p / (R_GAS * T)
    velocity = M * math.sqrt(gamma * R_GAS * T)
    return rho, velocity, p, M


def inicializar_quasi_1d_com_choque(centroids, params):
    """Chute: expansão supersônica + salto normal + difusor subsônico."""
    ref = params["_shock_reference"]
    gamma = float(params["gamma"])
    wall_aligned = bool(params.get("initialization_wall_aligned", True))
    U = np.empty((centroids.shape[0], 4), dtype=np.float64)
    for i, (x, y) in enumerate(centroids):
        rho, speed, p, _ = estado_referencia_choque_em_x(float(x), params, ref)
        slope = 0.0
        if wall_aligned:
            slope = max(-1.0, min(1.0, float(y) / f(float(x)))) * math.tan(SEMIANGULO_DIVERGENTE_RAD)
        u = speed / math.sqrt(1.0 + slope * slope)
        U[i] = primitive_to_conserv(
            np.array([rho, u, u * slope, p], dtype=np.float64), gamma
        )
    return U


def inicializar_isentropico_supersonico(centroids, params):
    """
    Chute inicial quase-1D no ramo supersônico do divergente plano.

    As condições totais são deduzidas do estado estático prescrito na garganta.
    A componente transversal apenas alinha gradualmente o vetor velocidade às
    paredes; o módulo continua correspondente ao Mach isentrópico local. Nada
    deste perfil é reaplicado depois da iteração zero.
    """
    gamma = float(params["gamma"])
    rho_in = float(params["rho0"])
    p_in = float(params["P0"])
    u_in = float(params["u0"])
    v_in = float(params["v0"])
    a_in = math.sqrt(gamma * p_in / rho_in)
    M_in = math.hypot(u_in, v_in) / a_in
    if M_in <= 1.0:
        raise ValueError(
            "initialization_mode='isentropic_supersonic' requer Mach de entrada > 1. "
            f"Valor calculado: M={M_in:.8f}."
        )

    fac_in = 1.0 + 0.5 * (gamma - 1.0) * M_in * M_in
    T_in = p_in / (rho_in * R_GAS)
    T_total = T_in * fac_in
    p_total = p_in * (fac_in ** (gamma / (gamma - 1.0)))
    area_ratio_in = razao_area_mach(M_in, gamma)
    half_height_in = f(float(params.get("min_x", X_GARGANTA_M)))
    wall_aligned = bool(params.get("initialization_wall_aligned", True))

    U = np.empty((centroids.shape[0], 4), dtype=np.float64)
    for i in range(centroids.shape[0]):
        x = float(centroids[i, 0])
        y = float(centroids[i, 1])
        half_height = max(f(x), SMALL)

        # Para uma formulação 2D plana, A é proporcional à altura do canal.
        area_ratio = area_ratio_in * max(half_height / half_height_in, 1.0)
        M = mach_supersonico_da_razao_area(area_ratio, gamma)
        fac = 1.0 + 0.5 * (gamma - 1.0) * M * M
        T = T_total / fac
        p = p_total / (fac ** (gamma / (gamma - 1.0)))
        rho = p / (R_GAS * T)
        speed = M * math.sqrt(gamma * R_GAS * T)

        slope = 0.0
        if wall_aligned:
            eta = max(-1.0, min(1.0, y / half_height))
            slope = eta * math.tan(SEMIANGULO_DIVERGENTE_RAD)
        u = speed / math.sqrt(1.0 + slope * slope)
        v = u * slope
        U[i] = primitive_to_conserv(
            np.array([rho, u, v, p], dtype=np.float64), gamma
        )
    return U


def inicializar_estado(centroids, params):
    mode = str(params.get("initialization_mode", "uniform")).strip().lower()
    if mode in ("uniform", "uniforme"):
        return inicializar_uniforme(
            centroids.shape[0], params["rho0"], params["u0"],
            params["v0"], params["P0"], params["gamma"]
        )
    if mode in ("quasi_1d_normal_shock", "normal_shock", "shock"):
        return inicializar_quasi_1d_com_choque(centroids, params)
    if mode in (
        "isentropic_supersonic", "isentropic", "quasi_1d",
        "quasi-1d", "isentrópico", "isentropico"
    ):
        return inicializar_isentropico_supersonico(centroids, params)
    raise ValueError(
        "initialization_mode deve ser 'uniform', 'isentropic_supersonic' ou 'quasi_1d_normal_shock'. "
        f"Valor recebido: {params.get('initialization_mode')!r}"
    )


def validar_parametros_fisicos_numericos(params):
    """Falha cedo para configurações que tornariam Euler/RK2 mal definidos."""
    positive = (
        "rho0", "P0", "T0", "gamma", "CFL0", "CFLmax_first",
        "CFLmax_muscl", "CFL_ramp", "eps_res", "eps_mass_balance",
        "eps_delta_U",
    )
    for key in positive:
        value = float(params[key])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{key} deve ser finito e positivo; recebido {value!r}.")
    if float(params["gamma"]) <= 1.0:
        raise ValueError("gamma deve ser maior que 1 para o fechamento de gás perfeito.")
    if int(params["max_iter"]) < 1:
        raise ValueError("max_iter deve ser pelo menos 1.")
    if float(params["max_x"]) <= float(params["min_x"]):
        raise ValueError("max_x deve ser maior que min_x.")
    if float(params.get("limiter_kappa", 0.0)) <= 0.0:
        raise ValueError("limiter_kappa deve ser positivo.")
    eos_ratio = float(params["P0"]) / (
        float(params["rho0"]) * R_GAS * float(params["T0"])
    )
    if abs(eos_ratio - 1.0) > 1.0e-3:
        raise ValueError(
            "Estado de entrada inconsistente com p=rho*R*T: "
            f"P0/(rho0*R*T0)={eos_ratio:.8f}."
        )


###############################################################################
# 9) Laço principal RK2 explícito com resíduo consistente, limitador congelável
#    e rejeicao de passo com recuo de CFL.
###############################################################################
def estimar_posicao_choque_y0(centroids, U, gamma, x_min, x_max,
                              y_band_m=0.006, n_bins=180):
    """Estimativa DIAGNOSTICA de x_s por max(dp/dx) na faixa |y| < y_band_m.

    O choque nao e imposto nem corrigido com este monitor. O metodo de
    identificacao e sensivel a malha e a oscilacoes; usar como tendencia.
    """
    xy = np.asarray(centroids)
    W = compute_primitives_all(U, gamma)
    x = xy[:, 0]
    y = xy[:, 1]
    p = W[:, 3]
    sel = np.isfinite(p) & (abs(y) <= y_band_m)
    if np.count_nonzero(sel) < 100:
        return math.nan, math.nan
    edges = np.linspace(x_min, x_max, int(n_bins) + 1)
    total, _ = np.histogram(x[sel], bins=edges, weights=p[sel])
    count, _ = np.histogram(x[sel], bins=edges)
    xc = 0.5 * (edges[:-1] + edges[1:])
    valid = count >= 1
    if np.count_nonzero(valid) < int(n_bins) // 4:
        return math.nan, math.nan
    pav = np.full(len(xc), np.nan)
    pav[valid] = total[valid] / count[valid]
    # Interpolar lacunas e suavizar discretamente antes de derivar.
    pav[~valid] = np.interp(xc[~valid], xc[valid], pav[valid])
    smooth = np.convolve(np.pad(pav, (2, 2), mode='edge'),
                         np.ones(5, dtype=float) / 5.0, mode='valid')
    gradp = np.gradient(smooth, xc)
    L = x_max - x_min
    search = (xc >= x_min + 0.20 * L) & (xc <= x_min + 0.95 * L)
    if not np.any(search):
        return math.nan, math.nan
    ids = np.flatnonzero(search)
    k = ids[int(np.argmax(gradp[search]))]
    # Evita registrar como choque uma perturbacao suavissima.
    if gradp[k] < 1.5e6:
        return math.nan, float(gradp[k])
    return float(xc[k]), float(gradp[k])


def salvar_checkpoint_restart(centroids, U, gamma, folder, iter_global, params,
                               save_snapshot=False):
    """Salva campo carregavel novamente, APOS RK2; substituicao atomica."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    current = folder / 'restart_ultimo.csv'
    temporary = folder / 'restart_ultimo.csv.tmp'
    final_primitives_dataframe(centroids, U, gamma).to_csv(temporary, index=False)
    temporary.replace(current)
    metadata = {
        'iteracoes_acumuladas': int(iter_global),
        'arquivo_campo': current.name,
        'p_back_Pa': float(params['P_out']),
        'gamma': float(gamma),
        'num_celulas': int(len(centroids)),
        'CFL0': float(params['CFL0']),
        'CFLmax_muscl': float(params['CFLmax_muscl']),
        'spatial_order': str(params['spatial_order']),
        'observacao': 'Estado apos a ultima atualizacao RK2; preservar mesma malha.'
    }
    mtmp = folder / 'restart_ultimo.json.tmp'
    mtmp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    mtmp.replace(folder / 'restart_ultimo.json')
    if save_snapshot:
        snapshot = folder / f'restart_{int(iter_global):09d}.csv'
        # Nao recalcule/reescreva 3 MB pela segunda vez.
        import shutil
        shutil.copyfile(current, snapshot)
    return current


def simular_euler_2D(celulas, faces, params, lsq_neigh, lsq_coef, U_initial=None):
    validar_parametros_fisicos_numericos(params)
    gamma = params["gamma"]
    spatial_order = resolve_spatial_order(params)
    ramp_mode = resolve_muscl_ramp_mode(params)
    outlet_pressure_mode = resolve_outlet_pressure_mode(params)
    boundary_first_order = resolve_muscl_boundary_order(params)
    use_hll_fallback = resolve_riemann_fallback(params)
    shock_pratio = float(params.get("shock_fix_pratio", 0.0))
    areas = celulas["areas"]
    normals = celulas["normals"]
    centroids = celulas["centroides"]
    neighbor_matrix = celulas["neighbor"]
    face_centers = celulas["face_centers"]

    owner = faces["owner"]
    neigh = faces["neighbor"]
    bc_code = faces["bc_code"]
    fnormal = faces["normal"]
    fcenter = faces["center"]

    num_cel = areas.shape[0]
    base_global_iter = int(params.get("restart_global_offset", 0))
    cp_every = int(params.get("checkpoint_every", 0))
    cp_keep_every = int(params.get("checkpoint_keep_every", 0))
    shock_monitor_every = max(1, int(params.get("shock_monitor_interval", 1000)))
    diagnostic_outdir = params.get("diagnostic_output_dir", None)
    shock_monitor = []
    inflow_primitive = np.array([params["rho0"], params["u0"], params["v0"], params["P0"]], dtype=np.float64)
    direct_supersonic_inflow = int(bool(params.get("supersonic_inflow_direct_flux", False)))
    direct_slip_wall_flux = int(bool(params.get("direct_slip_wall_flux", True)))
    require_supersonic_outlet = bool(params.get("require_supersonic_outlet", False))
    required_outlet_mach = max(1.0, float(params.get("outlet_min_normal_mach", 1.0)))

    if not np.any(bc_code == BC_OUTFLOW):
        raise ValueError("Nenhuma face de saída foi identificada na malha.")
    if require_supersonic_outlet and outlet_pressure_mode != OUTLET_EXTRAPOLATE:
        raise ValueError(
            "require_supersonic_outlet=True só é compatível com "
            "outlet_pressure_mode='extrapolate'. Para um caso com contrapressão e "
            "saída subsônica, desative esse requisito e use uma pressure outlet."
        )

    # Escalas de referência.
    rho_ref = max(params["rho0"], RHO_FLOOR)
    p_ref = max(params["P0"], P_FLOOR)
    a0 = math.sqrt(gamma * p_ref / rho_ref)
    Vmag0 = math.sqrt(params["u0"]**2 + params["v0"]**2)

    if direct_supersonic_inflow == 1:
        inflow_faces = np.where(bc_code == BC_INFLOW)[0]
        if inflow_faces.size == 0:
            raise ValueError("Nenhuma face de entrada foi identificada na malha.")
        min_mach_into_domain = math.inf
        for face_id in inflow_faces:
            nx = fnormal[face_id, 0]
            ny = fnormal[face_id, 1]
            mag = math.hypot(nx, ny)
            mach_into = -(
                params["u0"] * nx / max(mag, SMALL)
                + params["v0"] * ny / max(mag, SMALL)
            ) / a0
            min_mach_into_domain = min(min_mach_into_domain, mach_into)
        if min_mach_into_domain <= 1.0:
            raise ValueError(
                "supersonic_inflow_direct_flux=True exige Mach normal de entrada > 1 "
                f"em todas as faces; mínimo encontrado={min_mach_into_domain:.8f}."
            )

    # Para o limitador em primitivas, usar velocidade + som é uma escala robusta.
    Vref_limiter = Vmag0 + a0
    qref = np.array([
        rho_ref,
        max(Vref_limiter, 1.0),
        max(Vref_limiter, 1.0),
        p_ref,
    ], dtype=np.float64)

    # Para a norma do resíduo, usar uma escala física das variáveis conservativas.
    Vref_res = max(Vmag0, a0, 1.0)
    Lref = max(params["max_x"] - params["min_x"], SMALL)
    E_ref = p_ref / (gamma - 1.0) + 0.5 * rho_ref * Vref_res * Vref_res
    Uref_res = np.array([
        rho_ref,
        rho_ref * Vref_res,
        rho_ref * Vref_res,
        max(E_ref, SMALL),
    ], dtype=np.float64)

    inv_Lref = 1.0 / Lref

    if U_initial is None:
        U = inicializar_estado(centroids, params)
    else:
        U = np.asarray(U_initial, dtype=np.float64).copy()
        if U.shape != (num_cel, 4):
            raise ValueError(f"U_initial deve ter shape {(num_cel, 4)}, mas recebeu {U.shape}.")
    U = enforce_admissibility_numba(U, gamma)

    restart_beta = clamp01(params.get("continuation_restart_beta", 0.0))
    restart_active = U_initial is not None and restart_beta > 0.0
    if restart_active and not (
        spatial_order == SPATIAL_TWO_PHASE and ramp_mode == "staged"
    ):
        raise ValueError(
            "continuation_restart_beta > 0 requer spatial_order='two_phase' "
            "e muscl_ramp_mode='staged'."
        )

    history = {
        "iter_global": [], "iter_adicional": [],
        "res_abs_l2_nd": [], "res_abs_l2_nd_rel": [],
        "res_total": [], "res_rel_total": [],
        "res_rho": [], "res_rhou": [], "res_rhov": [], "res_E": [],
        "res_rel_rho": [], "res_rel_rhou": [], "res_rel_rhov": [], "res_rel_E": [],
        "res_rel_rms_components": [],
        "dt_min": [], "CFL": [], "beta_muscl": [],
        "mass_balance": [], "mdot_in": [], "mdot_out": [], "delta_U": [],
        "rho_min": [], "rho_max": [], "p_min": [], "p_max": [],
        "M_min": [], "M_max": [], "subsonic_cells": [],
        "fallbacks": [], "reverse_outflow": [],
        "outlet_pressure_faces": [], "outlet_supersonic_faces": [],
        "outlet_subsonic_faces": [], "outlet_min_normal_mach": [],
        "theta_min": [], "theta_mean": [], "cfl_scale_next": [],
        "ramp_state": [], "ramp_reason": [],
        "ramp_stable_steps": [], "res_growth_ratio": [],
        "ramp_reference_ratio": [],
        "continuation_stage": [], "continuation_stage_iter": [],
        "continuation_beta_step": [], "continuation_trend_ratio": [],
        "continuation_stage_res_ratio": [],
        "continuation_checkpoint_res_ratio": [],
        "continuation_residual_grace_active": [],
        "continuation_checkpoint_beta": [],
        "continuation_rollback": [],
        "continuation_rollbacks_total": [],
        "continuation_rollbacks_consecutive": [],
        "returned_checkpoint": [], "returned_checkpoint_iter": [],
        "termination_reason": [],
        "converged": [],
    }

    R0_components = None
    R0_total = None  # referência do diagnóstico legado (dominado por energia)
    log_interval = int(params.get("log_interval", 50))

    freeze_limiter = bool(params.get("freeze_limiter", True))
    stag_window = int(params.get("freeze_stagnation_window", 300))
    freeze_du_tol = float(params.get("freeze_du_tol", 3.0e-4))
    max_retries = int(params.get("max_cfl_retries", 8))
    cfl_min_scale = float(params.get("cfl_min_scale", 1.0e-3))
    rho_safe = float(params.get("safety_rho_frac", 1.0e-3)) * max(params["rho0"], RHO_FLOOR)
    p_safe = float(params.get("safety_p_frac", 1.0e-3)) * max(params["P0"], P_FLOOR)

    theta_frozen = np.ones((num_cel, 4), dtype=np.float64)
    use_frozen = 0
    frozen = False

    cfl_scale = 1.0
    steady_steps = 0
    prev_dU = np.inf
    diverged = False
    converged = False
    continuation_aborted = False
    termination_reason = ""

    # Estado da continuação. No modo staged, beta é constante em cada estágio.
    # Só um estágio aceito substitui o checkpoint; qualquer falha restaura tanto
    # U quanto o estado do limitador associados ao último beta validado.
    if spatial_order == SPATIAL_FIRST:
        beta, ramp_state, ramp_reason = 0.0, "first", "first_order"
    elif spatial_order == SPATIAL_MUSCL:
        beta, ramp_state, ramp_reason = 1.0, "full", "muscl_pure"
    elif restart_active:
        beta = restart_beta
        ramp_state = "restart"
        ramp_reason = "staged:restart_checkpoint"
    else:
        beta, ramp_state, ramp_reason = 0.0, "first", "two_phase:first"

    in_phase1 = (spatial_order == SPATIAL_TWO_PHASE and not restart_active)
    ramp_start_it = -1
    muscl_ramp_iters = max(1, int(params.get("muscl_ramp_iters", 2000)))
    phase1_min_iters = max(0, int(params.get("phase1_min_iters", 2000)))
    phase1_max_iters = max(phase1_min_iters, int(params.get("phase1_max_iters", 40000)))
    phase1_res_drop = float(params.get("phase1_res_drop", 2.0e-2))
    phase1_res_abs_max = float(params.get("phase1_res_abs_max", math.inf))
    phase1_stable_window = max(1, int(params.get("phase1_stable_window", 300)))
    phase1_dU_tol = float(params.get("phase1_dU_tol", 5.0e-5))
    phase1_mass_tol = float(params.get("phase1_mass_tol", 0.25))
    force_phase2_after_max = bool(params.get("ramp_force_start_after_max", False))
    allow_reverse = bool(params.get("ramp_allow_reverse_outflow", False))

    res_abs_l2_nd_initial = None
    prev_res_abs_for_ramp = None
    stable_steps_for_muscl = 0

    beta_step_min = max(1.0e-12, float(params.get("continuation_beta_step_min", 1.0e-3)))
    beta_step_max = max(beta_step_min, float(params.get("continuation_beta_step_max", 5.0e-2)))
    beta_step = min(
        beta_step_max,
        max(beta_step_min, float(params.get("continuation_beta_step_initial", 5.0e-2))),
    )
    restart_beta_step = params.get("continuation_restart_beta_step", None)
    if restart_active and restart_beta_step is not None:
        beta_step = min(
            beta_step_max,
            max(beta_step_min, float(restart_beta_step)),
        )
    beta_step_growth = max(1.0, float(params.get("continuation_step_growth", 1.2)))
    stage_min_iters = max(1, int(params.get("continuation_stage_min_iters", 500)))
    stage_max_iters = max(stage_min_iters, int(params.get("continuation_stage_max_iters", 6000)))
    stage_window = max(1, int(params.get("continuation_stage_window", 250)))
    stage_growth_grace = max(
        1, int(params.get("continuation_residual_grace_iters", 25))
    )
    stage_res_drop_accept = min(1.0, max(0.0, float(params.get("continuation_res_drop_accept", 0.995))))
    stage_trend_accept = max(0.0, float(params.get("continuation_trend_accept", 0.9995)))
    stage_res_growth_fail = max(1.0, float(params.get("continuation_res_growth_fail", 1.25)))
    checkpoint_growth_fail = max(1.0, float(params.get("continuation_checkpoint_growth_fail", 1.50)))
    stage_mass_accept = max(0.0, float(params.get("continuation_mass_accept", 1.2e-2)))
    stage_mass_fail = max(stage_mass_accept, float(params.get("continuation_mass_fail", 2.0e-2)))
    stage_du_accept = max(0.0, float(params.get("continuation_dU_accept", 2.0e-5)))
    recovery_iters_cfg = max(0, int(params.get("continuation_recovery_iters", 250)))
    max_consecutive_rollbacks = max(
        0,
        int(
            params.get(
                "continuation_max_consecutive_rollbacks",
                params.get("continuation_max_rollbacks", 8),
            )
        ),
    )
    max_total_rollbacks = max(
        0, int(params.get("continuation_max_total_rollbacks", 100))
    )
    rollback_cfl_factor = min(
        1.0, max(1.0e-6, float(params.get("continuation_cfl_rollback_factor", 0.5)))
    )

    checkpoint_U = U.copy() if restart_active else None
    checkpoint_theta = theta_frozen.copy()
    checkpoint_use_frozen = 0
    checkpoint_frozen = False
    checkpoint_beta = restart_beta if restart_active else 0.0
    checkpoint_res = math.inf
    checkpoint_it = -1
    stage_id = 1 if restart_active else 0
    stage_iter = 0
    stage_res_initial = None
    stage_res_samples = []
    recovery_remaining = 0
    # rollback_count é somente o histórico acumulado. rollback_streak mede as
    # falhas consecutivas desde o último estágio aceito e é o contador correto
    # para decidir se a continuação deve ser interrompida.
    rollback_count = 0
    rollback_streak = 0

    # Checkpoint independente da continuação: guarda o menor resíduo válido da
    # primeira ordem. Se uma instabilidade posterior atingir a saída, o campo
    # contaminado não é apresentado como resultado físico.
    phase1_best_U = None
    phase1_best_res = math.inf
    phase1_best_it = -1

    for it in range(params["max_iter"]):
        # Seleção do operador usado nesta iteração.
        if spatial_order == SPATIAL_FIRST:
            beta, ramp_state, ramp_reason = 0.0, "first", "first_order"
        elif spatial_order == SPATIAL_MUSCL:
            beta, ramp_state, ramp_reason = 1.0, "full", "muscl_pure"
        else:
            if in_phase1:
                beta, ramp_state, ramp_reason = 0.0, "first", "two_phase:first"
            elif ramp_mode == "fixed":
                s = (it - ramp_start_it) / float(muscl_ramp_iters)
                beta = smoothstep01(s)
                if beta >= 1.0:
                    beta, ramp_state, ramp_reason = 1.0, "full", "two_phase:full"
                else:
                    ramp_state, ramp_reason = "ramping", "two_phase:ramp"
            # No modo staged, beta/ramp_state/ramp_reason vêm do controlador da
            # iteração anterior e não são sobrescritos por um relógio.
        beta_used = beta
        ramp_state_used = ramp_state
        ramp_reason_used = ramp_reason
        stage_id_used = stage_id

        # Resíduo do iterado corrente R(U^n). Medida de convergência E estágio 1
        # do RK2. Não depende de dt. Devolve também o fluxo de massa conservativo.
        (Rn, fb, cin, cout, cwall, cint, rev, outlet_p_count, outlet_sup_count,
         outlet_sub_count, outlet_min_mach, theta_n, mdot_in, mdot_out) = build_residual_fast_numba(
            U, gamma, inflow_primitive, params["P_out"], outlet_pressure_mode,
            direct_supersonic_inflow, direct_slip_wall_flux,
            beta, params["limiter_kappa"],
            boundary_first_order, use_hll_fallback, shock_pratio,
            owner, neigh, bc_code, fnormal, fcenter,
            centroids, areas, neighbor_matrix, face_centers, lsq_neigh, lsq_coef,
            qref, inv_Lref, use_frozen, theta_frozen
        )

        total, comp = compute_residual_components_numba(Rn, areas)
        res_abs_l2_nd = compute_true_residual_l2_nondim_numba(
            Rn, areas, Uref_res, Lref, Vref_res
        )
        if R0_components is None:
            R0_components = np.maximum(comp.copy(), 1.0e-300)
            R0_total = max(float(total), 1.0e-300)
        if res_abs_l2_nd_initial is None:
            res_abs_l2_nd_initial = max(float(res_abs_l2_nd), 1.0e-300)
        res_abs_l2_nd_rel = float(res_abs_l2_nd) / max(res_abs_l2_nd_initial, 1.0e-300)

        # Diagnósticos legados, mantidos para comparar execuções antigas:
        #   rel_total soma grandezas com unidades distintas e é dominado por rhoE;
        #   rel_comp normaliza cada equação pelo próprio valor inicial.
        # A parada e o controlador usam exclusivamente ResL2* adimensional.
        rel_comp = comp / np.maximum(R0_components, 1.0e-300)
        rel_total = float(total) / R0_total
        rel_comp_rms = float(math.sqrt((rel_comp[0]**2 + rel_comp[1]**2 + rel_comp[2]**2 + rel_comp[3]**2) / 4.0))

        mdot_net = mdot_in + mdot_out
        mass_bal = abs(mdot_net) / max(abs(mdot_in), 1.0e-300)
        outlet_regime_bad = (
            require_supersonic_outlet
            and (
                cout <= 0
                or outlet_sub_count > 0
                or (not math.isfinite(outlet_min_mach))
                or outlet_min_mach < required_outlet_mach
            )
        )

        if (
            in_phase1
            and not outlet_regime_bad
            and math.isfinite(res_abs_l2_nd)
            and math.isfinite(mass_bal)
            and res_abs_l2_nd < phase1_best_res
        ):
            phase1_best_U = U.copy()
            phase1_best_res = float(res_abs_l2_nd)
            phase1_best_it = int(it)

        staged_controller_active = (
            spatial_order == SPATIAL_TWO_PHASE
            and ramp_mode == "staged"
            and not in_phase1
            and checkpoint_U is not None
        )
        fatal_outlet_before_step = outlet_regime_bad and not staged_controller_active

        # Congelamento opcional do limitador, mantido desligado neste caso suave.
        # Se ativado em um caso com choque, só ocorre após beta=1 e uma janela de
        # estado praticamente imóvel; todo rollback invalida o theta congelado.
        if beta >= 1.0 and math.isfinite(prev_dU) and prev_dU < freeze_du_tol:
            steady_steps += 1
        else:
            steady_steps = 0

        if (freeze_limiter and (not frozen) and beta >= 1.0
                and steady_steps >= stag_window):
            frozen = True
            use_frozen = 1
            theta_frozen = theta_n.copy()
            print(
                f"Limitador congelado na iteracao {it} (R/R0={rel_total:.3e}, "
                f"dU={prev_dU:.3e}, imovel por {steady_steps} passos). "
                f"theta fixo a partir daqui, resíduo deve cair monotonicamente."
            )

        # O operador MUSCL tem margem de estabilidade menor na malha triangular.
        # O teto do CFL é interpolado com o mesmo beta da continuação.
        cfl_max_first = float(params.get("CFLmax_first", params["CFLmax"]))
        cfl_max_muscl = float(params.get("CFLmax_muscl", params["CFLmax"]))
        cfl_limit = (1.0 - beta_used) * cfl_max_first + beta_used * cfl_max_muscl
        cfl_base = min(cfl_limit, params["CFL0"] * (params["CFL_ramp"] ** it))

        accepted = False
        step_failed = False
        n_retries = 0
        U_new = U
        CFL_used = cfl_base * cfl_scale
        dt_cell = compute_local_timestep_numba(U, areas, normals, gamma, CFL_used)
        if not fatal_outlet_before_step:
            for _attempt in range(max_retries + 1):
                CFL = cfl_base * cfl_scale
                dt_cell = compute_local_timestep_numba(U, areas, normals, gamma, CFL)

                U_stage = U + (dt_cell[:, None] / areas[:, None]) * Rn
                ns, fs = count_unsafe_numba(U_stage, gamma, rho_safe, p_safe)
                if (not fs) or ns > 0:
                    cfl_scale = max(cfl_scale * 0.5, cfl_min_scale)
                    n_retries += 1
                    if cfl_scale <= cfl_min_scale:
                        break
                    continue

                (R_stage, _f, _a, _b, _c, _d, _e, _op, _os, _ous, _om,
                 _t, _mi, _mo) = build_residual_fast_numba(
                    U_stage, gamma, inflow_primitive, params["P_out"], outlet_pressure_mode,
                    direct_supersonic_inflow, direct_slip_wall_flux,
                    beta, params["limiter_kappa"],
                    boundary_first_order, use_hll_fallback, shock_pratio,
                    owner, neigh, bc_code, fnormal, fcenter,
                    centroids, areas, neighbor_matrix, face_centers, lsq_neigh, lsq_coef,
                    qref, inv_Lref, use_frozen, theta_frozen
                )
                U_cand = rk2_update_fast_numba(U, Rn, R_stage, dt_cell, areas)
                nn, fn = count_unsafe_numba(U_cand, gamma, rho_safe, p_safe)
                if fn and nn == 0:
                    U_new = U_cand
                    CFL_used = CFL
                    accepted = True
                    break
                cfl_scale = max(cfl_scale * 0.5, cfl_min_scale)
                n_retries += 1
                if cfl_scale <= cfl_min_scale:
                    break
        else:
            step_failed = True
            CFL_used = math.nan

        if not accepted:
            step_failed = True
            U_new = U.copy()
            if not staged_controller_active and not fatal_outlet_before_step:
                print(
                    f"Simulação interrompida na iteração {it}: não foi possível estabilizar "
                    f"o passo após {n_retries} reduções de CFL (cfl_scale={cfl_scale:.2e})."
                )
                U = enforce_admissibility_numba(U, gamma)
                diverged = True
                termination_reason = "falha_CFL_sem_checkpoint"
                break

        # Recuperação lenta do CFL apenas em passos sem rejeição.
        if accepted and n_retries == 0:
            cfl_scale = min(1.0, cfl_scale * 1.02)

        dU_rel = compute_solution_delta_numba(U, U_new, Uref_res)
        if fatal_outlet_before_step:
            # Não houve passo RK2: NaN distingue a linha terminal de uma
            # atualização genuinamente nula e evita um falso ponto 1e-300.
            dU_rel = math.nan
        prev_dU = dU_rel
        (rho_min, rho_max, p_min, p_max,
         M_min, M_max, subsonic_cells) = compute_stats_numba(U_new, gamma)
        dt_min = math.nan if fatal_outlet_before_step else float(np.min(dt_cell))
        theta_min = float(np.min(theta_n))
        theta_mean = float(np.mean(theta_n))

        growth_ratio = 1.0
        if (prev_res_abs_for_ramp is not None
                and math.isfinite(prev_res_abs_for_ramp)
                and prev_res_abs_for_ramp > 1.0e-300
                and math.isfinite(res_abs_l2_nd)):
            growth_ratio = res_abs_l2_nd / prev_res_abs_for_ramp

        ramp_reference_ratio = math.nan
        if math.isfinite(checkpoint_res) and checkpoint_res > 1.0e-300:
            ramp_reference_ratio = res_abs_l2_nd / checkpoint_res

        # A fase 1 só termina quando a solução de primeira ordem permanece
        # convergida e estável por
        # uma janela contínua. phase1_max_iters só força o shift se
        # ramp_force_start_after_max=True.
        transitioned_to_phase2 = False
        if spatial_order == SPATIAL_TWO_PHASE and in_phase1:
            clean_step = (
                n_retries == 0
                and fb == 0
                and (allow_reverse or rev == 0)
                and not outlet_regime_bad
                and math.isfinite(res_abs_l2_nd_rel)
                and res_abs_l2_nd_rel <= phase1_res_drop
                and math.isfinite(res_abs_l2_nd)
                and res_abs_l2_nd <= phase1_res_abs_max
                and math.isfinite(dU_rel) and dU_rel <= phase1_dU_tol
                and math.isfinite(mass_bal) and mass_bal <= phase1_mass_tol
            )
            if clean_step:
                stable_steps_for_muscl += 1
            else:
                stable_steps_for_muscl = 0

            ready = (
                it >= phase1_min_iters
                and stable_steps_for_muscl >= phase1_stable_window
            )
            forced = force_phase2_after_max and it >= phase1_max_iters
            if ready or forced:
                in_phase1 = False
                ramp_start_it = it + 1
                ramp_reference_ratio = 1.0
                transitioned_to_phase2 = True
                if ramp_mode == "staged":
                    # checkpoint_res foi medido em U, portanto o campo do
                    # checkpoint deve ser exatamente o mesmo iterado.
                    checkpoint_U = U.copy()
                    checkpoint_theta = theta_frozen.copy()
                    checkpoint_use_frozen = int(use_frozen)
                    checkpoint_frozen = bool(frozen)
                    checkpoint_beta = 0.0
                    checkpoint_res = max(float(res_abs_l2_nd), 1.0e-300)
                    checkpoint_it = int(it)
                    stage_id = 1
                    stage_iter = 0
                    stage_res_initial = None
                    stage_res_samples = []
                why = "convergencia_estavel" if ready else "phase1_max_iters_forcado"
                print(
                    f"[fase 2] MUSCL ativado na iteracao {it + 1} ({why}): "
                    f"ResL2*_rel={res_abs_l2_nd_rel:.3e}, dU={dU_rel:.3e}, "
                    f"mass={mass_bal:.3e}, estavel={stable_steps_for_muscl}/{phase1_stable_window}."
                )
            elif it == phase1_max_iters:
                print(
                    f"[fase 1] phase1_max_iters={phase1_max_iters} atingido sem "
                    "convergencia; primeira ordem mantida porque "
                    "ramp_force_start_after_max=False."
                )

        # Continuação para a próxima iteração. No modo staged, o iterado de um
        # estágio malsucedido nunca substitui o último checkpoint aceito.
        beta_next, ramp_state_next, ramp_reason_next = beta_used, ramp_state_used, ramp_reason_used
        rollback_this_iter = 0
        returned_checkpoint_this_iter = 0
        stage_trend = math.nan
        stage_ratio = math.nan
        checkpoint_ratio = math.nan
        residual_grace_active = 0
        stage_iter_log = stage_iter
        if spatial_order == SPATIAL_TWO_PHASE and not in_phase1:
            if ramp_mode == "staged":
                if transitioned_to_phase2:
                    beta_next = min(1.0, checkpoint_beta + beta_step)
                    ramp_state_next = "stage"
                    ramp_reason_next = "staged:start_after_phase1"
                    stage_iter_log = 0
                elif ramp_state_used == "restart":
                    # O primeiro resíduo do reinício é avaliado no próprio beta
                    # salvo. Ele estabelece um checkpoint matematicamente
                    # coerente antes de tentar o próximo operador.
                    checkpoint_U = U.copy()
                    checkpoint_theta = theta_frozen.copy()
                    checkpoint_use_frozen = int(use_frozen)
                    checkpoint_frozen = bool(frozen)
                    checkpoint_beta = beta_used
                    checkpoint_res = max(float(res_abs_l2_nd), 1.0e-300)
                    checkpoint_it = int(it)
                    beta_next = min(1.0, checkpoint_beta + beta_step)
                    stage_iter = 0
                    stage_iter_log = 0
                    stage_res_initial = None
                    stage_res_samples = []
                    ramp_state_next = "stage"
                    ramp_reason_next = "staged:restart_loaded"
                    print(
                        f"[restart] checkpoint validado em beta={checkpoint_beta:.6f}, "
                        f"ResL2*={res_abs_l2_nd:.3e}; próximo beta={beta_next:.6f}."
                    )
                elif ramp_state_used == "recovery":
                    recovery_bad = (
                        step_failed
                        or n_retries > 0
                        or outlet_regime_bad
                        or ((not allow_reverse) and rev > 0)
                        or fb > 0
                        or (not math.isfinite(res_abs_l2_nd))
                        or (not math.isfinite(mass_bal))
                        or mass_bal > stage_mass_fail
                    )
                    if recovery_bad:
                        rollback_count += 1
                        rollback_streak += 1
                        rollback_this_iter = 1
                        returned_checkpoint_this_iter = 1
                        U_new = checkpoint_U.copy()
                        theta_frozen = checkpoint_theta.copy()
                        use_frozen = checkpoint_use_frozen
                        frozen = checkpoint_frozen
                        cfl_scale = max(cfl_min_scale, cfl_scale * rollback_cfl_factor)
                        recovery_remaining = recovery_iters_cfg
                        beta_next = checkpoint_beta
                        ramp_state_next = "recovery"
                        ramp_reason_next = "staged:recovery_restart"
                        too_many_consecutive = (
                            max_consecutive_rollbacks > 0
                            and rollback_streak > max_consecutive_rollbacks
                        )
                        too_many_total = (
                            max_total_rollbacks > 0
                            and rollback_count > max_total_rollbacks
                        )
                        if too_many_consecutive or too_many_total:
                            continuation_aborted = True
                            ramp_state_next = "aborted"
                            ramp_reason_next = "staged:abort_recovery_unstable"
                            termination_reason = ramp_reason_next
                    else:
                        recovery_remaining = max(0, recovery_remaining - 1)
                        if recovery_remaining == 0:
                            checkpoint_U = U.copy()
                            checkpoint_res = max(float(res_abs_l2_nd), 1.0e-300)
                            checkpoint_it = int(it)
                            checkpoint_theta = theta_frozen.copy()
                            checkpoint_use_frozen = int(use_frozen)
                            checkpoint_frozen = bool(frozen)
                            beta_next = min(1.0, checkpoint_beta + beta_step)
                            stage_id += 1
                            stage_iter = 0
                            stage_res_initial = None
                            stage_res_samples = []
                            ramp_state_next = "stage"
                            ramp_reason_next = "staged:retry_smaller_step"
                        else:
                            beta_next = checkpoint_beta
                            ramp_state_next = "recovery"
                            ramp_reason_next = "staged:recovery"
                elif ramp_state_used == "stage":
                    ramp_reason_next = "staged:holding"
                    if stage_iter == 0 or stage_res_initial is None:
                        stage_res_initial = max(float(res_abs_l2_nd), 1.0e-300)
                        stage_res_samples = []
                    stage_iter += 1
                    stage_iter_log = stage_iter
                    stage_res_samples.append(float(res_abs_l2_nd))
                    stage_trend = continuation_trend_ratio(stage_res_samples, stage_window)
                    stage_ratio = float(res_abs_l2_nd) / max(stage_res_initial, 1.0e-300)
                    checkpoint_ratio = float(res_abs_l2_nd) / max(checkpoint_res, 1.0e-300)
                    residual_grace_active = int(stage_iter <= stage_growth_grace)

                    fail_reason = ""
                    if step_failed:
                        fail_reason = "cfl_retries"
                    elif n_retries > 0:
                        fail_reason = "cfl_retry"
                    elif outlet_regime_bad:
                        fail_reason = "outlet_regime"
                    elif (not allow_reverse) and rev > 0:
                        fail_reason = "reverse_outflow"
                    elif fb > 0:
                        fail_reason = "reconstruction_fallback"
                    elif not math.isfinite(res_abs_l2_nd):
                        fail_reason = "nonfinite_residual"
                    elif not math.isfinite(mass_bal) or mass_bal > stage_mass_fail:
                        fail_reason = "mass_balance"
                    # stage_res_initial é calculado com o MESMO beta do
                    # estágio. O teste só começa depois da acomodação. Já
                    # checkpoint_ratio cruza dois operadores diferentes e é
                    # mantido exclusivamente como diagnóstico.
                    elif (
                        not residual_grace_active
                        and stage_ratio > stage_res_growth_fail
                    ):
                        fail_reason = "stage_residual_growth"

                    stage_can_be_accepted = (
                        not fail_reason
                        and stage_iter >= stage_min_iters
                        and math.isfinite(stage_trend)
                        and stage_trend <= stage_trend_accept
                        and stage_ratio <= stage_res_drop_accept
                        and math.isfinite(dU_rel) and dU_rel <= stage_du_accept
                        and math.isfinite(mass_bal) and mass_bal <= stage_mass_accept
                        and n_retries == 0
                    )
                    if stage_can_be_accepted:
                        rollback_streak = 0
                        checkpoint_U = U.copy()
                        checkpoint_theta = theta_frozen.copy()
                        checkpoint_use_frozen = int(use_frozen)
                        checkpoint_frozen = bool(frozen)
                        checkpoint_beta = beta_used
                        checkpoint_res = max(float(res_abs_l2_nd), 1.0e-300)
                        checkpoint_it = int(it)
                        if beta_used >= 1.0 - 1.0e-14:
                            beta_next = 1.0
                            ramp_state_next = "full"
                            ramp_reason_next = "staged:full_accepted"
                        else:
                            beta_step = min(beta_step_max, max(beta_step_min, beta_step * beta_step_growth))
                            beta_next = min(1.0, checkpoint_beta + beta_step)
                            stage_id += 1
                            stage_iter = 0
                            stage_res_initial = None
                            stage_res_samples = []
                            ramp_state_next = "stage"
                            ramp_reason_next = "staged:stage_accepted"
                        print(
                            f"[continuação] estágio aceito: beta={checkpoint_beta:.6f}, "
                            f"ResL2*={res_abs_l2_nd:.3e}, mass={mass_bal:.3e}, "
                            f"dU={dU_rel:.3e}, tendência={stage_trend:.6f}."
                        )
                    else:
                        if not fail_reason and stage_iter >= stage_max_iters:
                            fail_reason = "stage_timeout"
                        if fail_reason:
                            rollback_count += 1
                            rollback_streak += 1
                            rollback_this_iter = 1
                            returned_checkpoint_this_iter = 1
                            failed_increment = max(beta_used - checkpoint_beta, beta_step_min)
                            reduced_step = 0.5 * failed_increment
                            U_new = checkpoint_U.copy()
                            theta_frozen = checkpoint_theta.copy()
                            use_frozen = checkpoint_use_frozen
                            frozen = checkpoint_frozen
                            beta_next = checkpoint_beta
                            cfl_scale = max(cfl_min_scale, cfl_scale * rollback_cfl_factor)
                            stage_iter = 0
                            stage_res_initial = None
                            stage_res_samples = []
                            print(
                                f"[rollback] estágio beta={beta_used:.6f} rejeitado "
                                f"({fail_reason}); retorno a beta={checkpoint_beta:.6f}. "
                                f"Incremento tentado={failed_increment:.6f}."
                            )
                            too_many_consecutive = (
                                max_consecutive_rollbacks > 0
                                and rollback_streak > max_consecutive_rollbacks
                            )
                            too_many_total = (
                                max_total_rollbacks > 0
                                and rollback_count > max_total_rollbacks
                            )
                            if (
                                reduced_step < beta_step_min - 1.0e-15
                                or too_many_consecutive
                                or too_many_total
                            ):
                                continuation_aborted = True
                                ramp_state_next = "aborted"
                                ramp_reason_next = f"staged:abort_{fail_reason}"
                                termination_reason = ramp_reason_next
                            else:
                                beta_step = max(beta_step_min, reduced_step)
                                recovery_remaining = recovery_iters_cfg
                                ramp_state_next = "recovery"
                                ramp_reason_next = f"staged:rollback_{fail_reason}"
                elif ramp_state_used == "full":
                    ramp_reason_next = "staged:full_hold"
                    post_full_bad = (
                        step_failed
                        or n_retries > 0
                        or outlet_regime_bad
                        or ((not allow_reverse) and rev > 0)
                        or fb > 0
                        or (not math.isfinite(res_abs_l2_nd))
                        or (math.isfinite(checkpoint_res)
                            and res_abs_l2_nd > checkpoint_growth_fail * checkpoint_res)
                    )
                    if post_full_bad:
                        rollback_count += 1
                        rollback_streak += 1
                        rollback_this_iter = 1
                        returned_checkpoint_this_iter = 1
                        U_new = checkpoint_U.copy()
                        theta_frozen = checkpoint_theta.copy()
                        use_frozen = checkpoint_use_frozen
                        frozen = checkpoint_frozen
                        cfl_scale = max(cfl_min_scale, cfl_scale * rollback_cfl_factor)
                        beta_next = 1.0
                        recovery_remaining = recovery_iters_cfg
                        ramp_state_next = "recovery"
                        ramp_reason_next = "staged:rollback_after_full"
                        too_many_consecutive = (
                            max_consecutive_rollbacks > 0
                            and rollback_streak > max_consecutive_rollbacks
                        )
                        too_many_total = (
                            max_total_rollbacks > 0
                            and rollback_count > max_total_rollbacks
                        )
                        if too_many_consecutive or too_many_total:
                            continuation_aborted = True
                            ramp_state_next = "aborted"
                            ramp_reason_next = "staged:abort_after_full"
                            termination_reason = ramp_reason_next
                    elif res_abs_l2_nd < checkpoint_res:
                        rollback_streak = 0
                        checkpoint_U = U.copy()
                        checkpoint_res = max(float(res_abs_l2_nd), 1.0e-300)
                        checkpoint_it = int(it)
                        checkpoint_theta = theta_frozen.copy()
                        checkpoint_use_frozen = int(use_frozen)
                        checkpoint_frozen = bool(frozen)
                        beta_next = 1.0
                        ramp_state_next = "full"
                        ramp_reason_next = "staged:full_improving"
            elif beta_used >= 1.0:
                beta_next, ramp_state_next, ramp_reason_next = 1.0, "full", "fixed:full"

        # Evita acumular centenas de milhares de linhas em memoria.
        # Os calculos CFD e os criterios de convergencia continuam a CADA passo.
        # O hist completo e gravado em subamostragem; o passo final ou terminal
        # e sempre gravado, para que o resumo e o restart sejam consistentes.
        history_every = max(1, int(params.get("history_every", 1)))
        terminal_by_tol = (
            res_abs_l2_nd < float(params["eps_res"])
            and mass_bal <= float(params.get("eps_mass_balance", math.inf))
            and dU_rel <= float(params.get("eps_delta_U", math.inf))
        )
        record_history = (
            (it + 1) % history_every == 0
            or it == params["max_iter"] - 1
            or terminal_by_tol
            or continuation_aborted
            or fatal_outlet_before_step
        )
        if record_history:
            history["iter_global"].append(int(base_global_iter + it + 1))
            history["iter_adicional"].append(int(it + 1))
            history["res_abs_l2_nd"].append(float(res_abs_l2_nd))
            history["res_abs_l2_nd_rel"].append(float(res_abs_l2_nd_rel))
            history["res_total"].append(float(total))
            history["res_rel_total"].append(float(rel_total))
            history["res_rho"].append(float(comp[0])); history["res_rhou"].append(float(comp[1])); history["res_rhov"].append(float(comp[2])); history["res_E"].append(float(comp[3]))
            history["res_rel_rho"].append(float(rel_comp[0])); history["res_rel_rhou"].append(float(rel_comp[1])); history["res_rel_rhov"].append(float(rel_comp[2])); history["res_rel_E"].append(float(rel_comp[3]))
            history["res_rel_rms_components"].append(float(rel_comp_rms))
            history["dt_min"].append(dt_min)
            history["CFL"].append(float(CFL_used))
            history["beta_muscl"].append(float(beta_used))
            history["mass_balance"].append(float(mass_bal))
            history["mdot_in"].append(float(mdot_in))
            history["mdot_out"].append(float(mdot_out))
            history["delta_U"].append(float(dU_rel))
            history["rho_min"].append(float(rho_min))
            history["rho_max"].append(float(rho_max))
            history["p_min"].append(float(p_min))
            history["p_max"].append(float(p_max))
            history["M_min"].append(float(M_min))
            history["M_max"].append(float(M_max))
            history["subsonic_cells"].append(int(subsonic_cells))
            history["fallbacks"].append(int(fb))
            history["reverse_outflow"].append(int(rev))
            history["outlet_pressure_faces"].append(int(outlet_p_count))
            history["outlet_supersonic_faces"].append(int(outlet_sup_count))
            history["outlet_subsonic_faces"].append(int(outlet_sub_count))
            history["outlet_min_normal_mach"].append(float(outlet_min_mach))
            history["theta_min"].append(theta_min)
            history["theta_mean"].append(theta_mean)
            history["cfl_scale_next"].append(float(cfl_scale))
            history["ramp_state"].append(str(ramp_state_used))
            history["ramp_reason"].append(str(ramp_reason_next))
            history["ramp_stable_steps"].append(int(stable_steps_for_muscl))
            history["res_growth_ratio"].append(float(growth_ratio))
            history["ramp_reference_ratio"].append(float(ramp_reference_ratio))
            history["continuation_stage"].append(int(stage_id_used))
            history["continuation_stage_iter"].append(int(stage_iter_log))
            history["continuation_beta_step"].append(float(beta_step))
            history["continuation_trend_ratio"].append(float(stage_trend))
            history["continuation_stage_res_ratio"].append(float(stage_ratio))
            history["continuation_checkpoint_res_ratio"].append(float(checkpoint_ratio))
            history["continuation_residual_grace_active"].append(
                int(residual_grace_active)
            )
            history["continuation_checkpoint_beta"].append(float(checkpoint_beta))
            history["continuation_rollback"].append(int(rollback_this_iter))
            history["continuation_rollbacks_total"].append(int(rollback_count))
            history["continuation_rollbacks_consecutive"].append(int(rollback_streak))
            history["returned_checkpoint"].append(int(returned_checkpoint_this_iter))
            history["returned_checkpoint_iter"].append(
                int(checkpoint_it) if returned_checkpoint_this_iter else -1
            )
            history["termination_reason"].append("")
            history["converged"].append(0)
        U = U_new
        global_iteration = base_global_iter + it + 1
        if (diagnostic_outdir is not None
                and global_iteration % shock_monitor_every == 0):
            xs, max_dpdx = estimar_posicao_choque_y0(
                centroids, U, gamma, params["min_x"], params["max_x"],
                y_band_m=float(params.get("shock_monitor_y_band_m", 0.006)))
            xs_1d = float(params.get("_shock_reference", {}).get("x_s", math.nan))
            shock_monitor.append({
                "iter_global": global_iteration,
                "iter_adicional": it + 1,
                "x_choque_estimado_m": xs,
                "x_choque_estimado_mm": xs * 1000 if math.isfinite(xs) else math.nan,
                "x_sobre_L": (xs - params["min_x"]) / Lref if math.isfinite(xs) else math.nan,
                "x_referencia_1D_mm": xs_1d * 1000,
                "delta_x_mm": (xs - xs_1d) * 1000 if math.isfinite(xs) else math.nan,
                "max_dpdx_Pa_por_m": max_dpdx,
                "ResL2_estrela": res_abs_l2_nd,
                "mass_balance_rel": mass_bal,
                "CFL": CFL_used,
            })
            pd.DataFrame(shock_monitor).to_csv(
                Path(diagnostic_outdir) / f"{CASE_NAME}_monitor_choque.csv", index=False
            )
        if (diagnostic_outdir is not None and cp_every > 0
                and (it + 1) % cp_every == 0):
            dest = salvar_checkpoint_restart(
                centroids, U, gamma, Path(diagnostic_outdir) / "checkpoints",
                global_iteration, params,
                save_snapshot=(cp_keep_every > 0 and global_iteration % cp_keep_every == 0))
            print(f"[checkpoint] Iteracao global {global_iteration}: {dest}")
        if frozen and beta_next < 1.0 and not checkpoint_frozen:
            # Um recuo da continuação invalida o theta congelado do operador
            # anterior. O limitador voltará a ser calculado até beta=1 estável.
            frozen = False
            use_frozen = 0
            steady_steps = 0
        beta, ramp_state, ramp_reason = beta_next, ramp_state_next, ramp_reason_next
        prev_res_abs_for_ramp = float(res_abs_l2_nd)

        if it % log_interval == 0 or it == params["max_iter"] - 1:
            fz = "F" if frozen else "-"
            print(
                f"Iter {base_global_iter + it + 1:7d} (adicional {it + 1:6d}) | CFL_used={CFL_used:.3e}(next_scale={cfl_scale:.2f}) | beta={beta_used:.3f} | dt_min={dt_min:.3e} | "
                f"ResL2*={res_abs_l2_nd:.3e}(rel={res_abs_l2_nd_rel:.3e}) | Rtot/Rtot0={rel_total:.3e} | Rcomp_rms={rel_comp_rms:.3e} | "
                f"R=[{rel_comp[0]:.1e},{rel_comp[1]:.1e},{rel_comp[2]:.1e},{rel_comp[3]:.1e}] | "
                f"mass={mass_bal:.3e} | dU={dU_rel:.3e} | "
                f"rho=[{rho_min:.3e},{rho_max:.3e}] | "
                f"p=[{p_min:.3e},{p_max:.3e}] | "
                f"M=[{M_min:.3f},{M_max:.3f}] sub={subsonic_cells} | "
                f"theta=({theta_min:.2e},{theta_mean:.2e}) | fb={fb} | rev_out={rev} | retry={n_retries} | lim={fz} | "
                f"outP={outlet_p_count}/{cout} outSup={outlet_sup_count}/{cout} "
                f"outSub={outlet_sub_count}/{cout} Mn_out_min={outlet_min_mach:.4f} | "
                f"stage={stage_id_used}:{stage_iter_log} step={beta_step:.4f} "
                f"rb_total={rollback_count} rb_seq={rollback_streak} | "
                f"ramp={ramp_state_used}/{ramp_reason_next} beta_next={beta_next:.3f} | "
                f"BC(in={cin}, out={cout}, wall={cwall}, int={cint})"
            )

        # No modo two_phase, a simulação só pode terminar depois que o MUSCL
        # completo foi realmente alcançado. Assim, uma solução de primeira ordem
        # convergida provoca o shift automático em vez de encerrar o programa.
        final_scheme_active = (
            spatial_order != SPATIAL_TWO_PHASE
            or (
                (not in_phase1)
                and beta_used >= 1.0
                and ramp_state_next == "full"
                and rollback_this_iter == 0
            )
        )
        mass_converged = mass_bal <= float(params.get("eps_mass_balance", math.inf))
        update_converged = dU_rel <= float(params.get("eps_delta_U", math.inf))
        if (
            final_scheme_active
            and not outlet_regime_bad
            and res_abs_l2_nd < params["eps_res"]
            and mass_converged
            and update_converged
        ):
            converged = True
            history["converged"][-1] = 1
            termination_reason = "converged"
            history["termination_reason"][-1] = termination_reason
            print(
                f"Convergência estacionária atingida na iteração {it}: "
                f"ResL2*={res_abs_l2_nd:.3e}, mass={mass_bal:.3e}, "
                f"dU={dU_rel:.3e}."
            )
            break

        if fatal_outlet_before_step:
            diverged = True
            termination_reason = "saida_extrapolativa_deixou_de_ser_supersonica"
            if phase1_best_U is not None:
                U = phase1_best_U.copy()
                history["returned_checkpoint"][-1] = 1
                history["returned_checkpoint_iter"][-1] = phase1_best_it
                print(
                    f"[checkpoint] campo devolvido ao melhor estado válido de "
                    f"primeira ordem: it={phase1_best_it}, ResL2*={phase1_best_res:.3e}."
                )
            history["termination_reason"][-1] = termination_reason
            print(
                "Simulação interrompida: a saída extrapolativa perdeu o regime "
                f"supersônico (Mn_min={outlet_min_mach:.6f}, "
                f"faces_subsônicas={outlet_sub_count}/{cout})."
            )
            break

        if continuation_aborted:
            history["termination_reason"][-1] = termination_reason
            print(
                "Continuação MUSCL interrompida com retorno ao último checkpoint: "
                f"beta_aceito={checkpoint_beta:.6f}, motivo={termination_reason}. "
                "O campo retornado é estável, mas NÃO é uma solução MUSCL completa."
            )
            break

    if not converged and not diverged and not continuation_aborted:
        termination_reason = "max_iter_sem_convergencia"
        if (
            spatial_order == SPATIAL_TWO_PHASE
            and ramp_mode == "staged"
            and checkpoint_U is not None
            and ramp_state in ("stage", "recovery")
        ):
            U = checkpoint_U.copy()
            if history["returned_checkpoint"]:
                history["returned_checkpoint"][-1] = 1
                history["returned_checkpoint_iter"][-1] = checkpoint_it
            print(
                f"[checkpoint] max_iter atingido durante estágio não aceito; "
                f"campo devolvido em beta={checkpoint_beta:.6f}."
            )
        elif in_phase1 and phase1_best_U is not None:
            U = phase1_best_U.copy()
            if history["returned_checkpoint"]:
                history["returned_checkpoint"][-1] = 1
                history["returned_checkpoint_iter"][-1] = phase1_best_it
            print(
                f"[checkpoint] max_iter atingido na fase 1; campo devolvido ao "
                f"menor resíduo válido (it={phase1_best_it}, "
                f"ResL2*={phase1_best_res:.3e})."
            )
        if len(history["res_abs_l2_nd"]) > 0:
            history["termination_reason"][-1] = termination_reason
            print(
                "AVISO: max_iter foi atingido sem convergência do operador final: "
                f"ResL2*={history['res_abs_l2_nd'][-1]:.3e}, "
                f"beta={history['beta_muscl'][-1]:.6f}. "
                "Os arquivos são diagnósticos e não devem ser apresentados como solução convergida."
            )
        else:
            print("AVISO: nenhuma iteração foi executada.")

    if diverged and history["termination_reason"] and not history["termination_reason"][-1]:
        history["termination_reason"][-1] = termination_reason or "diverged"

    return U, history

###############################################################################
# 10) Pós-processamento
###############################################################################
def plotar_resultados(centroids, U_final, gamma, history):
    W_final = compute_primitives_all(U_final, gamma)
    rho = W_final[:, 0]
    u = W_final[:, 1]
    v = W_final[:, 2]
    p = np.maximum(W_final[:, 3], P_FLOOR)
    vel = np.sqrt(u * u + v * v)
    T = p / (np.maximum(rho, RHO_FLOOR) * R_GAS)
    a = np.sqrt(gamma * p / np.maximum(rho, RHO_FLOOR))
    Mach = vel / a

    fig, axs = plt.subplots(2, 3, figsize=(18, 10))

    sc0 = axs[0, 0].scatter(centroids[:, 0], centroids[:, 1], c=rho, cmap="viridis", s=12)
    axs[0, 0].set_title("Densidade (kg/m³)")
    plt.colorbar(sc0, ax=axs[0, 0])

    sc1 = axs[0, 1].scatter(centroids[:, 0], centroids[:, 1], c=vel, cmap="plasma", s=12)
    axs[0, 1].set_title("Velocidade |V| (m/s)")
    plt.colorbar(sc1, ax=axs[0, 1])

    sc2 = axs[0, 2].scatter(centroids[:, 0], centroids[:, 1], c=T, cmap="inferno", s=12)
    axs[0, 2].set_title("Temperatura (K)")
    plt.colorbar(sc2, ax=axs[0, 2])

    sc3 = axs[1, 0].scatter(centroids[:, 0], centroids[:, 1], c=p, cmap="cividis", s=12)
    axs[1, 0].set_title("Pressão (Pa)")
    plt.colorbar(sc3, ax=axs[1, 0])

    sc4 = axs[1, 1].scatter(centroids[:, 0], centroids[:, 1], c=Mach, cmap="coolwarm", s=12)
    axs[1, 1].set_title("Mach")
    plt.colorbar(sc4, ax=axs[1, 1])

    axs[1, 2].semilogy(np.maximum(history["res_rel_total"], 1e-300), label="total")
    axs[1, 2].semilogy(np.maximum(history["res_rel_rho"], 1e-300), label=r"rho")
    axs[1, 2].semilogy(np.maximum(history["res_rel_rhou"], 1e-300), label=r"rho u")
    axs[1, 2].semilogy(np.maximum(history["res_rel_rhov"], 1e-300), label=r"rho v")
    axs[1, 2].semilogy(np.maximum(history["res_rel_E"], 1e-300), label=r"rho E")
    axs[1, 2].set_title("Resíduos relativos por equação")
    axs[1, 2].set_xlabel("Iteração")
    axs[1, 2].set_ylabel("R_total/R_total0")
    axs[1, 2].grid(True, which="both", alpha=0.3)
    axs[1, 2].legend(fontsize=8)

    for ax in axs.ravel()[:5]:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def salvar_historico_csv(history, filename="historico_convergencia_solver_hllc.csv"):
    df = pd.DataFrame(history)
    df.to_csv(filename, index=False)
    print(f"Histórico salvo em: {Path(filename).resolve()}")



###############################################################################
# 11) Main sem Tkinter: caso supersônico divergente
###############################################################################

def find_excel_file():
    """
    Localiza a malha NACA selecionada; no exemplo, pode haver fallback explícito.

    A busca é feita primeiro nos caminhos diretos e depois RECURSIVAMENTE em
    todas as subpastas abaixo da pasta do script. O fallback pedagógico é tratado
    separadamente pelo main e identificado nos relatórios.
    """
    requested = Path(EXCEL_PATH)
    script_dir = Path(__file__).resolve().parent

    candidates = []
    if requested.is_absolute():
        candidates.append(requested)
    else:
        candidates.extend([
            script_dir / requested,
            Path.cwd() / requested,
            requested,
        ])
        # Caso os arquivos estejam organizados em pastas abaixo do solver.
        candidates.extend(script_dir.rglob(requested.name))

    checked = []
    for candidate in candidates:
        try:
            candidate = candidate.resolve()
        except OSError:
            continue
        if candidate in checked:
            continue
        checked.append(candidate)
        if candidate.exists() and candidate.is_file():
            print(f"Malha localizada em: {candidate}")
            return candidate

    locais = "\n  - ".join(str(p) for p in checked[:30])
    raise FileNotFoundError(
        "O arquivo de malha NACA especificado não foi encontrado nas "
        "subpastas do solver. Locais verificados:\n  - "
        f"{locais}\nArquivo esperado: {EXCEL_PATH!r}."
    )


def _restart_candidate_paths():
    """Gera candidatos de restart, incluindo busca recursiva em subpastas."""
    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()
    requested = Path(RESTART_FIELD_CSV) if RESTART_FIELD_CSV else None

    candidates = []
    if requested is not None:
        if requested.is_absolute():
            candidates.append(requested)
        else:
            candidates.extend([script_dir / requested, cwd / requested, requested])

    patterns = list(RESTART_SEARCH_PATTERNS)
    if requested is not None and requested.name not in patterns:
        patterns.insert(0, requested.name)

    # A pasta do script é a raiz oficial do caso; procurar apenas abaixo dela
    # evita capturar resultados de projetos externos.
    for pattern in patterns:
        candidates.extend(script_dir.rglob(pattern))

    unique = []
    seen = set()
    for p in candidates:
        try:
            rp = p.resolve()
        except OSError:
            continue
        key = str(rp).lower()
        if key not in seen and rp.exists() and rp.is_file():
            seen.add(key)
            unique.append(rp)
    return unique


def find_restart_field_file(centroids, gamma):
    """
    Localiza e VALIDA automaticamente o CSV de restart da mesma malha.

    Se existirem vários ``campo_final.csv`` em subpastas, cada candidato é
    testado pelo número de células e pela coincidência das coordenadas dos
    centróides. Assim, um campo da malha grossa não pode ser usado por engano.

    Retorna (path, U_initial, erro_coord_max) ou (None, None, None).
    """
    if RESTART_FIELD_CSV is None or str(RESTART_FIELD_CSV).strip() == "":
        return None, None, None

    candidates = _restart_candidate_paths()
    rejected = []
    for candidate in candidates:
        try:
            U_initial, coord_error = load_restart_conservative(
                candidate, centroids, gamma, RESTART_COORD_TOL_M
            )
            print(f"Campo de restart compatível localizado em: {candidate}")
            return candidate, U_initial, coord_error
        except Exception as exc:
            rejected.append((candidate, str(exc)))

    if RESTART_REQUIRED:
        details = "\n".join(
            f"  - {p}: {msg}" for p, msg in rejected[:15]
        )
        if not details:
            details = "  (nenhum CSV candidato foi encontrado nas subpastas)"
        raise FileNotFoundError(
            "RESTART_REQUIRED=True, mas nenhum campo de reinício compatível "
            "com a malha refinada foi encontrado abaixo da pasta do solver.\n"
            "Candidatos testados/rejeitados:\n" + details
        )
    return None, None, None


def load_restart_conservative(csv_path, centroids, gamma, coord_tol):
    """
    Reconstrói U a partir de um campo primitivo salvo e valida a correspondência
    geométrica célula a célula. Um CSV de outra malha é recusado explicitamente.
    """
    df = pd.read_csv(csv_path)
    required = ["x", "y", "rho", "u", "v", "p"]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(
            f"CSV de restart sem as colunas obrigatórias {missing}: {csv_path}"
        )

    source_xy = df[["x", "y"]].to_numpy(dtype=float)
    source_W = df[["rho", "u", "v", "p"]].to_numpy(dtype=float)
    centroids = np.asarray(centroids, dtype=float)
    if len(source_xy) != len(centroids):
        raise ValueError(
            "CSV de restart pertence a uma malha diferente: "
            f"{len(source_xy)} estados para {len(centroids)} células."
        )
    if not np.all(np.isfinite(source_xy)) or not np.all(np.isfinite(source_W)):
        raise ValueError("CSV de restart contém valores não finitos.")
    if np.any(source_W[:, 0] <= RHO_FLOOR) or np.any(source_W[:, 3] <= P_FLOOR):
        raise ValueError("CSV de restart contém densidade ou pressão não admissível.")

    tree = cKDTree(source_xy)
    distance, index = tree.query(centroids, k=1)
    if np.max(distance) > float(coord_tol):
        raise ValueError(
            "As coordenadas do restart não coincidem com a malha atual: "
            f"distância máxima={np.max(distance):.3e} m, "
            f"tolerância={float(coord_tol):.3e} m."
        )
    if len(np.unique(index)) != len(centroids):
        raise ValueError(
            "O mapeamento do restart não é unívoco; mais de uma célula atual "
            "foi associada ao mesmo estado salvo."
        )

    W = source_W[index]
    rho = W[:, 0]
    u = W[:, 1]
    v = W[:, 2]
    p = W[:, 3]
    U = np.empty((len(centroids), 4), dtype=np.float64)
    U[:, 0] = rho
    U[:, 1] = rho * u
    U[:, 2] = rho * v
    U[:, 3] = p / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    return U, float(np.max(distance))


def summarize_history(history, U_final=None, gamma=None):
    if len(history["res_rel_total"]) == 0:
        return {}
    arr = np.asarray(history["res_rel_total"])
    if "res_abs_l2_nd" in history and len(history["res_abs_l2_nd"]) == len(arr):
        arr_res_abs = np.asarray(history["res_abs_l2_nd"])
        kbest_res_abs = int(np.argmin(arr_res_abs))
    else:
        arr_res_abs = None
        kbest_res_abs = -1
    kbest = int(np.argmin(arr))
    last = len(arr) - 1
    if "res_rel_rms_components" in history and len(history["res_rel_rms_components"]) == len(arr):
        last_rcomp_rms = float(history["res_rel_rms_components"][last])
    else:
        rc = np.array([
            history["res_rel_rho"][last],
            history["res_rel_rhou"][last],
            history["res_rel_rhov"][last],
            history["res_rel_E"][last],
        ], dtype=float)
        last_rcomp_rms = float(np.sqrt(np.mean(rc * rc)))

    returned_checkpoint = (
        bool(history["returned_checkpoint"][last])
        if "returned_checkpoint" in history and len(history["returned_checkpoint"]) == len(arr)
        else False
    )
    checkpoint_beta = (
        float(history["continuation_checkpoint_beta"][last])
        if "continuation_checkpoint_beta" in history
        and len(history["continuation_checkpoint_beta"]) == len(arr)
        else np.nan
    )
    last_beta = float(history["beta_muscl"][last])

    summary = {
        "converged": bool(history["converged"][last]) if "converged" in history and len(history["converged"]) == len(arr) else False,
        "iterations_done": int(history["iter_adicional"][last]),
        "best_iter_Rtot_R0": int(history["iter_global"][kbest]),
        "best_Rtot_R0": float(history["res_rel_total"][kbest]),
        "last_Rtot_R0": float(history["res_rel_total"][last]),
        "best_iter_ResL2_star": int(history["iter_global"][kbest_res_abs]) if kbest_res_abs >= 0 else -1,
        "best_ResL2_star": float(arr_res_abs[kbest_res_abs]) if arr_res_abs is not None else np.nan,
        "last_ResL2_star": float(arr_res_abs[last]) if arr_res_abs is not None else np.nan,
        "last_ResL2_star_rel": float(history["res_abs_l2_nd_rel"][last]) if "res_abs_l2_nd_rel" in history and len(history["res_abs_l2_nd_rel"]) == len(arr) else np.nan,
        "last_Rcomp_rms": last_rcomp_rms,
        "last_mass_balance": float(history["mass_balance"][last]),
        "last_delta_U": float(history["delta_U"][last]),
        "last_rho_min": float(history["rho_min"][last]),
        "last_rho_max": float(history["rho_max"][last]) if "rho_max" in history else np.nan,
        "last_p_min": float(history["p_min"][last]),
        "last_p_max": float(history["p_max"][last]) if "p_max" in history else np.nan,
        "last_M_min": float(history["M_min"][last]) if "M_min" in history else np.nan,
        "last_M_max": float(history["M_max"][last]),
        "last_subsonic_cells": int(history["subsonic_cells"][last]) if "subsonic_cells" in history else -1,
        "last_mdot_in": float(history["mdot_in"][last]),
        "last_mdot_out": float(history["mdot_out"][last]),
        "last_mdot_net": float(history["mdot_in"][last] + history["mdot_out"][last]),
        "last_beta": last_beta,  # compatibilidade com resumos anteriores
        "last_beta_attempted": last_beta,
        "max_beta_attempted": float(np.max(np.asarray(history["beta_muscl"], dtype=float))),
        "returned_field_beta": checkpoint_beta if returned_checkpoint else last_beta,
        "returned_checkpoint": returned_checkpoint,
        "returned_checkpoint_iter": int(history["returned_checkpoint_iter"][last]) if "returned_checkpoint_iter" in history else -1,
        "last_CFL": float(history["CFL"][last]),
        "last_ramp_state": str(history["ramp_state"][last]) if "ramp_state" in history and len(history["ramp_state"]) == len(arr) else "",
        "last_ramp_reason": str(history["ramp_reason"][last]) if "ramp_reason" in history and len(history["ramp_reason"]) == len(arr) else "",
        "last_ramp_stable_steps": int(history["ramp_stable_steps"][last]) if "ramp_stable_steps" in history and len(history["ramp_stable_steps"]) == len(arr) else -1,
        "last_ramp_reference_ratio": float(history["ramp_reference_ratio"][last]) if "ramp_reference_ratio" in history and len(history["ramp_reference_ratio"]) == len(arr) else np.nan,
        "last_outlet_pressure_faces": int(history["outlet_pressure_faces"][last]) if "outlet_pressure_faces" in history and len(history["outlet_pressure_faces"]) == len(arr) else -1,
        "last_outlet_supersonic_faces": int(history["outlet_supersonic_faces"][last]) if "outlet_supersonic_faces" in history and len(history["outlet_supersonic_faces"]) == len(arr) else -1,
        "last_outlet_subsonic_faces": int(history["outlet_subsonic_faces"][last]) if "outlet_subsonic_faces" in history and len(history["outlet_subsonic_faces"]) == len(arr) else -1,
        "last_outlet_min_normal_mach": float(history["outlet_min_normal_mach"][last]) if "outlet_min_normal_mach" in history and len(history["outlet_min_normal_mach"]) == len(arr) else np.nan,
        "continuation_checkpoint_beta": checkpoint_beta,
        "continuation_rollbacks_total": int(history["continuation_rollbacks_total"][last]) if "continuation_rollbacks_total" in history and len(history["continuation_rollbacks_total"]) == len(arr) else 0,
        "continuation_rollbacks_consecutive": int(history["continuation_rollbacks_consecutive"][last]) if "continuation_rollbacks_consecutive" in history and len(history["continuation_rollbacks_consecutive"]) == len(arr) else 0,
        "termination_reason": str(history["termination_reason"][last]) if "termination_reason" in history and len(history["termination_reason"]) == len(arr) else "",
    }
    if U_final is not None and gamma is not None:
        (rho_min_f, rho_max_f, p_min_f, p_max_f,
         M_min_f, M_max_f, sub_f) = compute_stats_numba(
            np.asarray(U_final, dtype=np.float64), float(gamma)
        )
        summary.update({
            "returned_rho_min": float(rho_min_f),
            "returned_rho_max": float(rho_max_f),
            "returned_p_min": float(p_min_f),
            "returned_p_max": float(p_max_f),
            "returned_M_min": float(M_min_f),
            "returned_M_max": float(M_max_f),
            "returned_subsonic_cells": int(sub_f),
        })
    return summary


def final_primitives_dataframe(centroids, U_final, gamma):
    W = compute_primitives_all(U_final, gamma)
    rho = np.maximum(W[:, 0], RHO_FLOOR)
    u = W[:, 1]
    v = W[:, 2]
    p = np.maximum(W[:, 3], P_FLOOR)
    vel = np.sqrt(u * u + v * v)
    a = np.sqrt(gamma * p / rho)
    mach = vel / np.maximum(a, SMALL)
    T = p / (rho * R_GAS)
    return pd.DataFrame({
        "x": centroids[:, 0],
        "y": centroids[:, 1],
        "rho": rho,
        "u": u,
        "v": v,
        "speed": vel,
        "p": p,
        "T": T,
        "a": a,
        "Mach": mach,
    })


def mesh_quality_dataframe(celulas):
    """Tabela por célula para localizar triângulos que controlam o dt local."""
    return pd.DataFrame({
        "cell": np.arange(len(celulas["areas"]), dtype=int),
        "x_centroid": celulas["centroides"][:, 0],
        "y_centroid": celulas["centroides"][:, 1],
        "area": celulas["areas"],
        "quality_4sqrt3A_sumL2": celulas["quality"],
        "min_angle_deg": celulas["min_angle_deg"],
        "edge_ratio": celulas["edge_ratio"],
    })


def outlet_faces_dataframe(U, faces, gamma):
    """Estado adjacente e Mach normal em cada aresta da saída."""
    rows = []
    ids = np.where(faces["bc_code"] == BC_OUTFLOW)[0]
    W = compute_primitives_all(U, gamma)
    for face_id in ids:
        i = int(faces["owner"][face_id])
        nx, ny = faces["normal"][face_id]
        length = math.hypot(nx, ny)
        nxu, nyu = nx / max(length, SMALL), ny / max(length, SMALL)
        rho, u, v, p = W[i]
        rho = max(float(rho), RHO_FLOOR)
        p = max(float(p), P_FLOOR)
        a = math.sqrt(gamma * p / rho)
        speed = math.hypot(float(u), float(v))
        rows.append({
            "face": int(face_id), "owner_cell": i,
            "x_face": float(faces["center"][face_id, 0]),
            "y_face": float(faces["center"][face_id, 1]),
            "face_length": length,
            "rho": rho, "u": float(u), "v": float(v), "p": p,
            "Mach": speed / max(a, SMALL),
            "Mach_normal_out": (float(u) * nxu + float(v) * nyu) / max(a, SMALL),
        })
    return pd.DataFrame(rows)


def save_mesh_bc_plot(pontos, triangulos, faces, outdir):
    """Desenha a malha e colore a classificação efetiva das fronteiras."""
    if not SAVE_PLOTS:
        return
    outdir = Path(outdir)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.triplot(pontos[:, 0], pontos[:, 1], triangulos, color="0.78", linewidth=0.35)
    colors = {BC_INFLOW: "tab:blue", BC_OUTFLOW: "tab:red", BC_WALL: "black"}
    labels = {BC_INFLOW: "entrada", BC_OUTFLOW: "saída", BC_WALL: "parede"}
    for code in (BC_INFLOW, BC_OUTFLOW, BC_WALL):
        mask = (faces["neighbor"] < 0) & (faces["bc_code"] == code)
        first = True
        for face_id in np.where(mask)[0]:
            center = faces["center"][face_id]
            normal = faces["normal"][face_id]
            tangent = np.array([-normal[1], normal[0]], dtype=float)
            a = center - 0.5 * tangent
            b = center + 0.5 * tangent
            ax.plot([a[0], b[0]], [a[1], b[1]], color=colors[code],
                    linewidth=2.0, label=labels[code] if first else None)
            first = False
    xline = np.linspace(X_GARGANTA_M, X_SAIDA_M, 400)
    ax.plot(xline, f(xline), "--", color="tab:green", linewidth=1.0,
            label="f(x) analítica")
    ax.plot(xline, -f(xline), "--", color="tab:green", linewidth=1.0)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Malha e classificação das condições de contorno")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(outdir / f"{CASE_NAME}_malha_contornos.png", dpi=220)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def save_convergence_plot(history, outdir):
    if not SAVE_PLOTS:
        return
    outdir = Path(outdir)
    fig, ax = plt.subplots(figsize=(8, 5))
    def semilogy_valid(values, label):
        values = np.asarray(values, dtype=float)
        x = np.asarray(history.get("iter_global", np.arange(1, values.size + 1)))
        valid = np.isfinite(values) & (values > 0.0)
        if np.any(valid):
            ax.semilogy(x[valid], values[valid], label=label)

    if "res_abs_l2_nd" in history:
        semilogy_valid(history["res_abs_l2_nd"], "ResL2* (critério)")
    if "res_abs_l2_nd_rel" in history:
        semilogy_valid(history["res_abs_l2_nd_rel"], "ResL2*/ResL2*_0")
    semilogy_valid(history["res_rel_total"], "Rtot/Rtot0 (diagnóstico)")
    semilogy_valid(history["mass_balance"], "mass balance (diagnóstico)")
    semilogy_valid(history["delta_U"], "dU (diagnóstico)")
    ax.set_xlabel("Iteração")
    ax.set_ylabel("Valor")
    ax.set_title("Convergência: resíduo, balanço de massa e variação do estado")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / f"{CASE_NAME}_convergencia.png", dpi=180)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def save_continuation_plot(history, outdir, required_outlet_mach=1.0):
    """Salva os sinais que decidem aceitação ou rollback de cada estágio."""
    if not SAVE_PLOTS or len(history.get("beta_muscl", [])) == 0:
        return
    outdir = Path(outdir)
    it = np.asarray(history.get("iter_global", np.arange(len(history["beta_muscl"]))))
    beta = np.asarray(history["beta_muscl"], dtype=float)
    beta_checkpoint = np.asarray(history["continuation_checkpoint_beta"], dtype=float)
    rollbacks = np.asarray(history["continuation_rollback"], dtype=int) > 0
    mn_out = np.asarray(history["outlet_min_normal_mach"], dtype=float)

    fig, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axs[0].plot(it, beta, label=r"$\beta$ usado", linewidth=1.2)
    axs[0].plot(it, beta_checkpoint, label=r"$\beta$ do checkpoint", linewidth=1.2)
    if np.any(rollbacks):
        axs[0].scatter(it[rollbacks], beta[rollbacks], color="tab:red", s=20,
                       label="rollback", zorder=3)
    axs[0].set_ylabel(r"Peso MUSCL $\beta$")
    axs[0].set_ylim(-0.03, 1.03)
    axs[0].grid(True, alpha=0.3)
    axs[0].legend()

    axs[1].plot(it, mn_out, color="tab:purple", label=r"$M_{n,\min}$ na saída")
    axs[1].axhline(required_outlet_mach, color="tab:red", linestyle="--",
                   label=f"referência sônica M = {required_outlet_mach:.4f} (não exigida)")
    axs[1].set_xlabel("Iteração")
    axs[1].set_ylabel("Mach normal mínimo")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend()

    fig.suptitle("Continuação MUSCL e validade da saída")
    fig.tight_layout()
    fig.savefig(outdir / f"{CASE_NAME}_continuacao.png", dpi=180)
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def extract_centerline_dataframe(df, y_target=0.0, y_tol=None):
    yabs = np.abs(df["y"].values - y_target)
    if y_tol is None:
        # tolerância automática baseada na espessura típica da nuvem de centróides
        y_sorted = np.sort(np.unique(np.round(df["y"].values, 10)))
        if y_sorted.size >= 2:
            dy = np.diff(y_sorted)
            dy = dy[dy > 0.0]
            if dy.size > 0:
                y_tol = max(5.0 * float(np.median(dy)), 1.0e-6)
            else:
                y_tol = 1.0e-5
        else:
            y_tol = 1.0e-5

    mask = yabs <= y_tol
    df_line = df.loc[mask].copy()

    # Se a faixa ficou esparsa, procura o ponto mais próximo por coluna de x,
    # mas nunca aceita um centróide fora da tolerância declarada.
    if len(df_line) < 20:
        order = np.argsort(df["x"].values)
        x_all = df["x"].values[order]
        y_all = df["y"].values[order]
        rows = []
        nbins = 200
        xb = np.linspace(x_all.min(), x_all.max(), nbins + 1)
        inds = np.digitize(x_all, xb)
        for b in range(1, nbins + 1):
            idx = np.where(inds == b)[0]
            if idx.size == 0:
                continue
            local = idx[np.argmin(np.abs(y_all[idx] - y_target))]
            if abs(y_all[local] - y_target) <= y_tol:
                rows.append(order[local])
        if rows:
            df_line = df.iloc[rows].copy()

    df_line["abs_y_error"] = np.abs(df_line["y"].values - y_target)
    df_line = df_line.sort_values(["x", "abs_y_error"]).drop_duplicates(subset=["x"], keep="first")
    df_line = df_line.sort_values("x").reset_index(drop=True)
    return df_line, y_tol


def save_centerline_plots(df, outdir, y_target=0.0, y_tol=None):
    if not SAVE_PLOTS:
        return
    outdir = Path(outdir)
    df_line, y_tol_used = extract_centerline_dataframe(df, y_target=y_target, y_tol=y_tol)
    df_line.to_csv(outdir / f"{CASE_NAME}_linha_y0.csv", index=False)

    props = [
        ("rho", "Densidade (kg/m³)"),
        ("u", "Velocidade u (m/s)"),
        ("speed", "Velocidade |V| (m/s)"),
        ("p", "Pressão (Pa)"),
        ("T", "Temperatura (K)"),
        ("Mach", "Mach"),
    ]
    for col, ylabel in props:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(df_line["x"], df_line[col], "-o", markersize=2, linewidth=1)
        ax.set_xlabel("x (m)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} ao longo de y≈{y_target:.3e} m (tol={y_tol_used:.2e})")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / f"{CASE_NAME}_{col}_vs_x_y0.png", dpi=180)
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

def save_field_plots(df, outdir):
    if not SAVE_PLOTS:
        return
    outdir = Path(outdir)
    fields = [
        ("rho", "Densidade (kg/m³)"),
        ("speed", "Velocidade |V| (m/s)"),
        ("p", "Pressão (Pa)"),
        ("Mach", "Mach"),
        ("T", "Temperatura (K)"),
    ]
    for col, title in fields:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sc = ax.scatter(df["x"], df["y"], c=df[col], s=8)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title)
        fig.colorbar(sc, ax=ax)
        fig.tight_layout()
        fig.savefig(outdir / f"{CASE_NAME}_campo_{col}.png", dpi=180)
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)

    # Gráficos 1D por x para checar tendência quase-1D.
    for col, ylabel in [("Mach", "Mach"), ("p", "p (Pa)"), ("rho", "rho (kg/m³)")]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        order = np.argsort(df["x"].values)
        ax.plot(df["x"].values[order], df[col].values[order], ".", markersize=2)
        ax.set_xlabel("x (m)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs x")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(outdir / f"{CASE_NAME}_{col}_vs_x.png", dpi=180)
        if SHOW_PLOTS:
            plt.show()
        plt.close(fig)


def save_shock_example_plot(final_df, params, outdir):
    """Comparação ILUSTRATIVA CFD / referência 1D, sem métrica de validação."""
    if not SAVE_PLOTS:
        return
    ref = params["_shock_reference"]
    x = np.asarray(final_df["x"], dtype=float)
    y = np.asarray(final_df["y"], dtype=float)
    idx = np.abs(y) <= CENTERLINE_TOL
    if idx.sum() < 10:
        idx = np.abs(y) <= np.quantile(np.abs(y), 0.07)
    xx = np.linspace(X_GARGANTA_M, X_SAIDA_M, 450)
    # O perfil 1D tem salto exato na posição escolhida; inserir ambos os lados.
    left = xx[xx < ref["x_s"]]
    right = xx[xx > ref["x_s"]]
    gap = 1.0e-10 * COMPRIMENTO_DIVERGENTE_M
    xx = np.r_[left, ref["x_s"] - gap, ref["x_s"] + gap, right]
    states = np.array([estado_referencia_choque_em_x(float(xi), params, ref) for xi in xx])
    fig, axs = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    axs[0].scatter(x[idx] * 1000, np.asarray(final_df["p"])[idx] / 1000,
                   s=6, alpha=0.25, label="CFD: faixa central")
    axs[0].plot(xx * 1000, states[:, 2] / 1000, "k--", lw=1.3,
                label="Referência quase-1D com choque")
    axs[0].axhline(params["P_out"] / 1000, color="gray", linestyle=":",
                   label="Contrapressão imposta")
    axs[0].set_ylabel("Pressão estática (kPa)")
    axs[0].legend(fontsize=8)
    axs[1].scatter(x[idx] * 1000, np.asarray(final_df["Mach"])[idx],
                   s=6, alpha=0.25, label="CFD: faixa central")
    axs[1].plot(xx * 1000, states[:, 3], "k--", lw=1.3,
                label="Referência quase-1D")
    axs[1].axhline(1.0, color="gray", linestyle=":")
    axs[1].set_ylabel("Número de Mach")
    axs[1].set_xlabel("x (mm)")
    for ax in axs:
        ax.axvline(ref["x_s"] * 1000, color="tab:red", ls="--", lw=1.0,
                   label="Posição teórica de referência (não inicializada)")
        ax.grid(alpha=0.25)
    fig.suptitle("Choque por contrapressão — exemplo complementar Euler 2D plano")
    fig.tight_layout()
    fig.savefig(outdir / f"{CASE_NAME}_perfil_choque.png", dpi=180)
    plt.close(fig)


def plotar_monitor_choque(outdir, ref_xs):
    """Evolucao de x_s inferida do campo CFD, sem realimentar o solver."""
    csv = Path(outdir) / f"{CASE_NAME}_monitor_choque.csv"
    if not csv.exists() or not SAVE_PLOTS:
        return
    df = pd.read_csv(csv)
    if df.empty or "iter_global" not in df:
        return
    fig, axs = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axs[0].plot(df["iter_global"], df["x_choque_estimado_mm"],
                label="CFD: pico de dp/dx na faixa central", linewidth=1.5)
    axs[0].axhline(ref_xs * 1000, ls="--", color="tab:red",
                   label="Referencia quasi-1D (nao imposta)")
    axs[0].set_ylabel("Posicao do choque (mm)")
    axs[0].grid(alpha=0.25)
    axs[0].legend()
    axs[1].semilogy(df["iter_global"], df["ResL2_estrela"],
                    label="ResL2* absoluto")
    axs[1].semilogy(df["iter_global"], df["mass_balance_rel"],
                    label="Desequilibrio de massa (fracao)")
    axs[1].set_xlabel("Iteracao acumulada")
    axs[1].set_ylabel("Indicadores (escala log)")
    axs[1].grid(alpha=0.25, which="both")
    axs[1].legend()
    fig.suptitle("Continuacao CFD: tendencia da frente de choque e convergencia")
    fig.tight_layout()
    fig.savefig(Path(outdir) / f"{CASE_NAME}_monitor_choque.png", dpi=190)
    plt.close(fig)


def main():
    global EXCEL_PATH, RESTART_FIELD_CSV, OUTPUT_DIR, CASE_NAME
    parser = argparse.ArgumentParser(
        description="Continuar caso NACA choque a partir do campo CFD salvo (mesma malha).")
    parser.add_argument("--mesh", type=str, default=EXCEL_PATH,
                        help="Planilha Excel da malha usada na simulacao original.")
    parser.add_argument("--restart", type=str, default=RESTART_FIELD_CSV,
                        help="CSV campo_final anterior ou checkpoints/restart_ultimo.csv.")
    parser.add_argument("--extra-iter", type=int, default=SIM_PARAMS["max_iter"],
                        help="Quantidade de iteracoes ADICIONAIS neste ciclo.")
    parser.add_argument("--iter-offset", type=int, default=None,
                        help="Iteracoes ja concluidas; se omitido, le restart_ultimo.json "
                             "ao lado do checkpoint, ou usa 280000 somente para o CSV original desta versao.")
    parser.add_argument("--cflmax", type=float, default=SIM_PARAMS["CFLmax_muscl"],
                        help="CFL maximo MUSCL; padrao = 0.025.")
    parser.add_argument("--cfl0", type=float, default=SIM_PARAMS["CFL0"],
                        help="CFL inicial da continuacao; padrao = 0.025.")
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY,
                        help="Salvar checkpoint a cada N iteracoes; 0 desativa.")
    parser.add_argument("--history-every", type=int, default=HISTORY_EVERY,
                        help="Grava uma linha de historico a cada N iteracoes; CFD sempre integra todos os passos.")
    parser.add_argument("--output", type=str, default=OUTPUT_DIR,
                        help="Pasta independente para os resultados desta continuacao.")
    args = parser.parse_args()
    if (args.extra_iter < 1 or (args.iter_offset is not None and args.iter_offset < 0)
            or args.cflmax <= 0 or args.cfl0 <= 0 or args.history_every < 1):
        parser.error("Requer --extra-iter >= 1, --iter-offset >= 0 e CFLs positivos.")
    EXCEL_PATH = args.mesh
    RESTART_FIELD_CSV = args.restart
    OUTPUT_DIR = args.output
    outdir = Path(OUTPUT_DIR)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Modelo físico: Euler 2D plano (razão de área = H/H*).")
    print(f"Continuacao: ate {args.extra_iter:,} novas iteracoes alem do checkpoint selecionado.")
    print(f"Historico completo a cada {args.history_every} iteracoes; checkpoint a cada {args.checkpoint_every}.")
    print("AVISO: resíduo relativo do novo histórico é re-normalizado no inicio do restart;")
    print("       para comparar com o ensaio anterior, utilize ResL2* ABSOLUTO.")
    if not NUMBA_AVAILABLE:
        print(
            "AVISO: Numba não está instalado. O algoritmo permanece o mesmo, "
            "mas a execução será muito mais lenta. Instale com: pip install numba"
        )
    print(
        "Observação: comparação quantitativa com a tubeira NACA axisimétrica "
        "requer uma malha de meia-seção r>=0 e o termo-fonte axisimétrico."
    )

    try:
        excel = find_excel_file()
        pontos = carregar_pontos_excel(str(excel), GEOMETRY_SCALE)
        mesh_source = f"Excel original: {excel}"
    except FileNotFoundError:
        if not GENERATE_FALLBACK_MESH:
            raise
        pontos = gerar_pontos_malha_didatica()
        mesh_source = f"Malha didática automática: {FALLBACK_AXIAL_N} x {FALLBACK_TRANSVERSE_N} pontos"
    print(f"Fonte de malha: {mesh_source}")
    print(f"Caso de estudo: {MESH_STUDY_LABEL}")
    triangulos, _ = gerar_malha_delaunay(pontos)
    celulas = montar_celulas(pontos, triangulos)

    min_x = float(np.min(pontos[:, 0]))
    max_x = float(np.max(pontos[:, 0]))
    if (
        abs(min_x - X_GARGANTA_M) > GEOMETRY_FILTER_TOL_M
        or abs(max_x - X_SAIDA_M) > GEOMETRY_FILTER_TOL_M
    ):
        raise ValueError(
            "A extensão axial discreta não coincide com a geometria analítica: "
            f"[{min_x:.9e}, {max_x:.9e}] m versus "
            f"[{X_GARGANTA_M:.9e}, {X_SAIDA_M:.9e}] m."
        )
    tol_x = estimate_boundary_tolerance(celulas, min_x, max_x)
    faces = montar_faces_unicas(celulas, pontos, min_x, max_x, tol_x)
    mesh_report = validar_qualidade_malha(celulas)
    boundary_report = validar_contorno_discreto(faces)

    n_in = int(np.sum(faces["bc_code"] == BC_INFLOW))
    n_out = int(np.sum(faces["bc_code"] == BC_OUTFLOW))
    n_wall = int(np.sum(faces["bc_code"] == BC_WALL))
    n_int = int(np.sum(faces["bc_code"] == BC_INTERNAL))

    print(f"Pontos carregados: {len(pontos)}")
    print(f"Triângulos gerados: {len(triangulos)}")
    print(f"Tolerância geométrica BC: {tol_x:.3e} m")
    print(f"Faces únicas: internas={n_int}, entrada={n_in}, saída={n_out}, parede={n_wall}")
    print(
        "Qualidade da malha: "
        f"q_min={mesh_report['quality_min']:.4e}, "
        f"ângulo_min={mesh_report['min_angle_deg']:.4f} deg, "
        f"Amin/Amed={mesh_report['area_min_over_median']:.4e}."
    )
    print(
        "Fechamento geométrico do contorno: "
        f"{boundary_report['boundary_normal_closure_rel']:.3e}."
    )

    mesh_quality_dataframe(celulas).to_csv(
        outdir / f"{CASE_NAME}_qualidade_malha_por_celula.csv", index=False
    )
    pd.DataFrame([{**mesh_report, **boundary_report}]).to_csv(
        outdir / f"{CASE_NAME}_diagnostico_malha.csv", index=False
    )
    save_mesh_bc_plot(pontos, triangulos, faces, outdir)

    params = dict(SIM_PARAMS)
    params["min_x"] = min_x
    params["max_x"] = max_x
    ref = calcular_referencia_choque(params, SHOCK_X_OVER_L)
    params["_shock_reference"] = ref
    # Reinicio indispensavel: nunca iniciar campo uniforme por engano.
    if not RESTART_FIELD_CSV:
        raise RuntimeError("Para este ensaio o --restart CSV e obrigatorio.")
    params["max_iter"] = args.extra_iter
    params["restart_global_offset"] = (
        args.iter_offset if args.iter_offset is not None else RESTART_ITERATION_OFFSET
    )
    params["CFL0"] = args.cfl0
    params["CFLmax_muscl"] = args.cflmax
    params["CFLmax_first"] = args.cflmax
    params["CFLmax"] = args.cflmax
    params["checkpoint_every"] = args.checkpoint_every
    params["checkpoint_keep_every"] = CHECKPOINT_KEEP_EVERY
    params["history_every"] = args.history_every
    params["shock_monitor_interval"] = SHOCK_MONITOR_INTERVAL
    params["shock_monitor_y_band_m"] = SHOCK_MONITOR_Y_BAND_M
    params["diagnostic_output_dir"] = str(outdir)
    params["P_out"] = (
        float(SHOCK_PBACK_OVERRIDE_PA)
        if SHOCK_PBACK_OVERRIDE_PA is not None else ref["p_back"]
    )
    pd.DataFrame([ref | {"P_back_imposta_Pa": params["P_out"], "fonte_malha": mesh_source}]).to_csv(
        outdir / f"{CASE_NAME}_referencia_choque_1D.csv", index=False
    )
    print("CONTINUACAO: campo CFD de 280k salvo da simulacao anterior, sem inicializacao uniforme nem choque 1D imposto.")
    print(
        "\nREFERÊNCIA QUASE-1D (APENAS CÁLCULO DE P_BACK E COMPARAÇÃO):\n"
        f"  x_s/L={SHOCK_X_OVER_L:.4f} | x_s={ref['x_s']*1000:.3f} mm\n"
        f"  M1={ref['M1']:.6f}, M2={ref['M2']:.6f} | "
        f"p1={ref['p1']/1000:.3f} kPa, p2={ref['p2']/1000:.3f} kPa\n"
        f"  p_back_1D={ref['p_back']/1000:.3f} kPa | "
        f"p_back_imposta={params['P_out']/1000:.3f} kPa\n"
        f"  M_saida_sub={ref['M_exit']:.6f} | nu(M1)={ref['nu_1_deg']:.3f} deg"
    )

    restart_file, U_initial, restart_coord_error = find_restart_field_file(
        celulas["centroides"], params["gamma"]
    )
    if restart_file is None or U_initial is None:
        raise RuntimeError("RESTART OBRIGATORIO: o CSV nao foi carregado.")
    if args.iter_offset is None:
        companion = Path(restart_file).with_name("restart_ultimo.json")
        if companion.is_file() and Path(restart_file).name == "restart_ultimo.csv":
            metadata = json.loads(companion.read_text(encoding="utf-8"))
            args.iter_offset = int(metadata["iteracoes_acumuladas"])
            if args.iter_offset < 0:
                raise ValueError("Iteracao acumulada negativa no JSON do checkpoint.")
            if int(metadata.get("num_celulas", len(U_initial))) != len(U_initial):
                raise ValueError("Numero de celulas do metadata de restart diverge do CSV.")
            if not math.isclose(float(metadata.get("p_back_Pa", params["P_out"])),
                                float(params["P_out"]), rel_tol=1e-7, abs_tol=0.05):
                raise ValueError("p_back no JSON diverge da contrapressao configurada.")
            print(f"Iteracao acumulada recuperada automaticamente: {args.iter_offset}.")
        else:
            # CSV final nao tem iteracao na planilha. Para outros campos, recusar
            # a suposicao de 280k e solicitar --iter-offset explicitamente.
            nome_280k = "NACA_RM_E54H25_CHOQUE_RESTART_120K_campo_final.csv"
            if Path(restart_file).name != nome_280k:
                raise ValueError(
                    "Nao ha JSON de checkpoint para este CSV e ele nao e o campo final "
                    "de 280000 iteracoes. Informe --iter-offset N (total real ja executado)."
                )
            args.iter_offset = RESTART_ITERATION_OFFSET
            print(f"CSV original de 280k sem metadados: assumidas {args.iter_offset} iteracoes previas.")
    params["restart_global_offset"] = args.iter_offset
    # Beta=1 por spatial_order='muscl'. O controller staged nao deve reativar.
    params["continuation_restart_beta"] = 0.0
    params["continuation_restart_beta_step"] = None
    print(
        "Reinicio validado: "
        f"{restart_file} | {len(U_initial)} celulas | MUSCL completo beta=1 | "
        f"erro geometrico maximo={restart_coord_error:.3e} m | "
        f"iter_global_inicial={args.iter_offset}."
    )
    if args.iter_offset == 280000:
        print("Confirmado: restart no fim do ensaio anterior de 280000 iteracoes.")

    print("\nParâmetros principais:")
    for key in [
        "rho0", "u0", "v0", "P0", "T0", "P_out", "gamma",
        "initialization_mode", "initialization_wall_aligned",
        "supersonic_inflow_direct_flux", "direct_slip_wall_flux",
        "spatial_order", "muscl_ramp_mode",
        "continuation_restart_beta", "continuation_restart_beta_step",
        "history_every",
        "first_order_iters", "muscl_ramp_iters", "ramp_force_start_after_max",
        "phase1_res_drop", "phase1_res_abs_max", "phase1_dU_tol", "phase1_mass_tol",
        "continuation_beta_step_initial", "continuation_beta_step_min",
        "continuation_beta_step_max", "continuation_stage_min_iters",
        "continuation_stage_max_iters", "continuation_stage_window",
        "continuation_residual_grace_iters",
        "continuation_res_drop_accept", "continuation_trend_accept",
        "continuation_res_growth_fail", "continuation_checkpoint_growth_fail",
        "continuation_mass_accept", "continuation_mass_fail",
        "continuation_dU_accept", "continuation_recovery_iters",
        "continuation_max_consecutive_rollbacks",
        "continuation_max_total_rollbacks", "require_supersonic_outlet",
        "outlet_min_normal_mach",
        "outlet_pressure_mode", "muscl_boundary_order", "riemann_fallback",
        "CFL0", "CFLmax_first", "CFLmax_muscl", "CFL_ramp",
        "limiter_kappa", "max_iter", "eps_res", "eps_mass_balance", "eps_delta_U",
    ]:
        if key in params:
            print(f"  {key} = {params[key]}")

    lsq_neigh, lsq_coef = precomputar_lsq(celulas, triangulos)
    U_final, history = simular_euler_2D(
        celulas, faces, params, lsq_neigh, lsq_coef, U_initial=U_initial
    )

    hist_file = outdir / f"{CASE_NAME}_historico.csv"
    pd.DataFrame(history).to_csv(hist_file, index=False)
    print(f"\nHistórico salvo em: {hist_file.resolve()}")

    final_df = final_primitives_dataframe(celulas["centroides"], U_final, params["gamma"])
    final_file = outdir / f"{CASE_NAME}_campo_final.csv"
    final_df.to_csv(final_file, index=False)
    print(f"Campo final salvo em: {final_file.resolve()}")
    iter_concluidas = args.iter_offset + (int(history["iter_adicional"][-1]) if history["iter_adicional"] else 0)
    checkpoint_final = salvar_checkpoint_restart(
        celulas["centroides"], U_final, params["gamma"],
        outdir / "checkpoints", iter_concluidas, params, save_snapshot=False)
    print(f"Checkpoint final para proxima continuacao: {checkpoint_final.resolve()}")


    outlet_file = outdir / f"{CASE_NAME}_faces_saida.csv"
    outlet_faces_dataframe(U_final, faces, params["gamma"]).to_csv(outlet_file, index=False)
    print(f"Diagnóstico das faces de saída salvo em: {outlet_file.resolve()}")

    summary = summarize_history(history, U_final=U_final, gamma=params["gamma"])
    summary_file = outdir / f"{CASE_NAME}_resumo.csv"
    pd.DataFrame([summary]).to_csv(summary_file, index=False)
    print(f"Resumo salvo em: {summary_file.resolve()}")

    save_convergence_plot(history, outdir)
    save_continuation_plot(
        history, outdir,
        required_outlet_mach=float(params.get("outlet_min_normal_mach", 1.0)),
    )
    save_field_plots(final_df, outdir)
    save_centerline_plots(final_df, outdir, y_target=CENTERLINE_Y, y_tol=CENTERLINE_TOL)
    save_shock_example_plot(final_df, params, outdir)
    plotar_monitor_choque(outdir, ref["x_s"])

    print("\nResumo final:")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6e}")
        else:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
