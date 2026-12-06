"""
MOC_PLANAR_CLASSICO_RIGOROSO.py

Método das Características clássico para comparação com CFD Euler 2D planar.

Hipóteses:
- 2D planar;
- estacionário;
- invíscido;
- gás perfeito;
- isentrópico;
- irrotacional;
- supersônico;
- tubeira divergente reta e simétrica.

O código:
1. calcula o leque inicial de Prandtl-Meyer;
2. cria uma linha inicial ainda dentro da região de expansão simples;
3. constrói uma REDE DE CARACTERÍSTICAS;
4. trata explicitamente parede e eixo;
5. verifica invariantes C+ e C-;
6. verifica conservação de massa;
7. executa estudo de refinamento MOC;
8. só então compara CFD x MOC ponto a ponto.

Dependências:
    pip install numpy pandas matplotlib
"""

from dataclasses import dataclass
from pathlib import Path
import time
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.tri as mtri


# ============================================================
# 1. CONFIGURAÇÃO
# ============================================================

GAMMA = 1.4
R_GAS = 287.0

# Geometria usada no CFD
RT = 0.153670 / 2.0
RE = 0.199644 / 2.0
L = 0.22180955

M_IN = 1.001

# Apenas para reconstrução termodinâmica / vazão
P0_REF = 101325.0
T0_REF = 300.0

# Linha inicial:
# deve estar antes de a primeira característica chegar ao eixo.
X_INITIAL = 0.002

# Refinamento MOC
N_CHAR_FINAL = 161

RUN_CONVERGENCE = True

# O nível final DEVE estar presente.
MOC_LEVELS = (41, 81, 161)

MAX_COLUMNS = 20000

# Critérios de aceitação
MAX_MASS_SPAN_PCT = 2.0
MAX_FINE_MEDIUM_DIFF_PCT = 0.50
MAX_COMPATIBILITY_DEG = 1.0e-8

# Não compara com CFD caso a referência MOC falhe.
STRICT_MODE = True

# ------------------------------------------------------------
# CFD
# ------------------------------------------------------------
#
# Se None, procura automaticamente um arquivo contendo
# "campo_final" no nome na mesma pasta.
#
# Exemplo manual:
#
# CFD_CSV = "NACA_RM_E54H25_TESTE_C_MUSCL_CFL005_FREEZE_LIMITER_campo_final.csv"
#

CFD_CSV = None

BASE_DIR = Path(__file__).resolve().parent

OUTDIR = BASE_DIR / "moc_rigido_saida"
OUTDIR.mkdir(exist_ok=True)

ALPHA = math.atan((RE - RT) / L)


# ============================================================
# 2. PRANDTL-MEYER
# ============================================================

def prandtl_meyer(M):

    M = np.asarray(M, dtype=float)

    if np.any(M < 1.0):
        raise ValueError("Prandtl-Meyer requer M >= 1.")

    a = np.sqrt(
        (GAMMA + 1.0)
        /
        (GAMMA - 1.0)
    )

    b = np.sqrt(
        (GAMMA - 1.0)
        /
        (GAMMA + 1.0)
        *
        (M**2 - 1.0)
    )

    c = np.sqrt(M**2 - 1.0)

    return (
        a * np.arctan(b)
        -
        np.arctan(c)
    )


# tabela para inversão rápida nu -> M

M_TABLE = np.linspace(
    1.000000001,
    10.0,
    500000
)

NU_TABLE = prandtl_meyer(M_TABLE)


def mach_from_nu(nu):

    nu = np.asarray(nu, dtype=float)

    nu = np.clip(
        nu,
        NU_TABLE[0],
        NU_TABLE[-1]
    )

    return np.interp(
        nu,
        NU_TABLE,
        M_TABLE
    )


def mach_angle(M):

    M = np.asarray(M, dtype=float)

    return np.arcsin(
        1.0
        /
        np.maximum(M, 1.0 + 1e-14)
    )


def isentropic_properties(
    M,
    P0=P0_REF,
    T0=T0_REF
):

    M = np.asarray(M, dtype=float)

    fac = (
        1.0
        +
        0.5
        *
        (GAMMA - 1.0)
        *
        M**2
    )

    T = T0 / fac

    p = (
        P0
        /
        fac**(
            GAMMA
            /
            (GAMMA - 1.0)
        )
    )

    rho = p / (R_GAS * T)

    a = np.sqrt(
        GAMMA
        *
        R_GAS
        *
        T
    )

    V = M * a

    return p, T, rho, a, V


# ============================================================
# 3. ESTADO INICIAL
# ============================================================

NU_IN = float(
    prandtl_meyer(M_IN)
)

NU_AFTER_TURN = (
    NU_IN
    +
    ALPHA
)

M_AFTER_TURN = float(
    mach_from_nu(
        NU_AFTER_TURN
    )
)

MU_IN = float(
    mach_angle(M_IN)
)

MU_AFTER_TURN = float(
    mach_angle(
        M_AFTER_TURN
    )
)

# parede superior:
# característica que entra no domínio:
# beta = theta - mu

BETA_LEAD = -MU_IN

BETA_TRAIL = (
    ALPHA
    -
    MU_AFTER_TURN
)

X_LEAD_AXIS = (
    RT
    /
    math.tan(
        abs(BETA_LEAD)
    )
)

X_TRAIL_AXIS = (
    RT
    /
    math.tan(
        abs(BETA_TRAIL)
    )
)


# ============================================================
# 4. GEOMETRIA
# ============================================================

def wall_y(x):

    return (
        RT
        +
        x
        *
        math.tan(ALPHA)
    )


# ============================================================
# 5. LEQUE CENTRADO EXATO
# ============================================================

THETA_FAN_TABLE = np.linspace(
    0.0,
    ALPHA,
    100001
)

NU_FAN_TABLE = (
    NU_IN
    +
    THETA_FAN_TABLE
)

M_FAN_TABLE = mach_from_nu(
    NU_FAN_TABLE
)

MU_FAN_TABLE = mach_angle(
    M_FAN_TABLE
)

BETA_FAN_TABLE = (
    THETA_FAN_TABLE
    -
    MU_FAN_TABLE
)


def centered_fan_state(x, y):

    """
    Solução analítica do leque inicial
    no semiplano superior.
    """

    if x <= 1e-14:

        theta = 0.0
        nu = NU_IN

    else:

        beta = math.atan2(
            y - RT,
            x
        )

        # ainda não perturbado
        if beta <= BETA_LEAD:

            theta = 0.0
            nu = NU_IN

        # após toda a expansão
        elif beta >= BETA_TRAIL:

            theta = ALPHA
            nu = NU_AFTER_TURN

        # dentro do leque
        else:

            theta = float(
                np.interp(
                    beta,
                    BETA_FAN_TABLE,
                    THETA_FAN_TABLE
                )
            )

            nu = (
                NU_IN
                +
                theta
            )

    M = float(
        mach_from_nu(nu)
    )

    mu = float(
        mach_angle(M)
    )

    return theta, nu, M, mu


# ============================================================
# 6. NÓ MOC
# ============================================================

@dataclass
class Node:

    x: float
    y: float

    theta: float
    nu: float

    M: float
    mu: float

    kind: str

    col: int
    row: int


def make_node(
    x,
    y,
    theta,
    nu,
    kind,
    col,
    row
):

    M = float(
        mach_from_nu(nu)
    )

    mu = float(
        mach_angle(M)
    )

    return Node(
        x=float(x),
        y=float(y),

        theta=float(theta),
        nu=float(nu),

        M=M,
        mu=mu,

        kind=kind,

        col=col,
        row=row
    )


class CharacteristicCrossing(
    RuntimeError
):
    pass


# ============================================================
# 7. EQUAÇÕES CARACTERÍSTICAS
# ============================================================
#
# C+ :
#   dy/dx = tan(theta + mu)
#   theta - nu = constante
#
# C- :
#   dy/dx = tan(theta - mu)
#   theta + nu = constante
#
# ============================================================


def lambda_plus_mid(
    source,
    theta_target,
    nu_target
):

    theta_mid = (
        source.theta
        +
        theta_target
    ) / 2.0

    nu_mid = (
        source.nu
        +
        nu_target
    ) / 2.0

    M_mid = float(
        mach_from_nu(
            nu_mid
        )
    )

    mu_mid = float(
        mach_angle(
            M_mid
        )
    )

    return math.tan(
        theta_mid
        +
        mu_mid
    )


def lambda_minus_mid(
    source,
    theta_target,
    nu_target
):

    theta_mid = (
        source.theta
        +
        theta_target
    ) / 2.0

    nu_mid = (
        source.nu
        +
        nu_target
    ) / 2.0

    M_mid = float(
        mach_from_nu(
            nu_mid
        )
    )

    mu_mid = float(
        mach_angle(
            M_mid
        )
    )

    return math.tan(
        theta_mid
        -
        mu_mid
    )


# ============================================================
# 8. PONTO INTERNO
# ============================================================

def internal_point(
    plus_source,
    minus_source,
    col,
    row
):

    Jplus = (
        plus_source.theta
        -
        plus_source.nu
    )

    Jminus = (
        minus_source.theta
        +
        minus_source.nu
    )

    theta = (
        Jplus
        +
        Jminus
    ) / 2.0

    nu = (
        Jminus
        -
        Jplus
    ) / 2.0

    if nu < -1e-12:

        raise CharacteristicCrossing(
            "nu < 0 em ponto interno."
        )

    nu = max(
        nu,
        0.0
    )

    lp = lambda_plus_mid(
        plus_source,
        theta,
        nu
    )

    lm = lambda_minus_mid(
        minus_source,
        theta,
        nu
    )

    denominator = (
        lp
        -
        lm
    )

    if abs(denominator) < 1e-14:

        raise CharacteristicCrossing(
            "Características paralelas."
        )

    x = (
        minus_source.y
        -
        plus_source.y
        +
        lp * plus_source.x
        -
        lm * minus_source.x
    ) / denominator

    y = (
        plus_source.y
        +
        lp
        *
        (
            x
            -
            plus_source.x
        )
    )

    if x < max(
        plus_source.x,
        minus_source.x
    ) - 1e-10:

        raise CharacteristicCrossing(
            "Interseção a montante. "
            "Possível choque/cruzamento "
            "de características."
        )

    return make_node(
        x,
        y,
        theta,
        nu,
        "internal",
        col,
        row
    )


# ============================================================
# 9. PONTO DE PAREDE
# ============================================================

def wall_point(
    plus_source,
    col
):

    Jplus = (
        plus_source.theta
        -
        plus_source.nu
    )

    theta = ALPHA

    nu = (
        theta
        -
        Jplus
    )

    lp = lambda_plus_mid(
        plus_source,
        theta,
        nu
    )

    tw = math.tan(
        ALPHA
    )

    denominator = (
        lp
        -
        tw
    )

    if abs(denominator) < 1e-14:

        raise CharacteristicCrossing(
            "C+ tangente à parede."
        )

    x = (
        RT
        -
        plus_source.y
        +
        lp
        *
        plus_source.x
    ) / denominator

    y = wall_y(x)

    if x < plus_source.x - 1e-10:

        raise CharacteristicCrossing(
            "Ponto de parede "
            "calculado a montante."
        )

    return make_node(
        x,
        y,
        theta,
        nu,
        "wall",
        col,
        0
    )


# ============================================================
# 10. PONTO NO EIXO
# ============================================================

def axis_point(
    minus_source,
    col,
    row
):

    Jminus = (
        minus_source.theta
        +
        minus_source.nu
    )

    theta = 0.0
    nu = Jminus

    lm = lambda_minus_mid(
        minus_source,
        theta,
        nu
    )

    if abs(lm) < 1e-14:

        raise CharacteristicCrossing(
            "C- paralela ao eixo."
        )

    x = (
        minus_source.x
        -
        minus_source.y
        /
        lm
    )

    if x < minus_source.x - 1e-10:

        raise CharacteristicCrossing(
            "Ponto de eixo a montante."
        )

    return make_node(
        x,
        0.0,
        theta,
        nu,
        "axis",
        col,
        row
    )


# ============================================================
# 11. LINHA INICIAL
# ============================================================

def build_initial_column(
    N
):

    if (
        X_INITIAL
        >=
        X_LEAD_AXIS
    ):

        raise ValueError(
            "X_INITIAL está longe demais. "
            "A primeira onda já atingiu "
            "o eixo."
        )

    h = wall_y(
        X_INITIAL
    )

    yy = np.linspace(
        h,
        0.0,
        N
    )

    column = []

    for j, y in enumerate(yy):

        theta, nu, M, mu = (
            centered_fan_state(
                X_INITIAL,
                y
            )
        )

        kind = "initial"

        if j == 0:

            theta = ALPHA
            nu = NU_AFTER_TURN

            kind = "wall_initial"

        elif j == N - 1:

            theta = 0.0
            nu = NU_IN

            kind = "axis_initial"

        column.append(
            make_node(
                X_INITIAL,
                y,
                theta,
                nu,
                kind,
                0,
                j
            )
        )

    return column


# ============================================================
# 12. REDE MOC
# ============================================================

def build_moc_mesh(
    N,
    verbose=False
):

    start = time.perf_counter()

    columns = [
        build_initial_column(N)
    ]

    for col_id in range(
        1,
        MAX_COLUMNS + 1
    ):

        previous = columns[-1]
        new = []

        new_wall = wall_point(
            previous[1],
            col_id
        )

        new.append(
            new_wall
        )

        for k in range(
            1,
            N - 1
        ):

            plus_source = (
                previous[k + 1]
            )

            minus_source = (
                new[k - 1]
            )

            q = internal_point(
                plus_source,
                minus_source,
                col_id,
                k
            )

            new.append(q)

        a = axis_point(
            new[-1],
            col_id,
            N - 1
        )

        new.append(a)

        columns.append(new)

        if (
            verbose
            and
            (
                col_id % 50 == 0
                or
                new[0].x >= L
            )
        ):

            print(
                f"col={col_id:5d} | "
                f"x_wall={new[0].x:.6f} | "
                f"x_axis={new[-1].x:.6f}"
            )

        if new[0].x >= L:

            break

    else:

        raise RuntimeError(
            "MAX_COLUMNS atingido."
        )

    elapsed = (
        time.perf_counter()
        -
        start
    )

    return columns, elapsed


# ============================================================
# 13. TRIANGULAÇÃO
# ============================================================

def triangle_area(
    p1,
    p2,
    p3
):

    return 0.5 * (
        (p2.x-p1.x)
        *
        (p3.y-p1.y)
        -
        (p3.x-p1.x)
        *
        (p2.y-p1.y)
    )


def flatten_mesh(
    columns
):

    nodes = []
    index = {}

    for c, column in enumerate(
        columns
    ):

        for r, node in enumerate(
            column
        ):

            index[(c, r)] = len(nodes)
            nodes.append(node)

    triangles = []

    def add_triangle(
        i1,
        i2,
        i3
    ):

        p1 = nodes[i1]
        p2 = nodes[i2]
        p3 = nodes[i3]

        A = triangle_area(
            p1,
            p2,
            p3
        )

        if abs(A) < 1e-14:
            return

        if A < 0:
            i2, i3 = i3, i2

        triangles.append(
            [i1, i2, i3]
        )

    N = len(
        columns[0]
    )

    for c in range(
        1,
        len(columns)
    ):

        add_triangle(
            index[(c-1, 0)],
            index[(c-1, 1)],
            index[(c, 0)]
        )

        for k in range(
            1,
            N - 1
        ):

            A = index[(c, k-1)]
            B = index[(c-1, k)]
            C = index[(c-1, k+1)]
            D = index[(c, k)]

            add_triangle(
                A,
                B,
                C
            )

            add_triangle(
                A,
                C,
                D
            )

        add_triangle(
            index[(c, N-2)],
            index[(c-1, N-1)],
            index[(c, N-1)]
        )

    return (
        nodes,
        np.asarray(
            triangles,
            dtype=int
        )
    )


# ============================================================
# 14. INTERPOLAÇÃO
# ============================================================

class MOCField:

    def __init__(
        self,
        nodes,
        triangles
    ):

        self.nodes = nodes

        self.x = np.array(
            [n.x for n in nodes]
        )

        self.y = np.array(
            [n.y for n in nodes]
        )

        self.M = np.array(
            [n.M for n in nodes]
        )

        self.theta = np.array(
            [n.theta for n in nodes]
        )

        self.nu = np.array(
            [n.nu for n in nodes]
        )

        self.triangulation = (
            mtri.Triangulation(
                self.x,
                self.y,
                triangles=triangles
            )
        )

        self.M_interp = (
            mtri.LinearTriInterpolator(
                self.triangulation,
                self.M
            )
        )

        self.theta_interp = (
            mtri.LinearTriInterpolator(
                self.triangulation,
                self.theta
            )
        )

        self.nu_interp = (
            mtri.LinearTriInterpolator(
                self.triangulation,
                self.nu
            )
        )

    @staticmethod
    def to_array(a):

        if np.ma.isMaskedArray(a):

            return np.asarray(
                a.filled(np.nan)
            )

        return np.asarray(a)

    def upper(
        self,
        x,
        y
    ):

        x = np.asarray(x)
        y = np.asarray(y)

        M = self.to_array(
            self.M_interp(
                x,
                y
            )
        )

        theta = self.to_array(
            self.theta_interp(
                x,
                y
            )
        )

        nu = self.to_array(
            self.nu_interp(
                x,
                y
            )
        )

        return M, theta, nu

    def full(
        self,
        x,
        y
    ):

        x = np.asarray(x)
        y = np.asarray(y)

        ya = np.abs(y)

        M, theta, nu = (
            self.upper(
                x,
                ya
            )
        )

        theta = (
            theta
            *
            np.sign(y)
        )

        theta = np.where(
            np.abs(y) < 1e-14,
            0.0,
            theta
        )

        return (
            M,
            theta,
            nu
        )


# ============================================================
# 15. COMPATIBILIDADE
# ============================================================

def compatibility_check(
    columns
):

    rp = []
    rm = []

    wall_error = []
    axis_error = []

    for c in range(
        1,
        len(columns)
    ):

        prev = columns[c-1]
        new = columns[c]

        rp.append(
            (
                new[0].theta
                -
                new[0].nu
            )
            -
            (
                prev[1].theta
                -
                prev[1].nu
            )
        )

        wall_error.append(
            new[0].theta
            -
            ALPHA
        )

        for k in range(
            1,
            len(new)-1
        ):

            q = new[k]
            p = prev[k+1]
            m = new[k-1]

            rp.append(
                (
                    q.theta
                    -
                    q.nu
                )
                -
                (
                    p.theta
                    -
                    p.nu
                )
            )

            rm.append(
                (
                    q.theta
                    +
                    q.nu
                )
                -
                (
                    m.theta
                    +
                    m.nu
                )
            )

        rm.append(
            (
                new[-1].theta
                +
                new[-1].nu
            )
            -
            (
                new[-2].theta
                +
                new[-2].nu
            )
        )

        axis_error.append(
            new[-1].theta
        )

    def max_deg(values):

        return float(
            np.degrees(
                np.max(
                    np.abs(values)
                )
            )
        )

    return {
        "Cplus_max_deg":
            max_deg(rp),

        "Cminus_max_deg":
            max_deg(rm),

        "wall_theta_error_deg":
            max_deg(wall_error),

        "axis_theta_error_deg":
            max_deg(axis_error)
    }


# ============================================================
# 16. CONSERVAÇÃO DE MASSA
# ============================================================

def massflow_check(
    field,
    n_sections=150,
    n_y=501
):

    rows = []

    x_values = np.linspace(
        X_INITIAL * 1.05,
        L,
        n_sections
    )

    for x in x_values:

        h = wall_y(x)

        y = np.linspace(
            0.0,
            h,
            n_y
        )

        xx = np.full_like(
            y,
            x
        )

        M, theta, nu = (
            field.upper(
                xx,
                y
            )
        )

        valid = (
            np.isfinite(M)
            &
            np.isfinite(theta)
        )

        coverage = (
            valid.mean()
        )

        if coverage < 0.995:

            rows.append({
                "x_m": x,
                "mdot": np.nan,
                "coverage": coverage
            })

            continue

        p, T, rho, a, V = (
            isentropic_properties(
                M[valid]
            )
        )

        u = (
            V
            *
            np.cos(
                theta[valid]
            )
        )

        mdot = (
            2.0
            *
            np.trapezoid(
                rho * u,
                y[valid]
            )
        )

        rows.append({
            "x_m": x,
            "mdot": mdot,
            "coverage": coverage
        })

    df = pd.DataFrame(rows)

    ok = (
        df["mdot"]
        .notna()
    )

    mdot = (
        df.loc[
            ok,
            "mdot"
        ]
        .to_numpy()
    )

    if len(mdot) == 0:
        return df, np.inf

    mean = np.mean(mdot)

    span_pct = (
        100.0
        *
        (
            np.max(mdot)
            -
            np.min(mdot)
        )
        /
        mean
    )

    df.loc[
        ok,
        "deviation_pct"
    ] = (
        100.0
        *
        (
            mdot
            -
            mean
        )
        /
        mean
    )

    return (
        df,
        span_pct
    )


# ============================================================
# 17. EXECUTA UM NÍVEL
# ============================================================

def run_level(
    N,
    verbose=False
):

    print(
        f"\nConstruindo MOC com "
        f"N={N}..."
    )

    columns, elapsed = (
        build_moc_mesh(
            N,
            verbose
        )
    )

    nodes, triangles = (
        flatten_mesh(
            columns
        )
    )

    field = MOCField(
        nodes,
        triangles
    )

    compat = (
        compatibility_check(
            columns
        )
    )

    mass_df, mass_span = (
        massflow_check(
            field,
            n_sections=120,
            n_y=401
        )
    )

    summary = {
        "N": N,
        "columns": len(columns),
        "nodes": len(nodes),
        "triangles": len(triangles),
        "elapsed_s": elapsed,
        "mass_span_pct":
            mass_span,
        **compat
    }

    return {
        "columns": columns,
        "nodes": nodes,
        "triangles": triangles,
        "field": field,
        "mass": mass_df,
        "summary": summary
    }


# ============================================================
# 18. PROBES PARA CONVERGÊNCIA
# ============================================================

PROBE_X = [
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    1.00
]

PROBE_Y = [
    0.00,
    0.25,
    0.50,
    0.75,
    0.95
]


def probe_solution(
    result
):

    field = result["field"]

    rows = []

    for xf in PROBE_X:

        x = xf * L
        h = wall_y(x)

        for yf in PROBE_Y:

            y = yf * h

            M, theta, nu = (
                field.upper(
                    [x],
                    [y]
                )
            )

            rows.append({
                "x_L": xf,
                "y_h": yf,
                "M": M[0],
                "theta_deg":
                    np.degrees(
                        theta[0]
                    )
            })

    return pd.DataFrame(rows)


# ============================================================
# 19. ESTUDO DE REFINAMENTO MOC
# ============================================================

def convergence_study():

    levels = sorted(
        set(
            list(MOC_LEVELS)
            +
            [N_CHAR_FINAL]
        )
    )

    results = {}
    summaries = []

    for N in levels:

        res = run_level(
            N,
            verbose=(
                N
                ==
                levels[-1]
            )
        )

        results[N] = res
        summaries.append(
            res["summary"]
        )

    summary_df = (
        pd.DataFrame(
            summaries
        )
    )

    max_diff = np.nan

    if len(levels) >= 2:

        medium = (
            probe_solution(
                results[
                    levels[-2]
                ]
            )
        )

        fine = (
            probe_solution(
                results[
                    levels[-1]
                ]
            )
        )

        compare = medium.merge(
            fine,
            on=[
                "x_L",
                "y_h"
            ],
            suffixes=(
                "_medium",
                "_fine"
            )
        )

        compare[
            "M_diff_pct"
        ] = (
            100.0
            *
            np.abs(
                compare["M_fine"]
                -
                compare["M_medium"]
            )
            /
            compare["M_fine"]
        )

        max_diff = (
            compare[
                "M_diff_pct"
            ]
            .max()
        )

        compare.to_csv(
            OUTDIR
            /
            "moc_probe_convergence.csv",
            index=False
        )

    return (
        results,
        summary_df,
        max_diff
    )


# ============================================================
# 20. EXPORTAÇÃO MOC
# ============================================================

def export_moc(
    result
):

    nodes = result["nodes"]

    df = pd.DataFrame({
        "id":
            range(len(nodes)),

        "x_m":
            [n.x for n in nodes],

        "y_m":
            [n.y for n in nodes],

        "Mach":
            [n.M for n in nodes],

        "theta_deg":
            np.degrees(
                [n.theta for n in nodes]
            ),

        "nu_deg":
            np.degrees(
                [n.nu for n in nodes]
            ),

        "mu_deg":
            np.degrees(
                [n.mu for n in nodes]
            ),

        "kind":
            [n.kind for n in nodes],

        "column":
            [n.col for n in nodes],

        "row":
            [n.row for n in nodes]
    })

    df.to_csv(
        OUTDIR
        /
        "moc_nodes.csv",
        index=False
    )

    pd.DataFrame(
        result["triangles"],
        columns=[
            "n1",
            "n2",
            "n3"
        ]
    ).to_csv(
        OUTDIR
        /
        "moc_triangles.csv",
        index=False
    )

    result[
        "mass"
    ].to_csv(
        OUTDIR
        /
        "moc_massflow_sections.csv",
        index=False
    )


# ============================================================
# 21. DETECÇÃO DO CSV CFD
# ============================================================

def find_cfd_file():

    if CFD_CSV is not None:

        p = Path(CFD_CSV)

        if not p.is_absolute():

            p = (
                BASE_DIR
                /
                p
            )

        if p.exists():
            return p

        raise FileNotFoundError(p)

    candidates = list(
        BASE_DIR.glob(
            "*campo_final*.csv"
        )
    )

    candidates = [
        p
        for p in candidates
        if "moc" not in p.name.lower()
    ]

    if len(candidates) == 1:

        return candidates[0]

    if len(candidates) > 1:

        print(
            "\nMais de um campo_final "
            "foi encontrado:"
        )

        for p in candidates:
            print(
                "  ",
                p.name
            )

    return None


def detect_column(
    df,
    names
):

    mapping = {
        str(c).lower().strip(): c
        for c in df.columns
    }

    for name in names:

        if (
            name.lower()
            in
            mapping
        ):

            return mapping[
                name.lower()
            ]

    return None


# ============================================================
# 22. COMPARAÇÃO CFD x MOC
# ============================================================

def compare_cfd(
    field,
    path
):

    df = pd.read_csv(
        path,
        sep=None,
        engine="python"
    )

    cx = detect_column(
        df,
        [
            "x",
            "xc",
            "x_m",
            "centroid_x"
        ]
    )

    cy = detect_column(
        df,
        [
            "y",
            "yc",
            "y_m",
            "centroid_y"
        ]
    )

    cm = detect_column(
        df,
        [
            "mach",
            "m",
            "mach_number"
        ]
    )

    cu = detect_column(
        df,
        [
            "u",
            "vx",
            "velocity_x"
        ]
    )

    cv = detect_column(
        df,
        [
            "v",
            "vy",
            "velocity_y"
        ]
    )

    if (
        cx is None
        or
        cy is None
        or
        cm is None
    ):

        raise ValueError(
            "Não identifiquei "
            "x, y e Mach.\n"
            f"Colunas: {list(df.columns)}"
        )

    x = pd.to_numeric(
        df[cx],
        errors="coerce"
    ).to_numpy()

    y = pd.to_numeric(
        df[cy],
        errors="coerce"
    ).to_numpy()

    M_cfd = pd.to_numeric(
        df[cm],
        errors="coerce"
    ).to_numpy()

    mask = (
        np.isfinite(x)
        &
        np.isfinite(y)
        &
        np.isfinite(M_cfd)
        &
        (x >= X_INITIAL)
        &
        (x <= L)
    )

    x = x[mask]
    y = y[mask]
    M_cfd = M_cfd[mask]

    out = (
        df.loc[mask]
        .copy()
    )

    M_moc, theta_moc, nu_moc = (
        field.full(
            x,
            y
        )
    )

    valid = (
        np.isfinite(M_moc)
        &
        np.isfinite(theta_moc)
    )

    out = (
        out.loc[valid]
        .copy()
    )

    x = x[valid]
    y = y[valid]
    M_cfd = M_cfd[valid]
    M_moc = M_moc[valid]
    theta_moc = (
        theta_moc[valid]
    )

    out["x_CFD_m"] = x
    out["y_CFD_m"] = y
    out["M_CFD"] = M_cfd
    out["M_MOC"] = M_moc

    out[
        "M_error_pct"
    ] = (
        100.0
        *
        (
            M_cfd
            -
            M_moc
        )
        /
        M_moc
    )

    out[
        "M_abs_error_pct"
    ] = np.abs(
        out[
            "M_error_pct"
        ]
    )

    out[
        "theta_MOC_deg"
    ] = np.degrees(
        theta_moc
    )

    summary = {
        "n_points":
            len(out),

        "Mach_MAE_pct":
            float(
                np.mean(
                    np.abs(
                        out[
                            "M_error_pct"
                        ]
                    )
                )
            ),

        "Mach_RMSE_pct":
            float(
                np.sqrt(
                    np.mean(
                        out[
                            "M_error_pct"
                        ]**2
                    )
                )
            ),

        "Mach_P95_pct":
            float(
                np.percentile(
                    out[
                        "M_abs_error_pct"
                    ],
                    95
                )
            )
    }

    if (
        cu is not None
        and
        cv is not None
    ):

        u = pd.to_numeric(
            df.loc[
                mask,
                cu
            ],
            errors="coerce"
        ).to_numpy()[valid]

        v = pd.to_numeric(
            df.loc[
                mask,
                cv
            ],
            errors="coerce"
        ).to_numpy()[valid]

        theta_cfd = np.arctan2(
            v,
            u
        )

        theta_error = np.degrees(
            theta_cfd
            -
            theta_moc
        )

        out[
            "theta_CFD_deg"
        ] = np.degrees(
            theta_cfd
        )

        out[
            "theta_error_deg"
        ] = theta_error

        summary[
            "theta_MAE_deg"
        ] = float(
            np.mean(
                np.abs(
                    theta_error
                )
            )
        )

        summary[
            "theta_P95_deg"
        ] = float(
            np.percentile(
                np.abs(
                    theta_error
                ),
                95
            )
        )

    out[
        "x_over_L"
    ] = x / L

    out[
        "region"
    ] = pd.cut(
        out[
            "x_over_L"
        ],
        [
            0,
            0.25,
            0.50,
            0.75,
            1.00001
        ],
        labels=[
            "0-25%",
            "25-50%",
            "50-75%",
            "75-100%"
        ],
        include_lowest=True
    )

    regional = (
        out.groupby(
            "region",
            observed=True
        )
        .agg(
            n=(
                "M_MOC",
                "size"
            ),

            Mach_MAE_pct=(
                "M_abs_error_pct",
                "mean"
            )
        )
        .reset_index()
    )

    return (
        out,
        pd.DataFrame(
            [summary]
        ),
        regional
    )


# ============================================================
# 23. GRÁFICOS
# ============================================================

def plots(
    result,
    comparison=None
):

    nodes = result[
        "nodes"
    ]

    tri = result[
        "triangles"
    ]

    x = np.array(
        [n.x for n in nodes]
    )

    y = np.array(
        [n.y for n in nodes]
    )

    M = np.array(
        [n.M for n in nodes]
    )

    triang = (
        mtri.Triangulation(
            x,
            y,
            triangles=tri
        )
    )

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    tpc = ax.tripcolor(
        triang,
        M,
        shading="gouraud"
    )

    fig.colorbar(
        tpc,
        ax=ax,
        label="Mach"
    )

    xx = np.linspace(
        0,
        L,
        300
    )

    ax.plot(
        xx,
        RT
        +
        xx
        *
        np.tan(ALPHA)
    )

    ax.plot(
        xx,
        np.zeros_like(xx)
    )

    ax.set_xlim(
        0,
        L
    )

    ax.set_xlabel(
        "x [m]"
    )

    ax.set_ylabel(
        "y [m]"
    )

    ax.set_title(
        "Campo de Mach - "
        "MOC planar clássico"
    )

    fig.tight_layout()

    fig.savefig(
        OUTDIR
        /
        "MOC_Mach.png",
        dpi=200
    )

    plt.close(fig)

    mass = result[
        "mass"
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        mass["x_m"]
        /
        L,

        mass[
            "deviation_pct"
        ]
    )

    ax.axhline(
        0,
        linestyle="--"
    )

    ax.set_xlabel(
        "x/L"
    )

    ax.set_ylabel(
        "Desvio mdot [%]"
    )

    ax.set_title(
        "Conservação de massa MOC"
    )

    fig.tight_layout()

    fig.savefig(
        OUTDIR
        /
        "MOC_massflow.png",
        dpi=200
    )

    plt.close(fig)

    if comparison is not None:

        fig, ax = plt.subplots(
            figsize=(6, 6)
        )

        ax.scatter(
            comparison[
                "M_MOC"
            ],

            comparison[
                "M_CFD"
            ],

            s=4,
            alpha=0.4
        )

        mi = min(
            comparison[
                "M_MOC"
            ].min(),

            comparison[
                "M_CFD"
            ].min()
        )

        ma = max(
            comparison[
                "M_MOC"
            ].max(),

            comparison[
                "M_CFD"
            ].max()
        )

        ax.plot(
            [mi, ma],
            [mi, ma],
            "--"
        )

        ax.set_xlabel(
            "Mach MOC"
        )

        ax.set_ylabel(
            "Mach CFD"
        )

        ax.set_title(
            "CFD x MOC"
        )

        fig.tight_layout()

        fig.savefig(
            OUTDIR
            /
            "CFD_MOC_correlation.png",
            dpi=200
        )

        plt.close(fig)


# ============================================================
# 24. MAIN
# ============================================================

def main():

    print(
        "=" * 78
    )

    print(
        "MOC PLANAR CLÁSSICO"
    )

    print(
        "VERIFICAÇÃO RIGOROSA CFD x MOC"
    )

    print(
        "=" * 78
    )

    print(
        "\n[1] Prandtl-Meyer preliminar"
    )

    preliminary = {
        "alpha_deg":
            math.degrees(
                ALPHA
            ),

        "M_in":
            M_IN,

        "nu_in_deg":
            math.degrees(
                NU_IN
            ),

        "M_after_turn":
            M_AFTER_TURN,

        "mu_in_deg":
            math.degrees(
                MU_IN
            ),

        "mu_after_turn_deg":
            math.degrees(
                MU_AFTER_TURN
            ),

        "beta_lead_deg":
            math.degrees(
                BETA_LEAD
            ),

        "beta_trail_deg":
            math.degrees(
                BETA_TRAIL
            ),

        "x_lead_axis":
            X_LEAD_AXIS,

        "x_trail_axis":
            X_TRAIL_AXIS
    }

    for k, v in (
        preliminary.items()
    ):

        print(
            f"{k:28s}: "
            f"{v:.10g}"
        )

    pd.DataFrame(
        [preliminary]
    ).to_csv(
        OUTDIR
        /
        "preliminary_PM.csv",
        index=False
    )

    print(
        "\n[2] Rede característica"
    )

    if RUN_CONVERGENCE:

        results, conv, diff = (
            convergence_study()
        )

        final = results[
            max(
                results.keys()
            )
        ]

    else:

        final = run_level(
            N_CHAR_FINAL,
            verbose=True
        )

        conv = pd.DataFrame(
            [
                final[
                    "summary"
                ]
            ]
        )

        diff = np.nan

    conv.to_csv(
        OUTDIR
        /
        "moc_convergence.csv",
        index=False
    )

    export_moc(
        final
    )

    summary = final[
        "summary"
    ]

    compatibility = max(
        summary[
            "Cplus_max_deg"
        ],

        summary[
            "Cminus_max_deg"
        ],

        summary[
            "wall_theta_error_deg"
        ],

        summary[
            "axis_theta_error_deg"
        ]
    )

    mass_span = summary[
        "mass_span_pct"
    ]

    pass_compat = (
        compatibility
        <=
        MAX_COMPATIBILITY_DEG
    )

    pass_mass = (
        mass_span
        <=
        MAX_MASS_SPAN_PCT
    )

    if np.isfinite(diff):

        pass_grid = (
            diff
            <=
            MAX_FINE_MEDIUM_DIFF_PCT
        )

    else:

        pass_grid = (
            not RUN_CONVERGENCE
        )

    approved = (
        pass_compat
        and
        pass_mass
        and
        pass_grid
    )

    print(
        "\n[3] Verificação MOC"
    )

    print(
        "compatibilidade máx. = "
        f"{compatibility:.3e} deg"
    )

    print(
        "span de vazão = "
        f"{mass_span:.6f} %"
    )

    print(
        "dif. fine-medium = "
        f"{diff:.6f} %"
    )

    print(
        "\nREFERÊNCIA MOC APROVADA:",
        approved
    )

    validation = {
        **preliminary,
        **summary,

        "fine_medium_pct":
            diff,

        "PASS_compatibility":
            pass_compat,

        "PASS_mass":
            pass_mass,

        "PASS_grid":
            pass_grid,

        "MOC_APPROVED":
            approved
    }

    pd.DataFrame(
        [validation]
    ).to_csv(
        OUTDIR
        /
        "moc_validation_summary.csv",
        index=False
    )

    cfd_path = (
        find_cfd_file()
    )

    comparison = None

    if (
        not approved
        and
        STRICT_MODE
    ):

        print(
            "\nComparação CFD não executada."
        )

        print(
            "A referência MOC "
            "não passou nos critérios."
        )

    elif cfd_path is None:

        print(
            "\nNenhum CSV CFD único "
            "foi encontrado."
        )

        print(
            "Defina CFD_CSV manualmente."
        )

    else:

        print(
            "\n[4] CFD x MOC"
        )

        comparison, cfd_summary, regional = (
            compare_cfd(
                final[
                    "field"
                ],
                cfd_path
            )
        )

        comparison.to_csv(
            OUTDIR
            /
            "CFD_MOC_pointwise.csv",
            index=False
        )

        cfd_summary.to_csv(
            OUTDIR
            /
            "CFD_MOC_summary.csv",
            index=False
        )

        regional.to_csv(
            OUTDIR
            /
            "CFD_MOC_regional.csv",
            index=False
        )

        print(
            cfd_summary.T
        )

    plots(
        final,
        comparison
    )

    print(
        "\nResultados em:"
    )

    print(
        OUTDIR
    )

    print(
        "\nCONCLUÍDO."
    )


if __name__ == "__main__":

    main()
