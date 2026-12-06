"""Teste transiente de Sod em malha triangular 2D.

Nucleo de fluxo HLLC/HLL-Davis, LSQ + MUSCL/Venkatakrishnan e RK2
reaproveitado do script fornecido pelo usuario, com alteracoes no integrador:
 - todas as 4 fronteiras sao paredes inviscidas, sem entradas nem saidas;
 - tempo fisico global (o pseudotempo local do solver estacionario foi removido);
 - duas condicoes iniciais por posicao x, sem impor estado apos t=0;
 - integracao SSP-RK2 com rejeicao de passo em caso de nao admissibilidade;
 - comparacao com solucao exata do problema de Riemann (Sod 1978).

Requer: numpy scipy matplotlib numba (numba opcional, sem ele mais lento).
Le malha Gmsh ASCII .msh versao 2.2; sem dependencia de gmsh ou meshio.
"""
from __future__ import annotations
import math
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

# Constantes e codigos de contorno mantidos compativeis com o nucleo do TCC.
GAMMA = 1.4
SMALL = 1.e-14
GEOMETRY_FILTER_TOL_M = 1.e-10
RHO_FLOOR = 1.e-10
P_FLOOR = 1.e-10
BC_INTERNAL, BC_INFLOW, BC_OUTFLOW, BC_WALL = 0, 1, 2, 3
OUTLET_EXTRAPOLATE, OUTLET_PRESSURE_SUBSONIC_ONLY, OUTLET_PRESSURE_ALWAYS = 0, 1, 2

X0 = 0.5
LEFT = (1.0, 0.0, 0.0, 1.0)       # rho,u,v,p
RIGHT = (0.125, 0.0, 0.0, 0.1)
T_FINAL = 0.2

# -----------------------------------------------------------------------------
# Funcoes adaptadas da implementacao do TCC, preservando o nucleo numerico.
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# Leitor de Gmsh ASCII MSH 2.2 e infraestrutura de integracao transiente.
# -----------------------------------------------------------------------------
def read_gmsh22_mesh(filename: Path):
    lines = filename.read_text(encoding="utf-8").splitlines()
    if "$MeshFormat" not in lines or "$Nodes" not in lines or "$Elements" not in lines:
        raise ValueError("Arquivo nao parece MSH 2.2 ASCII. No Gmsh, exporte Gmsh MSH 2 ASCII.")
    fmt_idx = lines.index("$MeshFormat")
    if not lines[fmt_idx + 1].split()[0].startswith("2."):
        raise ValueError("Formato incompativel: exporte MSH 2.2 ASCII (nao MSH 4).")
    ni = lines.index("$Nodes")
    n = int(lines[ni + 1])
    node_ids = np.empty(n, dtype=np.int64)
    pts = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        a = lines[ni+2+i].split()
        node_ids[i] = int(a[0]); pts[i] = float(a[1]), float(a[2])
        if abs(float(a[3])) > 1.e-12:
            raise ValueError("Malha 3D detectada: use superficie plana z=0.")
    id2i = {int(tag):i for i,tag in enumerate(node_ids)}
    ei = lines.index("$Elements")
    ne = int(lines[ei+1]); tris=[]
    for i in range(ne):
        a = lines[ei+2+i].split()
        kind, ntags = int(a[1]), int(a[2])
        if kind == 2:
            tri_tags = [int(t) for t in a[3+ntags:6+ntags]]
            tris.append([id2i[t] for t in tri_tags])
        elif kind in (9, 20, 21, 22, 23, 25):
            raise ValueError("Elementos triangulares de ordem superior encontrados: exporte triangulos lineares.")
    if not tris: raise ValueError("Nenhum elemento triangular linear no MSH.")
    tris = np.array(tris, dtype=np.int64)
    used = np.unique(tris)
    if len(used) < len(pts):
        inverse = np.full(len(pts), -1, dtype=np.int64)
        inverse[used] = np.arange(len(used))
        pts = pts[used]; tris = inverse[tris]
    return pts, tris


def conservative_from_primitive(W, gamma=GAMMA):
    U = np.empty_like(W)
    U[:,0]=W[:,0]
    U[:,1]=W[:,0]*W[:,1]
    U[:,2]=W[:,0]*W[:,2]
    U[:,3]=W[:,3]/(gamma-1.0) + 0.5*W[:,0]*(W[:,1]**2 + W[:,2]**2)
    return U


def is_admissible(U, gamma=GAMMA):
    rho=U[:,0]
    if not np.isfinite(U).all() or np.any(rho <= RHO_FLOOR): return False
    p=(gamma-1.0)*(U[:,3]-0.5*(U[:,1]**2 + U[:,2]**2)/rho)
    return np.all(p > P_FLOOR) and np.isfinite(p).all()


def sod_initial(centroids):
    W=np.empty((len(centroids),4),dtype=np.float64)
    left=centroids[:,0] < X0
    W[left] = LEFT
    W[~left] = RIGHT
    return conservative_from_primitive(W)


def exact_star(gamma=GAMMA):
    rhoL,uL,_,pL=LEFT; rhoR,uR,_,pR=RIGHT
    aL=math.sqrt(gamma*pL/rhoL)
    aR=math.sqrt(gamma*pR/rhoR)
    A=2/((gamma+1)*rhoR)
    B=(gamma-1)/(gamma+1)*pR
    def fl(p): return 2*aL/(gamma-1)*((p/pL)**((gamma-1)/(2*gamma))-1)
    def fr(p): return (p-pR)*math.sqrt(A/(p+B))
    pstar=brentq(lambda p: fl(p)+fr(p)+(uR-uL), min(pL,pR)*1.e-7, max(pL,pR)*50,
                 xtol=1.e-14, rtol=1.e-14)
    ustar=0.5*(uL+uR+fr(pstar)-fl(pstar))
    rhoSL=rhoL*(pstar/pL)**(1/gamma)
    z=(gamma-1)/(gamma+1)
    r=pstar/pR
    rhoSR=rhoR*(r+z)/(1+z*r)
    aSL=math.sqrt(gamma*pstar/rhoSL)
    speeds={"rarefaction_head":uL-aL, "rarefaction_tail":ustar-aSL,
            "contact":ustar,
            "shock":uR+aR*math.sqrt((gamma+1)/(2*gamma)*r+(gamma-1)/(2*gamma))}
    return dict(pstar=pstar, ustar=ustar,rho_star_left=rhoSL,
                rho_star_right=rhoSR, aL=aL, aSL=aSL, speeds=speeds)


def sod_exact(x,t,star=None):
    x=np.asarray(x,dtype=float)
    W=np.empty((len(x),4),dtype=float)
    if t <= 0:
        W[x<X0] = LEFT
        W[x>=X0] = RIGHT
        return W
    star=exact_star() if star is None else star
    xi=(x-X0)/t
    aL=star["aL"]
    ustar=star["ustar"]; pstar=star["pstar"]
    sh=star["speeds"]
    masks=(xi<sh["rarefaction_head"],
           (xi>=sh["rarefaction_head"])&(xi<sh["rarefaction_tail"]),
           (xi>=sh["rarefaction_tail"])&(xi<sh["contact"]),
           (xi>=sh["contact"])&(xi<sh["shock"]),
           xi>=sh["shock"])
    W[masks[0]] = LEFT
    fan=masks[1]
    uf=2/(GAMMA+1)*(aL+xi[fan])
    af=2/(GAMMA+1)*(aL-0.5*(GAMMA-1)*xi[fan])
    ratio=af/aL
    W[fan,0]=LEFT[0]*ratio**(2/(GAMMA-1))
    W[fan,1]=uf
    W[fan,2]=0.0
    W[fan,3]=LEFT[3]*ratio**(2*GAMMA/(GAMMA-1))
    W[masks[2]] = (star["rho_star_left"],ustar,0,pstar)
    W[masks[3]] = (star["rho_star_right"],ustar,0,pstar)
    W[masks[4]] = RIGHT
    return W


def profiles_to_csv(outdir, centers, areas, W, exact, t):
    import csv
    a=areas/areas.sum()
    with (outdir/"Sod_erro_L1_L2_Linf.csv").open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['variavel','L1_area','L2_area','Linf','L1_rel_amplitude'])
        for i,name in ((0,'rho'),(1,'u'),(2,'v'),(3,'p')):
            d=np.abs(W[:,i]-exact[:,i])
            amp=np.ptp(exact[:,i])
            rel=float(np.dot(a,d)/amp) if amp>1.e-12 else float('nan')
            w.writerow([name,float(np.dot(a,d)),float(np.sqrt(np.dot(a,d*d))),
                        float(np.max(d)),rel])
    with (outdir/"Sod_celulas_tfinal.csv").open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['x','y','area','rho_CFD','u_CFD','v_CFD','p_CFD',
                    'rho_exato','u_exato','v_exato','p_exato'])
        for c,A,num,ana in zip(centers,areas,W,exact):
            w.writerow([*c,A,*num,*ana])
    # Perfil axial por media ponderada pela area de cada triangulo.
    # A divisao e feita por bins; compara-se cada bin com a solucao exata no centro.
    dx=0.005
    bins=np.arange(0,1+dx*1.01,dx)
    which=np.clip(np.searchsorted(bins,centers[:,0],side='right')-1,0,len(bins)-2)
    xs=0.5*(bins[:-1]+bins[1:])
    wsum=np.bincount(which,weights=areas,minlength=len(xs))
    avg=np.full((len(xs),4),np.nan)
    for k in range(4):
        avg[:,k]=np.divide(np.bincount(which,weights=areas*W[:,k],minlength=len(xs)),
                           wsum,out=np.full(len(xs),np.nan),where=wsum>0)
    with (outdir/"Sod_perfil_axial.csv").open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['x','rho_CFD','u_CFD','v_CFD','p_CFD',
                                     'rho_exato','u_exato','v_exato','p_exato'])
        exact_profile=sod_exact(xs,t)
        for x,ww,ee in zip(xs,avg,exact_profile): w.writerow([x,*ww,*ee])
    return xs,avg


def plot_profiles(outdir,x,mean,t,star):
    xx=np.linspace(0,1,2200)
    ex=sod_exact(xx,t,star)
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,constrained_layout=True)
    names=((0,'Densidade',r'$\rho$'),(1,'Velocidade axial',r'$u$'),
           (3,'Pressao',r'$p$'),(2,'Velocidade transversal',r'$v$'))
    for ax,(idx,name,label) in zip(axes.flat,names):
        ax.plot(xx,ex[:,idx],'k-',linewidth=1.7,label='Solucao exata')
        ax.plot(x,mean[:,idx],color='tab:blue',linewidth=1.1,label='CFD media transversal')
        ax.set_title(name);ax.set_ylabel(label);ax.grid(alpha=.22)
        for loc in star['speeds'].values():
            ax.axvline(X0+loc*t,color='0.5',ls=':',lw=.75,alpha=.65)
    axes[1,0].set_xlabel('x');axes[1,1].set_xlabel('x')
    axes[0,0].legend(loc='best',fontsize=9)
    fig.suptitle(f'Tubo de choque de Sod — t={t:.6f}, HLLC–MUSCL–SSP-RK2')
    fig.savefig(outdir/'Sod_CFD_vs_exato.png',dpi=175)
    plt.close(fig)


def plot_field(outdir,pts,tris,W,t):
    import matplotlib.tri as mtri
    triang=mtri.Triangulation(pts[:,0],pts[:,1],tris)
    fig,axs=plt.subplots(2,1,figsize=(12,5.5),constrained_layout=True)
    for ax,idx,title in zip(axs,(0,3),('Densidade','Pressao')):
        im=ax.tripcolor(triang,facecolors=W[:,idx],shading='flat',cmap='viridis')
        ax.set_ylabel('y');ax.set_xlabel('x');ax.set_title(title)
        ax.set_aspect('auto');fig.colorbar(im,ax=ax)
    fig.suptitle(f'Campo numerico 2D t={t:.5f}')
    fig.savefig(outdir/'Sod_campos_2D.png',dpi=165)
    plt.close(fig)


def run(args):
    mesh_path=Path(args.mesh).resolve()
    if not mesh_path.exists():
        raise FileNotFoundError(f'Malha ausente: {mesh_path}. Abra o .geo no Gmsh e exporte MSH 2.2 ASCII.')
    pts,tris=read_gmsh22_mesh(mesh_path)
    if np.min(pts[:,0]) < -1.e-12 or np.max(pts[:,0])>1+1.e-12 or abs(np.ptp(pts[:,0])-1)>1.e-8:
        raise ValueError('O teste exato exige dominio axial [0,1].')
    if abs(np.ptp(pts[:,1])-.1)>1.e-8:
        raise ValueError('O teste exige altura H=0.1; modifique o parametro H no .geo.')
    cells=montar_celulas(pts,tris)
    tol=estimate_boundary_tolerance(cells,np.min(pts[:,0]),np.max(pts[:,0]))
    faces=montar_faces_unicas(cells,pts,float(np.min(pts[:,0])),float(np.max(pts[:,0])),tol)
    # Sod: todas as quatro bordas sao paredes inviscidas refletivas.
    faces['bc_code'][faces['neighbor']<0]=BC_WALL
    if np.any(faces['bc_code'][faces['neighbor']>=0]!=BC_INTERNAL):
        raise ValueError('Malha possui faces internas indevidamente classificadas.')
    area=float(cells['areas'].sum()); expected=.1
    if abs(area-expected)>1.e-8:
        raise ValueError(f'Area do dominio {area}, deveria ser {expected}.')
    n=len(tris); print(f'Malha: {len(pts)} nos, {n} triangulos, area={area:.12g}')
    lsq_neigh,lsq_coef=precomputar_lsq(cells,tris)
    U=sod_initial(cells['centroides'])
    aL=math.sqrt(GAMMA*LEFT[3]/LEFT[0])
    qref=np.array([LEFT[0],max(aL,1.),max(aL,1.),LEFT[3]])
    frozen=np.ones((n,4),dtype=float)
    beta=0.0 if args.order=='first' else 1.0
    areas=cells['areas']
    res_params=(GAMMA,np.array(LEFT),RIGHT[3],OUTLET_EXTRAPOLATE,0,1,
                beta,args.kappa,1,1,args.shock_fix,
                faces['owner'],faces['neighbor'],faces['bc_code'],faces['normal'],faces['center'],
                cells['centroides'],areas,cells['neighbor'],cells['face_centers'],
                lsq_neigh,lsq_coef,qref,1.0,0,frozen)
    t=0.; step=0
    Q0=np.sum(U*areas[:,None],axis=0)
    hist=[]
    while t < args.tfinal-1.e-14:
        if step>=args.max_steps: raise RuntimeError('Numero maximo de passos atingido antes do tempo final.')
        dt=min(float(np.min(compute_local_timestep_numba(U,areas,cells['normals'],GAMMA,args.cfl))),args.tfinal-t)
        if dt<=0 or not np.isfinite(dt): raise RuntimeError('Passo temporal global invalido.')
        for tries in range(14):
            R0=build_residual_fast_numba(U,*res_params)[0]
            U1=U+dt*(R0/areas[:,None])
            if is_admissible(U1):
                R1=build_residual_fast_numba(U1,*res_params)[0]
                U2=rk2_update_fast_numba(U,R0,R1,np.full(n,dt),areas)
                if is_admissible(U2): break
            dt*=0.5
        else:
            raise RuntimeError('Estado nao admissivel apos 14 tentativas com dt reduzido.')
        U=U2
        t+=dt
        step+=1
        if step==1 or step%args.log_every==0 or t >= args.tfinal-1.e-14:
            W=compute_primitives_all_numba(U,GAMMA)
            mass=float(np.dot(U[:,0],areas))
            err_mass=abs(mass-Q0[0])/abs(Q0[0])
            print(f'passo={step:5d} | t={t:.8f} | dt={dt:.3e} | rho=[{W[:,0].min():.5f},{W[:,0].max():.5f}] | '
                  f'p=[{W[:,3].min():.5f},{W[:,3].max():.5f}] | delta_m={err_mass:.3e}')
            hist.append([step,t,dt,float(W[:,0].min()),float(W[:,0].max()),
                         float(W[:,3].min()),float(W[:,3].max()),err_mass])
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    W=compute_primitives_all_numba(U,GAMMA)
    star=exact_star()
    exact=sod_exact(cells['centroides'][:,0],t,star)
    xx,avg=profiles_to_csv(out,cells['centroides'],areas,W,exact,t)
    plot_profiles(out,xx,avg,t,star)
    plot_field(out,pts,tris,W,t)
    import csv
    with (out/'Sod_historico.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['passo','t','dt','rho_min','rho_max','p_min','p_max','erro_massa_rel']);writer.writerows(hist)
    Q=np.sum(U*areas[:,None],axis=0)
    with (out/'Sod_resumo.txt').open('w',encoding='utf-8') as f:
        f.write('Teste de Sod 2D, referencia exata de Riemann\n')
        f.write(f'GAMMA={GAMMA}, estados L={LEFT}, R={RIGHT}, diafragma={X0}\n')
        f.write(f'malha={mesh_path.name}, triangulos={n}, ordem={args.order}, CFL={args.cfl}, t_final={t}\n')
        f.write(f'passos={step}, p_star={star["pstar"]:.12g}, u_star={star["ustar"]:.12g}, '
                f'rho_star_L={star["rho_star_left"]:.12g}, rho_star_R={star["rho_star_right"]:.12g}\n')
        for name,sp in star['speeds'].items():
            f.write(f'{name}: velocidade={sp:.12g}, posicao_em_tfinal={X0+t*sp:.12g}\n')
        f.write(f'massa inicial/final: {Q0[0]:.15g}, {Q[0]:.15g}; erro relativo={abs(Q[0]-Q0[0])/abs(Q0[0]):.6e}\n')
        f.write(f'energia inicial/final: {Q0[3]:.15g}, {Q[3]:.15g}; erro relativo={abs(Q[3]-Q0[3])/abs(Q0[3]):.6e}\n')
        f.write('NOTA: a comparacao exata usa valores nos centroides (nao medias exatas de celula).\n')
        f.write('NOTA: erro L1 relativo por amplitude de v e indefinido (v_exato=0).\n')
        f.write('AVISO: o teste de Sod verifica resolucao de ondas; nao valida sozinho o solver de tubeira.\n')
    print('Solucao exata: p*=%.9f, u*=%.9f; onda de choque em x=%.8f'%(star['pstar'],star['ustar'],X0+t*star['speeds']['shock']))
    print('Resultados:',out)
    return out


def main():
    ap=argparse.ArgumentParser(description='Tubo de choque de Sod 2D / HLLC-MUSCL-RK2')
    ap.add_argument('--mesh',default='Sod_2D.msh',help='Malha Gmsh versao 2.2 ASCII')
    ap.add_argument('--output',default='resultados_Sod_2D')
    ap.add_argument('--order',choices=('first','muscl'),default='muscl')
    ap.add_argument('--cfl',type=float,default=0.35)
    ap.add_argument('--kappa',type=float,default=0.5)
    ap.add_argument('--shock-fix',type=float,default=0.0,
                    help='HLL-Davis para salto de pressao maior que este fator; 0 desliga (HLLC nominal)')
    ap.add_argument('--tfinal',type=float,default=T_FINAL)
    ap.add_argument('--max-steps',type=int,default=20000)
    ap.add_argument('--log-every',type=int,default=100)
    args=ap.parse_args()
    if not (0<args.cfl<=1): ap.error('CFL deve satisfazer 0 < CFL <= 1')
    if not (0<args.tfinal<=0.2): ap.error('Usar t_final <= 0.2, antes das reflexoes das ondas nos extremos')
    run(args)

if __name__=='__main__':
    main()
