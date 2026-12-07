"""
Venting and fragmentation of one MMM cube by the model of results/vent_frag/README_model.md, from the field of the cube at f = 1 and P_h = 0 (no MMM run), at the strength SIGMA_R and the confinements P_HS.

1. Ligaments: edges of the periodic Delaunay triangulation of the pore centres. s_lig = smallest sigma_I along the segment between the two walls (tetrahedron of the nearest centroid, every LIG_STEP, as cascade_state0.py) over pbar1, the volume-weighted mean net pressure at f = 1. A ligament whose segment crosses a third pore is dropped. Check: s_lig against the wall factors s_i = sigma_I_max / pbar1 of its two pores (a broken ligament implies both walls above the strength).
2. Network threshold: the ligaments are added in decreasing order of s_lig to a periodic union-find (zones.py); s_c = s_lig at which a cluster first wraps the cell, P_inf,k(t) = share of the pores of class k in wrapping clusters, B(t) = broken ligaments per pore (compared with 1.5 of Scher and Zallen).
3. Venting load f_v = (sigma_R + P_h) / (pbar1 s_c) at SIGMA_R for every confinement of P_HS (the network of the cube is the same), the load at which the first wall reaches SIGMA_R, and the strength that puts f_v at the pores of the NFIR disc (F_NFIR). At every f_v, the long crack in the mean field, no pore vented: cut pores per area nu_k = 2 N_k R_k, psi = sum nu_k V_k, eta_A = sum nu_k n_k (n_k from the hard-sphere EoS of SCIANTIX at p_k + 2 gamma / R_k + P_h); u(a) from rho = eta_A / (psi + beta u a / pi), u = P_EoS(rho, T) - P_h; K_I = 2 u sqrt(a / pi). a_c = first a with K_I >= K_high, a_arr = where it falls below again (P_h > 0); a_c0 = pi / 4 (K_high / u(0))^2 without dilution; G_inf = 3/4 k_B T eta_A (P_h = 0). Window below the threshold where the finite clusters reach a_c, |B - B_c| / B_c = (lambda / a_c)^(1 / NU_P). A nucleus at depth y from a free surface cuts a fragment when its crack starts and reaches the surface, a_c <= y <= a_arr: F_frag = max(0, min(a_arr, H) - a_c) / H (0 without a_c), for the representative distance H to a free surface.
4. Load path at SIGMA_R: broken ligaments per pore, vented share of the gas, plus the gas of the fragmented volume for the distance H to a free surface.

Prints the summary at SIGMA_R. Writes OUT = <tree>/vent_frag/run_<id>/side<L>_seed<NN>: LIG_FILE (the ligaments and their s_lig, the only data taken from the field), vent_frag.png (the chain at SIGMA_R for the confinements P_FIG: network, long crack, depths of the layer that vent or fragment, released gas against f), vent_frag_pores.vtu and vent_frag_ligaments.vtu (the network with the levels at which pores and ligaments break and vent, for vent_frag_pv.py in ParaView).
Usage: python3 vent_frag.py [CUBE]   (CUBE: a cube with every pore at the pressure c_dp / R_k of the closure: pk_matrix of the LHS, or pk_closure_matrix of closure_cube.py for older pk_matrix trees; with the field TestCaseBubble (stress tensor), or without it and with OUT/LIG_FILE copied from a run where the field is: then only the text files of the cube are read)

@author E. Cappellari
@date   December 2026
"""
# %% ------------------------------------------------------------------------------------------------------------------
# Libraries and paths
import glob
import itertools
import os
import re
import sys

import numpy as np
from scipy.spatial import Delaunay, cKDTree

import plot_bubbles as pb  # shared constants (PREF, file names, colours) and read_csv()
import zones as zn         # VTU reader, periodic union-find

plt = pb.plt
ROOT = os.path.expanduser(os.path.join("~", "mmm", "results", "test_free_side10_mesh0.3_graded_rfine0.45_nu0.3116", "pk_closure_matrix", "run_R00", "side10_seed01"))         # cube of closure_cube.py
FIELD = "TestCaseBubble"  # MMM field with the stress tensor (closure_cube.py, run with -p 1)
LIG_FILE = "ligaments.txt"  # in OUT: the ligaments and their s_lig, the only data taken from FIELD

SIGMA_R = 21                                   # MPa: rupture stress
P_HS = (0.0, 2.0, 10.0, 20.0, 70.0)             # MPa: confinement pressures, at SIGMA_R
P_FIG = (P_HS[0], P_HS[-1])                     # MPa: the confinements drawn in vent_frag.png

K_HIGH = (1.24, 1.89)    # MPa m^0.5: toughness of single grains of irradiated UO2 (34 GWd/t, room temperature): lowest ({111}) and highest ({110}) notched micro-cantilever of Henry et al., J. Nucl. Mater. 538 (2020) 152209, Table 2; grain boundaries not measured
GAMMA = 1.1              # N/m: surface energy (SetMatrix.C, UO2HBS)

F_NFIR = 4.57            # f of the pores measured on the NFIR disc at 903 K

H = 100.0                # um: distance from the nuclei to the nearest free surface, one representative value
# H is an input of the case, not of the cube. A nucleus at the depth y below the free surface cuts a fragment when its
# crack starts and reaches the surface before stopping, a_c <= y <= a_arr (README_model 6.3); it vents without fragment
# when y < a_c (its cluster reaches the surface first). With the nuclei uniform in depth, F_frag = max(0, min(a_arr, H)
# - a_c) / H. What H is:
# - layer between two free surfaces, all HBS (the NFIR disc, between its two faces): H = half the thickness;
# - HBS rim of a pellet, one free surface (the outer one): H = w, the whole width of the HBS. Limits: a crack larger
#   than w leaves the HBS and finds much less gas, so the mean field (uniform eta_A) overestimates K_I for a >~ w; the
#   outer surface is not free once the gap is closed or the fuel bonded to the cladding; the radial cracks of the pellet
#   are free surfaces too, but mm apart;
# - in a fuel performance code with radial nodes no average over H is needed: the node at the depth y = R_pellet - r
#   cuts fragments when a_c <= y <= a_arr and vents without fragments when y < a_c.
# 100 um: the order of the width of the HBS rim at high burnup; for NFIR to be replaced by half the disc thickness.

NU_P = 0.88              # correlation-length exponent of percolation in three dimensions
B_SZ = 1.5               # broken ligaments per pore at the threshold of bond percolation with independent bonds (Scher and Zallen)
B_RANDOM = (15.54 * 0.0822, 15.54 * 0.0050)  # z p_c and its error at the bond threshold of the 3D Delaunay network of random points, z = 15.54, p_c = 0.0822(50) (Jerauld, Scriven, Davis, J. Phys. C 17 (1984)): https://en.wikipedia.org/wiki/Percolation_threshold, tables of the 3D lattices, look at "Voronoi" (the network of the neighbouring Voronoi cells, i.e. the Delaunay edges)

A_GRID = np.logspace(-7.0, -1.0, 3000)         # m: crack radii for K_I(a)
K_B = 1.380651e-23   # J/K
ETA_CAP = 0.65       # cap of the hard-sphere packing fraction (HighBurnupStructurePorosity.C)


# %% ------------------------------------------------------------------------------------------------------------------
# Functions: hard-sphere (Carnahan-Starling) equation of state of SCIANTIX, as HBFF/pore_distribution.py

def xe_volume(T):
    """Volume of a Xe atom (m^3), pi/6 d^3 with the hard-sphere diameter d(T)."""
    return np.pi / 6.0 * (4.45e-10 * (0.8542 - 0.03996 * np.log(T / 231.2))) ** 3


def p_eos(rho, T):
    """Pressure (Pa) of Xe at the atomic density rho (1/m^3); linear in rho above the packing ETA_CAP."""
    eta = np.minimum(rho * xe_volume(T), ETA_CAP)
    return rho * K_B * T * (1 + eta + eta**2 - eta**3) / (1 - eta) ** 3


def rho_eos(p, T):
    """Atomic density (1/m^3) of Xe at the pressure p (Pa): the inverse of p_eos, by bisection on the density."""
    p = np.asarray(p, float)
    lo, hi = np.zeros_like(p), np.full_like(p, 1e30)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        below = p_eos(mid, T) < p
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return 0.5 * (lo + hi)


# %% ------------------------------------------------------------------------------------------------------------------
# Functions: long crack fed by the cut pores (mean field)

def crack_K(eta_A, psi, beta, T, p_h):
    """K_I(a) on A_GRID (MPa m^0.5) of the crack fed by the cut pores (eta_A gas atoms and psi pore volume per unit
    area, beta in 1/Pa) at the confinement p_h (MPa), and u0 = P_EoS(eta_A / psi) - P_h (Pa). u(a) from the gas balance
    rho = eta_A / (psi + beta u a / pi), u = P_EoS(rho, T) - P_h, by bisection in [0, u0] (it decreases with u)."""
    u0 = p_eos(eta_A / psi, T) - 1e6 * p_h
    lo, hi = np.zeros_like(A_GRID), np.full_like(A_GRID, u0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        pos = p_eos(eta_A / (psi + beta * mid * A_GRID / np.pi), T) - 1e6 * p_h - mid > 0.0
        lo, hi = np.where(pos, mid, lo), np.where(pos, hi, mid)
    return (lo + hi) * np.sqrt(A_GRID / np.pi) / 1e6, u0  # K_I = 2 u sqrt(a / pi), u = (lo + hi) / 2


def crossings(K_I, kh):
    """a_c = first radius with K_I >= kh, a_arr = first radius beyond it with K_I < kh (m; inf when none)."""
    over = np.flatnonzero(K_I >= kh)
    a_c = A_GRID[over[0]] if len(over) else np.inf
    below = np.flatnonzero((A_GRID > a_c) & (K_I < kh))
    return a_c, (A_GRID[below[0]] if len(below) else np.inf)


def frag_share(a_c, a_arr, h):
    """Fragmented fraction of a layer of half-thickness h (um): nuclei at the depth a_c <= y <= a_arr (radii in m)."""
    return max(0.0, min(1e6 * a_arr, h) - 1e6 * a_c) / h if np.isfinite(a_c) else 0.0


# %% ------------------------------------------------------------------------------------------------------------------
# Main

def main():
    cube = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ROOT)
    run, state = os.path.dirname(cube), os.path.dirname(os.path.dirname(cube))
    out = os.path.join(os.path.dirname(state), "vent_frag", os.path.basename(run), os.path.basename(cube))
    field, lig_file = os.path.isdir(os.path.join(cube, FIELD)), os.path.join(out, LIG_FILE)
    if not field and not os.path.isfile(lig_file):
        raise SystemExit(f"{cube}: no {FIELD} (stress tensor) and no {lig_file}: run MMM on the cube with -p 1, or copy "
                         f"there the {LIG_FILE} written where the field is")
    os.makedirs(out, exist_ok=True)

    # %% 1. pores, elastic constants, ligaments -----------------------------------------------------------------------
    # pores: centre (um), radius R (um), net pressure p1 at f = 1 (MPa); pbar1 = volume-weighted mean
    files = [q for q in glob.glob(os.path.join(cube, "bubbles_*.txt")) if os.path.basename(q) != pb.STRESSES]
    b = np.atleast_2d(np.loadtxt(files[0]))
    ids, centre, R, p1 = b[:, 0].astype(int), b[:, 1:4], b[:, 4], pb.PREF * b[:, 5]
    N, V = len(R), 4.0 / 3.0 * np.pi * R**3
    pbar1 = np.sum(V * p1) / np.sum(V)
    side = float(pb.CASE.match(os.path.basename(cube))["side"])
    radii, k_of = np.unique(np.round(R, 4), return_inverse=True)  # classes: one radius each
    K = len(radii)
    count = np.bincount(k_of, minlength=K)
    R_k, p1_k = np.array([R[k_of == k][0] for k in range(K)]), np.array([p1[k_of == k][0] for k in range(K)])
    row = {i: k for k, i in enumerate(ids)}  # row of every pore id
    if np.ptp(p1 * R) > 1e-3 * np.mean(p1 * R):  # the model loads the pores with the closure, p = f c_dp / R
        raise SystemExit(f"{cube}: the pores are not at the closure pressures c_dp / R (p R from {np.min(p1 * R):.3f} to "
                         f"{np.max(p1 * R):.3f} MPa um): use closure_cube.py on it first")

    # wall factors s_i = sigma_I_max / pbar1 (MMM maxima within R + delta)
    table = pb.read_csv(os.path.join(cube, pb.STRESSES))
    s_wall = np.full(N, np.nan)
    s_wall[[row[int(i)] for i in table["bubble_id"]]] = table["sigma_I_max"] / pbar1

    if field:  # elastic constants as MMM prints them, ligaments and their s_lig from the field, written to LIG_FILE
        m = None  # the line of E, nu, T: in run.log (closure_cube.py) or in the header of eps_hydro.txt (LHS pk_matrix)
        for name in ("run.log", "eps_hydro.txt"):
            if m is None and os.path.isfile(os.path.join(cube, name)):
                with open(os.path.join(cube, name)) as f:
                    m = re.search(r"Young modulus E = (\S+) GPa, Poisson ratio nu = (\S+) \(T = (\S+) K", f.read())
        if m is None:
            raise SystemExit(f"{cube}: no line 'Young modulus E = ...' in run.log or eps_hydro.txt")
        E, nu, T = 1e3 * float(m[1]), float(m[2]), float(m[3])  # MPa, -, K

        # periodic Delaunay triangulation of the pore centres: ligaments (i, j, shift of the image of j), i < j
        cells = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
        pts = (centre[None, :, :] + side * cells[:, None, :]).reshape(-1, 3)
        simp = Delaunay(pts).simplices
        simp = simp[np.all(np.floor(pts[simp].mean(axis=1) / side) == 0, axis=1)]
        ligs = {}
        for t in simp.tolist():
            for va, vb in itertools.combinations(t, 2):
                i, j, s = va % N, vb % N, tuple((cells[vb // N] - cells[va // N]).tolist())
                if i == j:
                    raise SystemExit("a pore is a neighbour of its own image: cell too small")
                ligs[(i, j, s) if i < j else (j, i, tuple(-c for c in s))] = None
        lig_l = list(ligs)
        lig_i, lig_j = np.array([l[0] for l in lig_l]), np.array([l[1] for l in lig_l])
        lig_s = [l[2] for l in lig_l]

        # sigma_I at f = 1 per tetrahedron (largest eigenvalue of the nodal tensor, MFront order with shear x sqrt(2), mean of the 4 nodes), sampled along every ligament at the nearest centroid
        points, S, tets, _ = zn.read_field(cube, FIELD, "Stress")
        t33 = np.zeros((len(S), 3, 3))
        t33[:, [0, 1, 2], [0, 1, 2]] = S[:, :3]
        for (r, c), col in zip(((0, 1), (0, 2), (1, 2)), (3, 4, 5)):
            t33[:, r, c] = t33[:, c, r] = S[:, col] / np.sqrt(2.0)
        sig_t = np.linalg.eigvalsh(t33)[:, -1][tets].mean(axis=1)
        G = points[tets].mean(axis=1)
        vec = centre[lig_j] + side * np.array(lig_s) - centre[lig_i]
        dist = np.linalg.norm(vec, axis=1)
        gap = dist - R[lig_i] - R[lig_j]
        LIG_STEP = 0.02          # um: spacing of the samples of sigma_I along a ligament
        n_s = np.maximum(2, np.ceil(gap / LIG_STEP).astype(int) + 1)
        first = np.concatenate([[0], np.cumsum(n_s)[:-1]])
        owner = np.repeat(np.arange(len(lig_l)), n_s)
        frac = np.concatenate([np.linspace(0.0, 1.0, n) for n in n_s])
        x = centre[lig_i][owner] + (R[lig_i][owner] + frac * gap[owner])[:, None] * (vec / dist[:, None])[owner]
        wrap = lambda y: np.where(np.mod(y, side) >= side, 0.0, np.mod(y, side))  # into [0, L) for the periodic trees
        sig_x = sig_t[cKDTree(wrap(G), boxsize=side).query(wrap(x))[1]]
        dp, ip = cKDTree(wrap(centre), boxsize=side).query(wrap(x), k=4)
        third = np.any((dp < R[ip]) & (ip != lig_i[owner][:, None]) & (ip != lig_j[owner][:, None]), axis=1)
        cut = np.logical_or.reduceat(third, first)
        s_lig = np.minimum.reduceat(sig_x, first) / pbar1
        np.savetxt(lig_file, np.column_stack([ids[lig_i], ids[lig_j], np.array(lig_s), s_lig, cut]),
                   fmt="%d %d %d %d %d %.10e %d", header=(
                       f"ligaments of {cube}: edges of the periodic Delaunay triangulation of the pore centres; s_lig = "
                       f"smallest sigma_I / pbar1 along the segment between the walls (f = 1, P_h = 0); cut = 1: the "
                       f"segment crosses a third pore (dropped)\nE_GPa {float(E) / 1e3!r} nu {float(nu)!r} T_K {float(T)!r} pbar1_MPa {float(pbar1)!r}\n"
                       f"id_i id_j shift_x shift_y shift_z s_lig cut   (ids of the bubbles file; shift: cells of the image of j)"))
    else:  # the same from LIG_FILE, with the text files of the cube (no field)
        with open(lig_file) as f:
            m = re.search(r"E_GPa (\S+) nu (\S+) T_K (\S+) pbar1_MPa (\S+)", f.read())
        E, nu, T = 1e3 * float(m[1]), float(m[2]), float(m[3])  # MPa, -, K
        if abs(float(m[4]) / pbar1 - 1.0) > 1e-9:
            raise SystemExit(f"{lig_file}: pbar1 {m[4]} MPa, not that of the pores of {cube} ({float(pbar1)!r} MPa)")
        L = np.atleast_2d(np.loadtxt(lig_file))
        lig_i, lig_j = np.array([row[int(i)] for i in L[:, 0]]), np.array([row[int(j)] for j in L[:, 1]])
        lig_s = [tuple(int(c) for c in v) for v in L[:, 2:5]]
        lig_l = list(zip(lig_i.tolist(), lig_j.tolist(), lig_s))
        s_lig, cut = L[:, 5], L[:, 6].astype(bool)
    E_p = E / (1.0 - nu**2)  # MPa, plane strain
    bonds = int((~cut).sum())  # ligaments of the network
    z = 2.0 * bonds / N
    # check of simplification 1: a ligament above both wall factors of its pores
    above = ~cut & (s_lig > np.minimum(s_wall[lig_i], s_wall[lig_j]))

    # %% 2. network threshold: ligaments by decreasing s_lig, periodic union-find, first wrap of every pore -----------
    order = np.argsort(-np.where(~cut, s_lig, -np.inf), kind="stable")
    order = order[~cut[order] & (s_lig[order] > 0.0)]
    t_step = s_lig[order]  # breaking level t at which the m-th ligament breaks
    uf = zn.new_uf(N, [1.0] * N)
    uf["roots"].update(range(N))
    for step, l in enumerate(order.tolist()):
        uf["t"] = step
        zn.union(uf, int(lig_i[l]), int(lig_j[l]), lig_s[l])
    W = zn.first_wrap(uf, [0] * N)  # step at which the cluster of every pore first wraps the cell
    if not np.isfinite(W).any():
        raise SystemExit(f"{cube}: the broken ligaments never wrap the cell")
    m_c = int(np.min(W))
    s_c = float(t_step[m_c])
    B = 2.0 * (np.arange(len(order)) + 1) / N  # broken ligaments per pore after step m
    B_c = float(B[m_c])
    steps = np.arange(len(order))
    P_inf = np.array([[np.mean(W[k_of == k] <= m) for k in range(K)] for m in steps])  # (step, class)
    P_all = np.array([np.mean(W <= m) for m in steps])

    # %% 3. venting load and long crack in the mean field at SIGMA_R and every confinement, no pore vented ------------
    f_wall = {p_h: (SIGMA_R + p_h) / (pbar1 * np.max(s_wall)) for p_h in P_HS}  # first wall at the strength SIGMA_R
    sigma_disc = F_NFIR * pbar1 * s_c  # strength that puts the threshold at the pores of the disc (P_h = 0)
    L_m = side * 1e-6
    N_k, Rm_k = count / L_m**3, R_k * 1e-6  # 1/m^3, m
    V_k = 4.0 / 3.0 * np.pi * Rm_k**3
    nu_k = 2.0 * N_k * Rm_k  # cut pores per unit area of the plane (1/m^2)
    psi = float(np.sum(nu_k * V_k))  # m
    lam = (N / L_m**3) ** (-1.0 / 3.0)  # pore spacing (m)
    a_1 = (np.pi * nu_k.sum()) ** -0.5
    beta = 16.0 / (3.0 * E_p * 1e6)  # 1/Pa
    gas_k = lambda f, p_h: rho_eos(1e6 * (f * p1_k + 2.0 * GAMMA / R_k + p_h), T) * V_k  # atoms per pore of class k (R in um: 2 gamma / R in MPa)
    ref = {}  # P_h: venting load, gas, K_I(a), share vented at the threshold, long crack for every K_high
    for p_h in P_HS:
        f = (SIGMA_R + p_h) / (pbar1 * s_c)
        n_k = gas_k(f, p_h)
        eta_A = float(np.sum(nu_k * n_k))
        K_I, u0 = crack_K(eta_A, psi, beta, T, p_h)
        r = {"f_v": f, "n_k": n_k, "eta_A": eta_A, "u0": u0, "K_I": K_I,
             "vent": np.sum(count * n_k * P_inf[m_c]) / np.sum(count * n_k)}
        for kh in K_HIGH:
            a_c, a_arr = crossings(K_I, kh)
            window = (lam / a_c) ** (1.0 / NU_P) if np.isfinite(a_c) else np.nan
            m_f = np.flatnonzero(B >= B_c * (1.0 - window)) if np.isfinite(a_c) else []
            r[kh] = {"a_c": a_c, "a_arr": a_arr, "a_c0": np.pi / 4.0 * (1e6 * kh / u0) ** 2, "window": window,
                     "f_frag": (SIGMA_R + p_h) / (pbar1 * t_step[m_f[0]]) if len(m_f) else np.nan,
                     "F": frag_share(a_c, a_arr, H)}
        ref[p_h] = r

    # %% 4. load path at SIGMA_R: broken ligaments, vented and released gas against f ---------------------------------
    f_grid = np.linspace(0.0, 1.5 * max(ref[p_h]["f_v"] for p_h in P_FIG), 400)[1:]
    B_f, vented, released = {}, {}, {}
    for p_h in P_FIG:
        F_h = ref[p_h][K_HIGH[0]]["F"]
        b_f, v_f, r_f = [], [], []
        for f in f_grid:
            m = int(np.sum(t_step >= (SIGMA_R + p_h) / (f * pbar1))) - 1  # last step broken at this load
            share = P_inf[m] if m >= 0 else np.zeros(K)
            w = count * gas_k(f, p_h)
            b_f.append(2.0 * (m + 1) / N)
            v_f.append(np.sum(w * share) / np.sum(w))
            r_f.append(v_f[-1] + (F_h * (1.0 - v_f[-1]) if f >= ref[p_h]["f_v"] else 0.0))
        B_f[p_h], vented[p_h], released[p_h] = np.array(b_f), np.array(v_f), np.array(r_f)

    # %% 5. summary on the terminal: cube, network, long crack at SIGMA_R ---------------------------------------------
    lines = [f"cube {cube}", f"pores {N} in {K} classes, side {side:g} um, T {T:.2f} K, E {E / 1e3:.3f} GPa, nu {nu:.4f}, "
             f"pbar1 {pbar1:.3f} MPa (f = 1)",
             f"ligaments {len(lig_l)}, {int(cut.sum())} cross a third pore (dropped), {int((~cut & (s_lig <= 0)).sum())} "
             f"with sigma_I <= 0 along them; network z = {z:.2f} neighbours per pore",
             f"s_lig of the network: max {s_lig[~cut].max():.4f}, median {np.median(s_lig[~cut]):.4f}; wall factors s_i "
             f"{np.min(s_wall):.3f}-{np.max(s_wall):.3f}",
             f"check (simplification 1): {int(above.sum())} ligaments above the smaller wall factor of their pores "
             f"(largest ratio {np.max(np.where(~cut, s_lig / np.minimum(s_wall[lig_i], s_wall[lig_j]), 0.0)):.3f})",
             "",
             f"network threshold s_c = {s_c:.4f} (step {m_c + 1} of {len(order)}), B_c = {B_c:.3f} (Scher-Zallen {B_SZ}), "
             f"p_b = {B_c / z:.4f}; share of the pores in the wrapping cluster at the threshold {P_all[m_c]:.3f}",
             "P_inf,k at the threshold, by class (R um: share): " + ", ".join(
                 f"{R_k[k]:.3f}: {P_inf[m_c, k]:.3f}" for k in range(K)),
             "t at which P_inf reaches 0.5 / 0.9 of the pores: " + ", ".join(
                 (f"{t_step[np.flatnonzero(P_all >= q)[0]]:.4f}" if (P_all >= q).any() else "never") for q in (0.5, 0.9)),
             "",
             f"strength sigma_R {SIGMA_R} MPa; strength that puts the threshold at the NFIR disc (f {F_NFIR}, P_h 0): "
             f"{sigma_disc:.1f} MPa",
             f"pore spacing lambda {1e6 * lam:.3f} um, a_1 {1e6 * a_1:.3f} um, psi {1e6 * psi:.4f} um, cut pores per area "
             f"{1e-12 * nu_k.sum():.4f} /um2, E' {E_p / 1e3:.1f} GPa"]
    for p_h in P_HS:
        c = ref[p_h]
        G_inf = 0.75 * K_B * T * c["eta_A"]
        lines += ["", f"P_h {p_h:g} MPa: first wall at the strength f {f_wall[p_h]:.3f}; venting f_v {c['f_v']:.3f} "
                  f"(pbar {c['f_v'] * pbar1:.1f} MPa)",
                  f"  gas at f_v: eta_A {c['eta_A']:.4e} /m2, u0 = P_EoS(eta_A/psi) - P_h {c['u0'] / 1e6:.1f} MPa, "
                  f"dilution length pi psi / (beta u0) {1e6 * np.pi * psi / (beta * c['u0']):.1f} um, K_I max on the grid "
                  f"{c['K_I'].max():.3f} MPa m^0.5" + (
                      f", G_inf {G_inf:.2f} J/m2 (K_inf {np.sqrt(E_p * 1e6 * G_inf) / 1e6:.3f})" if p_h == 0 else "")]
        for kh in K_HIGH:
            r = c[kh]
            lines.append(f"  K_high {kh}: a_c {1e6 * r['a_c']:.1f} um (without dilution {1e6 * r['a_c0']:.1f}), "
                         f"arrest {1e6 * r['a_arr']:.1f} um, window |B - B_c|/B_c {r['window']:.4f}, "
                         f"f where the clusters reach a_c {r['f_frag']:.3f}, F_frag (H {H:g} um) {r['F']:.2f}")
        m_12 = int(np.sum(t_step >= s_c / 1.2)) - 1  # last step broken at 1.2 f_v
        w_12 = count * gas_k(1.2 * c["f_v"], p_h)  # gas per class at 1.2 f_v
        lines.append(f"  vented share of the gas at f_v {c['vent']:.3f}, at 1.2 f_v {np.sum(w_12 * P_inf[m_12]) / np.sum(w_12):.3f}")
    print("\n".join(lines))

    # %% 6. vent_frag.png: the chain at SIGMA_R, for the confinements P_FIG -------------------------------------------
    col = {p_h: pb.SEQ_BLUE[1 + q * (len(pb.SEQ_BLUE) - 2) // max(len(P_FIG) - 1, 1)] for q, p_h in enumerate(P_FIG)}
    k_ls = dict(zip(K_HIGH, ("-", "--")))  # line style of every K_high
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    a = ax[0, 0]
    for p_h in P_FIG:
        a.plot(f_grid, B_f[p_h], color=col[p_h], lw=2, label=f"$P_h$ = {p_h:g} MPa")
        a.plot(ref[p_h]["f_v"], B_c, "o", ms=7, color=col[p_h])
        a.annotate(f"$f_v$ = {ref[p_h]['f_v']:.1f}", (ref[p_h]["f_v"], B_c), xytext=(-6, 6) if p_h == P_FIG[0] else (6, -14),
                   textcoords="offset points", ha="right" if p_h == P_FIG[0] else "left", fontsize=8, color="0.25")
    a.axhline(B_c, color=pb.REFERENCE_LINE, ls="--", lw=1,
              label=f"threshold $B_c$ = {B_c:.2f}: a cluster wraps the cell")
    # reference only: bond threshold of the 3D Delaunay network of random points with independent bonds, z p_c = 15.54 x
    # 0.0822(50) (Jerauld, Scriven, Davis, J. Phys. C 17 (1984); https://en.wikipedia.org/wiki/Percolation_threshold,
    # tables of the 3D lattices, "Voronoi"). Not directly comparable: the pores keep a minimum distance (not random
    # points) and the ligaments break in the order of their stress, not at random
    a.axhline(B_RANDOM[0], color=pb.REFERENCE_LINE, ls="-.", lw=1,
              label=f"reference: random bonds on random points, {B_RANDOM[0]:.2f}\n(not directly comparable)")
    a.axvline(F_NFIR, color=pb.REFERENCE_LINE, ls=":", lw=1, label=f"NFIR disc, f = {F_NFIR}")
    a.set(xlabel="load f", ylabel="broken ligaments per pore B",
          title=f"(a) venting: ligaments broken by the load, $\\sigma_R$ = {SIGMA_R:g} MPa")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a = ax[0, 1]
    a.axvline(H, color=pb.REFERENCE_LINE, lw=1.5, label=f"H = {H:g} um: distance to the free surface")
    for p_h in P_FIG:
        a.plot(1e6 * A_GRID, ref[p_h]["K_I"], color=col[p_h], lw=2, label=f"$P_h$ = {p_h:g} MPa, at $f_v$ = {ref[p_h]['f_v']:.1f}")
        for kh in K_HIGH:
            r = ref[p_h][kh]
            if np.isfinite(r["a_c"]):
                a.plot(1e6 * r["a_c"], kh, "o", ms=7, color=col[p_h])
            if np.isfinite(r["a_arr"]):
                a.plot(1e6 * r["a_arr"], kh, "s", ms=7, mfc="white", color=col[p_h])
    for kh in K_HIGH:
        a.axhline(kh, color=pb.REFERENCE_LINE, ls=k_ls[kh], lw=1)
        a.annotate(f"$K_{{high}}$ = {kh}", (1e6 * A_GRID[-1], kh), xytext=(-3, 3), textcoords="offset points", ha="right",
                   fontsize=8, color="0.25")
    a.axvline(1e6 * a_1, color=pb.REFERENCE_LINE, ls=":", lw=1)
    a.annotate("$a_1$: one cut pore\n(mean field for a >> $a_1$)", (1e6 * a_1, 0.02), xycoords=("data", "axes fraction"),
               xytext=(3, 0), textcoords="offset points", fontsize=8, color="0.25")
    a.plot([], [], "o", color="0.3", label="$a_c$: the crack starts ($K_I$ reaches $K_{high}$)")
    a.plot([], [], "s", mfc="white", color="0.3", label="$a_{arr}$: the crack stops ($K_I$ falls below)")
    a.set(xscale="log", xlabel="crack radius a (um)", ylabel=r"$K_I$ (MPa m$^{1/2}$)",
          ylim=(0, 1.35 * max(ref[p_h]["K_I"].max() for p_h in P_FIG)),
          title="(b) fragmentation: long crack fed by the cut pores, at $f_v$")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a = ax[1, 0]  # one column per case: the layer from the free surface (y = 0, top) to y = H
    cases = [(p_h, kh) for p_h in P_FIG for kh in K_HIGH]
    for q, (p_h, kh) in enumerate(cases):
        r = ref[p_h][kh]
        y_c = min(1e6 * r["a_c"], H)
        y_arr = min(1e6 * r["a_arr"], H)
        a.bar(q, y_c, width=0.6, color=pb.GRID, label="vents first: $y < a_c$" if q == 0 else None)
        a.bar(q, y_arr - y_c, bottom=y_c, width=0.6, color=pb.SEQ_BLUE[3],
              label=r"cuts a fragment: $a_c \leq y \leq a_{arr}$" if q == 0 else None)
        a.bar(q, H - y_arr, bottom=y_arr, width=0.6, color="white", edgecolor=pb.REFERENCE_LINE, hatch="//",
              label="stops inside: $y > a_{arr}$" if q == 0 else None)
    a.set_xticks(range(len(cases)))
    a.set_xticklabels([f"$P_h$ {p_h:g} MPa\n$K_{{high}}$ {kh}\n$F_{{frag}}$ = {ref[p_h][kh]['F']:.2f}" for p_h, kh in cases],
                      fontsize=8)
    a.set_axisbelow(True)
    a.set(xlim=(-0.6, len(cases) + 1.6), ylim=(H, 0.0), ylabel="depth y of the nucleus below the free surface (um)",
          title=f"(c) nuclei in the layer $0 \\leq y \\leq H$ = {H:g} um, at $f_v$")
    a.legend(frameon=False, fontsize=8, loc="center right")
    a = ax[1, 1]
    for p_h in P_FIG:
        a.plot(f_grid, vented[p_h], color=col[p_h], lw=2, label=f"vented, $P_h$ = {p_h:g} MPa")
        a.fill_between(f_grid, vented[p_h], released[p_h], color=col[p_h], alpha=0.3, lw=0)
    a.fill_between([np.nan], [np.nan], [np.nan], color="0.6", alpha=0.5, lw=0,
                   label=f"+ gas of the fragmented volume\n   (H = {H:g} um, $K_{{high}}$ = {K_HIGH[0]})")
    a.axvline(F_NFIR, color=pb.REFERENCE_LINE, ls=":", lw=1, label=f"NFIR disc, f = {F_NFIR}")
    a.set(xlabel="load f", ylabel="released share of the gas", ylim=(0, 1.02),
          title=f"(d) released gas = vented + fragmented, $\\sigma_R$ = {SIGMA_R:g} MPa")
    a.legend(frameon=False, fontsize=8, loc="center left")
    for a in ax.flat:
        a.grid(True, color=pb.GRID)
    ax[1, 0].xaxis.grid(False)  # the columns of (c) are cases
    fig.suptitle(f"{os.path.basename(run)} {os.path.basename(cube)}: venting and fragmentation from the MMM field")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "vent_frag.png"), dpi=150)

    # %% 7. network for ParaView (vent_frag_pv.py): pores and ligaments with the breaking level at which they change state
    # At the load f, P_h, sigma_R the level is t = (sigma_R + P_h) / (f pbar1): a ligament is broken when s_lig >= t, a pore
    # is in a cluster of broken ligaments when s_break >= t, vented (its cluster wraps the cell) when s_vent >= t
    net = np.flatnonzero(~cut)  # ligaments of the network
    s_vent = np.zeros(N)  # level t at which the cluster of the pore first wraps the cell (0: never)
    s_vent[np.isfinite(W)] = t_step[W[np.isfinite(W)].astype(int)]
    s_break = np.zeros(N)  # largest s_lig of the ligaments of the pore (0: none above 0)
    for end in (lig_i[net], lig_j[net]):
        np.maximum.at(s_break, end, np.maximum(s_lig[net], 0.0))
    info = {"pbar1": pbar1, "s_c": s_c, "side": side, "sigma_R": SIGMA_R}
    zn.write_vtu(os.path.join(out, "vent_frag_pores.vtu"), centre, np.arange(N)[:, None], 1,  # one vertex per pore centre
                 {"id": ids.astype(np.int64), "R": R, "class": k_of.astype(np.int64), "s_break": s_break, "s_vent": s_vent},
                 info)
    half = 0.5 * (centre[lig_j[net]] + side * np.array(lig_s)[net] - centre[lig_i[net]])  # half of the way to the image of j
    n = len(net)  # every ligament = two lines, from each centre to the middle: drawn next to the cell when it crosses a face
    zn.write_vtu(os.path.join(out, "vent_frag_ligaments.vtu"),
                 np.concatenate([centre[lig_i[net]], centre[lig_i[net]] + half, centre[lig_j[net]], centre[lig_j[net]] - half]),
                 np.concatenate([np.column_stack([np.arange(n), n + np.arange(n)]),
                                 np.column_stack([2 * n + np.arange(n), 3 * n + np.arange(n)])]), 3,
                 {"id_i": np.tile(ids[lig_i[net]], 2).astype(np.int64), "id_j": np.tile(ids[lig_j[net]], 2).astype(np.int64),
                  "s_lig": np.tile(s_lig[net], 2), "s_vent": np.tile(s_vent[lig_i[net]], 2)}, info)

    print(f"written {out}")


if __name__ == "__main__":
    main()
