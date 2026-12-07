"""
Zones of the matrix above the rupture stress in the cubes of a run of MMM: which pores vent and which pieces of matrix are cut loose. Largenton et al., TopFuel 2024 (CARACAS): gas release (F_fs, venting) and fine fragmentation (F_frag) are two different events; here both come from the stress field of the intact cube.

sigma_I (FirstEigenStress of Eigenstress-pp) scales with the load: at x = p_ref / sigma_R the matrix is above sigma_R where y = sigma_I / p_ref >= 1 / x (Omega; its surface is the isosurface of results/iso_sigma.py at sigma_R). 

Every tetrahedron takes the mean of its four nodal values; the tetrahedra are joined face to face, across the periodic faces of the cell too, from the highest y down (Omega) and from the lowest up (the intact matrix), by a union-find that keeps the cell shift of every tetrahedron from the root of its cluster: a cluster that meets a shifted copy of itself wraps around the periodic cell, i.e. it is infinite in the material.

broken pore = a tetrahedron of Omega has a face on its wall; the pore joins the clusters of Omega that reach it
vented pore = a broken pore in a wrapping cluster of Omega + broken pores: its gas reaches the whole material
fragment = a cluster of the intact matrix that does not wrap: a piece cut loose by Omega and the pores

The field is that of the intact cube (no unloading of the vented pores, no crack tips): a map of where cracks start.

Use the runs at zero stress (pk_matrix, unit_matrix), as s_hat.
The merge trees of the two union-finds give, per tetrahedron and pore, the sigma_R below which it is vented or in a piece, so the zones of any sigma_R are a threshold away (zones_pv.py in ParaView, opened at the end if PARAVIEW).

Writes in ROOT: zones.txt, zones.png; in every cube: zones.vtu (tetrahedra: sigma_I, sigma_vent, sigma_piece), zones_pores.vtu (pore walls: pore, sigma_break, sigma_vent)
Usage: python3 zones.py [ROOT]

@author E. Cappellari
@date   November 2026
"""
# %% ------------------------------------------------------------------------------------------------------------------
# Libraries and paths
import base64
import glob
import itertools
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib

import numpy as np
from scipy import stats
from scipy.spatial import Delaunay, cKDTree

import plot_bubbles as pb

plt = pb.plt
ROOT = os.path.expanduser(os.path.join("~", "mmm", "results", "test_free_side10_mesh0.3_graded_rfine0.45_nu0.3116", "pk_matrix", "run_R00"))
FIELD = "Eigenstress-pp"     # MMM post-processing with FirstEigenStress
SHARES = (1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98)  # volume shares of the matrix in Omega at which the state is written
CELL = "mean"                # value of a tetrahedron from its four nodes: "mean", or "max" (Omega one element fatter;
                             # the pores break at 0.79 instead of 0.66 of the MMM maximum, same picture, 27/11/2026)
TOL = 1e-6                   # x side: nodes closer than this are one node (also across the periodic faces)
WALL = 0.05                  # x R: a boundary face is on a pore if its nodes are this close to the sphere
PARAVIEW = False              # open zones_pv.py in ParaView on the first cube at the end (if paraview is installed)
NETWORK = False              # crack network through the pores, an assumption (off until it is judged, 27/11/2026): a ligament i-j of the periodic Delaunay triangulation of the pores cracks when one cluster of Omega, through the matrix only, touches both walls; a triangle i-j-k cracks when its three ligaments have; fragments = Delaunay tetrahedra joined through intact triangles that do not wrap. Writes zones_cracks.vtu, zones_fragments.vtu (shown by zones_pv.py)
DTYPE = {"Float64": "<f8", "Float32": "<f4", "Int32": "<i4", "Int64": "<i8", "UInt8": "u1", "UInt32": "<u4", "UInt64": "<u8"}


# %% ------------------------------------------------------------------------------------------------------------------
# Functions (used more than once, or by other scripts)

def decode(array, header):
    """Values of a DataArray of a VTK XML file, binary and zlib-compressed (MFEM ParaViewDataCollection)."""
    text = array.text.strip()
    item = np.dtype(header).itemsize
    blocks = int(np.frombuffer(base64.b64decode(text[:16])[:item], header)[0])
    size = item * (3 + blocks)
    head = 4 * ((size + 2) // 3)
    lengths = np.frombuffer(base64.b64decode(text[:head]), header)[3:3 + blocks].astype(np.int64)
    raw = base64.b64decode(text[head:])
    ends = np.cumsum(lengths)
    data = b"".join(zlib.decompress(raw[a:b]) for a, b in zip(ends - lengths, ends))
    return np.frombuffer(data, DTYPE[array.get("type")])


def find(uf, x):
    """Root of the cluster of x and the shift of x from it (cells), with path compression."""
    parent, off = uf["parent"], uf["off"]
    path = []
    while parent[x] != x:
        path.append(x)
        x = parent[x]
    sx = sy = sz = 0
    for y in reversed(path):
        o = off[y]
        sx, sy, sz = sx + o[0], sy + o[1], sz + o[2]
        off[y] = (sx, sy, sz)
        parent[y] = x
    return x, (off[path[0]] if path else (0, 0, 0))


def add_wrap(uf, root, w):
    """Adds the wrapping vector w to the cluster root if it is independent of those it has."""
    ws = uf["wraps"].setdefault(root, [])
    if len(ws) < 3 and np.linalg.matrix_rank(np.array(ws + [w])) > len(ws):
        ws.append(w)


def union(uf, a, b, s):
    """Joins a with the copy of b shifted by s cells next to it; True if the copy closes a loop around the cell."""
    ra, (ax, ay, az) = find(uf, a)
    rb, (bx, by, bz) = find(uf, b)
    d = (ax + s[0] - bx, ay + s[1] - by, az + s[2] - bz)  # shift of b's root in the frame of a's root
    if ra == rb:
        if d != (0, 0, 0):
            add_wrap(uf, ra, d)
            uf["wt"][ra] = min(uf["wt"][ra], uf["t"])
            return True
        return False
    size = uf["size"]
    if size[ra] < size[rb]:
        ra, rb, d = rb, ra, (-d[0], -d[1], -d[2])
    uf["parent"][rb], uf["off"][rb] = ra, d
    uf["tree"][rb], uf["t_attach"][rb] = ra, uf["t"]  # merge tree, never compressed
    uf["attached"].append(rb)
    size[ra] += size[rb]
    uf["roots"].discard(rb)
    for w in uf["wraps"].pop(rb, []):
        add_wrap(uf, ra, w)
    return False


def new_uf(n, size):
    """Union-find of n nodes with the volumes size, all inactive; t = the step of the pass."""
    inf = float("inf")
    return {"parent": list(range(n)), "off": [(0, 0, 0)] * n, "size": size, "wraps": {}, "roots": set(),
            "tree": list(range(n)), "t_attach": [inf] * n, "wt": [inf] * n, "attached": [], "t": 0}


def first_wrap(uf, start):
    """Step at which the cluster of every node first wraps (inf if never), from the merge tree: the attach steps grow
    towards the root, so from start[c] the cluster of c is rooted at the ancestor reached through the attach steps
    passed, with the children attached so far; m = first wrap there or first attach of a wrapping child."""
    inf = float("inf")
    tree, t_at = uf["tree"], uf["t_attach"]
    sub, m = uf["wt"][:], uf["wt"][:]
    for a in uf["attached"]:  # children before their parents
        if sub[a] < inf:
            p = tree[a]
            sub[p] = min(sub[p], sub[a])
            m[p] = min(m[p], t_at[a])
    W = [inf] * len(start)
    for c in range(len(start)):
        s, a = start[c], c
        while True:
            w = max(s, m[a])
            if w < t_at[a] or tree[a] == a:
                W[c] = w
                break
            s, a = t_at[a], tree[a]
    return np.array(W)


def write_vtu(path, points, cells, kind, arrays, field):
    """Unstructured grid of one VTK cell type with cell arrays and field values, zlib-compressed binary."""
    names = {"f8": "Float64", "i4": "Int32", "i8": "Int64", "u1": "UInt8"}

    def data(name, a, n=1, tuples=""):
        raw = np.ascontiguousarray(a).tobytes()
        packed = zlib.compress(raw)
        head = np.array([1, len(raw), 0, len(packed)], dtype="<u4").tobytes()
        return (f'<DataArray type="{names[a.dtype.str[1:]]}" Name="{name}" NumberOfComponents="{n}"{tuples} '
                f'format="binary">{base64.b64encode(head).decode()}{base64.b64encode(packed).decode()}</DataArray>')

    n, k = cells.shape
    text = ['<?xml version="1.0"?>',
            '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt32" '
            'compressor="vtkZLibDataCompressor">', "<UnstructuredGrid>", "<FieldData>"]
    text += [data(key, np.array([value], dtype="<f8"), tuples=' NumberOfTuples="1"') for key, value in field.items()]
    text += ["</FieldData>", f'<Piece NumberOfPoints="{len(points)}" NumberOfCells="{n}">',
             "<Points>", data("Points", points.astype("<f8"), 3), "</Points>", "<Cells>",
             data("connectivity", cells.astype("<i8").ravel()), data("offsets", np.arange(k, k * n + 1, k, dtype="<i8")),
             data("types", np.full(n, kind, dtype="u1")), "</Cells>", "<CellData>"]
    text += [data(key, value) for key, value in arrays.items()]
    text += ["</CellData>", "</Piece>", "</UnstructuredGrid>", "</VTKFile>"]
    with open(path, "w") as f:
        f.write("\n".join(text) + "\n")


def mesh_faces(folder, points, tets, side, centre, R):
    """Mesh of read_field (points, tets) in folder with the nodes merged (closer than TOL side, also across the periodic
    faces): nodes X, tetrahedra nodes, volumes vol; links, the pairs of tetrahedra sharing a face as (a, b, s: b shifted
    by s cells is next to a), inside and through the periodic faces (periodic: their number; unpaired: periodic faces
    left alone); the boundary faces bface, on_pore where they are on a pore, and for those the tetrahedron, the pore and
    the image of the pore (pore_cell, pore_id, pore_shift)."""
    N = len(R)
    keys = np.rint(points / (TOL * side)).astype(np.int64)
    _, first, node = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    node = node.ravel()
    X, nodes = points[first], node[tets]
    e = X[nodes[:, 1:]] - X[nodes[:, :1]]
    vol = np.abs(np.einsum("ij,ij->i", e[:, 0], np.cross(e[:, 1], e[:, 2]))) / 6.0
    C = len(tets)

    faces = np.sort(nodes[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]], axis=2).reshape(-1, 3)
    owner = np.repeat(np.arange(C), 4)
    _, which, count = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    which = which.ravel()
    if count.max() > 2:
        raise SystemExit(f"{folder}: a face shared by {count.max()} tetrahedra")
    order = np.argsort(which, kind="stable")
    same = which[order][1:] == which[order][:-1]
    links = [(owner[order][:-1][same], owner[order][1:][same], np.zeros((same.sum(), 3), dtype=int))]
    out = count[which] == 1
    bface, bowner = faces[out], owner[out]
    centroid = X[bface].mean(axis=1)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    images = (centre[None, :, :] + side * shifts[:, None, :]).reshape(-1, 3)
    _, near = cKDTree(images).query(centroid, k=4)
    pore = np.full(len(bface), -1)
    for k in range(near.shape[1]):
        j = near[:, k]
        gap = np.abs(np.linalg.norm(X[bface] - images[j][:, None, :], axis=2) - R[j % N][:, None]).max(axis=1)
        hit = (pore < 0) & (gap < WALL * R[j % N])
        pore[hit] = j[hit]
    on_pore = pore >= 0
    pore_cell, pore_id, pore_shift = bowner[on_pore], pore[on_pore] % N, shifts[pore[on_pore] // N]
    m = int(round(1.0 / TOL))
    canon = np.mod(keys[first], m)
    canon = (canon[:, 0] * m + canon[:, 1]) * m + canon[:, 2]
    outer = ~on_pore
    _, pair, n_pair = np.unique(np.sort(canon[bface[outer]], axis=1), axis=0, return_inverse=True,
                                return_counts=True)
    pair = pair.ravel()
    unpaired = int(np.sum(n_pair != 2))
    order = np.argsort(pair, kind="stable")
    same = pair[order][1:] == pair[order][:-1]
    f1, f2 = np.nonzero(outer)[0][order][:-1][same], np.nonzero(outer)[0][order][1:][same]
    t = np.rint((centroid[f1] - centroid[f2]) / side).astype(int)
    links.append((bowner[f1], bowner[f2], t))
    return {"X": X, "nodes": nodes, "vol": vol, "links": links, "periodic": len(f1), "unpaired": unpaired,
            "bface": bface, "on_pore": on_pore, "pore_cell": pore_cell, "pore_id": pore_id, "pore_shift": pore_shift}


def read_field(folder, field=FIELD, name="FirstEigenStress"):
    """Points, nodal values of the array name (n x components if more than one) and linear tetrahedra of the pieces of
    the last cycle of field in folder (one piece per MPI process), and the number of pieces of all the cycles."""
    pieces = sorted(glob.glob(os.path.join(folder, field, "Cycle*", "proc*.vtu")))
    cycle = os.path.dirname(pieces[-1])
    points, values, tets = [], [], []
    for path in (q for q in pieces if os.path.dirname(q) == cycle):
        vtk = ET.parse(path).getroot()
        header = "<u8" if vtk.get("header_type") == "UInt64" else "<u4"
        if vtk.get("compressor") != "vtkZLibDataCompressor":
            raise SystemExit(f"{path}: zlib-compressed binary arrays expected")
        piece = vtk.find("UnstructuredGrid/Piece")
        cells = {a.get("Name"): decode(a, header) for a in piece.find("Cells")}
        if np.any(cells["types"] != 10) or np.any(np.diff(cells["offsets"]) != 4):
            raise SystemExit(f"{path}: linear tetrahedra expected")
        base = sum(len(q) for q in values)
        points.append(decode(piece.find("Points/DataArray"), header).reshape(-1, 3))
        array = next(a for a in piece.find("PointData") if a.get("Name") == name)
        n = int(array.get("NumberOfComponents", "1"))
        values.append(decode(array, header).reshape(-1, n) if n > 1 else decode(array, header))
        tets.append(cells["connectivity"].reshape(-1, 4).astype(np.int64) + base)
    return np.vstack(points), np.concatenate(values), np.vstack(tets), len(pieces)


# %% ------------------------------------------------------------------------------------------------------------------
# Main

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else ROOT
    folders = sorted(f for f in glob.glob(os.path.join(root, "side*_seed*")) if pb.CASE.match(os.path.basename(f))
                     and not pb.CASE.match(os.path.basename(f))["variant"] and os.path.isdir(os.path.join(f, FIELD)))
    if not folders:
        raise SystemExit(f"no side<L>_seed<NN> folder with {FIELD} in {root}")
    lines = [f"# Zones above sigma_R in the intact cube (python3 zones.py {root}); y = sigma_I / p_ref of a tetrahedron (mean of its nodes), Omega = y >= 1 / x, x = p_ref / sigma_R"]
    fig, ax = plt.subplot_mosaic([["zones"], ["size"]], figsize=(8, 10.5))
    ax["size"].sharex(ax["zones"])
    colors = [pb.SEQ_BLUE[(4 - k) % len(pb.SEQ_BLUE)] for k in range(len(folders))]

    for folder, color in zip(folders, colors):
        name = os.path.basename(folder)
        side = float(pb.CASE.match(name)["side"])

        # %% 1. pores (bubbles file of Mérope: id, x, y, z, R, p) and MMM maximum at every pore -----------------------
        files = [p for p in glob.glob(os.path.join(folder, "bubbles_*.txt")) if os.path.basename(p) != pb.STRESSES]
        if len(files) != 1:
            raise SystemExit(f"{folder}: one bubbles_<run>.txt expected, found {len(files)}")
        bubbles = np.atleast_2d(np.loadtxt(files[0]))
        ids, centre, R, p = bubbles[:, 0].astype(int), bubbles[:, 1:4], bubbles[:, 4], pb.PREF * bubbles[:, 5]
        N, Vp = len(R), 4.0 / 3.0 * np.pi * R**3
        p_ref = np.sum(Vp * p) / np.sum(Vp)
        table = pb.read_csv(os.path.join(folder, pb.STRESSES))
        y_mmm = np.full(N, np.nan)
        if table is not None:
            row = {i: k for k, i in enumerate(ids)}
            y_mmm[[row[int(i)] for i in table["bubble_id"]]] = table["sigma_I_max"] / p_ref

        # %% 2. mesh: the pieces of the last cycle, nodes merged, tetrahedra with the mean of their nodal values; faces
        # inside (two tetrahedra), on a pore (which one, which image), periodic (pairs of faces) --------------------------
        points, values, tets, n_pieces = read_field(folder)
        msh = mesh_faces(folder, points, tets, side, centre, R)
        X, nodes, vol, links, bface, on_pore = (msh[q] for q in ("X", "nodes", "vol", "links", "bface", "on_pore"))
        pore_cell, pore_id, pore_shift = msh["pore_cell"], msh["pore_id"], msh["pore_shift"]
        y = getattr(np, CELL)(values[tets], axis=1) / p_ref
        C = len(y)
        a = np.concatenate([q for l in links for q in (l[0], l[1])])
        b = np.concatenate([q for l in links for q in (l[1], l[0])])
        s = np.concatenate([q for l in links for q in (l[2], -l[2])])
        order = np.argsort(a, kind="stable")
        start = np.searchsorted(a[order], np.arange(C + 1))
        nb, ns = b[order].tolist(), [tuple(v) for v in s[order].tolist()]
        order = np.argsort(pore_cell, kind="stable")
        pstart = np.searchsorted(pore_cell[order], np.arange(C + 1))
        pid, psh = pore_id[order].tolist(), [tuple(v) for v in pore_shift[order].tolist()]
        start, pstart = start.tolist(), pstart.tolist()

        # %% 4. Omega from the highest y down, with the broken pores; the intact matrix from the lowest y up ----------
        V_matrix = vol.sum()
        down = np.argsort(-y, kind="stable")
        levels = y[down][np.minimum(np.searchsorted(np.cumsum(vol[down]) / V_matrix, SHARES), C - 1)]
        vol_l, y_l = vol.tolist(), y.tolist()

        uf = new_uf(C + N, vol_l + [0.0] * N)
        active, born = [False] * C, [0] * (C + N)
        y_break = np.full(N, np.nan)
        omega, k, rec, vent = 0.0, 0, [], None
        broken = []

        def state_down(level):
            roots = [find(uf, C + i)[0] for i in broken]
            vented = [i for i, r in zip(broken, roots) if r in uf["wraps"]]
            linked = [i for i, r in zip(broken, roots) if roots.count(r) > 1]
            # k of npoint.py: Omega of the clusters of the broken pores as a shell (1 + k) R around them
            v_b = Vp[broken].sum()
            k_eff = np.cbrt(1.0 + sum(uf["size"][r] for r in set(roots)) / v_b) - 1.0 if broken else np.nan
            return {"y": level, "omega": omega / V_matrix, "D": len(broken) / N, "fgr": v_b / Vp.sum(), "k": k_eff,
                    "vent_D": len(vented) / N, "vent_fgr": Vp[vented].sum() / Vp.sum(),
                    "linked": len(linked) / max(len(broken), 1), "clusters": len(uf["roots"]),
                    "largest": max((uf["size"][r] for r in uf["roots"]), default=0.0) / V_matrix,
                    "wrap_rank": max((len(w) for w in uf["wraps"].values()), default=0)}

        for step, c in enumerate(down.tolist()):
            while k < len(levels) and y_l[c] < levels[k]:
                rec.append(state_down(levels[k]))
                k += 1
            uf["roots"].add(c)
            uf["t"] = born[c] = step
            active[c] = True
            omega += vol_l[c]
            wrapped = False
            for q in range(start[c], start[c + 1]):
                if active[nb[q]]:
                    wrapped |= union(uf, c, nb[q], ns[q])
            for q in range(pstart[c], pstart[c + 1]):
                i = pid[q]
                if np.isnan(y_break[i]):
                    y_break[i] = y_l[c]
                    broken.append(i)
                    uf["roots"].add(C + i)
                    born[C + i] = step
                wrapped |= union(uf, c, C + i, psh[q])
            if wrapped and vent is None:
                vent = state_down(y_l[c])
        while k < len(levels):
            rec.append(state_down(levels[k]))
            k += 1
        full_rank = max((len(w) for w in uf["wraps"].values()), default=0)
        W = first_wrap(uf, born)
        y_vent = np.where(np.isfinite(W), y[down][np.minimum(np.nan_to_num(W, posinf=0).astype(int), C - 1)], np.nan)

        up_order = np.argsort(y, kind="stable")
        uf = new_uf(C, vol_l[:])
        active = [False] * C
        intact, k, up, matrix = 0.0, 0, [], None
        asc = levels[::-1]

        def state_up(level):
            finite = np.array([uf["size"][r] for r in uf["roots"] if r not in uf["wraps"]])
            d = np.cbrt(6.0 * finite / np.pi)
            return {"y": level, "intact": intact / V_matrix, "finite": finite.sum() / V_matrix, "pieces": len(finite),
                    "d_w": float(np.sum(finite * d) / finite.sum()) if len(finite) else np.nan,
                    "d_max": float(d.max()) if len(finite) else np.nan}

        for step, c in enumerate(up_order.tolist()):
            while k < len(asc) and y_l[c] >= asc[k]:
                up.append(state_up(asc[k]))
                k += 1
            uf["roots"].add(c)
            uf["t"] = born[c] = step
            active[c] = True
            intact += vol_l[c]
            wrapped = False
            for q in range(start[c], start[c + 1]):
                if active[nb[q]]:
                    wrapped |= union(uf, c, nb[q], ns[q])
            if wrapped and matrix is None:
                matrix = y_l[c]
        while k < len(asc):
            up.append(state_up(asc[k]))
            k += 1
        up = up[::-1]
        full_rank_up = max((len(w) for w in uf["wraps"].values()), default=0)
        W = first_wrap(uf, born[:C])
        y_piece = np.where(np.isfinite(W), y[up_order][np.minimum(np.nan_to_num(W, posinf=0).astype(int), C - 1)],
                           np.nan)

        # the merge trees against the passes: vented pores and volume in pieces at every level
        bad_vent = sum(int(np.sum((y_break >= r["y"]) & (y_vent[C:] >= r["y"]))) != int(round(r["vent_D"] * N))
                       for r in rec)
        bad_piece = max(abs(vol[(y < u["y"]) & (y_piece >= u["y"])].sum() / V_matrix - u["finite"]) for u in up)
        write_vtu(os.path.join(folder, "zones.vtu"), X, nodes, 10,
                  {"sigma_I": y * p_ref, "sigma_vent": y_vent[:C] * p_ref, "sigma_piece": y_piece * p_ref},
                  {"p_ref": p_ref, "sigma_venting": vent["y"] * p_ref if vent else np.nan,
                   "sigma_matrix": matrix * p_ref if matrix is not None else np.nan,
                   "network": float(NETWORK)})  # zones_pv.py: crack files of this run (read on a pvserver too)
        write_vtu(os.path.join(folder, "zones_pores.vtu"), X, bface[on_pore], 5,
                  {"pore": ids[pore_id].astype("<i4"), "sigma_break": y_break[pore_id] * p_ref,
                   "sigma_vent": y_vent[C:][pore_id] * p_ref},
                  {"p_ref": p_ref, "sigma_venting": vent["y"] * p_ref if vent else np.nan})

        # %% 4b. crack network through the pores (NETWORK) --------------------------------------------------------------
        net = []
        if NETWORK:
            shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
            # periodic Delaunay triangulation of the centres: the tetrahedra with the centroid in the cell, once each
            points = (centre[None, :, :] + side * shifts[:, None, :]).reshape(-1, 3)
            simp = Delaunay(points).simplices
            simp = simp[np.all(np.floor(points[simp].mean(axis=1) / side) == 0, axis=1)]
            T = len(simp)
            e = points[simp[:, 1:]] - points[simp[:, :1]]
            tvol = (np.abs(np.einsum("ij,ij->i", e[:, 0], np.cross(e[:, 1], e[:, 2]))) / 6.0).tolist()
            edges = {tuple(sorted(v)) for v in (simp % N)[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]]
                     .reshape(-1, 2).tolist() if v[0] != v[1]}
            nbrs = [set() for _ in range(N)]
            for i, j in edges:
                nbrs[i].add(j)
                nbrs[j].add(i)

            # ligaments: Omega from the highest y down through the matrix only, with the walls each cluster touches
            bridge, par, touched = {}, list(range(C)), {}
            active = [False] * C

            def top(a):
                while par[a] != a:
                    par[a] = par[par[a]]
                    a = par[a]
                return a

            def meet(big, small, level):
                for a in small:
                    for b in nbrs[a] & big:
                        bridge.setdefault((min(a, b), max(a, b)), level)
                big |= small

            for c in down.tolist():
                active[c] = True
                own = touched.setdefault(c, set())
                for q in range(pstart[c], pstart[c + 1]):
                    meet(own, {pid[q]}, y_l[c])
                for q in range(start[c], start[c + 1]):
                    if active[nb[q]]:
                        ra, rb = top(c), top(nb[q])
                        if ra != rb:
                            sa, sb = touched.setdefault(ra, set()), touched.setdefault(rb, set())
                            if len(sa) < len(sb):
                                ra, rb, sa, sb = rb, ra, sb, sa
                            par[rb] = ra
                            meet(sa, sb, y_l[c])
                            touched.pop(rb)

            # triangles: cracked for y <= the weakest of their three ligaments; shared by two tetrahedra (shift s)
            first, links_n = {}, []
            for t in range(T):
                for f in ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)):
                    v = simp[t, list(f)]
                    pore_v, image = (v % N).tolist(), shifts[v // N]
                    ref = image[int(np.argmin(pore_v))]
                    key = tuple(sorted((p_,) + tuple((im - ref).tolist()) for p_, im in zip(pore_v, image)))
                    if key in first:
                        t0, ref0, v0 = first.pop(key)
                        y_f = min(bridge.get((min(a, b), max(a, b)), -np.inf)
                                  for a, b in itertools.combinations(pore_v, 2))
                        links_n.append((y_f, t0, t, tuple((ref0 - ref).tolist()), v0))
                    else:
                        first[key] = (t, ref, v)
            links_n.sort(key=lambda l: l[0])
            y_face = np.array([l[0] for l in links_n])
            y_edge = np.array(list(bridge.values()))

            # fragments: tetrahedra joined through the intact triangles (y_face < y), from the lowest y up
            uf = new_uf(T, tvol[:])
            uf["roots"] = set(range(T))
            k = 0
            for step, (y_f, t0, t1, s_, v0) in enumerate(links_n):
                while k < len(asc) and y_f >= asc[k]:
                    finite = np.array([uf["size"][r] for r in uf["roots"] if r not in uf["wraps"]])
                    d = np.cbrt(6.0 * finite / np.pi)
                    net.append({"edges": np.sum(y_edge >= asc[k]) / len(edges), "faces": np.mean(y_face >= asc[k]),
                                "finite": finite.sum() / side**3, "pieces": len(finite),
                                "d_w": float(np.sum(finite * d) / finite.sum()) if len(finite) else np.nan,
                                "d_max": float(d.max()) if len(finite) else np.nan})
                    k += 1
                uf["t"] = step
                union(uf, t0, t1, s_)
            while k < len(asc):
                net.append({"edges": np.sum(y_edge >= asc[k]) / len(edges), "faces": np.mean(y_face >= asc[k]), "finite": 0.0,
                            "pieces": 0, "d_w": np.nan, "d_max": np.nan})
                k += 1
            net = net[::-1]
            W = first_wrap(uf, [0] * T)
            y_frag = np.where(np.isfinite(W), y_face[np.minimum(np.nan_to_num(W, posinf=0).astype(int),
                                                                len(y_face) - 1)], np.nan)
            write_vtu(os.path.join(folder, "zones_cracks.vtu"), points, np.array([l[4] for l in links_n]), 5,
                      {"sigma_crack": y_face * p_ref}, {"p_ref": p_ref})
            write_vtu(os.path.join(folder, "zones_fragments.vtu"), points, simp, 10,
                      {"sigma_piece": y_frag * p_ref}, {"p_ref": p_ref})
            net_check = (f"#   crack network (NETWORK): {T} Delaunay tetrahedra, volume {sum(tvol):.4f} um3 (L^3 "
                         f"{side**3:g}), {len(edges)} ligaments ({len(bridge)} bridged at the end), {len(links_n)} "
                         f"triangles ({len(first)} unpaired); fragments = tetrahedra joined through intact triangles")

        # %% 5. zones.txt --------------------------------------------------------------------------------------------
        n_p = N / side**3
        r_ws = (3.0 / (4.0 * np.pi * n_p)) ** (1.0 / 3.0)
        ok = np.isfinite(y_mmm)
        rho = stats.spearmanr(y_break[ok], y_mmm[ok])[0] if ok.sum() > 2 else np.nan
        lines += ["#", f"# {name}: {N} pores, p_ref = sum(V p) / sum(V) = {p_ref:.6g}, {C} tetrahedra, "
                       f"{n_pieces} pieces, nodes merged to {len(X)}",
                  f"#   matrix volume {V_matrix:.4f} um3, cell L^3 - pores {side**3 - Vp.sum():.4f} um3 "
                  f"(ratio {V_matrix / (side**3 - Vp.sum()):.4f}); faces on pores {on_pore.sum()} "
                  f"(pores reached {len(np.unique(pore_id))}/{N}); periodic faces {2 * msh['periodic']}, unpaired {msh['unpaired']}",
                  f"#   whole matrix: wraps in {full_rank_up} directions; Omega + pores at the end: {full_rank}; merge "
                  f"trees vs passes: levels with other vented pores {bad_vent}, largest gap in the pieces "
                  f"{100 * bad_piece:.2g} % of the matrix",
                  f"#   breaking of the pores, y at the wall of the tetrahedra vs the MMM maximum sigma_I_max / p_ref: "
                  f"median ratio {np.nanmedian(y_break[ok] / y_mmm[ok]):.3f}, Spearman {rho:.3f}"]
        if vent is not None:
            lines.append(f"#   VENTING (Omega + broken pores wrap the cell) from y = {vent['y']:.4f} (x = {1 / vent['y']:.4f}, "
                         f"sigma_R = {vent['y'] * p_ref:.4g}): Omega {100 * vent['omega']:.2f} %, D {100 * vent['D']:.1f} %, "
                         f"FGR {100 * vent['fgr']:.1f} %, vented {100 * vent['vent_fgr']:.1f} % of the pore volume")
        if matrix is not None:
            share = vol[y >= matrix].sum() / V_matrix
            lines.append(f"#   the intact matrix stops wrapping (all of it in pieces) below y = {matrix:.4f} "
                         f"(x = {1 / matrix:.4f}, sigma_R = {matrix * p_ref:.4g}): Omega {100 * share:.1f} %")
        lines.append(f"#   SCIANTIX d = 2 R_WS / D, R_WS = {r_ws:.3f} um; cube side {side:g} um (pieces cannot be larger)")
        lines.append("# k = Omega of the clusters of the broken pores as a shell (1 + k) R around them (npoint.py); linked = % "
                     "of the broken pores sharing a cluster; wrap = directions in which a cluster wraps; piece% = % of "
                     "the matrix in pieces that do not wrap, d_w their volume-weighted equivalent diameter (um)")
        lines.append(f"# {'Omega_%':>8s}{'y':>8s}{'x':>8s}{'sigma_R':>9s}{'D_%':>7s}{'FGR_%':>7s}{'k':>6s}{'ventD_%':>8s}"
                     f"{'ventFGR':>8s}{'linked':>7s}{'clust':>6s}{'large%':>7s}{'wrap':>5s}{'piece%':>7s}{'pieces':>7s}"
                     f"{'d_w':>7s}{'d_max':>7s}{'d_SC':>7s}")
        for r, u in zip(rec, up):
            d_sc = 2.0 * r_ws / r["D"] if r["D"] > 0 else np.inf
            lines.append(f"  {100 * r['omega']:8.3f}{r['y']:8.4f}{1 / r['y']:8.4f}{r['y'] * p_ref:9.4g}{100 * r['D']:7.1f}"
                         f"{100 * r['fgr']:7.1f}{r['k']:6.2f}{100 * r['vent_D']:8.1f}{100 * r['vent_fgr']:8.1f}{100 * r['linked']:7.0f}"
                         f"{r['clusters']:6d}{100 * r['largest']:7.2f}{r['wrap_rank']:5d}{100 * u['finite']:7.2f}"
                         f"{u['pieces']:7d}{u['d_w']:7.2f}{u['d_max']:7.2f}{d_sc:7.2f}")
        if net:
            lines += [net_check, "# lig% = ligaments bridged, tri% = triangles cracked; frag% = % of the cell in fragments "
                                 "(Delaunay envelope, half-pores included), d_w their volume-weighted equivalent diameter (um)",
                      f"# {'Omega_%':>8s}{'sigma_R':>9s}{'D_%':>7s}{'lig%':>7s}{'tri%':>7s}{'frag%':>7s}{'frags':>7s}"
                      f"{'d_w':>7s}{'d_max':>7s}{'d_SC':>7s}"]
            for r, n_ in zip(rec, net):
                d_sc = 2.0 * r_ws / r["D"] if r["D"] > 0 else np.inf
                lines.append(f"  {100 * r['omega']:8.3f}{r['y'] * p_ref:9.4g}{100 * r['D']:7.1f}{100 * n_['edges']:7.1f}"
                             f"{100 * n_['faces']:7.1f}{100 * n_['finite']:7.2f}{n_['pieces']:7d}{n_['d_w']:7.2f}"
                             f"{n_['d_max']:7.2f}{d_sc:7.2f}")

        # %% 6. zones.png ----------------------------------------------------------------------------------------------
        yl = np.array([r["y"] for r in rec])
        pos = yl > 0.0
        x = 1.0 / yl[pos]
        D = np.array([r["D"] for r in rec])
        a = ax["zones"]
        for key, ls, label in (("omega", "-", "Matrix above sigma_R"), ("fgr", "--", "Broken pores"), ("vent_fgr", ":", "Vented pores")):
            a.plot(x, [100 * r[key] for r, ok_ in zip(rec, pos) if ok_], color=color, ls=ls, lw=1.8,
                   label=label)
        a.plot(x, [100 * u["finite"] for u, ok_ in zip(up, pos) if ok_], color=pb.D52_COLOR, lw=1.8, marker="o", ms=3,
               label="Intact matrix in isolated pieces")
        if net:
            a.plot(x, [100 * n_["finite"] for n_, ok_ in zip(net, pos) if ok_], color="#2f855a", lw=1.8, marker="o",
                   ms=3, label="Crack network: cell in fragments")
        a.set(xscale="log", xlabel=r"load x = $p_{ref}/\sigma_R$", ylabel="Volume %", ylim=(0, 100),
              title=f"{name}: zones above sigma_R")
        a.legend(frameon=False, loc="upper left")

        a = ax["size"]
        a.plot(x, np.array([u["d_w"] for u in up])[pos], color=pb.D52_COLOR, lw=1.8, marker="o", ms=3,
               label="pieces: volume-weighted size")
        if net:
            a.plot(x, np.array([n_["d_w"] for n_ in net])[pos], color="#2f855a", lw=1.8, marker="o", ms=3,
                   label="crack network: fragments, volume-weighted")
            a.plot(x, np.array([n_["d_max"] for n_ in net])[pos], color="#2f855a", lw=1.0, ls="--",
                   label="crack network: largest fragment")
        d_sc = np.divide(2.0 * r_ws, D, out=np.full_like(D, np.nan), where=D > 0.0)  # with the D of this cube at x
        a.plot(x, d_sc[pos], color="black", lw=1.4, label=r"SCIANTIX $d = 2R_{WS}/D$")
        a.axhline(side, color=pb.REFERENCE_LINE, ls=":", lw=1.0)
        a.annotate(f"cube side {side:g} um", (0.0, side), xycoords=("axes fraction", "data"), ha="left", va="bottom", color=pb.REFERENCE_LINE, xytext=(3, 2), textcoords="offset points")
        a.set(xscale="log", yscale="log", xlabel=r"load x = $p_{ref}/\sigma_R$",
              ylabel="equivalent diameter (6V/pi)^(1/3) (um)", title="Size of the pieces of intact matrix")
        a.legend(frameon=False, loc="upper right")

    for a in ax.values():
        a.grid(True, color=pb.GRID)
    fig.tight_layout()
    png = os.path.join(root, "zones.png")
    fig.savefig(png, dpi=150)
    plt.close(fig)
    with open(os.path.join(root, "zones.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote zones.txt and {png}; zones.vtu and zones_pores.vtu in every cube"
          + ("; zones_cracks.vtu and zones_fragments.vtu (NETWORK)" if NETWORK else ""))
    if PARAVIEW:
        if shutil.which("paraview") is None:
            print("no paraview on the PATH: zones_pv.py not opened")
        else:
            # software rendering: on WSL the Intel driver (LLVM 14) and Mesa (LLVM 15) crash ParaView
            env = dict(os.environ, GALLIUM_DRIVER="llvmpipe", ZONES_FOLDER=folders[0])
            env.pop("LD_LIBRARY_PATH", None)
            viewer = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zones_pv.py")
            subprocess.Popen(["paraview", "--script=" + viewer], env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            print(f"ParaView: {viewer} on {folders[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
