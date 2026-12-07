# %% settings
# Network of vent_frag.py in one cube at one load: pores intact, in a finite cluster of broken ligaments (a nucleus of
# fragmentation) or vented (their cluster wraps the periodic cell), and the broken ligaments (centre to centre).
# vent_frag.py writes the two files in OUT = <tree>/vent_frag/run_<id>/side<L>_seed<NN> also without the field (from its
# ligaments.txt). Set FOLDER = the cube given to vent_frag.py (<tree>/<state>/run_<id>/side<L>_seed<NN>) and run
#   env -u LD_LIBRARY_PATH GALLIUM_DRIVER=llvmpipe paraview --script=<this file>
# Through a pvserver (files on the server, script on the client): connect (File > Connect), then in View > Python Shell
#   import os; os.environ["VENT_FRAG_FOLDER"] = "<cube folder on the server>"
# and Run Script <this file>.
# At the load f, P_h, sigma_R the breaking level is t = (sigma_R + P_h) / (f pbar1) (README_model.md): a ligament is
# broken when s_lig >= t, a pore is in a cluster when s_break >= t, vented when s_vent >= t.
import os
import posixpath   # FOLDER is a path of the server (Linux), also from a Windows client

FOLDER = os.environ.get("VENT_FRAG_FOLDER", os.path.expanduser(os.path.join("~", "mmm", "results", "test_free_side10_mesh0.3_graded_rfine0.45_nu0.3116", "pk_closure_matrix", "run_R00", "side10_seed01")))         # cube of closure_cube.py
FOLDER = posixpath.normpath(FOLDER)
OUT = posixpath.join(posixpath.dirname(posixpath.dirname(posixpath.dirname(FOLDER))), "vent_frag",
                     posixpath.basename(posixpath.dirname(FOLDER)), posixpath.basename(FOLDER))  # as in vent_frag.py

F = None              # load f; None = the network threshold, t = s_c (the venting load f_v, whatever sigma_R and P_h)
P_H = 0.0             # MPa: confinement (with F, and for the f_v written in the label)
SIGMA_R = None        # MPa: strength (with F, and for the label); None = the SIGMA_R of vent_frag.py when it wrote the files
INTACT_OPACITY = 0.1  # of the intact pores, to see the clusters inside
PORE_SCALE = 1.0      # radius of the spheres / R: below 1 (e.g. 0.3) the broken ligaments show between the pores
STRESS = True        # True with the field of the cube (FIELD, where the cube was solved): the matrix above the level t,
                      # sigma_I / pbar1 >= t (sigma_I = largest eigenvalue of the stress tensor at f = 1, P_h = 0, mean of
                      # the 4 nodes of a tetrahedron, as vent_frag.py): a broken ligament lies in it from wall to wall
FIELD = "TestCaseBubble"  # MMM field with the stress tensor
OMEGA_OPACITY = 0.5   # of the matrix above t, to see the pores and ligaments inside

# %% pipeline
from paraview.simple import *
from paraview import servermanager

pores = XMLUnstructuredGridReader(registrationName="pores", FileName=[posixpath.join(OUT, "vent_frag_pores.vtu")])
pores.UpdatePipeline()
pbar1, s_c, side, s_r0 = (pores.FieldData[k].GetRange()[0] for k in ("pbar1", "s_c", "side", "sigma_R"))
s_r = SIGMA_R if SIGMA_R is not None else s_r0
t = s_c if F is None else (s_r + P_H) / (F * pbar1)
T = repr(float(t))

# 0 intact, 1 in a finite cluster of broken ligaments, 2 vented (3 matrix above t, with STRESS): one colour map "state"
state = Calculator(registrationName="pore state", Input=pores)
state.AttributeType = "Cell Data"
state.ResultArrayName = "state"
state.Function = f"(s_break >= {T}) + (s_vent >= {T})"
ligaments = XMLUnstructuredGridReader(registrationName="ligaments",
                                      FileName=[posixpath.join(OUT, "vent_frag_ligaments.vtu")])
lig_state = Calculator(registrationName="ligament state", Input=ligaments)
lig_state.AttributeType = "Cell Data"
lig_state.ResultArrayName = "state"
lig_state.Function = f"(s_lig >= {T}) * (1 + (s_vent >= {T}))"
broken = Threshold(registrationName="broken ligaments", Input=lig_state)
broken.Scalars = ["CELLS", "state"]
broken.LowerThreshold, broken.UpperThreshold = 0.5, 2.5
broken.ThresholdMethod = "Between"


def spheres(name, low, high):
    """Pores of state low..high as spheres of radius R."""
    chosen = Threshold(registrationName=name, Input=state)
    chosen.Scalars = ["CELLS", "state"]
    chosen.LowerThreshold, chosen.UpperThreshold = low, high
    chosen.ThresholdMethod = "Between"
    glyph = Glyph(registrationName=name + ", spheres", Input=CellDatatoPointData(Input=chosen), GlyphType="Sphere")
    glyph.ScaleArray = ["POINTS", "R"]
    glyph.ScaleFactor = 2.0 * PORE_SCALE  # the sphere of the glyph has radius 0.5
    glyph.GlyphMode = "All Points"
    glyph.GlyphType.ThetaResolution = glyph.GlyphType.PhiResolution = 16
    return glyph


view = GetActiveViewOrCreate("RenderView")
box = Show(Box(registrationName="cell", XLength=side, YLength=side, ZLength=side, Center=[side / 2.0] * 3), view)
box.SetRepresentationType("Outline")
box.ColorArrayName = ["POINTS", ""]
intact = Show(spheres("intact pores", -0.5, 0.5), view)
intact.ColorArrayName = ["POINTS", ""]
intact.AmbientColor = intact.DiffuseColor = [0.75, 0.75, 0.72]
intact.Opacity = INTACT_OPACITY
shown = Show(spheres("pores in clusters", 0.5, 2.5), view)
ColorBy(shown, ("POINTS", "state"))
lines = Show(broken, view)
ColorBy(lines, ("CELLS", "state"))
lines.LineWidth = 3.0
lines.RenderLinesAsTubes = 1
lut = GetColorTransferFunction("state")
lut.InterpretValuesAsCategories = 1
lut.Annotations = ["1", "in a finite cluster (nucleus)", "2", "vented"]
lut.IndexedColors = [0.16, 0.36, 0.67, 0.80, 0.10, 0.10]
shown.SetScalarBarVisibility(view, True)

# matrix above the level t, Omega of zones_pv.py at this level (only with STRESS: the field is large)
if STRESS:
    import numpy  # numpy >= 2.4 has no in1d, which the numpy interface of VTK still imports (ParaView 6.0)
    numpy.in1d = getattr(numpy, "in1d", numpy.isin)
    field = PVDReader(registrationName="field", FileName=posixpath.join(FOLDER, FIELD, FIELD + ".pvd"))
    s_I = ProgrammableFilter(registrationName="sigma_I / pbar1", Input=field)
    s_I.Script = f"""import numpy as np
S = np.asarray(inputs[0].PointData["Stress"])  # MFront order xx yy zz xy xz yz, shear x sqrt(2)
t33 = np.zeros((len(S), 3, 3))
t33[:, [0, 1, 2], [0, 1, 2]] = S[:, :3]
for (r, c), k in zip(((0, 1), (0, 2), (1, 2)), (3, 4, 5)):
    t33[:, r, c] = t33[:, c, r] = S[:, k] / np.sqrt(2.0)
output.ShallowCopy(inputs[0].VTKObject)
output.PointData.append(np.linalg.eigvalsh(t33)[:, -1] / {pbar1!r}, "s_I")"""
    omega = Threshold(registrationName="sigma_I / pbar1 >= t", Input=PointDatatoCellData(Input=s_I))
    omega.Scalars = ["CELLS", "s_I"]
    omega.LowerThreshold, omega.UpperThreshold = t, 1e300
    omega.ThresholdMethod = "Between"
    omega_state = Calculator(registrationName="matrix state", Input=omega)
    omega_state.AttributeType = "Cell Data"
    omega_state.ResultArrayName = "state"
    omega_state.Function = "3"
    above = Show(omega_state, view)
    ColorBy(above, ("CELLS", "state"))
    above.Opacity = OMEGA_OPACITY
    lut.Annotations = ["1", "in a finite cluster (nucleus)", "2", "vented", "3", "matrix above t (sigma_I / pbar1 >= t)"]
    lut.IndexedColors = [0.16, 0.36, 0.67, 0.80, 0.10, 0.10, 0.53, 0.71, 0.94]

# counts for the label (the pore states are small: fetched from the server)
data = servermanager.Fetch(state).GetCellData().GetArray("state")
counts = [0, 0, 0]
for i in range(data.GetNumberOfTuples()):
    counts[int(round(data.GetValue(i)))] += 1
n = data.GetNumberOfTuples()  # not sum(): the programmable filter may replace it with that of the numpy interface of VTK
where = (f"network threshold t = s_c = {s_c:.4f}: f_v = {(s_r + P_H) / (pbar1 * s_c):.3f} at sigma_R {s_r:g} MPa, "
         f"P_h {P_H:g} MPa" if F is None else
         f"f = {F:g}, sigma_R {s_r:g} MPa, P_h {P_H:g} MPa: t = {t:.4f} (s_c = {s_c:.4f}, f_v = "
         f"{(s_r + P_H) / (pbar1 * s_c):.3f})")
label = Text(registrationName="load", Text=(
    f"{posixpath.basename(posixpath.dirname(FOLDER))}/{posixpath.basename(FOLDER)}, {where}\n"
    f"pores {n}: intact {counts[0] / n:.3f}, in finite clusters {counts[1] / n:.3f}, vented {counts[2] / n:.3f}"))
Show(label, view).WindowLocation = "Upper Left Corner"
view.ApplyIsometricView()
view.ResetCamera()
Render()
print("t", t, "s_c", s_c, "pores intact / finite clusters / vented", counts, "folder", OUT)
