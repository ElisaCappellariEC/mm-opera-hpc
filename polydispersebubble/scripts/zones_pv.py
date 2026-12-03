# %% settings
# Zones of zones.py in one cube at one sigma_R: Omega (matrix above sigma_R) and its vented part (clusters that wrap
# the periodic cell together with the broken pores), pieces of intact matrix cut loose, pore walls intact / broken /
# vented. zones.py opens it at its end (PARAVIEW = True, ZONES_FOLDER = its first cube); by hand, set FOLDER and run
#   env -u LD_LIBRARY_PATH GALLIUM_DRIVER=llvmpipe paraview --script=<this file>
# Through a pvserver (files on the server, script on the client): connect (File > Connect), then in View > Python Shell
#   import os; os.environ["ZONES_FOLDER"] = "<cube folder on the server>"
# and Run Script <this file>. The readers open FOLDER on the server, so nothing here asks the client's disk about it.
import os
import posixpath   # FOLDER is a path of the server (Linux), also from a Windows client

FOLDER = os.environ.get("ZONES_FOLDER", os.path.expanduser(os.path.join(
    "~", "mmm", "results", "test_free_side10_mesh0.3_graded_rfine0.45_nu0.3116", "pk_matrix", "run_R00",
    "side10_seed01")))
SIGMAR = None       # sigma_R in the units of the pore pressures (MPa for pk, 1 = p for unit); None = where the
                    # venting starts (sigma_venting of zones.txt)
OMEGA_OPACITY = 0.5   # of the zones, to see the pore walls inside

# %% pipeline
from paraview.simple import *

matrix = XMLUnstructuredGridReader(registrationName="zones " + os.path.basename(FOLDER),
                                   FileName=[posixpath.join(FOLDER, "zones.vtu")])
matrix.UpdatePipeline()
p_ref = matrix.FieldData["p_ref"].GetRange()[0]
s = SIGMAR if SIGMAR is not None else matrix.FieldData["sigma_venting"].GetRange()[0]
S = repr(float(s))

# 1 piece of intact matrix, 2 Omega, 3 Omega vented (sigma_vent, sigma_piece of zones.py: see its docstring)
state = Calculator(registrationName="state at sigma_R " + format(s, ".4g"), Input=matrix)
state.AttributeType = "Cell Data"
state.ResultArrayName = "state"
state.Function = f"(sigma_I >= {S}) * (2 + (sigma_vent >= {S})) + (sigma_I < {S}) * (sigma_piece >= {S})"
zones = Threshold(registrationName="zones", Input=state)
zones.Scalars = ["CELLS", "state"]
zones.LowerThreshold, zones.UpperThreshold = 0.5, 3.5
zones.ThresholdMethod = "Between"

# 0 intact, 1 broken, 2 vented
pores = XMLUnstructuredGridReader(registrationName="pore walls", FileName=[posixpath.join(FOLDER, "zones_pores.vtu")])
walls = Calculator(registrationName="pore state", Input=pores)
walls.AttributeType = "Cell Data"
walls.ResultArrayName = "pore state"
walls.Function = f"(sigma_break >= {S}) + (sigma_vent >= {S})"

view = GetActiveViewOrCreate("RenderView")
box = Show(matrix, view)
box.SetRepresentationType("Outline")
box.ColorArrayName = ["POINTS", ""]
shown = Show(zones, view)
ColorBy(shown, ("CELLS", "state"))
lut = GetColorTransferFunction("state")
lut.InterpretValuesAsCategories = 1
lut.Annotations = ["1", "piece of intact matrix", "2", "Omega", "3", "Omega, vented"]
lut.IndexedColors = [0.93, 0.55, 0.13, 0.53, 0.71, 0.94, 0.80, 0.10, 0.10]
shown.Opacity = OMEGA_OPACITY
shown.SetScalarBarVisibility(view, True)
wall = Show(walls, view)
ColorBy(wall, ("CELLS", "pore state"))
lut = GetColorTransferFunction("pore state")
lut.InterpretValuesAsCategories = 1
lut.Annotations = ["0", "pore intact", "1", "pore broken", "2", "pore vented"]
lut.IndexedColors = [0.75, 0.75, 0.72, 0.16, 0.36, 0.67, 0.80, 0.10, 0.10]
wall.SetScalarBarVisibility(view, True)

# crack network of zones.py (NETWORK = True): cracked triangles between pores and the fragments they cut loose
# (field "network" of zones.vtu, read on the server; zones.vtu of before the field: the client's disk)
cracks_file = posixpath.join(FOLDER, "zones_cracks.vtu")
if ("network" in matrix.FieldData.keys() and matrix.FieldData["network"].GetRange()[0] > 0
        or "network" not in matrix.FieldData.keys() and os.path.isfile(cracks_file)):
    cracks = Threshold(registrationName="cracked triangles", Input=XMLUnstructuredGridReader(
        registrationName="crack network", FileName=[cracks_file]))
    cracks.Scalars = ["CELLS", "sigma_crack"]
    cracks.LowerThreshold, cracks.UpperThreshold = s, 1e300
    cracks.ThresholdMethod = "Between"
    shown_cracks = Show(cracks, view)
    shown_cracks.ColorArrayName = ["CELLS", ""]
    shown_cracks.AmbientColor = shown_cracks.DiffuseColor = [0.95, 0.80, 0.15]
    shown_cracks.Opacity = 0.6
    fragments = Threshold(registrationName="fragments", Input=XMLUnstructuredGridReader(
        registrationName="Delaunay tetrahedra", FileName=[posixpath.join(FOLDER, "zones_fragments.vtu")]))
    fragments.Scalars = ["CELLS", "sigma_piece"]
    fragments.LowerThreshold, fragments.UpperThreshold = s, 1e300
    fragments.ThresholdMethod = "Between"
    shown_fragments = Show(fragments, view)
    shown_fragments.SetRepresentationType("Wireframe")
    shown_fragments.ColorArrayName = ["CELLS", ""]
    shown_fragments.AmbientColor = shown_fragments.DiffuseColor = [0.18, 0.52, 0.35]
    shown_fragments.LineWidth = 1.5

label = Text(registrationName="sigma_R", Text=f"sigma_R = {s:.4g}   x = p_ref / sigma_R = {p_ref / s:.3f}   "
                                              f"({posixpath.basename(posixpath.dirname(posixpath.dirname(FOLDER)))}/"
                                              f"{posixpath.basename(posixpath.dirname(FOLDER))})")
Show(label, view).WindowLocation = "Upper Left Corner"
view.ApplyIsometricView()
view.ResetCamera()
Render()
print("sigma_R", s, "x", p_ref / s, "folder", FOLDER)
