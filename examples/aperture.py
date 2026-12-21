"""
.. currentmodule:: optical_diagram

`Aperture` demonstration
============================

"""

import optical_diagram as od

# %%
# Diverging beams with an aperture stop
# -------------------------------------

# Initialize the optical table
table = (
    od.OpticalTable(mode="top-down", size=(10, 5), dpi=200)
    .hide_axis_labels()
    .hide_ticks()
)

# create a simple point, lens and plane. Add an aperture stop before the lens
f = 4
p0 = od.Point((-f, 0)).set_color("C0")
p1 = p0.copy().shift(0.5 * od.UP).set_color("C1")
p2 = p0.copy().shift(0.2 * od.DOWN).set_color("C2")

lens = od.ConvergingLens(p0.center + f * od.RIGHT, size=3, focal_length=f)
end_plane = od.Plane(lens.center + f * od.RIGHT, size=3)

beam_0_clear = od.RayTracedBeam(
    elements=[p0, lens, end_plane], divergence=15, color=p0.color, alpha=0.1
)
beam_1_clear = od.RayTracedBeam(
    elements=[p1, lens, end_plane], divergence=8, color=p1.color, alpha=0.1
)
beam_2_clear = od.RayTracedBeam(
    elements=[p2, lens, end_plane], divergence=8, color=p2.color, alpha=0.1
)

table.add(p0, p1, p2, lens, end_plane, beam_0_clear, beam_1_clear, beam_2_clear)

sep = 1
diaphragm = od.Aperture(p0.center + sep * od.RIGHT, clear_diameter=0.2, size=1.5)
beam_0_block = od.RayTracedBeam(
    elements=[p0, diaphragm, lens, end_plane], divergence=15, color=p0.color, alpha=0.5
)
beam_1_block = od.RayTracedBeam(
    elements=[p1, diaphragm, lens, end_plane], divergence=8, color=p1.color, alpha=0.5
)
beam_2_block = od.RayTracedBeam(
    elements=[p2, diaphragm, lens, end_plane], divergence=10, color=p2.color, alpha=0.5
)

table.add(diaphragm, beam_0_block, beam_1_block, beam_2_block)
table.show()


# %%
# Collimated beams with an aperture stop
# --------------------------------------

table = (
    od.OpticalTable(mode="top-down", size=(10, 5), dpi=200)
    .hide_axis_labels()
    .hide_ticks()
)

plane_in = od.Plane((-4, 0), size=3)
plane_out = od.Plane((4, 0), size=3)


aper_0 = od.Aperture((-1, 0.25), clear_diameter=1, size=3)
aper_1 = od.Aperture((1, -0.25), clear_diameter=1, size=3)

beam_kwargs = {"divergence": 0, "color": "red", "initial_width": 2}
beam_0 = od.RayTracedBeam(elements=[plane_in, plane_out], **beam_kwargs)
beam_1 = od.RayTracedBeam(elements=[plane_in, aper_0, plane_out], **beam_kwargs)
beam_2 = od.RayTracedBeam(elements=[plane_in, aper_0, aper_1, plane_out], **beam_kwargs)

table.add(plane_in, plane_out, aper_0, aper_1, beam_0, beam_1, beam_2)
table.show()
