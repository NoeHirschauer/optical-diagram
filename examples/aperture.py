"""
.. currentmodule:: optical_diagram

Aperture demonstrations
========================

This example demonstrates how an :class:`Aperture` stops rays from a beam.
It compares the same optical setup with and without an aperture, and shows how
multiple apertures affect collimated beams.
"""

import optical_diagram as od

# %%
# Diverging beams with an aperture stop
# -------------------------------------
#
# In this example, three points emit diverging beams toward a converging lens.
# We first trace the beams without an aperture, then insert an aperture stop
# before the lens and compare the blocked rays.

# Initialize the top-down optical table.
table = (
    od.OpticalTable(mode="top-down", size=(10, 5), dpi=200)
    .hide_axis_labels()
    .hide_ticks()
)

# Define the focal length and three point sources at different heights.
# The separate colors make the rays from each source easy to identify.
f = 4
p0 = od.Point((-f, 0)).set_color("C0")
p1 = p0.copy().shift(0.5 * od.UP).set_color("C1")
p2 = p0.copy().shift(0.2 * od.DOWN).set_color("C2")

# Place the lens one focal length to the right of the central source.
# The output plane is another focal length to the right of the lens.
lens = od.ConvergingLens(p0.center + f * od.RIGHT, size=3, focal_length=f)
end_plane = od.Plane(lens.center + f * od.RIGHT, size=3)

# Trace the beams from the sources to the output plane without any aperture.
# ``divergence`` sets the angular spread of the rays.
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

# Insert a small aperture stop just before the lens. Rays that miss the
# aperture's clear diameter are removed from the traced beams.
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

# The higher opacity distinguishes the blocked setup from the clear setup.
table.add(diaphragm, beam_0_block, beam_1_block, beam_2_block)
table.show()


# %%
# Collimated beams with an aperture stop
# --------------------------------------
#
# Here, a perfectly collimated beam enters from the left. Apertures placed along
# the optical axis remove the rays that fall outside each clear diameter.

table = (
    od.OpticalTable(mode="top-down", size=(10, 5), dpi=200)
    .hide_axis_labels()
    .hide_ticks()
)

# The input and output planes mark the boundaries of the traced system.
plane_in = od.Plane((-4, 0), size=3)
plane_out = od.Plane((4, 0), size=3)

# Place two offset apertures. Each aperture has a clear diameter of 1 and a
# blocking size of 3 in the vertical direction.
aper_0 = od.Aperture((-1, 0.25), clear_diameter=1, size=3)
aper_1 = od.Aperture((1, -0.25), clear_diameter=1, size=3)

# A zero divergence angle represents collimated light. The three beams
# demonstrate transmission with no aperture, one aperture, and two apertures.
beam_kwargs = {"divergence": 0, "color": "red", "initial_width": 2}
beam_0 = od.RayTracedBeam(elements=[plane_in, plane_out], **beam_kwargs)
beam_1 = od.RayTracedBeam(elements=[plane_in, aper_0, plane_out], **beam_kwargs)
beam_2 = od.RayTracedBeam(elements=[plane_in, aper_0, aper_1, plane_out], **beam_kwargs)

table.add(plane_in, plane_out, aper_0, aper_1, beam_0, beam_1, beam_2)
table.show()
