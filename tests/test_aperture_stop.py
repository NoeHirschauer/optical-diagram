import numpy as np
import pytest
from matplotlib.path import Path

from optical_diagram._annotations import Plane, Point
from optical_diagram._beams import Aperture, RayTracedBeam


def test_aperture_stop_draws_two_wall_segments_around_clear_aperture():
    stop = Aperture(clear_diameter=1.0, size=4.0)

    artist = stop._get_mpl_artist()
    path = artist.get_path()

    assert np.allclose(path.vertices, [[0, -2], [0, -0.5], [0, 0.5], [0, 2]])
    assert np.array_equal(
        path.codes,
        [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO],
    )


def test_aperture_stop_passes_through_hole_and_routes_blocked_ray_to_edge():
    stop = Aperture(clear_diameter=1.0, size=4.0)

    through = stop._trace_ray((-2, 0.25), (1, 0))
    assert through is not None
    assert len(through[0]) == 1
    assert np.allclose(through[0][0], [0, 0.25])
    assert np.allclose(through[1], [1, 0])

    routed = stop._trace_ray((-2, 1), (1, 0))
    assert routed is not None
    assert np.allclose(routed[0], [[0, 1], [0, 0.5]])
    assert np.allclose(routed[1], [4, -1] / np.sqrt(17))

    outside_wall = stop._trace_ray((-2, 3), (1, 0))
    assert outside_wall is not None
    assert np.allclose(outside_wall[0], [[0, 3]])
    assert np.allclose(outside_wall[1], [1, 0])


def test_diverging_ray_traced_beam_continues_from_aperture_edge():
    source = Point((-2, 0))
    stop = Aperture(clear_diameter=1.0, size=4.0)
    end = Plane((2, 0), size=4.0)
    beam = RayTracedBeam([source, stop, end], divergence=30)

    paths = [path.vertices for path in beam._get_mpl_artist().get_paths()]

    assert any(np.allclose(vertex, [0, 0.5]) for vertex in paths[0])
    assert any(np.allclose(vertex, [0, -0.5]) for vertex in paths[0])
    assert any(np.allclose(vertex, [2, 1]) for vertex in paths[1])


def test_scaling_aperture_stop_scales_clear_diameter_and_wall_size():
    stop = Aperture(clear_diameter=1.0, size=2.0)

    stop.scale(2)

    assert stop.clear_diameter == 2.0
    assert stop.size == 4.0


@pytest.mark.parametrize(
    ("clear_diameter", "size"),
    [(-0.1, 1.0), (1.1, 1.0)],
)
def test_aperture_stop_rejects_invalid_dimensions(clear_diameter, size):
    with pytest.raises(ValueError):
        Aperture(clear_diameter=clear_diameter, size=size)


def test_collimated_beam_stays_horizontal_through_offset_apertures():
    plane_in = Plane((-4, 0), size=3)
    plane_out = Plane((4, 0), size=3)
    aperture_in = Aperture((-1, 0.25), clear_diameter=1, size=3)
    aperture_out = Aperture((1, -0.25), clear_diameter=1, size=3)
    beam = RayTracedBeam(
        [plane_in, aperture_in, aperture_out, plane_out],
        divergence=0,
        initial_width=2,
    )

    segments = [path.vertices for path in beam._get_mpl_artist().get_paths()]

    assert any(np.allclose(vertex, [1, 0.25]) for vertex in segments[2])
    assert any(np.allclose(vertex, [4, 0.25]) for vertex in segments[2])
    assert any(np.allclose(vertex, [4, -0.25]) for vertex in segments[2])
    assert np.isclose(segments[2][1, 1], segments[2][0, 1])
    assert np.isclose(segments[2][2, 1], segments[2][3, 1])


def test_diverging_beam_reaches_the_aperture_edge_from_its_source():
    source = Point((-4, 0))
    stop = Aperture((-3, 0), clear_diameter=0.2, size=1.5)
    end = Plane((0, 0), size=3)
    beam = RayTracedBeam([source, stop, end], divergence=15)

    segments = [path.vertices for path in beam._get_mpl_artist().get_paths()]

    assert any(np.allclose(vertex, [0, 0.4]) for vertex in segments[1])
    assert any(np.allclose(vertex, [0, -0.4]) for vertex in segments[1])


def test_beam_entirely_blocked_by_aperture_does_not_reach_next_element():
    source = Point((-4, 0.5))
    stop = Aperture((-3, 0), clear_diameter=0.2, size=1.5)
    end = Plane((0, 0), size=3)
    beam = RayTracedBeam([source, stop, end], divergence=8)

    assert len(beam._get_mpl_artist().get_paths()) == 1
    with pytest.raises(RuntimeError, match="blocked by an aperture stop"):
        beam.get_intersection_with(end)


def test_beam_divergence_does_not_change_output_if_masked_by_aperture():
    # this test ensures that the divergence of a beam does not affect the output
    # (i.e. the ray that passes through the aperture) if both marginal rays are
    # blocked by the aperture stop.
    # In this case, as the aperture is always limited by the clear diameter, the output
    # should be the same regardless of the divergence of the beam.

    source = Point((-4, 0))
    stop = Aperture((-3, 0), clear_diameter=0.2, size=1.5)
    end = Plane((0, 0), size=3)

    beam_div_10 = RayTracedBeam([source, stop, end], divergence=10)
    beam_div_15 = RayTracedBeam([source, stop, end], divergence=15)
    beam_div_20 = RayTracedBeam([source, stop, end], divergence=20)

    segments_10 = [path.vertices for path in beam_div_10._get_mpl_artist().get_paths()]
    segments_15 = [path.vertices for path in beam_div_15._get_mpl_artist().get_paths()]
    segments_20 = [path.vertices for path in beam_div_20._get_mpl_artist().get_paths()]

    # The incoming segment varies with source divergence, but the aperture-limited
    # output segment is defined by the clear aperture and should remain unchanged.
    assert not np.allclose(segments_10[0], segments_15[0])
    assert np.allclose(segments_10[1:], segments_15[1:])
    assert np.allclose(segments_10[1:], segments_20[1:])
