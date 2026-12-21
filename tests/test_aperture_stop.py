import numpy as np
import pytest
from matplotlib.path import Path

from optical_diagram._annotations import _Aperture, _Plane, _Point
from optical_diagram._beams import _RayTracedBeam


def test_aperture_stop_draws_two_wall_segments_around_clear_aperture():
    stop = _Aperture(clear_diameter=1.0, size=4.0)

    artist = stop._get_mpl_artist()
    path = artist.get_path()

    assert np.allclose(path.vertices, [[0, -2], [0, -0.5], [0, 0.5], [0, 2]])
    assert np.array_equal(
        path.codes,
        [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO],
    )


def test_aperture_stop_passes_through_hole_and_routes_blocked_ray_to_edge():
    stop = _Aperture(clear_diameter=1.0, size=4.0)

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
    source = _Point((-2, 0))
    stop = _Aperture(clear_diameter=1.0, size=4.0)
    end = _Plane((2, 0), size=4.0)
    beam = _RayTracedBeam([source, stop, end], divergence=30)

    paths = [path.vertices for path in beam._get_mpl_artist().get_paths()]

    assert any(np.allclose(vertex, [0, 0.5]) for vertex in paths[0])
    assert any(np.allclose(vertex, [0, -0.5]) for vertex in paths[0])
    assert any(np.allclose(vertex, [2, 1]) for vertex in paths[1])


def test_scaling_aperture_stop_scales_clear_diameter_and_wall_size():
    stop = _Aperture(clear_diameter=1.0, size=2.0)

    stop.scale(2)

    assert stop.clear_diameter == 2.0
    assert stop.size == 4.0


@pytest.mark.parametrize(
    ("clear_diameter", "size"),
    [(-0.1, 1.0), (1.1, 1.0)],
)
def test_aperture_stop_rejects_invalid_dimensions(clear_diameter, size):
    with pytest.raises(ValueError):
        _Aperture(clear_diameter=clear_diameter, size=size)


def test_collimated_beam_stays_horizontal_through_offset_apertures():
    plane_in = _Plane((-4, 0), size=3)
    plane_out = _Plane((4, 0), size=3)
    aperture_in = _Aperture((-1, 0.25), clear_diameter=1, size=3)
    aperture_out = _Aperture((1, -0.25), clear_diameter=1, size=3)
    beam = _RayTracedBeam(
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
    source = _Point((-4, 0))
    stop = _Aperture((-3, 0), clear_diameter=0.2, size=1.5)
    end = _Plane((0, 0), size=3)
    beam = _RayTracedBeam([source, stop, end], divergence=15)

    segments = [path.vertices for path in beam._get_mpl_artist().get_paths()]

    assert any(np.allclose(vertex, [0, 0.4]) for vertex in segments[1])
    assert any(np.allclose(vertex, [0, -0.4]) for vertex in segments[1])


def test_beam_entirely_blocked_by_aperture_does_not_reach_next_element():
    source = _Point((-4, 0.5))
    stop = _Aperture((-3, 0), clear_diameter=0.2, size=1.5)
    end = _Plane((0, 0), size=3)
    beam = _RayTracedBeam([source, stop, end], divergence=8)

    assert len(beam._get_mpl_artist().get_paths()) == 1
    with pytest.raises(RuntimeError, match="blocked by an aperture stop"):
        beam.get_intersection_with(end)
