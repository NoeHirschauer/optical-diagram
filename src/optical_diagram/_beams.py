"""Beam representations"""

from collections.abc import Iterable

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.pyplot import (
    Axes,
    Polygon as MplPolygon,
)

from ._base import ORIGIN, OpticalElement
from .typings import Position, PositionLike, Vector, VectorLike

# set __all__ to an empty list to avoid exposing internal classes in the public API
__all__: list[str] = [
    # "SimpleBeam",
    # "DivergingBeam",
    # "RayTracedBeam",
]


class SimpleBeam(OpticalElement):
    """A simple line beam that passes through the centers of provided elements.

    There is no physics logic applied to this beam, it is simply a visual representation
    of a beam path.
    """

    def __init__(self, elements: Iterable[OpticalElement], **kwargs):
        """
        Parameters
        ----------
        elements : Iterable of OpticalElement
            The sequence of optical elements the beam passes through.
        **kwargs : dict, optional
            Additional styling options for the beam. Passed to the underlying
            `plt.Polygon` artist.
        """
        self.elements = elements
        kwargs.setdefault("edgecolor", "C0")
        kwargs.setdefault("linewidth", 1.0)
        kwargs.setdefault("facecolor", "none")
        super().__init__(next(iter(elements)).center, 0, **kwargs)

    def _get_path_points(self):
        return np.array([el.center for el in self.elements])

    def _get_mpl_artist(self):
        pts = self._get_path_points()
        return MplPolygon(pts, closed=False, **self._style)

    # SimpleBeam is a simple line - treat `color` as edgecolor
    @property
    def color(self):
        return self._style.get("edgecolor", None)

    @color.setter
    def color(self, value):
        if value is None:
            self._style.pop("edgecolor", None)
            self._style.pop("color", None)
        else:
            self._style["edgecolor"] = value
            self._style.pop("color", None)


class DivergingBeam(OpticalElement):
    """A beam with variable width defined by offsets at each optical element.

    This is a simple visual representation of a beam path, with no physics logic applied.
    The beam is defined by a list of offsets (half-widths) at each optical element
    """

    def __init__(
        self,
        elements: Iterable[OpticalElement],
        offsets: Iterable[float],
        **kwargs,
    ):
        """
        Parameters
        ----------
        elements : Iterable of OpticalElement
            The sequence of optical elements the beam passes through.
        offsets : Iterable of float
            The half-widths of the beam at each optical element. Must be the same length
            as `elements`.
        **kwargs : dict, optional
            Additional styling options for the beam. Passed to the underlying
            `plt.Polygon` artist.
        """
        self.elements = elements
        self.offsets = np.asarray(offsets)
        kwargs.setdefault("color", "C0")
        kwargs.setdefault("alpha", 0.2)
        super().__init__(next(iter(elements)).center, 0, **kwargs)

    # DivergingBeam is a filled polygon — treat `color` as facecolor
    @property
    def color(self):
        return self._style.get("facecolor", None)

    @color.setter
    def color(self, value):
        if value is None:
            self._style.pop("facecolor", None)
            self._style.pop("edgecolor", None)
        else:
            self._style["facecolor"] = value
            self._style.pop("color", None)

    def _get_mpl_artist(self):
        centers = np.array([el.center for el in self.elements])
        top_side = centers + self.offsets
        bottom_side = (centers - self.offsets)[-1:0:-1]
        verts = np.vstack([top_side, bottom_side])
        return MplPolygon(verts, closed=True, **self._style)


class RayTracedBeam(OpticalElement):
    """A beam represented by a filled polygon traced through multiple elements.

    Notes
    -----

    The beam is defined by an initial width and divergence angle. Rays are traced
    from the edges of the beam through each optical element in sequence, adjusting
    their directions based on the element's interaction rules.

    For this to work correctly, all elements must implement `_intersect` and `_interact`.
    Notably, for lenses and mirrors, these methods are only valid if they have a defined
    focal length.

    """

    def __init__(
        self,
        elements: Iterable[OpticalElement],
        initial_width: float = 0,
        divergence: float = 0.0,
        **kwargs,
    ):
        """
        Parameters
        ----------
        elements : Iterable of OpticalElement
            The sequence of optical elements the beam passes through.
        initial_width : float, optional
            The initial width of the beam. Defaults to 0.
        divergence : float, optional
            The divergence (half-angle) of the beam in degrees. Defaults to 0.0.
        """
        self.elements: list[OpticalElement] = np.asarray(elements).ravel().tolist()
        """List of OpticalElements this beam is passing through"""

        self.initial_width: float = initial_width
        """Initial width of the beam"""

        self.divergence: float = np.deg2rad(2 * divergence)
        """Divergence (half-angle) of the beam in degrees"""

        # Ensure the beam has a default color and alpha
        kwargs.setdefault("color", "C0")
        kwargs.setdefault("alpha", 0.2)
        kwargs.setdefault("linewidth", 0)
        kwargs.setdefault("zorder", 5)
        super().__init__(next(iter(elements)).center, 0, **kwargs)

    # RayTracedBeam is a filled polygon — treat `color` as facecolor
    @property
    def color(self):
        return self._style.get("facecolor", None)

    @color.setter
    def color(self, value):
        if value is None:
            self._style.pop("facecolor", None)
            self._style.pop("edgecolor", None)
        else:
            self._style["facecolor"] = value
            self._style.pop("color", None)

    def _get_line_intersection(self, p1, v1, p2, v2):
        """Helper to find the corner where incident and reflected rays 'meet'."""
        # Solving p1 + t*v1 = p2 + u*v2
        # det = v2_y * v1_x - v2_x * v1_y
        det = v2[1] * v1[0] - v2[0] * v1[1]
        if abs(det) < 1e-9:
            return p1
        t = (v2[0] * (p2[1] - p1[1]) - v2[1] * (p2[0] - p1[0])) / det
        return p1 + t * v1

    def _get_initial_axis(self):
        next_element = next(
            (
                element
                for element in self.elements[1:]
                if not isinstance(element, Aperture)
            ),
            self.elements[1],
        )
        axis = next_element.center - self.elements[0].center
        return axis / np.linalg.norm(axis)

    def _get_mpl_artist(self):
        if len(self.elements) < 2:
            return MplPolygon(np.array([[0, 0]]), closed=False)

        # 1. Initial Setup: Calculate starting points and directions
        axis = self._get_initial_axis()
        perp = np.array([-axis[1], axis[0]])

        # Current top and bottom marginal ray positions
        t_pos = self.elements[0].center + perp * (self.initial_width / 2)
        b_pos = self.elements[0].center - perp * (self.initial_width / 2)

        # Initial directions (with divergence)
        div = self.divergence / 2
        rot_t = np.array([[np.cos(div), -np.sin(div)], [np.sin(div), np.cos(div)]])
        rot_b = np.array([[np.cos(-div), -np.sin(-div)], [np.sin(-div), np.cos(-div)]])
        t_dir = rot_t @ axis
        b_dir = rot_b @ axis

        polys = []

        # 2. Iterate through gaps between elements
        for i in range(len(self.elements) - 1):
            next_el: OpticalElement = self.elements[i + 1]
            future_pos = (
                self.elements[i + 2].center if i + 2 < len(self.elements) else None
            )

            preserve_direction = np.allclose(t_dir, b_dir)
            t_trace = next_el._trace_ray(t_pos, t_dir, future_pos, preserve_direction)
            b_trace = next_el._trace_ray(b_pos, b_dir, future_pos, preserve_direction)
            t_hit = t_trace[0][-1] if t_trace is not None else None
            b_hit = b_trace[0][-1] if b_trace is not None else None
            fully_blocked = isinstance(next_el, Aperture) and next_el._blocks_beam(
                (t_pos, b_pos), (t_dir, b_dir)
            )
            if fully_blocked:
                assert t_trace is not None and b_trace is not None
                t_hit = t_trace[0][0]
                b_hit = b_trace[0][0]

            # Fallback projection if rays miss the physical aperture (for visualization)
            if t_hit is None or b_hit is None:
                normal = next_el.get_normal_vector()
                for ray_p, ray_d, missing, is_top in (
                    (t_pos, t_dir, t_trace is None, True),
                    (b_pos, b_dir, b_trace is None, False),
                ):
                    if not missing:
                        continue
                    denom = np.dot(ray_d, normal)
                    if abs(denom) > 1e-9:
                        hit = (
                            ray_p
                            + (np.dot(next_el.center - ray_p, normal) / denom) * ray_d
                        )
                        if is_top:
                            t_hit = hit
                        else:
                            b_hit = hit

                if t_hit is None or b_hit is None:
                    break

            # Trace the top path forward and bottom path backward to close the beam area.
            t_path = (
                [t_hit]
                if fully_blocked
                else (t_trace[0] if t_trace is not None else [t_hit])
            )
            b_path = (
                [b_hit]
                if fully_blocked
                else (b_trace[0] if b_trace is not None else [b_hit])
            )
            polys.append(np.array([t_pos, *t_path, *reversed(b_path), b_pos]))
            if fully_blocked:
                break

            # 3. Update for the next segment
            # Calculate new directions after interacting with the element
            t_dir = (
                t_trace[1]
                if t_trace is not None
                else next_el._interact(t_hit, t_dir, future_pos)
            )
            b_dir = (
                b_trace[1]
                if b_trace is not None
                else next_el._interact(b_hit, b_dir, future_pos)
            )
            # The hit points on this surface become the start points for the next gap
            t_pos, b_pos = t_hit, b_hit

        # 4. Create the PolyCollection with the established style
        style = self._style.copy()
        # Map OpticalElement style keys to PolyCollection keywords
        if "facecolor" in style:
            style["facecolors"] = style.pop("facecolor")
        if "edgecolor" in style:
            style["edgecolors"] = style.pop("edgecolor")
        if "linewidth" in style:
            style["linewidths"] = style.pop("linewidth")

        return PolyCollection(polys, **style)

    def draw(self, ax: Axes):
        # Override draw to add PolyCollection instead of Patch
        artist = self._get_mpl_artist()
        ax.add_collection(artist)
        return artist

    def get_intersection_with(self, element: OpticalElement) -> Position | None:
        """Return the intersections of this beam with the provided OpticalElement's plane.

        - element must be one of self.elements (ValueError otherwise).
        - If the element is the first element (beam source), returns its center.
        - If the two marginal rays hit at different points returns their midpoint.
        - If rays miss the element (after fallback), raises RuntimeError.

        This is useful for positionning other elements relative to the beam path, for
        example placing an annotation at the focal point of a lens in the beam if the
        beam has an angle.

        Parameters
        ----------
        element : OpticalElement
            The target element to find the beam intersection with.

        Returns
        -------
        np.ndarray
            The (x, y) coordinates of the beam intersection with the element.

        Raises
        ------
        ValueError
            If the provided element is not part of this beam's element list.
        RuntimeError
            If the beam does not intersect the requested element (rays missed).
        """
        if element not in self.elements:
            raise ValueError("Provided element is not part of this beam's element list.")

        idx = self.elements.index(element)
        # If target is the source element, return its center
        if idx == 0:
            return np.asarray(element.center, dtype=float)

        # Initialize marginal ray positions and directions (same as _get_mpl_artist)
        axis = self._get_initial_axis()
        perp = np.array([-axis[1], axis[0]])

        t_pos: Position = self.elements[0].center + perp * (self.initial_width / 2)
        b_pos: Position = self.elements[0].center - perp * (self.initial_width / 2)

        div = self.divergence / 2
        rot_t = np.array([[np.cos(div), -np.sin(div)], [np.sin(div), np.cos(div)]])
        rot_b = np.array([[np.cos(-div), -np.sin(-div)], [np.sin(-div), np.cos(-div)]])
        t_dir = rot_t @ axis
        b_dir = rot_b @ axis

        # Propagate until we compute hits on the target element
        for i in range(len(self.elements) - 1):
            next_el: OpticalElement = self.elements[i + 1]
            future_pos = (
                self.elements[i + 2].center if i + 2 < len(self.elements) else None
            )

            preserve_direction = np.allclose(t_dir, b_dir)
            t_trace = next_el._trace_ray(t_pos, t_dir, future_pos, preserve_direction)
            b_trace = next_el._trace_ray(b_pos, b_dir, future_pos, preserve_direction)
            t_hit = t_trace[0][-1] if t_trace is not None else None
            b_hit = b_trace[0][-1] if b_trace is not None else None
            fully_blocked = isinstance(next_el, Aperture) and next_el._blocks_beam(
                (t_pos, b_pos), (t_dir, b_dir)
            )
            if fully_blocked:
                assert t_trace is not None and b_trace is not None
                t_hit = t_trace[0][0]
                b_hit = b_trace[0][0]

            # Fallback projection if rays miss the aperture (mirrors the visualization
            # fallback)
            if t_hit is None or b_hit is None:
                normal = next_el.get_normal_vector()
                for ray_p, ray_d, assign_to, missing in (
                    (t_pos, t_dir, "t", t_trace is None),
                    (b_pos, b_dir, "b", b_trace is None),
                ):
                    if not missing:
                        continue
                    denom = np.dot(ray_d, normal)
                    if abs(denom) > 1e-9:
                        hit: Position = (
                            ray_p
                            + (np.dot(next_el.center - ray_p, normal) / denom) * ray_d
                        )
                    else:
                        hit = None
                    if assign_to == "t" and t_hit is None:
                        t_hit = hit
                    if assign_to == "b" and b_hit is None:
                        b_hit = hit

            # If we reached the target element, return the midpoint (or point)
            if i + 1 == idx:
                if t_hit is None or b_hit is None:
                    raise RuntimeError(
                        "Beam does not intersect the requested element (rays missed)."
                    )
                t_hit: Position = np.asarray(t_hit, dtype=float)
                b_hit: Position = np.asarray(b_hit, dtype=float)
                return (t_hit + b_hit) / 2.0
            if fully_blocked:
                raise RuntimeError(
                    "Beam is blocked by an aperture stop before the requested element."
                )

            # Prepare for next gap: update directions and start points
            assert t_hit is not None
            assert b_hit is not None
            t_dir = (
                t_trace[1]
                if t_trace is not None
                else next_el._interact(t_hit, t_dir, future_pos)
            )
            b_dir = (
                b_trace[1]
                if b_trace is not None
                else next_el._interact(b_hit, b_dir, future_pos)
            )
            t_pos, b_pos = t_hit, b_hit


class Aperture(OpticalElement):
    """A diaphragm with a centered clear aperture and a finite wall.

    Rays through the opening continue unchanged. Rays hitting the wall are clipped to the
    nearest aperture edge while retaining their incoming direction.
    """

    def __init__(
        self,
        position: PositionLike | OpticalElement = ORIGIN,
        clear_diameter: float = 1.0,
        size: float = 1.0,
        angle: float = 0.0,
        **kwargs,
    ):
        """
        Parameters
        ----------
        position : PositionLike or OpticalElement
            Center position of the diaphragm. If an OpticalElement is provided, its
            center is used. Default is the origin (0, 0).
        clear_diameter : float, optional
            Diameter of the clear aperture. Default is 1.0.
        size : float, optional
            Total length of the diaphragm along its surface. Default is 1.0.
        angle : float, optional
            Rotation angle in degrees. Default is 0.0, resulting in a vertical diaphragm.
        """
        clear_diameter = float(clear_diameter)
        size = float(size)
        if clear_diameter < 0:
            raise ValueError("Aperture diameter must be non-negative.")
        if size < clear_diameter:
            raise ValueError("Diaphragm size must be at least the aperture diameter.")

        kwargs.setdefault("linestyle", "-")
        kwargs.setdefault("color", "gray")
        self.clear_diameter: float = clear_diameter
        """The diameter of the clear aperture (the hole) in the diaphragm."""

        super().__init__(position, size, angle, **kwargs)

    def _get_local_points(self):
        half_size = self._size / 2
        half_diameter = self.clear_diameter / 2
        return np.array(
            [
                [0, -half_size],
                [0, -half_diameter],
                [0, half_diameter],
                [0, half_size],
            ]
        )

    def _get_mpl_artist(self):
        points = self._get_critical_points()
        path = MplPath(
            points,
            [
                MplPath.MOVETO,
                MplPath.LINETO,
                MplPath.MOVETO,
                MplPath.LINETO,
            ],
        )
        return PathPatch(path, fill=False, **self._style)

    def _get_intersection_path(
        self,
        ray_origin: PositionLike,
        ray_direction: VectorLike,
    ) -> list[Position] | None:
        ray_origin = np.asarray(ray_origin, dtype=float)
        ray_direction = np.asarray(ray_direction, dtype=float)
        normal = self.get_normal_vector()
        denominator = np.dot(ray_direction, normal)
        if np.isclose(denominator, 0):
            return None

        distance = np.dot(self.center - ray_origin, normal) / denominator
        if distance < 1e-9:
            return None

        intersection = ray_origin + distance * ray_direction
        surface_coordinate = np.dot(
            intersection - self.center, self.get_direction_vector()
        )
        if abs(surface_coordinate) > self._size / 2:
            return [intersection]
        if abs(surface_coordinate) <= self.clear_diameter / 2:
            return [intersection]

        aperture_edge = (
            self.center
            + np.sign(surface_coordinate)
            * (self.clear_diameter / 2)
            * self.get_direction_vector()
        )
        return [intersection, aperture_edge]

    def _intersect(
        self, ray_origin: PositionLike, ray_direction: VectorLike
    ) -> Position | None:
        path = self._get_intersection_path(ray_origin, ray_direction)
        return None if path is None else path[-1]

    def _trace_ray(
        self,
        ray_origin: PositionLike,
        ray_direction: VectorLike,
        next_element_center: PositionLike | None = None,
        preserve_direction: bool = False,
    ) -> tuple[list[Position], Vector] | None:
        path = self._get_intersection_path(ray_origin, ray_direction)
        if path is None:
            return None

        if preserve_direction or len(path) == 1:
            direction: Vector = np.asarray(ray_direction, dtype=float)
        else:
            direction = path[-1] - np.asarray(ray_origin, dtype=float)
        direction = direction / np.linalg.norm(direction)
        return path, direction

    def _blocks_beam(self, ray_origins, ray_directions) -> bool:
        coordinates = []
        normal = self.get_normal_vector()
        tangent = self.get_direction_vector()
        for origin, direction in zip(ray_origins, ray_directions):
            origin = np.asarray(origin, dtype=float)
            direction = np.asarray(direction, dtype=float)
            denominator = np.dot(direction, normal)
            if np.isclose(denominator, 0):
                return False

            distance = np.dot(self.center - origin, normal) / denominator
            if distance < 1e-9:
                return False

            intersection = origin + distance * direction
            coordinates.append(np.dot(intersection - self.center, tangent))

        lower, upper = sorted(coordinates)
        half_size = self.size / 2
        half_aperture = self.clear_diameter / 2
        beam_within_wall = lower >= -half_size and upper <= half_size
        beam_misses_opening = upper < -half_aperture or lower > half_aperture
        return beam_within_wall and beam_misses_opening

    def scale(self, scale_factor, about_point=None):
        self.clear_diameter *= scale_factor
        return super().scale(scale_factor, about_point)
