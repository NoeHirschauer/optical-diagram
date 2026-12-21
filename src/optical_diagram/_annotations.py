from collections.abc import Iterable

import numpy as np
from matplotlib.patches import (
    Circle as MplCircle,
    FancyArrowPatch,
    PathPatch,
    Polygon as MplPolygon,
)
from matplotlib.path import Path as MplPath

from ._base import (
    _ORIGIN as ORIGIN,
    _OpticalElement as OpticalElement,
)
from .typings import Position, PositionLike, Vector, VectorLike

__all__: list[str] = [
    # "_Plane",
    # "_Aperture",
    # "_Point",
    # "_Circle",
    # "_OpticalAxis",
    # "_Label",
    # "_Rectangle",
    # "_SurroundingRectangle",
]


class _Plane(OpticalElement):
    """A plane represented by a dashed line.

    Used for visualization; rays pass through without interaction.
    The default Plane with ``angle=0.0`` is vertical to match the Lens/Mirror convention.
    Behind the scenes, this is a `plt.FancyArrowPatch` with no arrowheads.
    """

    def __init__(self, position=ORIGIN, size=1.0, angle=0.0, **kwargs):
        # Default Plane is vertical at 0 deg to match Lens/Mirror convention
        kwargs.setdefault("linestyle", "--")
        kwargs.setdefault("color", "gray")
        super().__init__(position, size, angle, **kwargs)

    def _get_local_points(self):
        # Defines a vertical line segment in local space
        h = self._size / 2.0
        return np.array([[0, -h], [0, h]])

    def _get_mpl_artist(self):
        pts = self._get_critical_points()
        style = self._style.copy()
        style.setdefault("arrowstyle", "-")
        return FancyArrowPatch(pts[0], pts[1], **style)


class _Aperture(OpticalElement):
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


class _Point(OpticalElement):
    """A reference point represented by a small filled dot.

    Rays pass through its plane without interaction.
    Behind the scenes, this is a `matplotlib.patches.Circle` filled with the specified
    color. Due to implementation details, it is not possible to set the facecolor to
    "none" and have a visible edgecolor.
    For an outline circle, see `~optical_diagram.Circle`
    """

    def __init__(self, position=ORIGIN, size=0.1, **kwargs):
        # Style for the visual dot
        kwargs.setdefault("color", "black")
        kwargs.setdefault("zorder", 15)
        # size=0.1 defines the visual diameter of the dot.
        super().__init__(position, size=size, angle=0.0, **kwargs)

    # override the color property to ensure it sets both edge and face color for the dot
    @property
    def color(self):
        """Shorthand color proxy.

        Defaults to `color`. Setting this will remove any existing edgecolor/facecolor to
        avoid conflicts, and set the overall color for the dot. If value is None, it
        clears all color settings.
        """
        return self._style.get("color")

    @color.setter
    def color(self, value):
        if value is None:
            self._style.pop("color", None)
            self._style.pop("edgecolor", None)
            self._style.pop("facecolor", None)
        else:
            # we remove edgecolor/facecolor to not raise warnings about conflicts
            # (matplotlib will warn if both color and edgecolor/facecolor are set)
            self._style.pop("edgecolor", None)
            self._style.pop("facecolor", None)
            self._style["color"] = value

    def _get_local_points(self):
        # A point has no extent, but provides the center for the artist
        return np.array([[0, 0]])

    def _get_mpl_artist(self):
        style = self._style.copy()
        # Ensure the dot is filled
        if style.get("facecolor") == "none":
            style["facecolor"] = style.get("edgecolor", "k")

        return MplCircle((self.x, self.y), radius=self._size / 2, **style)


class _Circle(OpticalElement):
    """A circle with independent edgecolor and facecolor.

    This is a minimal wrapper around `plt.Circle`. Unlike `Point`, this allows for an
    unfilled circle with a visible edgecolor, and can be used to outline other elements.

    The default style is::

        edgecolor='k', facecolor='none', linewidth=1.5, zorder=10
    """

    def __init__(self, position=ORIGIN, radius: float = 0.5, **kwargs):
        self.radius = float(radius)
        super().__init__(position, size=2 * radius, angle=0.0, **kwargs)
        # Default style for a circle
        defaults = {"edgecolor": "k", "facecolor": "none", "linewidth": 1.5, "zorder": 10}
        for k, v in defaults.items():
            self._style.setdefault(k, v)

    def _get_local_points(self):
        # Get 100 points around the circle for boundary calculations
        theta = np.linspace(0, 2 * np.pi, 100)
        return np.array([self.radius * np.cos(theta), self.radius * np.sin(theta)]).T

    def _get_mpl_artist(self):
        return MplCircle((self.x, self.y), radius=self._size / 2, **self._style)


class _OpticalAxis(OpticalElement):
    """An optical axis connecting two points.

    Note: OpticalAxis behaves slightly differently as it is defined by
    two points rather than center+size.
    """

    def __init__(
        self,
        start_point: PositionLike | OpticalElement,
        end_point: PositionLike | OpticalElement,
        **kwargs,
    ) -> None:
        """
        Parameters
        ----------
        start_point : PositionLike or OpticalElement
            The starting point of the optical axis. Can be a 2D position or an optical
            element, in which case the center of the element is used.
        end_point : PositionLike or OpticalElement
            The ending point of the optical axis. Can be a 2D position or an optical
            element, in which case the center of the element is used.
        """
        if isinstance(start_point, OpticalElement):
            self._start = start_point.center
        else:
            self._start = np.asarray(start_point)
        if isinstance(end_point, OpticalElement):
            self._end = end_point.center
        else:
            self._end = np.asarray(end_point)
        center = (self._start + self._end) / 2
        dist = np.linalg.norm(self._end - self._start)

        # Calculate angle
        delta = self._end - self._start
        angle = np.degrees(np.arctan2(delta[1], delta[0]))

        kwargs.setdefault("color", "gray")
        kwargs.setdefault("linestyle", "--")
        kwargs.setdefault("zorder", -1)

        super().__init__(center, dist, angle, **kwargs)

    def _get_local_points(self):
        h = self._size / 2.0
        return np.array([[-h, 0], [h, 0]])

    def _get_mpl_artist(self):
        # We re-calculate based on current center/angle in case it was moved
        pts = self._get_critical_points()
        style = self._style.copy()
        style.setdefault("arrowstyle", "-")
        return FancyArrowPatch(pts[0], pts[1], **style)


class _Label(OpticalElement):
    """A text label positioned relative to an anchor point or element."""

    def __init__(
        self,
        anchor: PositionLike | OpticalElement,
        direction: VectorLike | None = None,
        text: str = "label",
        buffer: float = 0.1,
        **kwargs,
    ) -> None:
        """
        Parameters
        ----------
        anchor : PositionLike or OpticalElement
            The anchor point or element to which the label is positioned.
        direction : VectorLike or None
            The direction in which the label is positioned relative to the anchor.
        text : str
            The text of the label.
        buffer : float
            The distance between the anchor and the label.
        """
        self.anchor = anchor
        self.direction = (
            np.asarray(direction) if direction is not None else np.array((0, 0))
        )
        self.text = text
        self.buffer = buffer
        kwargs.setdefault(
            "horizontalalignment",
            self._get_alignment(self.direction[0], "left", "right", "center"),
        )
        kwargs.setdefault(
            "verticalalignment",
            self._get_alignment(self.direction[1], "bottom", "top", "center"),
        )
        base_pos = (
            anchor.get_edge(self.direction)
            if isinstance(anchor, OpticalElement)
            else np.asarray(anchor)
        )
        final_pos = base_pos + (self.direction * self.buffer)
        super().__init__(final_pos, size=0, angle=0.0, **kwargs)

    def _get_alignment(self, val, pos_res, neg_res, zero_res):
        if val > 0.05:
            return pos_res
        if val < -0.05:
            return neg_res
        return zero_res

    def _get_mpl_artist(self):
        return None

    def draw(self, ax):
        style = self._style.copy()
        color = style.pop("color", style.pop("edgecolor", "black"))
        style.pop("facecolor", None)
        style.pop("linewidth", None)
        style.pop("rotation", None)
        return ax.text(
            self.center[0],
            self.center[1],
            self.text,
            color=color,
            rotation=self._angle,
            **style,
        )


class _Rectangle(OpticalElement):
    """A rectangle represented by a polygon, defined by width and height."""

    def __init__(
        self,
        position: PositionLike | OpticalElement = ORIGIN,
        width: float = 1.0,
        height: float = 1.0,
        angle: float = 0.0,
        **kwargs,
    ):
        """
        Parameters
        ----------
        position : PositionLike or OpticalElement
            The position of the rectangle. If an OpticalElement is provided, its center
            is used.
        width : float
            The width of the rectangle.
        height : float
            The height of the rectangle.
        angle : float
            The angle of the rectangle.
        **kwargs
            Additional keyword arguments to pass to the base class.
        """
        self.width: float = float(width)
        """The width of the rectangle."""

        self.height: float = float(height)
        """The height of the rectangle."""

        super().__init__(position, size=max(width, height), angle=angle, **kwargs)
        defaults = {"edgecolor": "k", "facecolor": "none", "linewidth": 1.5, "zorder": 10}
        for k, v in defaults.items():
            self._style.setdefault(k, v)

    def _get_local_points(self):
        w2, h2 = self.width / 2.0, self.height / 2.0
        return np.array([[-w2, -h2], [w2, -h2], [w2, h2], [-w2, h2]])

    def _get_mpl_artist(self):
        pts = self._get_critical_points()
        return MplPolygon(pts, closed=True, **self._style)

    def scale(self, scale_factor, about_point=None):
        self.width *= scale_factor
        self.height *= scale_factor
        return super().scale(scale_factor, about_point)

    # Rectangle uses facecolor as its shorthand "color" (filled boxes)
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


class _SurroundingRectangle(_Rectangle):
    """A rectangle that surrounds a set of optical elements, with optional buffer."""

    def __init__(
        self,
        elements: Iterable[OpticalElement] | OpticalElement,
        buff: float = 0.2,
        **kwargs,
    ):
        """
        Parameters
        ----------
        elements : Iterable[OpticalElement] or OpticalElement
            The optical elements to be surrounded by the rectangle.
        buff : float
            The buffer distance to add around the elements (default: 0.2).
            If the buffer is 0, the rectangle will tightly fit around the elements.
        **kwargs
            Additional keyword arguments to pass to the base class.
        """
        elements = np.asarray(elements)
        all_min_x, all_min_y, all_max_x, all_max_y = [], [], [], []
        for el in elements:
            x_min, y_min, x_max, y_max = el.get_boundary_box()
            all_min_x.append(x_min)
            all_min_y.append(y_min)
            all_max_x.append(x_max)
            all_max_y.append(y_max)
        g_min_x, g_max_x = min(all_min_x), max(all_max_x)
        g_min_y, g_max_y = min(all_min_y), max(all_max_y)
        width = (g_max_x - g_min_x) + 2 * buff
        height = (g_max_y - g_min_y) + 2 * buff
        center = np.array([(g_min_x + g_max_x) / 2, (g_min_y + g_max_y) / 2])
        kwargs.setdefault("edgecolor", "C3")
        kwargs.setdefault("linewidth", 2.0)
        kwargs.setdefault("zorder", 5)
        super().__init__(position=center, width=width, height=height, angle=0.0, **kwargs)
