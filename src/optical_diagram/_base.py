"""Base classes, constants, and helpers"""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from copy import deepcopy
from typing import Any, Self

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from numpy.typing import ArrayLike

from .typings import Position, PositionLike, Vector, VectorLike

__all__: list[str] = [
    # "RIGHT",
    # "LEFT",
    # "UP",
    # "DOWN",
    # "UR",
    # "UL",
    # "DR",
    # "DL",
    # "ORIGIN",
    # "OpticalElement",
    # "OpticalSystem",
    # "Group",
    # "get_axis_direction",
    # "get_normal_direction",
    # "get_normal_vector",
]

# Constants
RIGHT: Vector = np.array((1.0, 0.0), dtype=np.float64)
"""Unit vector pointing to the right ``(1, 0)``."""
LEFT: Vector = np.array((-1.0, 0.0), dtype=np.float64)
"""Unit vector pointing to the left ``(-1, 0)``."""
UP: Vector = np.array((0.0, 1.0), dtype=np.float64)
"""Unit vector pointing up ``(0, 1)``."""
DOWN: Vector = np.array((0.0, -1.0), dtype=np.float64)
"""Unit vector pointing down ``(0, -1)``."""
ORIGIN: Position = np.array((0.0, 0.0), dtype=np.float64)
"""The origin ``(0, 0)``."""

UR: Vector = UP + RIGHT
"""Vector pointing up and to the right ``(1, 1)``."""
UL: Vector = UP + LEFT
"""Vector pointing up and to the left ``(-1, 1)``."""
DR: Vector = DOWN + RIGHT
"""Vector pointing down and to the right ``(1, -1)``."""
DL: Vector = DOWN + LEFT
"""Vector pointing down and to the left ``(-1, -1)``."""


class OpticalElement(ABC):
    """
    Abstract base class for all optical elements.

    Implements a state-based approach (Manim-style). The geometric properties
    (center, angle, size) are stored as attributes and the Matplotlib patch
    is generated only when requested.

    """

    def __init__(
        self,
        position: PositionLike | OpticalElement = ORIGIN,  # type: ignore
        size: float = 1,
        angle: float = 0.0,
        **kwargs,
    ) -> None:
        """
        Parameters
        ----------
        position : PositionLike or OpticalElement
            The (x, y) coordinates of the center. Can be a sequence of 2 numbers or an
            instance of :class:`.OpticalElement` whose `center` coordinates will be used.
            Defaults to :attr:`~optical_diagram.ORIGIN` = ``(0, 0)``.
        size : float
            Characteristic size (diameter for lens, side for square). Defaults to ``1.0``
        angle : float
            Rotation angle in degrees. Defaults to ``0.0``
        **kwargs
            Style arguments passed to `matplotlib.patches.Patch` (color, alpha, etc).
        """
        if isinstance(position, OpticalElement):
            _position = position.center
        else:
            _position = position

        self._center = np.asarray(_position, dtype=float).ravel()
        if self._center.size != 2:
            raise ValueError("Position must be a length-2 sequence.")

        self._size = float(size)
        self._angle = float(angle)

        # Default styles
        self._style: dict[str, Any] = {
            # "edgecolor": "k",
            # "facecolor": "none",
            "linewidth": 1.5,
            "zorder": 10,
        }

        # Apply incoming kwargs into style first (but handle 'color' specially)
        # Extract shorthand color so we can map it to the correct category for this
        # instance
        _col = kwargs.pop("color", None)

        # Apply any explicit kwargs (edgecolor/facecolor/etc) first
        self._style.update(kwargs)

        # Map shorthand color to the correct slot. For this to work, an override
        # of the color property is needed in subclasses that want facecolor semantics.
        # By default, we map to edgecolor (as implemented in @color.setter).
        if _col is not None:
            self.color = _col

        # Ensure no leftover 'color' key remains in the style dict
        self._style.pop("color", None)

    # -------------------------------------------------------------------------
    # Geometric Properties
    # -------------------------------------------------------------------------
    @property
    def center(self) -> Position:
        """The current (`x`, `y`) center of the element.

        This property can be set directly to move the element, or it can be modified via
        the `move_to`, `shift`, `rotate`, `flip`, and `scale` methods for chainable
        transformations.
        """
        return self._center

    @center.setter
    def center(self, value: PositionLike):
        self._center = np.asarray(value, dtype=float)

    @property
    def x(self) -> float:
        """The current x-coordinate of the element's `center`.

        Setting this property directly will move the element horizontally, while leaving
        the y-coordinate unchanged.
        """
        return self._center[0]

    @x.setter
    def x(self, value: float) -> None:
        self._center[0] = float(value)

    def set_x(self, value: float) -> Self:
        """Set the x-coordinate of the element's `center` and return self for chaining.

        Parameters
        ----------
        value : float
            The new x-coordinate for the element's center.

        Returns
        -------
        Self
            The element itself, for chaining.
        """
        self.x = value
        return self

    @property
    def y(self) -> float:
        """The current y-coordinate of the element's `center`.

        Setting this property directly will move the element vertically, while leaving
        the x-coordinate unchanged.
        """
        return self._center[1]

    @y.setter
    def y(self, value: float) -> None:
        self._center[1] = float(value)

    def set_y(self, value: float) -> Self:
        """Set the y-coordinate of the element's `center` and return self for chaining.

        Parameters
        ----------
        value : float
            The new y-coordinate for the element's center.

        Returns
        -------
        Self
            The element itself, for chaining.
        """
        self.y = value
        return self

    @property
    def size(self) -> float:
        """The current characteristic size of the element.

        Setting this property directly will resize the element, while leaving its
        position and orientation unchanged.
        """
        return self._size

    @size.setter
    def size(self, value: float) -> None:
        self._size = float(value)

    def set_size(self, value: float) -> Self:
        """Set the characteristic size of the element and return self for chaining.

        Parameters
        ----------
        value : float
            The new characteristic size for the element.

        Returns
        -------
        Self
            The element itself, for chaining.
        """
        self.size = value
        return self

    @property
    def angle(self) -> float:
        """The current rotation angle in degrees.

        Setting this property directly will rotate the element, while leaving its
        position and size unchanged.
        """
        return self._angle

    @angle.setter
    def angle(self, value):
        self._angle = float(value)

    def set_angle(self, value: float) -> Self:
        """Set the rotation angle of the element and return self for chaining.

        Parameters
        ----------
        value : float
            The new rotation angle in degrees.

        Returns
        -------
        Self
            The element itself, for chaining.
        """
        self.angle = value
        return self

    # -------------------------------------------------------------------------
    # Creation & Duplication
    # -------------------------------------------------------------------------
    def copy(self) -> OpticalElement:  # type: ignore
        """Return a deep copy of this element.

        This is useful for creating multiple identical or similar elements
        without redefining all properties.

        Returns
        -------
        OpticalElement
            A new instance of the same class with identical properties, independent of
            the original.
        """
        return deepcopy(self)

    # -------------------------------------------------------------------------
    # Geometric Utilities (Anchors)
    # -------------------------------------------------------------------------
    def _get_rotation_matrix(self) -> np.ndarray:
        """Get the 2D rotation matrix based on the element's `angle`.

        Returns
        -------
        np.ndarray
            A 2x2 rotation matrix.
        """
        theta = np.deg2rad(self.angle)
        return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    def _get_local_points(self) -> np.ndarray:
        """Return key points (like corners or ends) in unrotated, local coordinates

        Coordinates are relative to ``(0,0)``. Must be implemented by subclasses to
        support `get_boundary`.

        Returns
        -------
        np.ndarray
            An array of shape (N, 2) containing the local coordinates of key points.
        """
        # Default: just top and bottom based on size (good for lines/lenses)
        half = self._size / 2.0
        return np.array([[0, half], [0, -half]])

    def _get_critical_points(self) -> np.ndarray:
        """Return the key geometric points transformed to world space.

        Returns
        -------
        np.ndarray
            An array of shape (N, 2) containing the world coordinates of key points.
        """
        local_pts = self._get_local_points()
        rot = self._get_rotation_matrix()
        return (rot @ local_pts.T).T + self.center

    def get_boundary_box(self) -> tuple[float, float, float, float]:
        """Returns (min_x, min_y, max_x, max_y) of the element's bounding box."""
        pts = self._get_critical_points()
        return np.min(pts[:, 0]), np.min(pts[:, 1]), np.max(pts[:, 0]), np.max(pts[:, 1])

    def get_edge(self, direction: VectorLike) -> Position:
        """Get the (x, y) point on the bounding box in a specific direction.

        Parameters
        ----------
        direction : VectorLike
            Vector indicating direction (e.g. `~optical_diagram.RIGHT`, ``(-1, 3)``.
        """
        min_x, min_y, max_x, max_y = self.get_boundary_box()
        center_box = np.array([(min_x + max_x) / 2, (min_y + max_y) / 2])

        # Simple box mapping
        direction = np.asarray(direction)
        # Normalize roughly to find corner or edge
        half_w = (max_x - min_x) / 2
        half_h = (max_y - min_y) / 2

        return center_box + direction * [half_w, half_h]

    # -------------------------------------------------------------------------
    # Physical Utilities (for ray tracing)
    # -------------------------------------------------------------------------
    def get_normal_vector(self) -> Vector:
        """Returns a vector normal to the element's plane."""
        theta = np.deg2rad(self.angle)
        # Assuming element lies along local Y, normal is along local X
        # Rotated by theta:
        return np.array([np.cos(theta), np.sin(theta)])

    def get_direction_vector(self) -> Vector:
        """Returns the vector pointing along the element's surface."""
        theta = np.deg2rad(self.angle)
        return np.array([-np.sin(theta), np.cos(theta)])

    def _intersect(
        self, ray_origin: PositionLike, ray_direction: VectorLike
    ) -> Position | None:
        r"""Calculate intersection point of a ray with this element's plane.

        Parameters
        ----------
        ray_origin : PositionLike
            The (x, y) starting point of the ray.
        ray_direction : VectorLike
            The (x, y) direction vector of the ray (must be normalized).

        Returns
        -------
        intersection : Position or None
            The (x, y) intersection point, or None if no intersection occurs.

        Notes
        -----
        The intersection is calculated using the plane equation and line equation.

        Plane: :math:`(P - Center) \cdot Normal = 0`
        Line: :math:`P = Origin + t \cdot Direction`
        Solving for t gives the intersection point:

        .. math::

            t = \frac{(Center - Origin) \cdot Normal}{Direction \cdot Normal}
        """

        # Plane equation: (P - Center) . Normal = 0
        # Ray equation: P = Origin + t * Direction
        # Solve for t: t = (Center - Origin) . Normal / (Direction . Normal)

        ray_origin: Position = np.asarray(ray_origin, dtype=float)
        ray_direction: Vector = np.asarray(ray_direction, dtype=float)

        normal = self.get_normal_vector()
        denom = np.dot(ray_direction, normal)

        if np.isclose(denom, 0):
            return None  # Parallel

        t: float = np.dot(self.center - ray_origin, normal) / denom

        # Check if t is positive (element is in front)
        if t < 1e-9:
            return None

        intersection: Position = ray_origin + t * ray_direction

        # Check if intersection is within the element's size (aperture check)
        dist_from_center = np.linalg.norm(intersection - self.center)
        if dist_from_center > self._size / 2:
            return None  # Missed the lens aperture

        return intersection

    def _interact(
        self,
        ray_origin: PositionLike,
        ray_direction: VectorLike,
        next_element_center: PositionLike | None = None,
    ) -> Vector:
        """Physics logic: How does this element alter an incoming ray?

        This method should be overridden by subclasses representing lenses, mirrors, etc.
        By default, it returns the ray direction unchanged (i.e., transparent element).

        Parameters
        ----------
        ray_origin : PositionLike
            Incoming ray origin point.
        ray_direction : VectorLike
            Incoming direction vector.
        next_element_center : PositionLike, optional
            Center of the next optical element in the ray path (if applicable).

        Returns
        -------
        new_direction : Vector
            The normalized direction vector after interaction.

        Notes
        -----

        The default implementation assumes no interaction (e.g., glass slab). However,
        this call signature must be maintained for compatibility with ray tracing logic.
        """
        # Default behavior: Pass through unchanged (Glass slab / Window / Free space)
        ray_direction = np.asarray(ray_direction, dtype=float)
        return ray_direction / np.linalg.norm(ray_direction)  # Ensure normalized

    def _trace_ray(
        self,
        ray_origin: PositionLike,
        ray_direction: VectorLike,
        next_element_center: PositionLike | None = None,
        preserve_direction: bool = False,
    ) -> tuple[list[Position], Vector] | None:
        """Return the path and outgoing direction for a ray that intersects this element.

        ``preserve_direction`` is available to elements whose ray tracing behavior
        depends on whether the incoming beam is parallel.
        """
        intersection = self._intersect(ray_origin, ray_direction)
        if intersection is None:
            return None
        direction = self._interact(intersection, ray_direction, next_element_center)
        return [intersection], direction

    # -------------------------------------------------------------------------
    # Transformations (Chainable)
    # -------------------------------------------------------------------------
    def move_to(self, target: PositionLike | OpticalElement) -> Self:  # type: ignore
        """Move the center of the element to the specified point (chainable).

        Parameters
        ----------
        target : PositionLike or OpticalElement
            The point ``(x, y)`` to move to, or an `~optical_diagram.OpticalElement`
            whose `center` coordinates will be used as target

        Returns
        -------
        Self
            The instance itself (for chaining).

        See Also
        --------
        shift : Translate the element by a vector instead of moving to a specific point.
        set_x : Directly set the x-coordinate.
        set_y : Directly set the y-coordinate.
        """
        if isinstance(target, OpticalElement):
            target = target.center
        else:
            target = np.asarray(target)
        self.center = target
        return self

    def shift(self, vector: VectorLike) -> Self:
        """Translate the element by a vector (chainable).

        Parameters
        ----------
        vector : VectorLike
            (dx, dy) translation vector.

        Returns
        -------
        Self
            The instance itself (for chaining).

        See Also
        --------
        move_to : Move the element to a specific point instead of shifting.
        set_x : Directly set the x-coordinate without shifting.
        set_y : Directly set the y-coordinate without shifting.
        """
        self.center = self.center + np.asarray(vector)
        return self

    def rotate(
        self,
        angle_degrees: float,
        about_point: PositionLike | OpticalElement | None = None,  # type: ignore
    ) -> Self:
        """Rotate the element (chainable).

        Parameters
        ----------
        angle_degrees : float
            Angle to add to current rotation.
        about_point : PositionLike or OpticalElement or None, optional
            Point to rotate about. If an `~optical_diagram.OpticalElement` is provided,
            its `center` is used as the pivot point. If None, rotates about
            `self.center`. Defaults to None.

        Returns
        -------
        Self
            The instance itself (for chaining).

        See Also
        --------
        set_angle : Directly set the angle without rotating about a point.
        """
        self._angle += angle_degrees

        # If rotating about a specific point, we must also update the center position
        if about_point is not None:
            if isinstance(about_point, OpticalElement):
                about_point = about_point.center
            else:
                about_point = np.asarray(about_point, float)

            pivot = np.asarray(about_point)
            rad = np.deg2rad(angle_degrees)
            rot_matrix = np.array(
                [[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]]
            )
            # v' = R(v - p) + p
            self.center = rot_matrix @ (self.center - pivot) + pivot

        return self

    def flip(
        self,
        axis: VectorLike = UP,
        about_point: PositionLike | OpticalElement | None = None,  # type: ignore
    ) -> Self:
        """Mirror the element across an axis passing through a point (chainable).

        Parameters
        ----------
        axis : VectorLike
            Vector defining the line of reflection (e.g., `~optical_diagram.UP` for
            vertical flip, `~optical_diagram.RIGHT` for horizontal flip).
            Defaults to `~optical_diagram.UP`.
        about_point : PositionLike or OpticalElement or None, optional
            Point the reflection axis passes through.
            If an `~optical_diagram.OpticalElement` is provided, its `center` is used.
            If None, flips about the instance's `center`. Defaults to None.

        Returns
        -------
        Self
            The instance itself (for chaining).
        """
        # 1. Resolve the pivot (about_point)
        if about_point is None:
            pivot = self.center
        elif isinstance(about_point, OpticalElement):
            pivot = about_point.center
        else:
            pivot = np.asarray(about_point, float)

        # 2. Normalize the axis vector
        axis_vec = np.asarray(axis, float)
        axis_unit = axis_vec / np.linalg.norm(axis_vec)

        # 3. Update Position
        # Reflection formula: v' = 2 * proj_axis(v) - v
        # where v is the vector from pivot to center
        v = self.center - pivot
        v_reflected = 2 * np.dot(v, axis_unit) * axis_unit - v
        self.center = pivot + v_reflected

        # 4. Update Angle
        # Reflecting an orientation theta across a line at angle phi
        # results in a new angle: 2*phi - theta
        axis_angle = np.degrees(np.arctan2(axis_unit[1], axis_unit[0]))
        self._angle = 2 * axis_angle - self._angle

        return self

    def scale(
        self,
        scale_factor: float,
        about_point: PositionLike | OpticalElement | None = None,  # type: ignore
    ) -> Self:
        """Scale the element's size and potentially its position.

        Parameters
        ----------
        scale_factor : float
            Factor to multiply the current size by.
        about_point : PositionLike or OpticalElement or None, optional
            The reference point for the scaling operation.
            If an `~optical_diagram.OpticalElement` is provided, its `center` is used.
            If None, the element scales about its own `center`.

        Returns
        -------
        Self
            The instance itself (for chaining).

        See Also
        --------
        set_size : Directly set the size without scaling about a point.
        """
        # 1. Update the internal size
        self._size *= scale_factor

        # 2. If scaling about a different point, update the center position
        if about_point is not None:
            if isinstance(about_point, OpticalElement):
                pivot = about_point.center
            else:
                pivot = np.asarray(about_point, float)

            # The vector from the pivot to the center scales by the factor
            # v' = s * (v - p) + p
            relative_vector = self.center - pivot
            self.center = (scale_factor * relative_vector) + pivot

        return self

    def next_to(
        self,
        other: OpticalElement,  # type: ignore
        direction: ArrayLike = RIGHT,
        buff: float = 0.0,
    ) -> Self:
        """Move this element next to another element.

        Parameters
        ----------
        other : OpticalElement
            The reference element.
        direction : ArrayLike
            Direction to place this element relative to the other element.
            Defaults to `~optical_diagram.RIGHT`.
        buff : float
            Buffer distance. Defaults to 0

        Returns
        -------
        Self
            The instance itself (for chaining).

        See Also
        --------
        move_to : Move the element to a specific point
        shift : Translate the element by a vector
        """
        target_point = other.get_edge(direction)
        my_anchor = self.get_edge(-np.array(direction))

        shift_vec = target_point - my_anchor + np.array(direction) * buff
        self.shift(shift_vec)
        return self

    # -------------------------------------------------------------------------
    # Style Properties & Methods
    # -------------------------------------------------------------------------

    # Simplified color proxy: default maps to edgecolor.
    # Concrete subclasses can override this behavior when they want facecolor semantics.
    @property
    def color(self):
        """Shorthand color proxy.

        Defaults to edgecolor; subclasses may override to map to facecolor instead.
        If edgecolor is not set, falls back to facecolor.
        If neither is set, returns None.
        """
        return self._style.get("edgecolor", self._style.get("facecolor", None))

    @color.setter
    def color(self, value):
        """Set shorthand color -> edgecolor by default. Subclasses may override."""
        if value is None:
            self._style.pop("edgecolor", None)
            self._style.pop("facecolor", None)
        else:
            self._style["edgecolor"] = value
            self._style.pop("color", None)

    # Chainable style setters
    def set_color(self, color) -> Self:
        """Set the shorthand color (chainable).

        Parameters
        ----------
        color : str or tuple
            Color specification (name, hex, RGB, etc).

        Returns
        -------
        Self
            The instance itself (for chaining).

        Note
        ----
        This is equivalent to setting the `color` property directly.
        """
        self.color = color
        return self

    def set_facecolor(self, color) -> Self:
        """Set the facecolor of the element (chainable).

        Parameters
        ----------
        color : str or tuple
            Color specification (name, hex, RGB, etc.).

        Returns
        -------
        Self
            The instance itself (for chaining).
        """
        self.facecolor = color
        return self

    def set_edgecolor(self, color) -> Self:
        """Set the edgecolor of the element (chainable).

        Parameters
        ----------
        color : str or tuple
            Color specification (name, hex, RGB, etc.).

        Returns
        -------
        Self
            The instance itself (for chaining).
        """
        self.edgecolor = color
        return self

    def set_style(self, **kwargs) -> Self:
        """Update matplotlib style parameters (linewidth, alpha, etc). Chainable.

        Parameters
        ----------
        **kwargs
            Style parameters to update.

        Returns
        -------
        Self
            The instance itself (for chaining).
        """
        self._style.update(kwargs)
        return self

    # -------------------------------------------------------------------------
    # Rendering
    # -------------------------------------------------------------------------
    @abstractmethod
    def _get_mpl_artist(self) -> Artist:
        """Generate and return the matplotlib artist for the current state."""

    def draw(self, ax: plt.Axes):
        """Add the element to the provided Axes.

        Parameters
        ----------
        ax : plt.Axes
            The axes to which the element will be added.
        """
        artist = self._get_mpl_artist()
        ax.add_artist(artist)
        return artist


class OpticalSystem(OpticalElement):
    """Abstract base class for optical elements that can have a focal length."""

    def __init__(
        self,
        position: Position | OpticalElement = ORIGIN,
        size: float = 1.0,
        angle: float = 0.0,
        focal_length: float | None = None,
        **kwargs,
    ) -> None:
        """

        Parameters
        ----------
        position : Position or OpticalElement
            The (x, y) coordinates of the center. Can be a sequence of 2 numbers or an
            instance of :class:`.OpticalElement` whose `center` coordinates will be used.
            Defaults to :attr:`~optical_diagram.ORIGIN` = ``(0, 0)``.
        size : float
            Characteristic size (diameter for lens, side for square). Defaults to ``1.0``
        angle : float
            Rotation angle in degrees. Defaults to ``0.0``
        focal_length : float or None, optional
            The focal length of the optical system. Defaults to None
        **kwargs
            Style arguments passed to `matplotlib.patches.Patch` (color, alpha, etc).
        """
        self._focal_length = focal_length
        super().__init__(position, size, angle, **kwargs)

        # Default styles
        defaults = {
            "edgecolor": "k",
            "facecolor": "none",
            "linewidth": 1.5,
            "zorder": 10,
        }
        for k, v in defaults.items():
            self._style.setdefault(k, v)

        # Respect the shorthand 'color' here as well (same semantics as in base class)
        if "color" in kwargs:
            col = kwargs["color"]
            self._style["edgecolor"] = col
            if "facecolor" not in kwargs:
                self._style["facecolor"] = col

    @property
    def focal_length(self) -> float | None:
        """The focal length of the optical system.

        If None, the element has no focusing power. Setting this property directly will
        update the focal length, while leaving other properties unchanged.
        """
        return self._focal_length

    @focal_length.setter
    def focal_length(self, value):
        self._focal_length = value

    def set_focal_length(self, value: float | None) -> Self:
        """Set the focal length of the optical system and return self for chaining.

        Parameters
        ----------
        value : float or None
            The new focal length for the optical system. If None, the element has no
            focusing power.

        Returns
        -------
        Self
            The instance itself (for chaining).
        """
        self.focal_length = value
        return self


class Group(OpticalElement):
    """A collection of OpticalElements treated as a single unit.

    Transformations applied to the group (`move`, `rotate`, `scale`, etc.) are delegated
    to all contained elements.
    """

    def __init__(self, elements: Iterable[OpticalElement], **kwargs):
        """
        Parameters
        ----------
        elements : Iterable of OpticalElement
            The elements to include in the group.
        **kwargs
            Additional keyword arguments to pass to the base class.
        """

        # Compute center as the centroid of all elements
        centers = np.array([el.center for el in elements])
        group_center = np.mean(centers, axis=0)

        # Compute size as the max distance from center to any element's edge
        max_dist = 0.0
        for el in elements:
            min_x, min_y, max_x, max_y = el.get_boundary_box()
            corners = np.array(
                [[min_x, min_y], [min_x, max_y], [max_x, min_y], [max_x, max_y]]
            )
            dists = np.linalg.norm(corners - group_center, axis=1)
            max_dist = max(max_dist, np.max(dists))

        super().__init__(position=group_center, size=2 * max_dist, angle=0.0, **kwargs)

        self.elements: list[OpticalElement] = list(elements)
        """List of OpticalElement contained in the group, in the order they were added."""

    def add(self, *elements: OpticalElement):
        """Add one or more elements to the group and update its geometry.

        This method appends the given elements to ``self.elements`` and then
        recomputes the group's center and size based on all contained elements.
        The new center is taken as the centroid of the element centers, and the
        size is updated to twice the maximum distance from the center to any
        corner of any element's boundary box.

        Parameters
        ----------
        *elements
            One or more `~optical_diagram.OpticalElement` instances to be added to the
            group.
        """
        self.elements.extend(elements)

        # Recompute center and size
        centers = np.array([el.center for el in self.elements])
        self.center: Position = np.mean(centers, axis=0)

        max_dist = 0.0
        for el in self.elements:
            min_x, min_y, max_x, max_y = el.get_boundary_box()
            corners = np.array(
                [[min_x, min_y], [min_x, max_y], [max_x, min_y], [max_x, max_y]]
            )
            dists = np.linalg.norm(corners - self.center, axis=1)
            max_dist = max(max_dist, np.max(dists))
        self._size = 2 * max_dist

    def get_boundary_box(self) -> tuple[float, float, float, float]:
        """Calculate the bounding box that contains all elements in the group.

        Returns
        -------
        bbox : tuple of four floats
            The bounding box as (min_x, min_y, max_x, max_y).
        """
        if not self.elements:
            return self.center[0], self.center[1], self.center[0], self.center[1]

        bboxes = [el.get_boundary_box() for el in self.elements]
        min_x = min(el[0] for el in bboxes)
        min_y = min(el[1] for el in bboxes)
        max_x = max(el[2] for el in bboxes)
        max_y = max(el[3] for el in bboxes)

        return min_x, min_y, max_x, max_y

    def _get_mpl_artist(self):
        # Groups do not have a direct artist; they render their elements instead.
        raise NotImplementedError("Group does not have a direct matplotlib artist.")

    def draw(self, ax):
        """Draw all elements in the group."""
        artists = []
        for el in self.elements:
            artist = el.draw(ax)
            artists.append(artist)
        return artists

    # ----- Delegated transforms (update group props AND elements) -----
    def move_to(self, target) -> Self:
        if isinstance(target, OpticalElement):
            target = target.center
        else:
            target = np.asarray(target, float)
        delta = target - self.center
        # Update group center
        self.center = target
        # Apply to elements
        for el in self.elements:
            el.shift(delta)
        return self

    def shift(self, vector) -> Self:
        vec = np.asarray(vector, float)
        # Update group center
        self.center = self.center + vec
        # Apply to elements
        for el in self.elements:
            el.shift(vec)
        return self

    def rotate(self, angle_degrees, about_point=None) -> Self:
        # Resolve pivot
        if about_point is None:
            pivot = self.center
        elif isinstance(about_point, OpticalElement):
            pivot = about_point.center
        else:
            pivot = np.asarray(about_point, float)

        # Update group angle
        self._angle += angle_degrees

        # If rotating about a pivot not equal to group's center, update group's center
        if pivot is not None:
            rad = np.deg2rad(angle_degrees)
            rot_matrix = np.array(
                [
                    [np.cos(rad), -np.sin(rad)],
                    [np.sin(rad), np.cos(rad)],
                ]
            )
            self.center = rot_matrix @ (self.center - pivot) + pivot

        # Delegate to elements
        for el in self.elements:
            el.rotate(angle_degrees, about_point=pivot)
        return self

    def flip(self, axis=UP, about_point=None) -> Self:
        # Resolve pivot
        if about_point is None:
            pivot = self.center
        elif isinstance(about_point, OpticalElement):
            pivot = about_point.center
        else:
            pivot = np.asarray(about_point, float)

        # Normalize axis
        axis_vec = np.asarray(axis, float)
        axis_unit = axis_vec / np.linalg.norm(axis_vec)

        # Update group's center by reflection
        v = self.center - pivot
        v_reflected = 2 * np.dot(v, axis_unit) * axis_unit - v
        self.center = pivot + v_reflected

        # Update group's angle
        axis_angle = np.degrees(np.arctan2(axis_unit[1], axis_unit[0]))
        self._angle = 2 * axis_angle - self._angle

        # Delegate to elements
        for el in self.elements:
            el.flip(axis=axis, about_point=pivot)
        return self

    def scale(self, scale_factor, about_point=None) -> Self:
        # Resolve pivot
        if about_point is None:
            pivot = self.center
        elif isinstance(about_point, OpticalElement):
            pivot = about_point.center
        else:
            pivot = np.asarray(about_point, float)

        # Update group's size
        self._size *= scale_factor

        # Update group's center if scaling about another point
        if pivot is not None:
            relative_vector = self.center - pivot
            self.center = (scale_factor * relative_vector) + pivot

        # Delegate to elements
        for el in self.elements:
            el.scale(scale_factor, about_point=pivot)
        return self

    def next_to(self, other, direction=RIGHT, buff=0.0) -> Self:
        target_point = other.get_edge(direction)
        my_anchor = self.get_edge(-np.array(direction))
        shift_vec = target_point - my_anchor + np.array(direction) * buff

        # Update group center
        self.center = self.center + shift_vec

        # Apply to elements
        for el in self.elements:
            el.shift(shift_vec)
        return self


# helper functions
def get_axis_direction(e1: OpticalElement, e2: OpticalElement) -> Vector:
    """Returns the unit vector from element 1 to element 2

    Parameters
    ----------
    e1 : OpticalElement
        Starting element to determine the axis direction

    e2 : OpticalElement
        Ending element to determine the axis direction

    Returns
    -------
    Vector
        unit vector pointing from ``e1`` to ``e2``
    """
    vec = e2.center - e1.center
    return vec / np.linalg.norm(vec)


def get_normal_direction(e1: OpticalElement, e2: OpticalElement) -> Vector:
    """Returns the unit vector perpendicular to the direction from ``e1`` to ``e2``.

    Parameters
    ----------
    e1 : OpticalElement
        Starting element to determine the normal direction.
    e2 : OpticalElement
        Ending element to determine the normal direction.

    Returns
    -------
    Vector
        Unit vector obtained by rotating the axis direction by +90°
        (counter clockwise) in the 2D plane.
    """
    # axis direction (unit vector) from e1 to e2

    u = get_axis_direction(e1, e2)

    # rotate by +90°: (x, y) → (‑y, x)
    n = np.array([-u[1], u[0]])

    # ensure unit length (mostly redundant)
    return n / np.linalg.norm(n)


def get_normal_vector(vec: VectorLike) -> Vector:
    """Returns a unit vector perpendicular to ``vec``

    Parameters
    ----------
    vec : ArrayLike
        Input vector, 2 elements (x, y).

    Returns
    -------
    Vector
        Unit vector obtained by rotating ``vec`` direction by +90° (counter clockwise)
        in the 2D plane.
    """
    vec = np.asarray(vec, dtype=float)
    n = np.array([-vec[1], vec[0]])
    return n / np.linalg.norm(n)
