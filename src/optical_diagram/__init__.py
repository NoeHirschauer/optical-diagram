"""
``optical_diagram``
===================


This package provides a set of classes and functions to create optical diagrams.
They are all available in the ``optical_diagram`` namespace, but this documentation
is organized into sections for clarity.


Base Classes
------------

To create a new optical element, you can inherit from the base classes. They are
documented here for reference as they implement a lot of the core functionality of the
package::

    OpticalElement
    OpticalSystem

Directions and coordinate system
--------------------------------

Helper constants for directions and positions in the 2D plane::

    RIGHT
    LEFT
    UP
    DOWN
    UR
    UL
    DR
    DL
    ORIGIN


Lenses & Refractive Elements
----------------------------

Classes implementing lenses and other refractive elements. They are all subclasses of
a common base class ``Lens`` which implements the basic functionality of a lens::

    ConvergingLens
    DivergingLens


Mirrors & Reflective Elements
-----------------------------

Classes implementing mirrors and other reflective elements. They are all subclasses of
a common base class ``Mirror`` which implements the basic functionality of a mirror::

    PlaneMirror
    ConcaveMirror
    ConvexMirror
    BeamSplitter


Fibers & Waveguides
--------------------

Classes implementing optical fibers, waveguides and related integrated optics components::

    Fiber
    FiberSplitter
    FiberCoupler


Beams & Ray Tracing
-------------------

Classes implementing beam-tracing utilities::

    ApertureStop
    SimpleBeam
    DivergingBeam
    RayTracedBeam


Annotations & Labels
--------------------

Tools to annotate the optical diagram with labels, arrows, and other visual elements::

    OpticalAxis
    Plane
    Circle
    Point
    Label
    Rectangle
    SurroundingRectangle


Optical Table (figure container)
--------------------------------

Base class to create a figure with an optical table and associated elements::

    OpticalTable


Helpers & Utilities
-------------------

Other utility classes and functions to manage multiple optical elements or perform common
operations::

    Group
    get_axis_direction
    get_normal_direction
    get_normal_vector

"""

import importlib.metadata as _importlib_metadata

__version__ = _importlib_metadata.version("optical_diagram")


from ._base import (
    _RIGHT as RIGHT,
    _LEFT as LEFT,
    _UP as UP,
    _DOWN as DOWN,
    _UR as UR,
    _UL as UL,
    _DR as DR,
    _DL as DL,
    _ORIGIN as ORIGIN,
    _OpticalElement as OpticalElement,
    _OpticalSystem as OpticalSystem,
    _Group as Group,
    _get_axis_direction as get_axis_direction,
    _get_normal_direction as get_normal_direction,
    _get_normal_vector as get_normal_vector,
)
from ._mirrors import (
    _PlaneMirror as PlaneMirror,
    _ConcaveMirror as ConcaveMirror,
    _ConvexMirror as ConvexMirror,
    _BeamSplitter as BeamSplitter,
)
from ._lenses import (
    _ConvergingLens as ConvergingLens,
    _DivergingLens as DivergingLens,
)
from ._beams import (
    _SimpleBeam as SimpleBeam,
    _DivergingBeam as DivergingBeam,
    _RayTracedBeam as RayTracedBeam,
)
from ._annotations import (
    _Plane as Plane,
    _ApertureStop as ApertureStop,
    _Circle as Circle,
    _Point as Point,
    _OpticalAxis as OpticalAxis,
    _Label as Label,
    _Rectangle as Rectangle,
    _SurroundingRectangle as SurroundingRectangle,
)
from ._fiber import (
    _Fiber as Fiber,
    _FiberSplitter as FiberSplitter,
    _FiberCoupler as FiberCoupler,
)
from ._table import _OpticalTable as OpticalTable

__all__: list[str] = [  # noqa: RUF022
    # Directions
    "RIGHT",
    "LEFT",
    "UP",
    "DOWN",
    "UR",
    "UL",
    "DR",
    "DL",
    "ORIGIN",
    # Base classes
    "OpticalElement",
    "OpticalSystem",
    # Mirrors
    "PlaneMirror",
    "ConcaveMirror",
    "ConvexMirror",
    "BeamSplitter",
    # Lenses
    "ConvergingLens",
    "DivergingLens",
    # Annotations
    "Plane",
    "Circle",
    "Point",
    "OpticalAxis",
    "Label",
    "Rectangle",
    "SurroundingRectangle",
    # Fiber components
    "Fiber",
    "FiberSplitter",
    "FiberCoupler",
    # Beams
    "ApertureStop",
    "SimpleBeam",
    "DivergingBeam",
    "RayTracedBeam",
    # Table
    "OpticalTable",
    # Utilities
    "Group",
    "get_axis_direction",
    "get_normal_direction",
    "get_normal_vector",
]
