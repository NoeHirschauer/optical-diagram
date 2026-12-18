"""Typing utilities for the library."""

import numpy as np
from numpy.typing import ArrayLike

type Position = np.ndarray[tuple[int], np.dtype[np.float64]]
"""A position in 2D space, array with shape ``(2,)`` and dtype `float`."""

type PositionLike = ArrayLike
"""A Position-like object, can be converted to a `Position` by calling `numpy.asarray`.

Includes any object that can be converted to a numpy array, such as lists, tuples, or
other arrays. The only requirement is that the resulting array must have shape ``(2,)``
"""

type Vector = np.ndarray[tuple[int], np.dtype[np.float64]]
"""Type alias for a vector in 2D space, array with shape ``(2,)`` and dtype `float`."""

type VectorLike = ArrayLike
"""A Vector-like object, can be converted to a `Vector` by calling `numpy.asarray`.

Includes any object that can be converted to a numpy array, such as lists, tuples, or
other arrays. The only requirement is that the resulting array must have shape ``(2,)``
"""
