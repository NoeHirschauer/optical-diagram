"""Typing utilities for the optical diagram package."""

from typing import Literal

import numpy as np

type Position = np.ndarray[tuple[Literal[2],], np.dtype[np.float64]]
"""A position in 2D space, array with shape ``(2,)`` and dtype `float`."""

type PositionLike = np.ArrayLike
"""A Position-like object, can be converted to a `Position` by calling `numpy.asarray`.

Includes any object that can be converted to a numpy array, such as lists, tuples, or 
other arrays. The only requirement is that the resulting array must have shape ``(2,)``
"""

type Vector = np.ndarray[tuple[Literal[2],], np.dtype[np.float64]]
"""Type alias for a vector in 2D space, array with shape ``(2,)`` and dtype `float`."""

type VectorLike = np.ArrayLike
"""A Vector-like object, can be converted to a `Vector` by calling `numpy.asarray`.

Includes any object that can be converted to a numpy array, such as lists, tuples, or 
other arrays. The only requirement is that the resulting array must have shape ``(2,)``
"""
