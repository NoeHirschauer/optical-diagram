========
Releases
========

.. currentmodule:: optical_diagram

.. contents:: All Releases
   :depth: 2
   :local:


-------------
Version 0.6.2
-------------
- Rolled back the renaming of private implementation classes in the private modules to have a leading underscore. The public API is unchanged, but the internal implementation classes in the private modules are now named without a leading underscore. For example, the public `Fiber` class is still re-exported at the top level of the package, while the internal implementation class in `_fiber.py` is now named `Fiber` instead of `_Fiber`. The private modules `__all__` lists have been emptied to avoid confusion.

-----------------
Previous Releases
-----------------

Version 0.6.1
-------------
- Previous `optical_diagram.typing` module has been renamed to `optical_diagram.typings` to avoid confusion with the built-in `typing` module.
- Added `Aperture` class for modeling apertures in the optical diagram which has lead to a lot of under-the-hood implementation changes for `RayTracedBeam` which may prove useful for more complex elements in the future.

Version 0.6.0
-------------
- Added `typing` module for type hints of positions and vectors.
- Clarified the names of the classes to avoid confusion between the publicly re-exported classes at the top level of the package and the internal classes in the private modules. All public classes are now re-exported at the top level of the package without the leading underscore, while the internal implementation classes in the private modules have been renamed to have a leading underscore. For example, the public `Fiber` class is now re-exported at the top level of the package, while the internal implementation class in `_fiber.py` is now named `_Fiber`.

Version 0.5.1
-------------
- Added `Circle` class for drawing circles in the optical diagram.
- Updated the elements included in the documentation.

Version 0.5.0
-------------
- Cleaned up the public and private API of the package. All physics-related methods are now private, and the public API is focused on creating and manipulating optical elements and beams.

Version 0.4.3
-------------

- Moved to a src layout for the project to make it easier to install and use as a package.
- Updated the documentation to reflect the new src layout and added instructions for installing the package.
- Added project scripts for the documentation and for running tests, compatible with `uv run ...`

Version 0.4.2
-------------

- fixed the color property of `Point` and changed the color logic of fibers to ensure
  that the color of the `Fiber` is properly reflected in the end `Points`

Version 0.4.1
--------------

- Fixed the anchor point of `FiberSplitter` for move_to such that it uses its input point.
- Changed the coordinate system of `OpticalTable` such that it is centered. This breaks backwards compatibility, but I am alone on this project, so I can do that. 
- Updated the examples to reflect the changes to `OpticalTable`.
- Added display tests for `FiberSplitter`.
- Added show_labels method for debugging in `FiberSplitter` and `FiberCoupler`.

Version 0.4.0
-------------

- Added `FiberCoupler` class for modeling 2x2 fiber couplers.
- Improved documentation and examples for `FiberSplitter`.
- Better logic of `FiberSplitter` properties and methods to avoid code duplication and improve maintainability.

Version 0.3.0
-------------

- Added `Group` class for grouping multiple optical elements together. Transforms applied to the group affect all contained elements.
- Added `FiberSplitter` modelling a 1x2 fiber splitter.

Version 0.2.0
-------------

- Split the module `optical_diagram` into a package with submodules for different types of optical elements (lenses, mirrors, fibers, beams).
- Updated documentation to reflect the new structure and added an example of how to use the `BeamSplitter` & `Fiber`.
- Added tests for base classes, lenses & mirrors to make sure that the ray tracing logic is correct and that the properties of the optical elements are properly calculated.

Version 0.1.0
-------------
- Initial release with basic classes for optical elements (lenses, mirrors) and ray tracing functionality.