"""cgmath 4.1 removed UVData.renderer and RenderMethod, and with them the
scikit-image renderer: the draws use OpenCV's pixel rules in numba and need
neither cv2 nor scikit-image. A script that still uses them fails loudly, and
never draws some other way unawares:

* setting UVData.renderer raises AttributeError, Data's strict guard naming
  the names a UVData takes; reading it raises AttributeError;
* importing RenderMethod raises ImportError, and looking it up on the module
  AttributeError;
* nothing of them is left on the module or the class.
"""

import unittest

import numpy as np
from cgmath.geometry import mesh as mesh_module
from cgmath.geometry.mesh import UVData


def _triangle(**kwargs) -> UVData:
    """a UVData of one triangle, given kwargs besides its points"""
    return UVData(points=np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]), counts=np.array([3], dtype=np.int32), indices=np.arange(3, dtype=np.int32), **kwargs)


class TestOldScriptsFailLoudly(unittest.TestCase):
    def test_setting_the_renderer(self):
        for value in ("skimage", "cv2"):
            with self.subTest(value=value):
                uv = _triangle()
                with self.assertRaisesRegex(AttributeError, r"^'UVData' has no attribute 'renderer'; .*'resolution'"):
                    uv.renderer = value
                with self.assertRaisesRegex(AttributeError, r"^'UVData' has no attribute 'renderer'"):
                    setattr(uv, "renderer", value)
                self.assertNotIn("renderer", vars(uv))

    def test_reading_the_renderer(self):
        uv = _triangle()
        with self.assertRaisesRegex(AttributeError, "'renderer'"):
            uv.renderer  # noqa: B018
        self.assertFalse(hasattr(uv, "renderer"))

    def test_no_constructor_takes_it(self):
        with self.assertRaisesRegex(TypeError, r"unexpected keyword argument 'renderer'"):
            _triangle(renderer="skimage")

    def test_importing_render_method(self):
        with self.assertRaisesRegex(ImportError, "RenderMethod"):
            from cgmath.geometry.mesh import RenderMethod  # noqa: F401
        with self.assertRaisesRegex(ImportError, "RenderMethod"):
            from cgmath.geometry import RenderMethod  # noqa: F401, F811

    def test_render_method_as_an_attribute(self):
        with self.assertRaisesRegex(AttributeError, "RenderMethod"):
            mesh_module.RenderMethod  # noqa: B018

    def test_nothing_of_them_is_left(self):
        for name in ("RenderMethod", "_RenderMethod", "skimage"):
            with self.subTest(module_attribute=name):
                self.assertFalse(hasattr(mesh_module, name))
        for name in ("renderer", "_renderer", "_render_method"):
            with self.subTest(class_attribute=name):
                self.assertFalse(hasattr(UVData, name))
        self.assertNotIn("_renderer", UVData._STATE)
        with self.assertRaisesRegex(AttributeError, "_STATE"):
            _triangle()._renderer = "skimage"


if __name__ == "__main__":
    unittest.main()
