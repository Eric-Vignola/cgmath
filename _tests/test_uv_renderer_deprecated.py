"""UVData.renderer and RenderMethod are deprecated: cgmath 4.1 removes them.
The draws use OpenCV's pixel rules in numba and need neither cv2 nor
scikit-image.

* Setting or reading renderer, and looking RenderMethod up (an attribute of
  cgmath.geometry.mesh or a from-import), each issue one DeprecationWarning at
  the line that did it, and still work as before: SKIMAGE draws with
  scikit-image until 4.1.
* Code that leaves them alone sees no warning of theirs: importing cgmath, the
  default draws (antialiased and thick too), buffer_from_file, render.scene's
  wireframe bake, and a UVData's copies, pickles, comparisons and dicts.
"""

import copy
import inspect
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
from cgmath.geometry import mesh as mesh_module
from cgmath.geometry.mesh import Image, skimage, UVData
from cgmath.render.scene import _bake_wireframe

RENDERER_MESSAGE = (
    "UVData.renderer is deprecated and will be removed in cgmath 4.1; the draws use "
    "OpenCV's pixel rules in numba and need neither cv2 nor scikit-image"
)
RENDER_METHOD_MESSAGE = (
    "RenderMethod is deprecated and will be removed in cgmath 4.1, with UVData.renderer; "
    "the draws use OpenCV's pixel rules in numba and need neither cv2 nor scikit-image"
)


def _triangle() -> UVData:
    """a UVData of one triangle"""
    return UVData(points=np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]), counts=np.array([3], dtype=np.int32), indices=np.arange(3, dtype=np.int32))


def _deprecations(caught) -> list:
    """the warnings among ``caught`` that are renderer's or RenderMethod's"""
    return [w for w in caught if issubclass(w.category, DeprecationWarning) and "cgmath 4.1" in str(w.message)]


def _next_line() -> int:
    """the line after the caller's"""
    return inspect.currentframe().f_back.f_lineno + 1


class TestTheyWarn(unittest.TestCase):
    """each use warns once, at its own line, and works as before"""

    def _check(self, caught, line, message):
        found = _deprecations(caught)
        self.assertEqual(len(found), 1, [str(w.message) for w in caught])
        self.assertIs(found[0].category, DeprecationWarning)
        self.assertEqual(str(found[0].message), message)
        self.assertEqual(os.path.normcase(found[0].filename), os.path.normcase(__file__))
        self.assertEqual(found[0].lineno, line)

    def test_setting_the_renderer(self):
        uv = _triangle()
        for value in ("cv2", mesh_module._RenderMethod.CV2):
            with self.subTest(value=value):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    line = _next_line()
                    uv.renderer = value
                self._check(caught, line, RENDERER_MESSAGE)
                self.assertIs(uv._render_method, mesh_module._RenderMethod.CV2)

    def test_setattr(self):
        uv = _triangle()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            line = _next_line()
            setattr(uv, "renderer", "cv2")
        self._check(caught, line, RENDERER_MESSAGE)

    def test_reading_the_renderer(self):
        uv = _triangle()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            line = _next_line()
            value = uv.renderer
        self._check(caught, line, RENDERER_MESSAGE)
        self.assertIs(value, mesh_module._RenderMethod.CV2)
        self.assertEqual(repr(value), "<RenderMethod.CV2: 'cv2'>")

    def test_render_method_as_an_attribute(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            line = _next_line()
            method = mesh_module.RenderMethod
        self._check(caught, line, RENDER_METHOD_MESSAGE)
        self.assertIs(method, mesh_module._RenderMethod)
        self.assertEqual([m.value for m in method], ["cv2", "skimage"])

    def test_render_method_imported(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            line = _next_line()
            from cgmath.geometry.mesh import RenderMethod
        self._check(caught, line, RENDER_METHOD_MESSAGE)
        self.assertIs(RenderMethod, mesh_module._RenderMethod)

    def test_other_names_still_raise(self):
        with self.assertRaises(AttributeError):
            mesh_module.RenderMethods  # noqa: B018

    def test_it_still_works(self):
        """until 4.1: a bad value raises ValueError, SKIMAGE without
        scikit-image RuntimeError; SKIMAGE is kept, and a copy draws with CV2"""
        uv = _triangle()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            with self.assertRaises(ValueError):
                uv.renderer = "opengl"
            with mock.patch.object(mesh_module, "skimage", None), self.assertRaises(RuntimeError):
                uv.renderer = "skimage"
            self.assertIs(uv.renderer, mesh_module._RenderMethod.CV2)
            if skimage is not None:
                uv.renderer = "skimage"
                self.assertIs(uv.renderer, mesh_module._RenderMethod.SKIMAGE)
                self.assertIs(uv.copy()._render_method, mesh_module._RenderMethod.CV2)

    @unittest.skipIf(skimage is None, "needs scikit-image")
    def test_skimage_still_draws(self):
        """the skimage renderer draws with scikit-image until 4.1"""
        uv            = _triangle()
        uv.resolution = 64
        with self.assertWarns(DeprecationWarning):
            uv.renderer = "skimage"
        draw = mesh_module.skimage.draw
        with mock.patch.object(draw, "polygon", wraps=draw.polygon) as polygon:
            uv.draw_faces()
        self.assertGreater(polygon.call_count, 0)
        self.assertGreater(int(uv.pixel_counts.sum()), 0)


class TestTheRestIsSilent(unittest.TestCase):
    """code that leaves renderer and RenderMethod alone sees no warning of
    theirs"""

    def _silent(self, function):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            function()
        self.assertEqual([str(w.message) for w in _deprecations(caught)], [])

    def test_draws(self):
        def draw():
            uv            = _triangle()
            uv.resolution = 64
            for antialias in (False, True):
                uv.antialias = antialias
                uv.draw_faces()
                uv.draw_edges()
                uv.draw_edges(thickness=3)
                uv.draw_points(radius=3)
                uv.draw_mask()
                uv.draw_mask(contour=True)
                self.assertGreater(int(uv.pixel_counts.sum()), 0)

        self._silent(draw)

    @unittest.skipIf(Image is None, "needs PIL")
    def test_buffer_from_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "image.png")
            Image.fromarray(np.full((8, 12, 3), 100, dtype=np.uint8)).save(path)
            uv = _triangle()
            self._silent(lambda: uv.buffer_from_file(path))
        self.assertEqual(uv.buffer.shape, (8, 12, 3))

    def test_wireframe_bake(self):
        """render.scene's wireframe: antialiased edges, of thickness 1 and 2"""
        uv            = _triangle()
        uv.resolution = 64
        for thickness in (1, 2):
            with self.subTest(thickness=thickness):
                self._silent(lambda: _bake_wireframe(uv, None, (0.5, 0.5, 0.5), (255, 0, 0), thickness))

    def test_copies_pickles_comparisons(self):
        uv = _triangle()

        def use():
            twin = uv.copy()
            copy.copy(uv)
            copy.deepcopy(uv)
            pickle.loads(pickle.dumps(uv))
            repr(uv)
            self.assertTrue(uv == twin)
            UVData.from_dict(uv.to_dict())

        self._silent(use)

    def test_imports(self):
        """a fresh interpreter, where the deprecation raises, imports cgmath,
        render.scene and every name of cgmath.geometry and its mesh module"""
        code = (
            "import json, sys, warnings\n"
            "sys.path[:] = json.loads(sys.argv[1])\n"
            "warnings.filterwarnings('error', message='.*cgmath 4.1', category=DeprecationWarning)\n"
            "import cgmath, cgmath.geometry, cgmath.render.scene\n"
            "from cgmath.geometry import *\n"
            "from cgmath.geometry.mesh import *\n"
            "assert 'RenderMethod' not in globals()\n"
        )
        child = subprocess.run(
            [sys.executable, "-c", code, json.dumps(sys.path)],
            capture_output = True,
            text           = True,
            timeout        = 600,
        )
        self.assertEqual(child.returncode, 0, child.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
