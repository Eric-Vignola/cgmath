"""composite_sprite imports its numba kernel on its first call, not at
each: the draws call it for every face, edge or point."""

import builtins
import unittest
from unittest import mock

import numpy as np
from cgmath.geometry.utils import composite_sprite
from cgmath.geometry.utils import main as utils_main


class TestCompositeSpriteImport(unittest.TestCase):
    def test_kernel_imported_once(self):
        """composite_sprite imports its kernel on the first call, not at each:
        with PySide loaded, every import statement goes through shiboken"""
        buffer = np.zeros((8, 8, 3), np.uint8)
        sprite = np.full((2, 2), 255, np.uint8)
        composite_sprite(sprite, buffer, None, (1, 1), (1, 2, 3))
        self.assertIsNotNone(utils_main._composite_sprite_kernel)

        imported = []
        real     = builtins.__import__

        def spy(name, *args, **kwargs):
            imported.append(name)
            return real(name, *args, **kwargs)

        with mock.patch.object(builtins, "__import__", spy):
            for _ in range(3):
                composite_sprite(sprite, buffer, None, (1, 1), (1, 2, 3))
        self.assertEqual([n for n in imported if "_rasterize" in n], [])


if __name__ == "__main__":
    unittest.main()
