"""Euler filtering and rotate order changes, checked against Maya.

test_assets/maya_euler.npz holds what Maya 2025 did, recorded by
tools/make_maya_euler_fixture.py (its docstring lists every array). Nothing
here needs Maya.
"""
import os
import unittest

import numpy as np
from cgmath.transforms import XYZ, euler_filter, euler_reorder, euler_to_matrix
from cgmath.transforms._numba._euler import MAYA_EA

FIXTURE = os.path.join(os.path.dirname(__file__), "test_assets", "maya_euler.npz")

# degrees. cgmath and Maya agree to 5.1e-14 on the filtered keys and to
# 3.2e-13 on the reordered rotates, in python 3.11 and in mayapy alike; a
# wrong pick between two solutions is off by whole degrees
TOLERANCE = 1e-11


def load_fixture():
    with np.load(FIXTURE) as data:
        return {key: data[key] for key in data.files}


def maya_rotate_order_change(rotate, from_order, to_order):
    """The rotate Maya's ``xform -rotateOrder <order> -preserve`` leaves, in
    degrees, one row per rotate: the rule the coming set_rotate_order is to
    follow.

    Take euler_reorder's solution with every angle in [-180, 180) (+180
    becomes -180), and the other solution of the same rotation: the first
    and last axes the new order applies turned by 180, the middle one
    reflected (180 - angle), not wrapped, so its angles can pass 180. Keep
    whichever has the smaller sum of absolute angles; on a tie, the first.

    Maya follows it on all 2550 joints of the fixture, the other solution
    winning on 157, except that where it ends on an angle of exactly 180 it
    writes +180 or -180 as its own arithmetic falls (145 and 82 times), so
    on 83 joints this rule's -180 is Maya's +180. Compare with
    ``angle_error``.
    """
    rotate   = np.asarray(rotate, dtype=float)
    to_order = np.asarray(to_order)
    rows     = np.arange(len(rotate))
    first, middle, last = MAYA_EA[to_order].T

    standard = np.degrees(euler_reorder(np.radians(rotate), from_order, to_order))
    standard = (standard + 180.0) % 360.0 - 180.0

    other = standard.copy()
    other[rows, first] += 180.0
    other[rows, last]  += 180.0
    other[rows, middle] = 180.0 - standard[rows, middle]

    shorter = np.abs(other).sum(axis=1) < np.abs(standard).sum(axis=1)
    return np.where(shorter[:, None], other, standard)


def angle_error(a, b):
    """|a - b| per angle, where +180 and -180 are the same angle."""
    a, b = np.asarray(a), np.asarray(b)
    error = np.abs(a - b)
    half  = np.isclose(np.abs(a), 180.0, rtol=0.0, atol=1e-9)
    half &= np.isclose(np.abs(b), 180.0, rtol=0.0, atol=1e-9)
    return np.where(half, np.abs(np.abs(a) - np.abs(b)), error)


class TestEulerFilterMaya(unittest.TestCase):
    """
    euler_filter against Maya 2025's ``filterCurve -filter euler`` on the rx,
    ry and rz curves of a transform, in every rotate order: a smooth rotation
    decomposed at 8, 25, 60 and 110 degrees a frame, a curve with whole turns
    and flips, one with the middle axis near 90 and one starting far outside
    -180..180 (42 curves); 150 two-key pairs where summing the axes and
    squaring them pick a different solution; 30 two-key pairs with the
    middle axis at 90, 6 of them exact ties (Maya keeps the key) and 24 near
    ties (the other solution 10 to 40 degrees shorter, and Maya takes it).
    Maya moves 1458 of the 2232 keys, on 139 of the 222 curves.
    """

    @classmethod
    def setUpClass(cls):
        data       = load_fixture()
        cls.names  = data["filter_name"]
        cls.orders = data["filter_order"]
        cls.start  = data["filter_start"]
        cls.keys   = data["filter_keys"]
        cls.maya   = data["filter_maya"]

    def curves(self, length):
        """(frames, curves, 3) keys and Maya's keys of every curve that long,
        and the curves' indices"""
        picked = np.flatnonzero(np.diff(self.start) == length)
        rows   = self.start[picked][:, None] + np.arange(length)
        keys   = self.keys[rows].transpose(1, 0, 2)
        maya   = self.maya[rows].transpose(1, 0, 2)
        return keys, maya, picked

    def test_every_key_is_mayas(self):
        lengths = np.unique(np.diff(self.start))
        self.assertEqual(lengths.tolist(), [2, 24, 48])
        for length in lengths:
            keys, maya, picked = self.curves(length)
            ours  = np.degrees(euler_filter(np.radians(keys), self.orders[picked]))
            error = np.abs(ours - maya).max(axis=(0, 2))
            bad   = self.names[picked][error > TOLERANCE]
            self.assertEqual(bad.tolist(), [], f"worst {error.max():.3g} degrees")

    def test_maya_keeps_the_first_key(self):
        first = self.start[:-1]
        self.assertTrue(np.allclose(self.maya[first], self.keys[first], rtol=0.0, atol=TOLERANCE))

    def test_maya_sums_the_axes(self):
        # on every pair, the squared distance would take the other solution:
        # Maya sums the axes, as euler_filter does
        keys, maya, picked = self.curves(2)
        pairs    = np.char.find(self.names[picked], "_pair") >= 0
        previous = keys[0, pairs]
        current  = keys[1, pairs]
        rows     = np.arange(len(current))
        first, middle, last = MAYA_EA[self.orders[picked][pairs]].T

        other = current.copy()
        other[rows, first] += 180.0
        other[rows, last]  += 180.0
        other[rows, middle] = 180.0 - current[rows, middle]

        candidates = np.stack((current, other))
        candidates += 360.0 * np.round((previous - candidates) / 360.0)
        squared    = ((candidates - previous) ** 2).sum(axis=-1)
        by_squares = candidates[squared.argmin(axis=0), rows]

        self.assertEqual(int(pairs.sum()), 150)
        self.assertTrue((np.abs(by_squares - maya[1, pairs]).max(axis=1) > 1.0).all())


def rotation_between(a, b, order):
    """The angle, in radians, of the rotation from euler angles ``a`` to
    ``b`` (radians, rows), read off the chord between their matrices"""
    chord = np.linalg.norm(euler_to_matrix(a, order) - euler_to_matrix(b, order), axis=(-2, -1))
    return 2.0 * np.arcsin(np.minimum(1.0, chord / (2.0 * np.sqrt(2.0))))


class TestEulerFilterMayaEdges(unittest.TestCase):
    """
    euler_filter against Maya 2025's ``filterCurve -filter euler`` where its
    choice is close, keyed in radians through the API: per rotate order, 63
    pairs with an axis an odd number of half turns from the key before,
    exactly and one ulp either side; 20 pairs with the middle axis at the
    same pole on both keys (90, -90, 270, -270); 8 with the key before
    2.5e-7 to 1e-5 radians from 90 and the key at 90; 6 with the key before
    at the pole or 5e-7 from it and the key 1, 5 or 20 degrees off it; two
    40-key curves that stay at the gimbal from key 10 to key 24, their outer
    axes trading there without turning the rotation (hold) or moving freely
    (slide); 4 curves of 13 keys 1e-9 to 9e-7 radians from 90 or -90, the
    first at it or 1.3e-7 from it, their outer axes jumping back and forth
    10 to 40 degrees (hair); and 32 pairs with the key before at 90 or -90
    or 5e-7 from it and the key 3e-6 to 1e-4 from it, which Maya's share
    turns by 2.7e-6 radians or more (large) or by 3e-7 to 1e-6 (small)
    (beyond). 810 curves, 2340 keys.
    """

    # radians: Maya's key is the key it was given, as a rotation, within this
    POSE = 1e-11

    # radians: the most euler_filter turns a key, after one within 1e-6
    # radians of the gimbal. Maya's share turns no key here by between 1.5e-6
    # and 2.5e-6, where rounding could leave a key either side of it
    BOUND = 2e-6

    @classmethod
    def setUpClass(cls):
        data       = load_fixture()
        cls.names  = data["edge_name"]
        cls.orders = data["edge_order"]
        cls.start  = data["edge_start"]
        cls.keys   = data["edge_keys"]
        cls.maya   = data["edge_maya"]

    def curves(self, kind):
        """(keys, Maya's keys, rotate order, name) of every curve whose kind
        starts with ``kind``"""
        for c, name in enumerate(self.names):
            if name.split("_", 1)[1].startswith(kind):
                rows = slice(self.start[c], self.start[c + 1])
                yield self.keys[rows], self.maya[rows], int(self.orders[c]), name

    def assertMayas(self, kind, count):
        found = 0
        for keys, maya, order, name in self.curves(kind):
            ours  = euler_filter(keys, order)
            error = np.degrees(np.abs(ours - maya)).max()
            self.assertLess(error, TOLERANCE, name)
            self.assertLess(rotation_between(keys, maya, order).max(), self.POSE, name)
            found += 1
        self.assertEqual(found, count)

    def test_a_half_turn_takes_the_turn_nearer_the_key(self):
        self.assertMayas("half", 378)

        # on an exact half Maya adds the whole turns nearer zero: 1.5 turns
        # away takes 1, where rounding half to even would take 2
        turn = 2.0 * np.pi
        for keys, maya, order, name in self.curves("half"):
            if not name.endswith("ulp+0"):
                continue
            axis  = int(np.flatnonzero(keys[1])[0])
            half  = (keys[0, axis] - keys[1, axis]) / turn
            added = (maya[1, axis] - keys[1, axis]) / turn
            self.assertEqual(round(added), np.trunc(half), name)

    def test_maya_shares_the_outer_axes_at_the_gimbal(self):
        # the key before at the pole: Maya moves the outer axes from it by
        # half of what the angle they hold moved each, the same rotation
        self.assertMayas("share", 120)

        # within 1e-6 radians of it too; past that, the nearest solution
        for keys, maya, order, name in self.curves("near"):
            ours = euler_filter(keys, order)
            self.assertLess(np.degrees(np.abs(ours - maya)).max(), TOLERANCE, name)
            self.assertLess(rotation_between(keys, maya, order).max(), self.POSE, name)

    def test_maya_turns_a_key_off_the_gimbal(self):
        # the key before at the gimbal and the key off it: Maya's share turns
        # the key's rotation, by 0.11 to 20 degrees here; euler_filter keeps
        # the key's rotation, its nearest solution
        found = 0
        for keys, maya, order, name in self.curves("turned"):
            ours = euler_filter(keys, order)
            self.assertGreater(rotation_between(keys[1], maya[1], order), 1e-3, name)
            self.assertLess(rotation_between(keys, ours, order).max(), self.POSE, name)
            found += 1
        self.assertEqual(found, 36)

    def test_a_curve_through_the_gimbal(self):
        # Maya's keys hold their rotation up to key 25, the first off the
        # gimbal, which its share turns: euler_filter is Maya's up to there,
        # and keeps every key's rotation
        found = 0
        for kind in ("hold", "slide"):
            for keys, maya, order, name in self.curves(kind):
                ours  = euler_filter(keys, order)
                moved = rotation_between(keys, maya, order) > self.POSE
                self.assertEqual(np.flatnonzero(moved).tolist()[:1], [25], name)
                self.assertLess(np.degrees(np.abs(ours[:25] - maya[:25])).max(), TOLERANCE, name)
                self.assertLess(rotation_between(keys, ours, order).max(), self.POSE, name)
                found += 1
        self.assertEqual(found, 12)

    def test_keys_a_hair_off_the_gimbal_are_mayas(self):
        # every key within 1e-6 radians of the pole: Maya shares each one,
        # which takes back the jumps of the outer axes and turns the key by
        # 1.8e-10 to 6.1e-7 radians here. euler_filter gives Maya's keys
        found = 0
        for keys, maya, order, name in self.curves("hair"):
            ours   = euler_filter(keys, order)
            turned = rotation_between(keys, ours, order)
            self.assertLess(np.degrees(np.abs(ours - maya)).max(), TOLERANCE, name)
            self.assertLess(turned.max(), self.BOUND, name)
            self.assertGreater(turned[1:].min(), self.POSE, name)
            found += 1
        self.assertEqual(found, 24)

    def test_a_key_past_the_gimbal_band(self):
        # the key before at the gimbal, the key 3e-6 to 1e-4 radians off it.
        # where Maya's share turns the key by more than the bound (large),
        # euler_filter keeps the key's rotation; where by less (small), it
        # gives Maya's key
        found = {"large": 0, "small": 0}
        for keys, maya, order, name in self.curves("beyond"):
            ours   = euler_filter(keys, order)
            turned = rotation_between(keys[1], maya[1], order)
            move   = name.rsplit("_", 1)[1]
            if move == "large":
                self.assertGreater(turned, self.BOUND, name)
                self.assertLess(rotation_between(keys, ours, order).max(), self.POSE, name)
            else:
                self.assertLess(turned, self.BOUND, name)
                self.assertLess(np.degrees(np.abs(ours - maya)).max(), TOLERANCE, name)
            found[move] += 1
        self.assertEqual(found, {"large": 96, "small": 96})

    def test_every_key_maya_keeps_is_mayas(self):
        # one step at a time, from Maya's own key before: wherever Maya's key
        # is the rotation it was given, within the bound, euler_filter's step
        # gives it
        steps = 0
        for c in range(len(self.names)):
            rows   = slice(self.start[c], self.start[c + 1])
            keys   = self.keys[rows]
            maya   = self.maya[rows]
            order  = int(self.orders[c])
            turned = rotation_between(keys[1:], maya[1:], order)
            kept   = turned <= self.BOUND
            step   = euler_filter(np.stack((maya[:-1], keys[1:])), order)[1]
            error  = np.degrees(np.abs(step - maya[1:])).max(axis=-1)
            self.assertFalse(((turned > 1.5e-6) & (turned < 2.5e-6)).any(), self.names[c])
            self.assertLess(error[kept].max(initial=0.0), TOLERANCE, self.names[c])
            steps += int(kept.sum())
        self.assertEqual(steps, 2340 - 810 - 48 - 96)


class TestRotateOrderChangeMaya(unittest.TestCase):
    """
    Rotate order changes against Maya 2025's ``xform -rotateOrder <order>
    -preserve`` on a joint with a joint orient: 85 rotations through all 30
    pairs of rotate orders, 2550 joints. 40 rotations are random or picked
    by hand; the other 45 are zero, single axes at +-90, +-180 and 720, one
    axis at +-90, 1e-7 either side of it or +-180 with the others not zero,
    every axis at 180, every axis at -180, (180, -180, 90), and two +-720
    spins.
    """

    @classmethod
    def setUpClass(cls):
        data             = load_fixture()
        cls.rotate       = data["reorder_rotate"]
        cls.from_order   = data["reorder_from"]
        cls.to_order     = data["reorder_to"]
        cls.joint_orient = data["reorder_joint_orient"]
        cls.maya         = data["reorder_maya"]
        cls.orient_after = data["reorder_joint_orient_after"]
        cls.world_before = data["reorder_world_before"]
        cls.world_change = data["reorder_world_change"]

        # the 120 joints near gimbal: the middle axis of the order they
        # start in is 1e-7 from +-90. an angle 1e-7 from 90 on another axis
        # (240 more joints) does not trouble Maya: 7.8e-16 at most
        rows            = np.arange(len(cls.rotate))
        middle          = cls.rotate[rows, MAYA_EA[cls.from_order][:, 1]]
        off             = np.abs(np.abs(middle) - 90.0)
        cls.near_gimbal = (off > 0.0) & (off < 1e-6)

        # the 8 of those whose new rotate lands 1e-7 from gimbal again, its
        # new middle axis 4.2e-8 or 9.1e-8 from 90
        middle    = cls.maya[rows, MAYA_EA[cls.to_order][:, 1]]
        cls.twice = cls.near_gimbal & (np.abs(np.abs(middle) - 90.0) < 1e-6)

    def test_mayas_rule(self):
        ours = maya_rotate_order_change(self.rotate, self.from_order, self.to_order)
        self.assertLess(angle_error(ours, self.maya).max(), TOLERANCE)

        # the other solution stays unwrapped, as in Maya
        self.assertGreater(self.maya.max(), 180.0)

    def test_maya_keeps_the_joint_orient_and_the_pose(self):
        self.assertTrue(np.array_equal(self.orient_after, self.joint_orient))

        # Maya's world matrix moves by up to 4.3e-9 through the change on the
        # 120 joints near gimbal, and by 3.7e-15 at most on the other 2430
        moved = np.abs(self.world_change).max(axis=(1, 2))
        self.assertEqual(int(self.near_gimbal.sum()), 120)
        self.assertLess(moved[self.near_gimbal].max(), 1e-8)
        self.assertLess(moved[~self.near_gimbal].max(), 1e-14)

    def test_cgmath_poses_are_mayas(self):
        # a joint's world matrix is its rotate, then its joint orient (xyz)
        orient = euler_to_matrix(np.radians(self.joint_orient), XYZ)
        before = euler_to_matrix(np.radians(self.rotate), self.from_order) @ orient
        after  = euler_to_matrix(np.radians(self.maya), self.to_order) @ orient
        self.assertLess(np.abs(before - self.world_before).max(), 1e-14)

        # Maya's new rotate holds the old pose to 3.8e-15, except on the 8
        # joints that start and end 1e-7 from gimbal: the decomposition
        # loses digits there, up to 3.1e-9 (on 6 of the 8), in Maya and in
        # euler_reorder alike
        moved = np.abs(after - self.world_before).max(axis=(1, 2))
        self.assertEqual(int(self.twice.sum()), 8)
        self.assertLess(moved[self.twice].max(), 1e-8)
        self.assertLess(moved[~self.twice].max(), 1e-14)


if __name__ == "__main__":
    unittest.main()
