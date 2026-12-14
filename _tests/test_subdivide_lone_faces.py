"""MeshData.subdivide, sample and raycast on meshes where no two faces share
an edge, and on meshes holding a point no face holds.

A mesh's tables are as wide as it needs: ``e2f`` is one face wide where no
edge has two faces, and ``v2f`` and ``v2e`` hold no row for a point after the
last one a face holds. The Catmull-Clark kernels read two faces an edge and a
row a point, unchecked: subdivide_catmull_clark gives them the tables at that
size, so a lone face is subdivided as the same face is beside others, and
Python no longer crashes. ``v2f`` and ``v2e`` hold a row for each point up to
the last one a face holds, so a point no face holds before it (which a
Catmull-Clark pass makes of a point after the last) has its row too.
"""

import os
import subprocess
import sys
import unittest

import numpy as np
import cgmath
from cgmath.geometry import MeshData
from cgmath.geometry.utils.main import subdivide_catmull_clark

QUAD   = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [1.1, 1.0, 0.3], [0.0, 0.9, -0.1]]
QUAD2  = [[2.0, 0.0, 0.0], [3.0, 0.1, 0.2], [3.0, 1.0, 0.0], [2.1, 1.0, 0.1]]
TRI    = [[2.0, 0.0, 0.1], [3.0, 0.2, 0.0], [2.4, 1.0, 0.2]]
BOWTIE = [[2.0, 1.1, 0.0], [2.1, 2.0, 0.2], [1.2, 2.1, 0.1]]  # a quad with QUAD's third point

# no two faces share an edge
LONE = {
    "one quad":           (QUAD, [[0, 1, 2, 3]]),
    "one triangle":       (TRI, [[0, 1, 2]]),
    "two quads apart":    (QUAD + QUAD2, [[0, 1, 2, 3], [4, 5, 6, 7]]),
    "two quads a vertex": (QUAD + BOWTIE, [[0, 1, 2, 3], [2, 4, 5, 6]]),
    "quad and triangle":  (QUAD + TRI, [[0, 1, 2, 3], [4, 5, 6]]),
}

# two quads sharing an edge, far off
PAIR = ([[20.0, 0.0, 0.0], [21.0, 0.0, 0.1], [22.0, 0.0, 0.0], [20.0, 1.0, 0.1], [21.0, 1.0, 0.0], [22.0, 1.0, 0.2]],
        [[0, 1, 4, 3], [1, 2, 5, 4]])

CATMULL_CLARK = (
    ("catmull-clark", {}),
    ("catmull-clark", {"keep_borders": True}),
    ("catmull-clark", {"keep_edges": True}),
    ("catmull-clark-fit", {}),
)
PATCHES = ("bilinear", "bezier", "gregory")


def make(points, faces, hard=None) -> MeshData:
    mesh = MeshData(
        points  = np.asarray(points, dtype=np.float64),
        indices = np.concatenate([np.asarray(face, dtype=np.int32) for face in faces]),
        counts  = np.array([len(face) for face in faces], dtype=np.int32),
    )
    if hard is not None:
        mesh.hard_edges = hard
    return mesh


def beside_the_pair(points, faces, hard=None) -> MeshData:
    """the piece, then two quads sharing an edge, numbered after it: e2f two faces wide"""
    count = len(points)
    return make(list(points) + PAIR[0], list(faces) + [[count + v for v in face] for face in PAIR[1]], hard)


def subdivided(mesh: MeshData, steps: int, **options) -> MeshData:
    held = mesh.copy()
    held.subdivide(steps, **options)
    return held


def corners(mesh: MeshData, count: int) -> np.ndarray:
    """the points of the first ``count`` corners of the faces, in order"""
    return np.asarray(mesh.points)[np.asarray(mesh.indices)[:count]]


def queries(points) -> np.ndarray:
    rng    = np.random.default_rng(3)
    points = np.asarray(points, dtype=np.float64)
    return rng.uniform(points.min(axis=0) - 0.2, points.max(axis=0) + 0.2, size=(30, 3))


# every lone case, each call, in a process of its own: a read past a table
# kills the process, where it can not fail a test
CHILD = r"""
import numpy as np
from cgmath.geometry import MeshData

QUAD   = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [1.1, 1.0, 0.3], [0.0, 0.9, -0.1]]
QUAD2  = [[2.0, 0.0, 0.0], [3.0, 0.1, 0.2], [3.0, 1.0, 0.0], [2.1, 1.0, 0.1]]
TRI    = [[2.0, 0.0, 0.1], [3.0, 0.2, 0.0], [2.4, 1.0, 0.2]]
BOWTIE = [[2.0, 1.1, 0.0], [2.1, 2.0, 0.2], [1.2, 2.1, 0.1]]
LONE = [
    (QUAD, [[0, 1, 2, 3]]),
    (TRI, [[0, 1, 2]]),
    (QUAD + QUAD2, [[0, 1, 2, 3], [4, 5, 6, 7]]),
    (QUAD + BOWTIE, [[0, 1, 2, 3], [2, 4, 5, 6]]),
    (QUAD + TRI, [[0, 1, 2, 3], [4, 5, 6]]),
]

def make(points, faces):
    return MeshData(
        points  = np.asarray(points, dtype=np.float64),
        indices = np.concatenate([np.asarray(face, dtype=np.int32) for face in faces]),
        counts  = np.array([len(face) for face in faces], dtype=np.int32),
    )

meshes = []
for points, faces in LONE:
    hard = make(points, faces)
    hard.hard_edges = [faces[0][:2]]
    meshes.append((make(points, faces), ("bilinear", "bezier", "gregory")))
    meshes.append((hard, ("bilinear", "bezier", "gregory")))
    meshes.append((make(points + [[5.0, 5.0, 5.0]], faces), ("bilinear", "bezier", "gregory")))  # a point no face holds, last
    # and first
    meshes.append((make([[5.0, 5.0, 5.0]] + points, [[v + 1 for v in face] for face in faces]), ("bilinear", "bezier", "gregory")))
calls = [(m, o) for m in ("catmull-clark", "catmull-clark-fit") for o in ({}, {"keep_borders": True})]
calls += [("catmull-clark", {"keep_edges": True})]
rng = np.random.default_rng(1)
for mesh, patches in meshes:
    for method, options in calls:
        for steps in (1, 2, 3, 4):
            mesh.copy().subdivide(steps, method=method, hard_edges=True, **options)
    for method in patches:
        for steps in (1, 2, 3):
            mesh.copy().subdivide(steps, method=method, hard_edges=True)
        query = rng.uniform(-0.5, 3.5, size=(20, 3))
        mesh.sample(query, method=method)
        mesh.raycast(query + [0.0, 0.0, 5.0], np.tile([0.0, 0.0, -1.0], (20, 1)), method=method)
print("ok")
"""

# one quad holding a hard edge, subdivided by each method past 64 faces (so
# raycast casts through a BVH), sampled and cast on, its points then moved by
# a write and cast on again: every ray hits the moved mesh as it hits a mesh
# made of the moved points, each normal at unit length
CHILD_MOVED = r"""
import numpy as np
from cgmath.geometry import MeshData

QUAD    = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.1], [1.1, 1.0, 0.3], [0.0, 0.9, -0.1]])
side    = np.linspace(0.25, 0.75, 6)
u, v    = [a.ravel()[:, None] for a in np.meshgrid(side, side)]
inside  = (1 - u) * (1 - v) * QUAD[0] + u * (1 - v) * QUAD[1] + u * v * QUAD[2] + (1 - u) * v * QUAD[3]
down    = np.tile([0.0, 0.0, -1.0], (len(inside), 1))
shift   = np.array([3.0, -2.0, 0.5])
for method, steps in (("catmull-clark", 4), ("catmull-clark-fit", 4), ("bilinear", 8), ("bezier", 8), ("gregory", 8)):
    mesh = MeshData(points=QUAD.copy(), indices=np.arange(4, dtype=np.int32), counts=np.array([4], dtype=np.int32))
    mesh.hard_edges = [[0, 1]]
    mesh.subdivide(steps, method=method, hard_edges=True)
    assert mesh.face_count > 64 and mesh.hard_edges is not None, (method, mesh.face_count)
    for cast in ("bilinear", "bezier", "gregory"):
        work  = mesh.copy()
        found = work.sample(inside + [0.0, 0.0, 0.05], method=cast)
        hits  = work.raycast(inside + [0.0, 0.0, 5.0], down, method=cast)
        assert hits.hit.all(), (method, cast, int(hits.hit.sum()))
        work.points = np.asarray(work.points) + shift
        moved = work.raycast(inside + shift + [0.0, 0.0, 5.0], down, method=cast)
        fresh = MeshData(points=np.array(work.points), indices=np.array(work.indices), counts=np.array(work.counts))
        fresh.hard_edges = work.hard_edges
        want  = fresh.raycast(inside + shift + [0.0, 0.0, 5.0], down, method=cast)
        assert moved.hit.all(), (method, cast, int(moved.hit.sum()))
        assert np.array_equal(moved.projections, want.projections), (method, cast)
        assert np.array_equal(moved.normals, want.normals), (method, cast)
        assert np.abs(moved.projections - (hits.projections + shift)).max() < 1e-12, (method, cast)
        for normals in (found.normals, hits.normals, moved.normals):
            assert np.abs(np.linalg.norm(normals, axis=1) - 1.0).max() < 1e-15, (method, cast)
print("ok")
"""


def fresh_processes(test: unittest.TestCase, child: str, count: int) -> None:
    """``child`` in ``count`` fresh processes, each to exit cleanly printing ok"""
    here                  = os.path.dirname(os.path.dirname(os.path.abspath(cgmath.__file__)))
    env                   = dict(os.environ)
    env["PYTHONPATH"]     = os.pathsep.join(part for part in (here, env.get("PYTHONPATH")) if part)
    env["PYTHONWARNINGS"] = "ignore"
    command               = [sys.executable, "-c", child]

    # one first, so a cold numba cache compiles once, then the others at once
    runs  = [subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)]
    alive = [subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(count - 1)]
    for process in alive:
        out, err = process.communicate(timeout=600)
        runs.append(subprocess.CompletedProcess(command, process.returncode, out, err))
    for k, run in enumerate(runs):
        with test.subTest(run=k):
            test.assertEqual(run.returncode, 0, run.stderr[-2000:])
            test.assertEqual(run.stdout.strip().splitlines()[-1:], ["ok"])


class TestNoCrash(unittest.TestCase):
    def test_lone_faces_in_fresh_processes(self):
        """every lone case under every method, in 7 fresh processes: each
        exits cleanly (e220bd9 crashed about one run in three on one quad
        alone)"""
        fresh_processes(self, CHILD, 7)

    def test_a_lone_quad_subdivided_cast_on_and_moved(self):
        """one quad holding a hard edge, subdivided by each method past 64
        faces, sampled and cast on with each method, then moved by a points
        write and cast on again, in 3 fresh processes: each exits cleanly;
        every ray hits the moved mesh where it hits a mesh made of the moved
        points, the old hits moved with it (to 1.8e-15); every normal at
        unit length (to 2.2e-16)"""
        fresh_processes(self, CHILD_MOVED, 3)


class TestLoneFaces(unittest.TestCase):
    def test_the_tables_are_as_wide_as_the_mesh_needs(self):
        """the premise: one face wide where no edge has two"""
        self.assertEqual(make(*LONE["one quad"]).e2f.shape, (4, 1))
        self.assertEqual(make(*LONE["two quads a vertex"]).e2f.shape, (8, 1))
        self.assertEqual(beside_the_pair(*LONE["one quad"]).e2f.shape[1], 2)

    def test_one_quad_keeps_its_border(self):
        """one Catmull-Clark pass: every edge an open border, so each point
        made on an edge is its middle and each corner stays"""
        mesh = subdivided(make(*LONE["one quad"]), 1)
        quad = np.asarray(QUAD)
        np.testing.assert_array_equal(np.asarray(mesh.points)[:4], quad)
        middles = np.sort((quad + np.roll(quad, -1, axis=0)) * 0.5, axis=0)
        np.testing.assert_allclose(np.sort(np.asarray(mesh.points)[4:8], axis=0), middles, atol=1e-15)
        np.testing.assert_allclose(np.asarray(mesh.points)[8], quad.mean(axis=0), atol=1e-15)

    def test_a_lone_piece_is_subdivided_as_beside_others(self):
        """each method and option: the faces made of a lone piece hold, bit
        for bit, the points the same piece's faces make beside two quads
        sharing an edge; with a hard edge too, kept (hard_edges=True)"""
        for label, (points, faces) in LONE.items():
            for hard in (None, [faces[0][:2]]):
                alone = make(points, faces, hard)
                both  = beside_the_pair(points, faces, hard)
                calls = [(m, o, s) for m, o in CATMULL_CLARK for s in (1, 2, 3)] + [(m, {}, s) for m in PATCHES for s in (1, 2)]
                for method, options, steps in calls:
                    with self.subTest(label, hard=hard is not None, method=method, steps=steps, **options):
                        one   = subdivided(alone, steps, method=method, hard_edges=True, **options)
                        two   = subdivided(both, steps, method=method, hard_edges=True, **options)
                        count = len(one.indices)
                        np.testing.assert_array_equal(one.counts, np.asarray(two.counts)[: len(one.counts)])
                        np.testing.assert_array_equal(corners(one, count), corners(two, count))

    def test_sample_and_raycast_on_a_lone_piece(self):
        """near the piece, sample and raycast find what they find beside the
        pair, bit for bit; with a hard edge too, which folds the curved
        patches by the faces across each edge (there are none here)"""
        for label, (points, faces) in LONE.items():
            for hard in (None, [faces[0][:2]]):
                alone = make(points, faces, hard)
                both  = beside_the_pair(points, faces, hard)
                query = queries(points)
                above = query + [0.0, 0.0, 5.0]
                down  = np.tile([0.0, 0.0, -1.0], (len(query), 1))
                for method in PATCHES:
                    with self.subTest(label, hard=hard is not None, method=method):
                        for one, two in (
                            (alone.sample(query, method=method), both.sample(query, method=method)),
                            (alone.raycast(above, down, method=method), both.raycast(above, down, method=method)),
                        ):
                            np.testing.assert_array_equal(one.projections, two.projections)
                            np.testing.assert_array_equal(one.normals, two.normals)

    def test_the_kernel_takes_e2f_one_face_wide(self):
        """subdivide_catmull_clark with mesh.e2f one column wide, as a mesh
        holds it, and padded to two by hand: the same"""
        mesh        = make(*LONE["two quads a vertex"])
        args        = [mesh.points, mesh.indices, mesh.counts, mesh.f2v, mesh.f2e, mesh.e2v, mesh.e2f, mesh.v2f, mesh.v2e]
        wide        = np.full((len(mesh.e2f), 2), -1, dtype=np.int32)
        wide[:, :1] = mesh.e2f
        for options in ({}, {"keep_borders": True}, {"hard_edges": [0]}):
            with self.subTest(**{key: True for key in options}):
                given  = subdivide_catmull_clark(*args, **options)
                padded = subdivide_catmull_clark(*args[:6], wide, *args[7:], **options)
                for one, two in zip(given, padded):
                    np.testing.assert_array_equal(one, two)


class TestPointNoFaceHolds(unittest.TestCase):
    def test_v2f_and_v2e_hold_a_row_up_to_the_last_point_held(self):
        """a point no face holds before the last one held has its row, all
        -1; one after it has none, as before"""
        first = make([[5.0, 5.0, 5.0]] + QUAD, [[1, 2, 3, 4]])
        self.assertEqual(first.v2f.shape, (5, 1))
        self.assertEqual(first.v2e.shape, (5, 2))
        np.testing.assert_array_equal(first.v2f[0], [-1])
        np.testing.assert_array_equal(first.v2e[0], [-1, -1])
        last = make(QUAD + [[5.0, 5.0, 5.0]], [[0, 1, 2, 3]])
        self.assertEqual(last.v2f.shape, (4, 1))

    def test_it_stays_and_the_faces_are_subdivided_as_without_it(self):
        """Catmull-Clark, each option, Bezier and Gregory, 3 steps: the
        point no face holds stays where it is and the faces make the points
        they make without it, bit for bit (a pass makes a point after the
        last held one the point before the points it makes)"""
        apart  = [[5.0, 5.0, 5.0]]
        points = QUAD + TRI
        faces  = [[0, 1, 2, 3], [4, 5, 6]]
        plain  = beside_the_pair(points, faces)
        for where, mesh in (
            ("last", make(points + apart + PAIR[0], faces + [[8 + v for v in face] for face in PAIR[1]])),
            ("first", make(apart + points + PAIR[0], [[1 + v for v in face] for face in faces + [[7 + v for v in f] for f in PAIR[1]]])),
        ):
            spare = 7 if where == "last" else 0
            for method, options in CATMULL_CLARK[:3] + (("bezier", {}), ("gregory", {})):
                with self.subTest(where, method=method, **options):
                    one = subdivided(mesh, 3, method=method, **options)
                    two = subdivided(plain, 3, method=method, **options)
                    np.testing.assert_array_equal(np.asarray(one.points)[spare], apart[0])
                    np.testing.assert_array_equal(corners(one, len(one.indices)), corners(two, len(two.indices)))


if __name__ == "__main__":
    unittest.main()
