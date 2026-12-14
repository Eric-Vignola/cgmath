"""A mesh's hard_edges naming a pair of points that is no edge of it:
MeshData.subdivide refuses it with RuntimeError, by every method, wherever a
pass reads the hard edges (``steps`` above 0, ``hard_edges`` True), and
accepts it at ``steps`` 0 and with ``hard_edges=False``, the default. Every
record that follows the mesh (SkinData, SkinList, MorphData, MorphList,
MaterialData, MaterialList) refuses exactly then, with the mesh's error,
before anything changes, through the one check the mesh makes: a record
called first, as the API asks, is never left split by a call the mesh then
refuses. A list holding no record of the mesh refuses too. A UV set, which
subdivides by the mesh's own subdivide, refuses a pair of its own alike.
"""

import unittest

import numpy as np
from cgmath.geometry import MaterialData, MaterialList, MeshData, MorphData, MorphList, SkinData, SkinList, UVData

METHODS = ("catmull-clark", "catmull-clark-fit", "bilinear", "bezier", "gregory")


def make(points, faces, name: str = "") -> MeshData:
    return MeshData(
        points  = np.asarray(points, dtype=np.float64),
        indices = np.concatenate([np.asarray(face, dtype=np.int32) for face in faces]),
        counts  = np.array([len(face) for face in faces], dtype=np.int32),
        name    = name,
    )


def cube(name: str = "") -> MeshData:
    """a cube of side 2 about the origin, six quads"""
    points = [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    return make(points, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]], name)


def sheet() -> MeshData:
    """an open bent sheet of quads and two triangles, 12 points"""
    points = [[x, y, 0.1 * x * y] for y in range(3) for x in range(4)]
    faces  = [[0, 1, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7, 6], [4, 5, 9, 8], [5, 6, 10, 9], [6, 7, 11, 10]]
    return make(points, faces, "sheetShape")


def bad_meshes() -> tuple:
    """meshes whose hard_edges hold a pair that is no edge of them"""
    corners            = cube()
    corners.hard_edges = [[0, 7]]                  # two opposite corners
    some               = cube("cubeShape")
    some.hard_edges    = [[0, 1], [0, 7], [2, 5]]  # an edge and two pairs that are not
    open_              = sheet()
    open_.hard_edges   = [[0, 5], [1, 2]]          # a quad's diagonal and an edge
    return (("cube, two opposite corners", corners), ("cube, an edge and two pairs", some), ("sheet, a diagonal", open_))


def followers(mesh: MeshData) -> list:
    """(label, record) for each kind of record that follows the mesh"""
    n       = mesh.point_count
    rng     = np.random.default_rng(n)
    weights = rng.uniform(0.0, 1.0, size=(n, 3))
    weights = weights / weights.sum(axis=1, keepdims=True)
    moved   = np.array([1, n - 2], dtype=np.int32)
    offsets = rng.uniform(-0.1, 0.1, size=(2, 3))
    faces   = np.array([0, len(mesh.counts) - 1], dtype=np.int32)

    def skin():
        return SkinData(influences=list("abc"), weights=weights.copy(), mesh_uuid=mesh.uuid)

    def morph():
        return MorphData(name="t", indices=moved.copy(), offsets=offsets.copy(), mesh_uuid=mesh.uuid)

    def material():
        return MaterialData(name="some", faces=faces.copy(), mesh_uuid=mesh.uuid)

    return [
        ("SkinData", skin()),
        ("SkinList", SkinList([skin()])),
        ("MorphData", morph()),
        ("MorphList", MorphList([morph()])),
        ("MaterialData", material()),
        ("MaterialList", MaterialList([material(), MaterialData(name="all", mesh_uuid=mesh.uuid)])),
    ]


def held(record) -> list:
    """copies of the arrays a record holds, a list's records in order"""
    if isinstance(record, (SkinList, MorphList, MaterialList)):
        return [array for one in record for array in held(one)]
    if isinstance(record, SkinData):
        return [np.array(record.weights)]
    if isinstance(record, MorphData):
        return [np.array(record.indices), np.array(record.offsets)]
    return [None if record.faces is None else np.array(record.faces)]


def assert_held(test, before: list, after: list, atol: float = 0.0) -> None:
    test.assertEqual(len(before), len(after))
    for one, two in zip(before, after):
        if one is None:
            test.assertIsNone(two)
        else:
            test.assertEqual((one.dtype, one.shape), (two.dtype, two.shape))
            if atol:
                np.testing.assert_allclose(one, two, rtol=0.0, atol=atol)
            else:
                np.testing.assert_array_equal(one, two)


def refusal(call):
    """the error ``call`` raises, or None"""
    try:
        call()
    except Exception as error:  # noqa: BLE001
        return error
    return None


class TestTheMesh(unittest.TestCase):
    def test_refused_at_steps_above_0_by_every_method(self):
        """RuntimeError naming the pairs that are no edge, the mesh as it was"""
        for label, mesh in bad_meshes():
            for method in METHODS:
                for steps in (1, 2):
                    with self.subTest(label, method=method, steps=steps):
                        work = mesh.copy()
                        with self.assertRaisesRegex(RuntimeError, r"hard_edges names \d vertex pair\(s\) that are no edge of it"):
                            work.subdivide(steps, method=method, hard_edges=True)
                        np.testing.assert_array_equal(work.points,     mesh.points)
                        np.testing.assert_array_equal(work.indices,    mesh.indices)
                        np.testing.assert_array_equal(work.hard_edges, mesh.hard_edges)

    def test_accepted_where_no_pass_reads_the_hard_edges(self):
        """steps 0 with hard_edges=True changes no point and keeps the
        pairs; hard_edges=False, the default, subdivides as a mesh holding
        none and drops them, at steps 0 too"""
        for label, mesh in bad_meshes():
            for method in METHODS:
                with self.subTest(label, method=method):
                    work = mesh.copy()
                    work.subdivide(0, method=method, hard_edges=True)
                    np.testing.assert_array_equal(work.points, mesh.points)
                    np.testing.assert_array_equal(work.hard_edges, mesh.hard_edges)
                    for options in ({}, {"hard_edges": False}):  # the default, and said
                        for steps in (0, 1):
                            work = mesh.copy()
                            work.subdivide(steps, method=method, **options)
                            none            = mesh.copy()
                            none.hard_edges = None
                            none.subdivide(steps, method=method)
                            np.testing.assert_array_equal(work.points, none.points)
                            self.assertIsNone(work.hard_edges)


class TestFollowers(unittest.TestCase):
    def test_each_refuses_with_the_mesh_s_error_before_anything_changes(self):
        """the mesh's error type and message, by every method, the record's
        arrays as they were"""
        for label, mesh in bad_meshes():
            for method in METHODS:
                for steps in (1, 2):
                    said = refusal(lambda: mesh.copy().subdivide(steps, method=method, hard_edges=True))
                    self.assertIsInstance(said, RuntimeError)
                    for kind, record in followers(mesh):
                        with self.subTest(label, method=method, steps=steps, follower=kind):
                            before = held(record)
                            got    = refusal(lambda: record.subdivide(mesh, steps, method=method, hard_edges=True))
                            self.assertIs(type(got), type(said))
                            self.assertEqual(str(got), str(said))
                            assert_held(self, before, held(record))

    def test_a_list_holding_no_record_of_the_mesh_refuses_too(self):
        mesh  = bad_meshes()[0][1]
        other = cube().uuid
        said  = refusal(lambda: mesh.copy().subdivide(1, method="bilinear", hard_edges=True))
        for listed in (
            SkinList([SkinData(influences=["a"], weights=np.ones((8, 1)), mesh_uuid=other)]),
            MorphList([MorphData(name="t", indices=np.array([0], dtype=np.int32), offsets=[[0.0, 0.0, 1.0]], mesh_uuid=other)]),
            MaterialList([MaterialData(name="m", faces=np.array([0, 1], dtype=np.int32), mesh_uuid=other)]),
            SkinList(),
            MorphList(),
            MaterialList(),
        ):
            with self.subTest(type(listed).__name__, records=len(listed)):
                before = held(listed)
                got    = refusal(lambda: listed.subdivide(mesh, 1, method="bilinear", hard_edges=True))
                self.assertIs(type(got), RuntimeError)
                self.assertEqual(str(got), str(said))
                assert_held(self, before, held(listed))

    def test_each_accepts_where_the_mesh_does(self):
        """steps 0 with hard_edges=True leaves the record as it was;
        hard_edges=False, the default, gives what it gives with a mesh
        holding no hard edge. Bit for bit, but for a target under the fit,
        Bezier and Gregory, whose offsets are the moved mesh subdivided less
        the mesh subdivided: to rounding (at steps 0 too, as at e220bd9)"""
        for label, mesh in bad_meshes():
            none            = mesh.copy()
            none.hard_edges = None
            for method in METHODS:
                for options in ({}, {"hard_edges": False}):  # the default, and said
                    for (kind, record), (_, twin) in zip(followers(mesh), followers(none)):
                        with self.subTest(label, method=method, follower=kind, **options):
                            moved  = kind.startswith("Morph") and method in ("catmull-clark-fit", "bezier", "gregory")
                            atol   = 1e-12 if moved else 0.0
                            before = held(record)
                            record.subdivide(mesh, 0, method=method, hard_edges=True)
                            assert_held(self, before, held(record), atol)
                            record.subdivide(mesh, 1, method=method, **options)
                            twin.subdivide(none, 1, method=method)
                            assert_held(self, held(twin), held(record), atol)


class TestUVSet(unittest.TestCase):
    def test_a_uv_set_refuses_a_pair_of_its_own_as_a_mesh_does(self):
        """a UV set subdivides by the mesh's subdivide: a pair of its own
        hard_edges that is no edge of it is refused alike, its points as they
        were, and accepted at steps 0 and with hard_edges=False, the
        default"""
        mesh = sheet()
        for method in METHODS:
            for options in ({}, {"hard_edges": False}):  # the default, and said
                with self.subTest(method=method, **options):
                    uv            = UVData(points=np.asarray(mesh.points)[:, :2].copy(), indices=mesh.indices.copy(), counts=mesh.counts.copy())
                    uv.hard_edges = [[0, 5]]
                    points        = np.array(uv.points)
                    with self.assertRaisesRegex(RuntimeError, r"mesh 'map1''s hard_edges names 1 vertex pair\(s\) that are no edge of it: \(0, 5\)"):
                        uv.subdivide(1, method=method, hard_edges=True)
                    np.testing.assert_array_equal(uv.points, points)
                    uv.subdivide(0, method=method, hard_edges=True)
                    np.testing.assert_array_equal(uv.points, points)
                    uv.subdivide(1, method=method, **options)
                    self.assertGreater(len(uv.points), len(points))
                    self.assertIsNone(uv.hard_edges)


if __name__ == "__main__":
    unittest.main()
