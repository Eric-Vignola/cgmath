"""
A mesh's skin and the file's bind pose, by cgmath alone: the twin of
``cgmath.formats._write._write_skin`` and ``_write_bind_pose``, which make
the same objects through the SDK, and of ``_fbx_affine``, whose matrices
they hand it.

A skin is a ``Deformer`` of subclass ``Skin`` tied to the mesh's
``Geometry``; each influence a ``Deformer`` of subclass ``Cluster``
(``SubDeformer``) tied to the skin, its joint's ``Model`` tied to it. The
bind pose is a ``Pose`` of subclass ``BindPose``, tied to nothing: each
``PoseNode`` names a node by its id and holds its world.

What the SDK writes for the calls the SDK path makes (measured, SDK
2020.3.10, on the sample files and on 800 random skinned meshes, 1 to 61
nodes, reflections among them, written through that path and read back
as records, bit for bit):

- a skin's record holds ``Version`` 101, ``Link_DeformAcuracy`` 50.0 and
  ``SkinningType`` "Linear", no ``Properties70``;
- a cluster's holds ``Version`` 100, ``UserData`` "" "", then, where it
  weighs a point, ``Indexes`` (int32) and ``Weights`` (float64), the points
  in their order, then ``Transform`` and ``TransformLink``, 16 doubles
  each; no ``Mode`` (the normalized link mode is the default); an influence
  that weighs no point keeps its cluster;
- a cluster keeps a matrix set on it as its translation, angles and scale
  (``GetT``, ``GetR``, ``GetS``) and hands back the matrix ``SetTRS``
  builds of them (:func:`kept`), a few ulps off the one set: the twin's
  ``_fbx_affine`` matrices go through ``SetTRS`` twice;
- ``TransformLink`` is the link matrix the cluster hands back and
  ``Transform`` the writer's ``TransformLink.Inverse() * Transform`` of the
  two it hands back, in the SDK's own arithmetic (:func:`inverse`,
  :func:`product`), bit for bit;
- the pose's record holds ``Type`` "BindPose", ``Version`` 100,
  ``NbPoseNodes``, then one ``PoseNode`` a node, ``Node`` its id (64 bits)
  and ``Matrix`` the 16 doubles set, as they were set;
- the mesh's node has its translation, rotation and scaling locked,
  members 0 to 2 (flags ``AL7``, ``A+L7`` once animated), written at any
  value;
- a world with a row of no length (a scale of 0, or one whose square
  underflows or overflows) makes the twin's matrices NaN: the SDK inverts
  a link that is no number as the identity, so its ``Transform`` is the
  mesh's own, as here, its NaN the SDK's, signs included (and the SDK
  refuses to read such a file back).

The SDK's affine arithmetic, measured to the bit on 3,000 random matrices
of every scale sign, and on 7,000 calls of each fed NaN of either sign,
infinities and zeros: ``SetTRS`` builds the rotation of xyz angles from
the plain product formulas with the C runtime's sin and cos, scales its
rows and puts the translation in the last row; ``GetS`` reads each row's
length, all three negated where the rows are a reflection (a determinant
that is no number counts as one); ``GetR`` reads the rows over that scale
as Shoemake's "Euler angle conversion" does; ``Inverse`` takes the
adjugate times one over the determinant expanded down the first column,
the translation the negated sum of the three products, and hands back the
identity where the determinant is within the double epsilon of 0 (found
to the bit) or no number; a product sums three terms an element, left to
right, the last row adding the left matrix's translation, and leaves the
last column 0, 0, 0, 1. Where both operands of an operation are NaN, x86
hands back the first one's: each operation here takes its operands in the
order whose NaN the SDK keeps (:func:`_first`), which numpy's own loops do
not keep to. numpy's sin, cos and arctan2 hand back the C runtime's bits,
a NaN's included (Python's ``math.atan2`` hands back a NaN of its own).
"""

import numpy as np

from cgmath.formats._native.records import Long, Node

__all__ = ["affine", "angles_of", "inverse", "kept", "product", "scale_of", "trs", "write_bind_pose", "write_skin"]

# a degree in radians and a radian in degrees, as the SDK holds them, and
# the least reach of a matrix's first row over x and y under which its
# angles are taken as locked (16 times the float32 epsilon)
_DEGREE = 0.017453292519943295
_RADIAN = 57.29577951308232
_LOCKED = 16.0 * 1.1920928955078125e-07

# the determinant at or under which (in size), or no number, the SDK's
# FbxAMatrix.Inverse hands back the identity: the double epsilon (measured)
_EPSILON = 2.220446049250313e-16


def _first(a, made) -> np.ndarray:
    """``made``, the result of an operation whose first operand is ``a``,
    holding ``a`` made quiet where ``a`` is no number: the NaN an x86
    operation hands back where both operands are NaN, which numpy's own
    loops do not keep to"""
    with np.errstate(all="ignore"):
        return np.where(a != a, a + 0.0, made)


def _times(a, b) -> np.ndarray:
    """``a * b``, the NaN of ``a`` where both are NaN"""
    return _first(a, a * b)


def _plus(a, b) -> np.ndarray:
    """``a + b``, the NaN of ``a`` where both are NaN"""
    return _first(a, a + b)


def _minus(a, b) -> np.ndarray:
    """``a - b``, the NaN of ``a`` where both are NaN"""
    return _first(a, a - b)


def _over(a, b) -> np.ndarray:
    """``a / b``, the NaN of ``a`` where both are NaN"""
    return _first(a, a / b)


def trs(translate, rotate, scale) -> np.ndarray:
    """the (..., 4, 4) row-vector matrices the SDK's ``FbxAMatrix.SetTRS``
    builds: the xyz rotations ``rotate`` (..., 3, degrees), their rows
    scaled by ``scale``, then moved by ``translate``, to the bit, the NaN
    of each element as the SDK picks it"""
    translate = np.asarray(translate, dtype=np.float64)[..., :3]
    rotate    = np.asarray(rotate, dtype=np.float64)[..., :3]
    scale     = np.asarray(scale, dtype=np.float64)[..., :3]
    shape     = np.broadcast_shapes(translate.shape, rotate.shape, scale.shape)[:-1]
    matrix    = np.zeros(shape + (4, 4))
    with np.errstate(all="ignore"):
        x, y, z    = rotate[..., 0] * _DEGREE, rotate[..., 1] * _DEGREE, rotate[..., 2] * _DEGREE
        sx, cx     = np.sin(x), np.cos(x)
        sy, cy     = np.sin(y), np.cos(y)
        sz, cz     = np.sin(z), np.cos(z)
        s0, s1, s2 = scale[..., 0], scale[..., 1], scale[..., 2]

        # each element's operands in the order whose NaN the SDK keeps (measured)
        matrix[..., 0, 0] = _times(_times(cz, cy), s0)
        matrix[..., 0, 1] = _times(_times(sz, cy), s0)
        matrix[..., 0, 2] = _times(s0, -sy)
        matrix[..., 1, 0] = _times(_minus(_times(_times(sy, sx), cz), _times(cx, sz)), s1)
        matrix[..., 1, 1] = _times(_plus(_times(_times(sy, sx), sz), _times(cx, cz)), s1)
        matrix[..., 1, 2] = _times(s1, _times(cy, sx))
        matrix[..., 2, 0] = _times(_plus(_times(_times(sy, cx), cz), _times(sx, sz)), s2)
        matrix[..., 2, 1] = _times(_minus(_times(_times(sy, cx), sz), _times(sx, cz)), s2)
        matrix[..., 2, 2] = _times(s2, _times(cy, cx))
    matrix[..., 3, :3] = translate
    matrix[..., 3, 3]  = 1.0
    return matrix


def scale_of(matrices) -> np.ndarray:
    """the scales (..., 3) the SDK's ``FbxAMatrix.GetS`` reads off the
    (..., 4, 4) row-vector ``matrices``: each row's length, all three
    negated where the rows are a reflection, to the bit"""
    rows = np.asarray(matrices, dtype=np.float64)[..., :3, :3]
    a, b, c = rows[..., 0, 0], rows[..., 0, 1], rows[..., 0, 2]
    d, e, f = rows[..., 1, 0], rows[..., 1, 1], rows[..., 1, 2]
    g, h, i = rows[..., 2, 0], rows[..., 2, 1], rows[..., 2, 2]
    with np.errstate(all="ignore"):
        turned = ((b * f - c * e) * g + (c * d - a * f) * h) + (a * e - b * d) * i
        square = rows * rows
        size   = np.sqrt(_plus(_plus(square[..., 0], square[..., 1]), square[..., 2]))
    # a determinant that is no number counts as a reflection in the SDK (measured)
    return np.where((turned >= 0.0)[..., None], size, -size)


def angles_of(matrices, scale=None) -> np.ndarray:
    """the xyz angles (..., 3), in degrees, the SDK's ``FbxAMatrix.GetR``
    reads off the (..., 4, 4) row-vector ``matrices``: the rows over their
    scale (:func:`scale_of`, or ``scale`` given), read as Shoemake's "Euler
    angle conversion" reads them, the turn about z 0 where the first row
    leaves x and y; to the bit"""
    matrices = np.asarray(matrices, dtype=np.float64)
    scale    = scale_of(matrices) if scale is None else scale
    with np.errstate(all="ignore"):
        unit   = _over(matrices[..., :3, :3], scale[..., :, None])
        square = unit[..., 0, :2] * unit[..., 0, :2]
        # the SDK keeps the NaN of the y term before the x term's (measured)
        reach = np.sqrt(_plus(square[..., 1], square[..., 0]))
        tilt  = np.arctan2(-unit[..., 0, 2], reach)
        free  = reach > _LOCKED
        turn = np.where(
            free, np.arctan2(unit[..., 1, 2], unit[..., 2, 2]), np.arctan2(-unit[..., 2, 1], unit[..., 1, 1])
        )
        spin = np.where(free, np.arctan2(unit[..., 0, 1], unit[..., 0, 0]), 0.0)
        return np.stack((turn * _RADIAN, tilt * _RADIAN, spin * _RADIAN), axis=-1)


def kept(matrices) -> np.ndarray:
    """the matrices an ``FbxCluster`` hands back for the (..., 4, 4)
    row-vector ``matrices`` set as its transform or link, or read from a
    file as such: each kept as its translation, angles and scale, built
    again by ``SetTRS`` (:func:`trs`)"""
    matrices = np.asarray(matrices, dtype=np.float64)
    scale    = scale_of(matrices)
    return trs(matrices[..., 3, :3], angles_of(matrices, scale), scale)


def affine(matrices) -> np.ndarray:
    """the matrices the SDK holds for ``_write._fbx_affine`` of each
    (..., 4, 4) row-vector matrix: each taken apart as that does it (its
    rows' lengths the scale, the last one negated for a reflection, the xyz
    angles of the rows over their lengths), then built again by
    :func:`trs`; many at once to the bits of one at a time"""
    from cgmath.transforms import matrix_to_euler

    matrices          = np.asarray(matrices, dtype=np.float64)
    core              = matrices[..., :3, :3]
    scale             = np.linalg.norm(core, axis=-1)
    mirrored          = np.linalg.det(core) < 0.0
    scale[..., 2]     = np.where(mirrored, -scale[..., 2], scale[..., 2])
    turn              = np.zeros(matrices.shape)
    turn[..., 3, 3]   = 1.0
    turn[..., :3, :3] = core / scale[..., None]
    rotate            = np.degrees(matrix_to_euler(turn.reshape(-1, 4, 4), 0)).reshape(scale.shape)
    return trs(matrices[..., 3, :3], rotate, scale)


def inverse(matrices: np.ndarray) -> np.ndarray:
    """(n, 4, 4) affine row-vector matrices inverted as the SDK's
    ``FbxAMatrix.Inverse`` inverts one, to the bit, a NaN's sign included:
    the identity for one whose determinant is within the double epsilon of
    0, or no number"""
    a, b, c = matrices[:, 0, 0], matrices[:, 0, 1], matrices[:, 0, 2]
    d, e, f = matrices[:, 1, 0], matrices[:, 1, 1], matrices[:, 1, 2]
    g, h, i = matrices[:, 2, 0], matrices[:, 2, 1], matrices[:, 2, 2]
    out = np.zeros(matrices.shape)
    with np.errstate(all="ignore"):
        first  = _minus(_times(e, i), _times(f, h))
        second = _minus(_times(b, i), _times(c, h))
        third  = _minus(_times(b, f), _times(c, e))
        det    = _plus(_minus(_times(a, first), _times(d, second)), _times(g, third))
        over   = 1.0 / det

        out[:, 0, 0] = _times(first, over)
        out[:, 0, 1] = _times(-second, over)
        out[:, 0, 2] = _times(third, over)
        out[:, 1, 0] = _times(-_minus(_times(d, i), _times(f, g)), over)
        out[:, 1, 1] = _times(_minus(_times(a, i), _times(c, g)), over)
        out[:, 1, 2] = _times(-_minus(_times(a, f), _times(c, d)), over)
        out[:, 2, 0] = _times(_minus(_times(d, h), _times(e, g)), over)
        out[:, 2, 1] = _times(-_minus(_times(a, h), _times(b, g)), over)
        out[:, 2, 2] = _times(_minus(_times(a, e), _times(b, d)), over)

        moved = matrices[:, 3, :3]
        for j in range(3):
            # the SDK keeps the NaN of the second product before the first's (measured)
            out[:, 3, j] = -_plus(
                _plus(_times(moved[:, 1], out[:, 1, j]), _times(moved[:, 0], out[:, 0, j])),
                _times(moved[:, 2], out[:, 2, j]),
            )
        singular = ~(np.abs(det) > _EPSILON)
    out[:, 3, 3]  = 1.0
    out[singular] = np.eye(4)
    return out


def product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """the SDK's affine ``left * right`` of (n, 4, 4) row-vector matrices
    (``right`` applied first: ``right @ left``), summed as it sums, to the
    bit, a NaN's sign included"""
    out = np.zeros(np.broadcast_shapes(left.shape, right.shape))
    with np.errstate(all="ignore"):
        for j in range(3):
            terms = [_times(right[..., :, k], left[..., k, j, None]) for k in range(3)]
            # the SDK keeps the NaN of the second product before the first's, but in element (0, 0) (measured)
            pair = _plus(terms[1], terms[0])
            if j == 0:
                pair[..., 0] = _plus(terms[0][..., 0], terms[1][..., 0])
            out[..., :, j] = _plus(pair, terms[2])
            out[..., 3, j] = _plus(out[..., 3, j], left[..., 3, j])
    out[..., 3, 3] = 1.0
    return out


def write_skin(scene, mesh_node, shape, skin, hierarchy, nodes, at) -> None:
    """one skin on ``shape``, a cluster an influence, linked to its node of
    ``nodes`` at its world in ``hierarchy``, every cluster's transform the
    mesh's node at its world (column ``at`` of the hierarchy; identity for
    None, a root made for the mesh); the mesh node's channels locked. The
    twin of ``_write._write_skin``, which says what is written and why"""
    worlds   = np.asarray(hierarchy.world_matrix, dtype=np.float64)
    bound    = kept(affine(np.eye(4) if at is None else worlds[at]))
    place    = {node.name: column for column, node in enumerate(hierarchy)}
    weights  = np.asarray(skin.weights, dtype=np.float64)
    deformer = scene.make("FbxSkin", skin.name or "", sub="Skin")
    deformer.head.append(Node("Version", 101))
    deformer.head.append(Node("Link_DeformAcuracy", 50.0))
    deformer.head.append(Node("SkinningType", "Linear"))

    linked = [place[str(influence)] for influence in skin.influences]
    links  = kept(affine(worlds[linked])) if linked else np.zeros((0, 4, 4))
    placed = product(inverse(links), bound[None])
    for column, influence in enumerate(skin.influences):
        cluster = scene.make("FbxCluster", str(influence), sub="Cluster")
        scene.connect(nodes[linked[column]], cluster)
        cluster.head.append(Node("Version", 100))
        cluster.head.append(Node("UserData", "", ""))
        rows = np.flatnonzero(weights[:, column])
        if rows.size:
            cluster.head.append(Node("Indexes", rows.astype(np.int32)))
            cluster.head.append(Node("Weights", weights[rows, column]))
        cluster.head.append(Node("Transform", placed[column].ravel()))
        cluster.head.append(Node("TransformLink", links[column].ravel()))
        scene.connect(cluster, deformer)
    scene.connect(deformer, shape)

    for name in ("Lcl Translation", "Lcl Rotation", "Lcl Scaling"):
        mesh_node.flags(name, "AL7")


def write_bind_pose(scene, nodes, hierarchy, roots) -> None:
    """one bind pose listing every node of the hierarchy at its world, and
    ``roots``, the nodes made for skinned meshes on no node, at identity:
    the twin of ``_write._write_bind_pose``"""
    worlds = np.asarray(hierarchy.world_matrix, dtype=np.float64)
    pose   = scene.make("FbxPose", "BindPose", sub="BindPose")
    listed = [(node, worlds[at]) for at, node in enumerate(nodes)] + [(node, np.eye(4)) for node in roots]
    pose.head.append(Node("Type", "BindPose"))
    pose.head.append(Node("Version", 100))
    pose.head.append(Node("NbPoseNodes", len(listed)))
    for node, matrix in listed:
        entry = Node("PoseNode")
        entry.add("Node", Long(node.id))
        entry.add("Matrix", np.array(matrix, dtype=np.float64).ravel())
        pose.head.append(entry)
