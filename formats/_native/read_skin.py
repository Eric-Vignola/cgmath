"""
A mesh's skin and its bind pose, read off a binary fbx file's records: the
twin of ``cgmath.formats._load._read_skin`` and ``_read_bind``, which read
the same through the SDK.

A skin is a ``Deformer`` of subclass ``Skin`` connected to the mesh's
``Geometry``; its clusters are the ``Deformer`` records of subclass
``Cluster`` connected to it, in the file's order, and a cluster's joint is
the first ``Model`` connected to the cluster. A cluster holds ``Indexes``
and ``Weights``, left out where it weighs no point, and two matrices of 16
doubles, row by row in the row-vector layout: ``TransformLink``, the
joint's world at the bind, and ``Transform``, the mesh's world at the bind
in the joint's space.

A bind pose is a ``Pose`` of subclass ``BindPose`` (its ``Type`` child is
not read): its ``PoseNode`` children each name a node by id and hold its
world matrix, ``Matrix``, which the SDK hands back as it is stored.

What the SDK makes of these records, measured (SDK 2020.3), where the
twin's code does not say it:

- no object of a kind the file's ``Definitions`` declares no
  ``ObjectType`` of is read: a file declaring no ``Deformer`` holds no
  skin, one declaring no ``Pose`` no pose;
- a skin one of whose clusters holds a negative index is dropped, as if
  the file held none; an index past the mesh's points is kept;
- an object connected twice to another is connected once;
- ``Indexes`` are read from an int32 array only, ``Weights`` from a float64
  array only; a cluster weighs as many points as it holds indices, the
  weights it lacks 0;
- a matrix is read from a float64 array only, its first 16 values, those
  it lacks 0, and 16 zeros from a record holding anything else; a matrix
  the record leaves out is the identity;
- a cluster keeps each of its matrices as its translation, angles and
  scale and hands back the matrix ``SetTRS`` builds of them
  (``write_skin.kept``), so a shear does not come back:
  ``GetTransformLinkMatrix`` is ``TransformLink`` kept so and
  ``GetTransformMatrix`` the mesh's world, ``Transform`` then
  ``TransformLink`` multiplied as 16 elements (:func:`_placed`), kept so;
  bit for bit, the signs of a zero and of a NaN included;
- a pose lists its first ``NbPoseNodes`` entries, none where it holds no
  integer count; an entry naming no node of the hierarchy counts among
  them, and a node it lists twice keeps its first matrix.
"""

import weakref

import numpy as np

from cgmath.formats._native.records import Array
from cgmath.formats._native.write_skin import _plus, _times, kept

__all__ = ["read_bind", "read_skin"]

_INT32  = np.dtype("<i4")
_DOUBLE = np.dtype("<f8")

# what each document declares and its bind poses, read once:
# (kinds of object declared, [{node id: PoseNode record}])
_READ = weakref.WeakKeyDictionary()


def _array(held, dtype):
    """the array the record ``held`` holds, where it is of ``dtype``; None
    for no record, or one holding anything else"""
    if held is None or not held.values:
        return None
    value = held.values[0]
    if type(value) is not Array or value.dtype != dtype:
        return None
    return value.get()


def _matrix(record, name: str) -> np.ndarray:
    """the (4, 4) row-vector matrix ``record`` holds in its child ``name``,
    as the SDK reads it: identity for no such child"""
    held = record.first(name)
    if held is None:
        return np.eye(4)
    out  = np.zeros(16)
    held = _array(held, _DOUBLE)
    if held is not None:
        held            = held[:16]
        out[:len(held)] = held
    return out.reshape(4, 4)


def _placed(meshes: np.ndarray, links: np.ndarray) -> np.ndarray:
    """the mesh's worlds, ``meshes @ links`` of (n, 4, 4) row-vector
    matrices, as the SDK multiplies a cluster's ``Transform`` and
    ``TransformLink``: all 16 elements, each the sum of its four products
    left to right, to the bit, the NaN of each as the SDK picks it"""
    with np.errstate(all="ignore"):
        terms = [_times(meshes[:, :, k, None], links[:, k, None, :]) for k in range(4)]
        # the SDK keeps the NaN of the second product before the first's, but in elements (1, 1), (2, 1)
        # and (3, 1) (measured)
        pair           = _plus(terms[1], terms[0])
        pair[:, 1:, 1] = _plus(terms[0][:, 1:, 1], terms[1][:, 1:, 1])
        return _plus(_plus(pair, terms[2]), terms[3])


def _read(doc) -> tuple:
    """(kinds of object ``doc`` declares, [{node id: PoseNode record}] of
    its bind poses in the file's order, each its first entry of a node)"""
    found = _READ.get(doc)
    if found is not None:
        return found
    held     = doc.file.first("Definitions")
    declared = set() if held is None else {r.values[0] for r in held.kids if r.name == "ObjectType" and r.values}
    poses    = []
    if "Pose" in declared:
        for pose in doc.by_kind.get("Pose", ()):
            if pose.sub != "BindPose":
                continue
            count  = pose.value("NbPoseNodes", 0)
            count  = max(0, count) if isinstance(count, int) else 0
            listed = {}
            for entry in pose.record.all("PoseNode")[:count]:
                listed.setdefault(entry.value("Node"), entry)
            poses.append(listed)
    found = _READ[doc] = (declared, poses)
    return found


def _unique(objects: list) -> list:
    """``objects`` each once, where it comes first"""
    seen = set()
    return [obj for obj in objects if not (obj.id in seen or seen.add(obj.id))]


def _points(shape) -> int:
    """the count of the mesh's points, from its ``Vertices`` array's size,
    the array left packed"""
    held = shape.first("Vertices")
    if held is None or not held.values:
        return 0
    return len(held.values[0]) // 3


def read_skin(reading, at: int, label: str, shape, weights: bool = True) -> dict:
    """the one skin on the mesh (``label``, its ``Geometry`` object
    ``shape``) of the node at place ``at``: its clusters' nodes (places in
    ``reading.found``), weights and matrices, and the bind pose listing the
    mesh's node; None for no skin, ValueError for several skins or several
    bind poses. ``weights`` False leaves every cluster's indices and
    weights unread, empty"""
    from cgmath.formats._load import FORK

    doc = reading.doc
    declared, poses = _read(doc)
    skins = []
    if "Deformer" in declared:
        for skin in _unique(doc.sources(shape, kind="Deformer", sub="Skin")):
            members = _unique(doc.sources(skin, kind="Deformer", sub="Cluster"))
            indices = [_array(cluster.first("Indexes"), _INT32) for cluster in members]
            if not any(len(found) and found.min() < 0 for found in indices if found is not None):
                skins.append((skin, members, indices))
    if not skins:
        return None
    if len(skins) > 1:
        raise ValueError(f"load_fbx: {label} holds {len(skins)} skin deformers; {FORK} reads one")
    skin, members, indices = skins[0]
    place    = reading.place
    clusters = []
    links    = []
    meshes   = []
    for k, (cluster, found) in enumerate(zip(members, indices)):
        joints = doc.sources(cluster, kind="Model")
        if not joints:
            continue
        link      = joints[0]
        linked_at = place.get(link.id)
        if linked_at is None:
            raise ValueError(
                f"load_fbx: skin {skin.name!r} cluster {k} links {link.name!r}, no node of the hierarchy"
            )
        count = 0 if found is None or not weights else len(found)
        added = np.zeros(count, dtype=np.float64)
        if count:
            stored = _array(cluster.first("Weights"), _DOUBLE)
            if stored is not None:
                stored              = stored[:count]
                added[:len(stored)] = stored
        clusters.append(
            {
                "node":    linked_at,
                "indices": found.astype(np.int64) if count else np.zeros(0, dtype=np.int64),
                "weights": added,
            }
        )
        links.append(_matrix(cluster.record, "TransformLink"))
        meshes.append(_matrix(cluster.record, "Transform"))
    if clusters:
        # the joints' worlds and the mesh's, Transform then TransformLink, kept by the cluster in one pass
        links = np.array(links)
        made  = kept(np.concatenate((links, _placed(np.array(meshes), links))))
        for cluster, link, mesh in zip(clusters, made[:len(links)], made[len(links):]):
            cluster["link"] = link
            cluster["mesh"] = mesh

    node   = reading.found[at][0]
    listed = [entries for entries in poses if node.id in entries]
    if len(listed) > 1:
        raise ValueError(f"load_fbx: {label} is listed by {len(listed)} bind poses; {FORK} reads one")
    binds = {}
    for entries in listed:
        for ident, entry in entries.items():
            target = place.get(ident)
            if target is not None:
                binds[target] = _matrix(entry, "Matrix")
    return {
        "name":     skin.name,
        "mesh":     label,
        "node":     at,
        "count":    _points(shape),
        "clusters": clusters,
        "binds":    binds,
    }


def read_bind(reading, at: int):
    """the skin alone of the mesh on the node at place ``at``, for a read
    of the bind pose with the meshes off: the mesh's record holding its
    skin and no geometry, no cluster's weights read; None for a mesh no
    skin deforms"""
    node  = reading.found[at][0]
    shape = reading.attribute(node)
    name  = shape.name or None
    label = f"mesh {name!r}" if name else f"the mesh on node {node.name!r}"
    skin  = read_skin(reading, at, label, shape, weights=False)
    if skin is None:
        return None
    return {"name": name, "label": label, "node": at, "points": np.zeros((0, 3)), "morphs": [], "skin": skin}
