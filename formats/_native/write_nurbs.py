"""
NURBS curves, lines and NURBS surfaces written as a file's geometries, by
cgmath alone: the twin of ``cgmath.formats._write._write_shapes``,
``_write_lines`` and ``_write_nurbs``, which make the same through the SDK.

A curve of degree 1 holding no knots and no weights is a line
(``_write._is_line``), and the lines of one node are one ``Geometry`` of
subclass ``Line``: ``Points``, three doubles a point, the lines' points one
after another, and ``PointsIndex``, each point's place, a line's last
stored as ``-index - 1``. Any other curve is a ``Geometry`` of subclass
``NurbsCurve``: ``Order``, ``Dimension``, ``Form``, ``Rational``,
``Points``, four doubles a point (x, y, z and its weight, the point as it
stands) and ``KnotVector``, the curve's knots and one more at each end. A
surface is a ``Geometry`` of subclass ``NurbsSurface``: ``SurfaceDisplay``,
``NurbsSurfaceOrder`` and ``Dimensions``, u then v, ``Step``, ``Form``,
``Points``, u running fastest, ``KnotVectorU``, ``KnotVectorV``. A shape on
no node of the hierarchy hangs from a new root node named "curve" or
"surface".

The order of making that gives the SDK's file: a new node for each shape
on no node, in the order of the curves then the surfaces, as the shapes
are met; then a line a node holding lines, in the order its first line was
met; then the NURBS geometries in the order of the shapes, curves first,
each tied to its node as it is made. None is ``late``: the SDK path moves
them into its scene before it exports.

The SDK path cannot set a knot through the SDK's Python binding: it makes
the NURBS shapes in a scene of their own, writes it as ASCII, swaps the
numbers in the text, reads the text back and moves the geometries it read
into the scene it exports. What that trip makes of them (measured, SDK
2020.3.10, on files the SDK path wrote, record by record):

- a moved geometry holds no property off its class's defaults; the node's
  attribute it replaces (the ``FbxNull`` of a hierarchy's transform) goes
  out of the file, as a line's does
  (:meth:`~cgmath.formats._native.scene.Scene.attach`);
- a number comes back as the double its ``repr`` names, but for one nearer
  0 than 2 ** -1021, read as 0 (``_write._as_read``; on 38,000 doubles of
  every exponent, the edge to the last bit either side); a line's points
  take no such trip. The text reads -inf as 0 and a nan of any sign or
  payload as one nan: save_fbx refuses a NURBS shape holding either, or
  +inf (``_write._check_drawn``);
- ``Rational`` is 1 on a curve holding a weight further from 1 than 1e-6,
  0 on any other (to the last bit either side); a surface holds no such
  record;
- the SDK's reader drops a shape of an order above 24, one holding a weight
  at or below 1e-5, a surface whose counts and orders make ``u * v +
  order_u < v + order_v``, and a surface whose knots of a direction fall
  back or repeat a value more times than its order
  (``_write._dropped_knots``); the SDK path then finds no shape to move:
  save_fbx refuses each before either path writes (``_write._check_drawn``);
- a line holding no point holds no record but its own.
"""

import numpy as np

from cgmath.formats._native.records import Node

__all__ = ["write_shapes"]

# a curve holding a weight further from 1 than this is rational
_RATIONAL = 1e-6


def write_shapes(scene, curves, surfaces, by_uuid: dict, made: dict, count: int) -> None:
    """the curves and surfaces, each the shape of the node of ``by_uuid``
    its ``parent_uuid`` names, or of a new root node at identity named
    "curve" or "surface", kept in ``made`` by the shape's uuid and placed
    after the ``count`` nodes of the hierarchy and the ones made so far: the
    curves of degree 1 holding no knots of one node as the lines of one
    line, every other curve and every surface as a NURBS shape. The twin of
    ``_write._write_shapes``"""
    from cgmath.formats._native.write import index
    from cgmath.formats._write import _is_line

    lines = {}  # the node's uuid, or the curve's own on a new node, to (the node, its lines)
    nurbs = []
    for kind, shapes in (("curve", curves or []), ("surface", surfaces or [])):
        for shape in shapes:
            node = by_uuid.get(shape.parent_uuid)
            if node is None:
                node = scene.node(kind)
                # the SDK's eInheritRSrs
                node.set("InheritType", 1)
                scene.connect(node, None)
                index(node, count + len(made))
                made[shape.uuid] = node
            if kind == "curve" and _is_line(shape):
                key = shape.parent_uuid if shape.parent_uuid in by_uuid else shape.uuid
                lines.setdefault(key, (node, []))[1].append(shape)
            else:
                nurbs.append((kind, shape, node))
    for node, held in lines.values():
        _write_lines(scene, held, node)
    if nurbs:
        _write_nurbs(scene, nurbs)


def _write_lines(scene, lines: list, node) -> None:
    """the curves of ``lines``, each of degree 1 holding no knots, as the
    lines of one unnamed line on ``node``: their points one after another,
    each line ending at its last point. The twin of ``_write._write_lines``;
    a line of no point ends none, and a line of no point at all holds no
    record but its own, as the SDK writes it"""
    points = np.concatenate([np.asarray(line.points, dtype=np.float64) for line in lines], axis=0)
    sizes  = np.array([len(line.points) for line in lines], dtype=np.int64)
    ends   = (np.cumsum(sizes) - 1)[sizes > 0]
    stream = np.arange(len(points), dtype=np.int32)
    # a line's last point stored as -index - 1
    stream[ends] = ~stream[ends]

    shape = scene.make("FbxLine", "", "Line")
    if len(points):
        shape.head += [
            Node("GeometryVersion", 124),
            Node("Type", "Line"),
            Node("LineVersion", 100),
            Node("Points", np.ascontiguousarray(points.reshape(-1))),
            Node("PointsIndex", stream),
        ]
    scene.attach(node, shape)


def _fbx_knots(held, computed) -> np.ndarray:
    """the knots a file holds for a shape: ``held``, its ``knots``, or for
    None ``computed``, the ones it makes for itself, and one more at each
    end, a step past it as its neighbour's (``_write._fbx_knots``)"""
    knots = np.asarray(computed if held is None else held, dtype=np.float64)
    return np.concatenate([[2.0 * knots[0] - knots[1]], knots, [2.0 * knots[-1] - knots[-2]]])


def _fbx_points(points, weights=None) -> np.ndarray:
    """x, y, z and its weight a point, flat, the point as it stands and 1
    for ``weights`` None (``_write._fbx_points``)"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if weights is None:
        weights = np.ones(len(points))
    weights = np.asarray(weights, dtype=np.float64).reshape(-1, 1)
    return np.concatenate([points, weights], axis=1).reshape(-1)


def _knot_count(count: int, order: int, periodic: bool) -> int:
    """the knots the SDK holds for ``count`` points of an order, open or periodic"""
    return count + 2 * order - 1 if periodic else count + order


def _form(periodic: bool) -> str:
    return "Periodic" if periodic else "Open"


def _write_nurbs(scene, held: list) -> None:
    """the NURBS curves and surfaces of ``held``, each ("curve" or
    "surface", the shape, its node), as an unnamed NURBS curve or surface on
    its node, made after every other object. The twin of
    ``_write._write_nurbs``, which says why the SDK path goes through a
    text; the same errors are raised. A surface's points run u fastest"""
    from cgmath.formats._write import _as_read

    made = []
    for kind, shape, _ in held:
        if kind == "curve":
            order = shape.degree + 1
            count = len(shape.points)
            arrays = {
                "Points":     _fbx_points(shape.points, shape.weights),
                "KnotVector": _fbx_knots(shape.knots, shape.kv),
            }
            sizes = {"Points": 4 * count, "KnotVector": _knot_count(count, order, shape.periodic)}
            made.append((order, count, arrays, sizes))
        else:
            points = np.asarray(shape.points, dtype=np.float64)
            orders = (shape.degree_u + 1, shape.degree_v + 1)
            counts = (points.shape[0], points.shape[1])
            arrays = {
                "Points": _fbx_points(
                    points.transpose(1, 0, 2),
                    None if shape.weights is None else np.asarray(shape.weights, dtype=np.float64).T,
                ),
                "KnotVectorU": _fbx_knots(shape.knots_u, shape.kv_u),
                "KnotVectorV": _fbx_knots(shape.knots_v, shape.kv_v),
            }
            sizes = {
                "Points":      4 * counts[0] * counts[1],
                "KnotVectorU": _knot_count(counts[0], orders[0], shape.periodic_u),
                "KnotVectorV": _knot_count(counts[1], orders[1], shape.periodic_v),
            }
            made.append((orders, counts, arrays, sizes))

    # the SDK path swaps each array of the text for the shape's, refusing one of another length
    for _, _, arrays, sizes in made:
        for name, row in arrays.items():
            if sizes[name] != len(row):
                raise RuntimeError(
                    f"save_fbx: the sdk holds {sizes[name]} numbers as a NURBS shape's {name}, where "
                    f"the shape holds {len(row)}"
                )
    for _, _, arrays, _ in made:
        for name in arrays:
            arrays[name] = _as_read(arrays[name])

    for (kind, shape, node), (order, count, arrays, _) in zip(held, made):
        if kind == "curve":
            weights  = arrays["Points"][3::4]
            geometry = scene.make("FbxNurbsCurve", "", "NurbsCurve")
            geometry.head += [
                Node("GeometryVersion", 124),
                Node("Type", "NurbsCurve"),
                Node("NurbsCurveVersion", 100),
                Node("Order", order),
                Node("Dimension", 3),
                Node("Form", _form(shape.periodic)),
                Node("Rational", int(bool((np.abs(weights - 1.0) > _RATIONAL).any()))),
                Node("Points", arrays["Points"]),
                Node("KnotVector", arrays["KnotVector"]),
            ]
        else:
            geometry = scene.make("FbxNurbsSurface", "", "NurbsSurface")
            geometry.head += [
                Node("Type", "NurbsSurface"),
                Node("NurbsSurfaceVersion", 100),
                Node("SurfaceDisplay", 4, 1, 1),
                Node("NurbsSurfaceOrder", *order),
                Node("Dimensions", *count),
                Node("Step", 1, 1),
                Node("Form", _form(shape.periodic_u), _form(shape.periodic_v)),
                Node("Points", arrays["Points"]),
                Node("KnotVectorU", arrays["KnotVectorU"]),
                Node("KnotVectorV", arrays["KnotVectorV"]),
                Node("GeometryVersion", 124),
                Node("FlipNormals", 0),
            ]
        scene.attach(node, geometry)
