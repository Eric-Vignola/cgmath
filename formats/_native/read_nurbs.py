"""
NURBS curves, lines and NURBS surfaces read off a binary fbx file's
records: the twin of ``cgmath.formats._load._read_curve``, ``_read_lines``
and ``_read_surface``, which read the same through the SDK. The knots and
weights are laid out by the twin's own ``_span`` and ``_apart``.

A curve is a ``Geometry`` of subclass ``NurbsCurve``: ``Order``,
``Dimension``, ``Form`` (Open, Closed or Periodic), ``Rational``, ``Points``,
four doubles a point (x, y, z and its weight) and ``KnotVector``. A surface
is a ``Geometry`` of subclass ``NurbsSurface``: ``NurbsSurfaceOrder`` and
``Dimensions``, u then v, ``Form``, two strings, ``Points``, u running
fastest, ``KnotVectorU`` and ``KnotVectorV``. A line is a ``Geometry`` of
subclass ``Line``: ``Points``, three doubles a point, and ``PointsIndex``,
the points its lines run through, a line's last stored as ``-index - 1``.

What the SDK makes of these records, measured (SDK 2020.3) on files changed
record by record, and followed here:

- an order or a count is the first value of its record, two on a surface,
  read off a 32-bit or a 64-bit int (``I``, ``L``), the latter cut to its
  low 32 bits; a record of fewer values, of another type (a double, a 16-bit
  int, a byte ...) or none at all drops the shape;
- a form is spelt Open, Closed or Periodic, case aside, up to a first NUL;
  any other spelling, or a form that is no string, drops the shape;
- ``Dimension``, ``Rational``, ``Step``, ``SurfaceDisplay`` and the like
  change nothing read here: a NURBS point is four doubles whatever its
  dimension, and its weight the file's whatever ``Rational`` says;
- an array of another type than doubles reads as empty, as a record with no
  value does; a NURBS ``Points`` whose length is no multiple of 4, a line's
  no multiple of 3, drops the shape;
- a curve or a surface holds as many knots a direction as its points and
  order make: n + order open, n + order + 1 closed, n + 2 order - 1
  periodic, whatever its order against its points. A knot vector of
  another length or type drops the shape; a curve with no ``KnotVector``
  holds that many knots, which the SDK leaves as its memory holds them,
  zeros most often (zeros here); a surface missing either is dropped;
- an order below 1 or above 24 (:data:`MAX_ORDER`) drops the shape; an
  order of 1, degree 0, does not, and the twin refuses it;
- a surface whose v count is 0 and u count is not is dropped, and so is one
  whose v order passes its u order by more than (u count - 1) times its v
  count, whatever its forms: ``u * v + order_u < v + order_v``;
- a weight at or below 1e-5 (:data:`WEIGHT_FLOOR`) drops a curve or a
  surface; nan and inf pass, and the twin refuses them;
- a surface's ``Points`` holds exactly its u by v points or the surface is
  dropped; a surface with no ``Points`` record holds u by v points of
  zeros, their weights too;
- a line's index past its points reads as 0 and ends no line, but a last
  one past its points drops the line; a line holding no index array, or one
  of another type, runs through every point once;
- a shape the SDK drops is no object of its scene: its node holds no
  attribute (:func:`kept`).

The SDK's process dies on a curve with no ``Points`` record whose knots fit
no point, a curve with no ``Order`` record and no point, a periodic curve of
order -1, a surface of a negative count and a surface of no point whose
orders are no ints: :func:`kept` reads the first as a curve of no point and
drops the others.
"""

import numpy as np

from cgmath.formats._native import records

__all__ = ["MAX_ORDER", "WEIGHT_FLOOR", "kept", "read_curve", "read_lines", "read_surface"]

# a NURBS weight at or below this drops its shape (measured: 1e-5 drops a
# curve and a surface, the next double above it does not)
WEIGHT_FLOOR = 1e-5

# the highest order the SDK reads, a curve's or each of a surface's
MAX_ORDER = 24

# a form as the SDK spells it, lower case -> as _load._span names it
_FORMS = {"open": "open", "closed": "closed", "periodic": "periodic"}

_EMPTY                 = np.zeros(0)
_EMPTY.flags.writeable = False


def _ints(record, name: str, count: int):
    """the first ``count`` values of ``record``'s child ``name`` as the SDK
    reads them: 32-bit or 64-bit ints, the latter cut to their low 32 bits;
    None for no such child, fewer values or one of another type"""
    kid = record.first(name)
    if kid is None:
        return None
    held = kid.thaw().values
    if len(held) < count:
        return None
    out = []
    for value in held[:count]:
        if type(value) is not int and type(value) is not records.Long:
            return None
        out.append((int(value) + 2**31) % 2**32 - 2**31)
    return out


def _forms(record, count: int):
    """the first ``count`` forms ``record``'s ``Form`` child holds, "open",
    "closed" or "periodic" each; None for no such child, fewer values, or
    one the SDK does not know"""
    kid = record.first("Form")
    if kid is None or len(kid.values) < count:
        return None
    out = []
    for value in kid.values[:count]:
        form = _FORMS.get(value.partition("\x00")[0].lower()) if type(value) is str else None
        if form is None:
            return None
        out.append(form)
    return out


def _doubles(record, name: str) -> np.ndarray:
    """the doubles ``record``'s child ``name`` holds, read only; empty for no
    such child, one holding no value or an array of another type"""
    values = record.array(name)
    return _EMPTY if values is None or values.dtype != np.float64 else values


def _knots(count: int, order: int, form: str) -> int:
    """the count of knots the SDK holds for ``count`` points of an order and a form"""
    if form == "open":
        return count + order
    if form == "closed":
        return count + order + 1
    return count + 2 * order - 1


def _knot_vector(record, name: str, wanted: int):
    """``(there, knots)``: whether ``record`` holds a child ``name``, and its
    doubles, read only; ``knots`` None where the child is there and is no
    array of ``wanted`` doubles, which drops the shape"""
    if record.first(name) is None:
        return False, None
    values = record.array(name)
    if values is None or values.dtype != np.float64 or len(values) != wanted:
        return True, None
    return True, values


def _light(weights) -> bool:
    """whether a weight is at or below :data:`WEIGHT_FLOOR`, which drops its shape"""
    return bool((weights <= WEIGHT_FLOOR).any())


def _curve(shape):
    """``(order, form, points, knots)`` of a curve's ``Geometry`` object as the
    SDK holds it, the points (count * 4,) and the knots as many as its form
    makes, both read only, ``knots`` None for no ``KnotVector`` record; None
    for a curve the SDK drops"""
    record = shape.record
    order  = _ints(record, "Order", 1)
    form   = _forms(record, 1)
    if order is None or form is None or not 1 <= order[0] <= MAX_ORDER:
        return None
    order, form = order[0], form[0]
    points = _doubles(record, "Points")
    if len(points) % 4:
        return None
    there, knots = _knot_vector(record, "KnotVector", _knots(len(points) // 4, order, form))
    if there and knots is None:
        return None
    if _light(points[3::4]):
        return None
    return order, form, points, knots


def _line(shape):
    """``(points, index, ends)`` of a line's ``Geometry`` object as the SDK
    holds it: its points (count * 3,), read only, the point of each place of
    its index array, int32, and whether a line ends there, bool; None for a
    line the SDK drops"""
    record = shape.record
    points = _doubles(record, "Points")
    if len(points) % 3:
        return None
    stream = record.array("PointsIndex")
    if stream is None or stream.dtype != np.int32 or not len(stream):
        return points, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=bool)
    ends   = stream < 0
    index  = np.where(ends, ~stream, stream)
    inside = index < len(points) // 3
    if not inside[-1]:
        return None
    return points, np.where(inside, index, 0).astype(np.int32), ends & inside


def _surface(shape):
    """``(orders, counts, forms, points, knots_u, knots_v)`` of a surface's
    ``Geometry`` object as the SDK holds it, u then v each, the points
    (count_u * count_v * 4,), u fastest, the knots as many as each form
    makes; None for a surface the SDK drops"""
    record = shape.record
    orders = _ints(record, "NurbsSurfaceOrder", 2)
    counts = _ints(record, "Dimensions", 2)
    forms  = _forms(record, 2)
    if orders is None or counts is None or forms is None:
        return None
    (order_u, order_v), (count_u, count_v) = orders, counts
    if not (1 <= order_u <= MAX_ORDER and 1 <= order_v <= MAX_ORDER) or count_u < 0 or count_v < 0:
        return None
    if count_v == 0 and count_u > 0 or count_u * count_v + order_u < count_v + order_v:
        return None
    _, knots_u = _knot_vector(record, "KnotVectorU", _knots(count_u, order_u, forms[0]))
    _, knots_v = _knot_vector(record, "KnotVectorV", _knots(count_v, order_v, forms[1]))
    if knots_u is None or knots_v is None:
        return None
    total = count_u * count_v * 4
    if record.first("Points") is None:
        return orders, counts, forms, np.zeros(total), knots_u, knots_v
    points = _doubles(record, "Points")
    if len(points) != total or _light(points[3::4]):
        return None
    return orders, counts, forms, points, knots_u, knots_v


def kept(shape) -> bool:
    """whether the SDK reads the NURBS curve, line or NURBS surface of
    ``Geometry`` object ``shape`` at all: it leaves one whose records it
    does not take (see the module's notes) off its node, which then holds no
    attribute. True for any other kind of object"""
    sub = shape.sub
    if sub == "NurbsCurve":
        return _curve(shape) is not None
    if sub == "Line":
        return _line(shape) is not None
    if sub == "NurbsSurface":
        return _surface(shape) is not None
    return True


def _held(shape, read, label: str, what: str):
    """``read(shape)``, ValueError for a shape the SDK does not read, which
    no node holds (:func:`kept`)"""
    held = read(shape)
    if held is None:
        raise ValueError(f"load_fbx: {label} is no {what} the fbx sdk reads; its node holds no attribute")
    return held


def read_curve(reading, at: int) -> dict:
    """the NURBS curve on the node at place ``at`` of the file's nodes: its
    points, weights, degree, form and knots (``_load._span``,
    ``_load._apart``); ValueError for a node holding a geometric transform.
    The twin of ``_load._read_curve``"""
    from cgmath.formats._load import _apart, _span
    from cgmath.formats._native.read_mesh import refuse_offset

    node  = reading.found[at][0]
    label = f"the curve on node {node.name!r}"
    refuse_offset(node, label, "a curve")
    order, form, points, knots = _held(reading.attribute(node), _curve, label, "curve")
    degree = order - 1
    held   = np.array(points, dtype=np.float64).reshape(-1, 4)
    knots  = np.zeros(_knots(len(held), order, form)) if knots is None else np.array(knots, dtype=np.float64)
    held, periodic, knots = _span(held, knots, degree, form, label)
    points, weights = _apart(held, label)
    return {
        "node":     at,
        "label":    label,
        "points":   points,
        "weights":  weights,
        "degree":   degree,
        "periodic": periodic,
        "knots":    knots,
    }


def read_lines(reading, at: int) -> list:
    """the polylines of the line on the node at place ``at`` of the file's
    nodes, each a curve of degree 1 holding no knots; ValueError for a node
    holding a geometric transform, or a line of one point. The twin of
    ``_load._read_lines``"""
    from cgmath.formats._native.read_mesh import refuse_offset

    node  = reading.found[at][0]
    label = f"the curve on node {node.name!r}"
    refuse_offset(node, label, "a curve")
    points, index, ends = _held(reading.attribute(node), _line, label, "line")
    points = np.array(points, dtype=np.float64).reshape(-1, 3)
    # the points each line runs through, and where each line ends in them
    indices = index if len(index) else np.arange(len(points))
    ends    = np.flatnonzero(ends).tolist()
    if len(indices) and (not ends or ends[-1] != len(indices) - 1):
        ends.append(len(indices) - 1)
    found, start = [], 0
    for end in ends:
        line  = indices[start : end + 1]
        start = end + 1
        if len(line) < 2:
            raise ValueError(f"load_fbx: {label} holds a line of {len(line)} point, which is no curve")
        found.append({
            "node":     at,
            "label":    label,
            "points":   points[line],
            "weights":  None,
            "degree":   1,
            "periodic": False,
            "knots":    None,
        })
    return found


def read_surface(reading, at: int) -> dict:
    """the NURBS surface on the node at place ``at`` of the file's nodes:
    its points and weights ``[u][v]`` (the file runs u fastest,
    ``_load._apart``) and each direction's degree, form and knots
    (``_load._span``); ValueError for a node holding a geometric transform.
    The twin of ``_load._read_surface``"""
    from cgmath.formats._load import _apart, _span
    from cgmath.formats._native.read_mesh import refuse_offset

    node  = reading.found[at][0]
    label = f"the surface on node {node.name!r}"
    refuse_offset(node, label, "a surface")
    orders, counts, forms, points, knots_u, knots_v = _held(reading.attribute(node), _surface, label, "surface")
    count_u, count_v = counts
    points = np.array(points, dtype=np.float64).reshape(-1, 4)
    if len(points) != count_u * count_v:
        raise ValueError(f"load_fbx: {label} holds {len(points)} control points, not its {count_u} by {count_v}")
    degree_u = orders[0] - 1
    degree_v = orders[1] - 1
    # the file's point v * count_u + u is ours [u][v]
    points  = points.reshape(count_v, count_u, 4).transpose(1, 0, 2)
    knots_u = np.array(knots_u, dtype=np.float64)
    knots_v = np.array(knots_v, dtype=np.float64)
    points, periodic_u, knots_u = _span(points, knots_u, degree_u, forms[0], label, " in u")
    across = points.transpose(1, 0, 2)
    across, periodic_v, knots_v = _span(across, knots_v, degree_v, forms[1], label, " in v")
    points, weights = _apart(across.transpose(1, 0, 2), label)
    return {
        "node":       at,
        "label":      label,
        "points":     points,
        "weights":    weights,
        "degree_u":   degree_u,
        "degree_v":   degree_v,
        "periodic_u": periodic_u,
        "periodic_v": periodic_v,
        "knots_u":    knots_u,
        "knots_v":    knots_v,
    }
