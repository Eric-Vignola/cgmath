"""
The user defined attributes of a node of a binary fbx file, as specs:
``cgmath.hierarchy.hierarchy._fbx_user_attributes`` on the node's own
records.

A user defined property is a ``P`` record flagged ``U``. A node
``save_fbx`` wrote comes back with the specs it had, kept in a hidden
property, its values read from the properties, or kept there too for a
value a property cannot give back. Any other property reads the way
Maya's own FBX importer reads it.
"""

import json
import urllib.parse
import warnings

from cgmath.formats._native.datatypes import data_type

__all__ = ["user_attributes"]

# the hidden property keeping a node's specs, and what a stringArray's
# string starts with (cgmath.formats.fbx.FbxExporter)
USER_ATTR_SPECS   = "cgmath:userAttributes"
STRING_ARRAY_MARK = "cgmath:stringArray:"

# the value type save_fbx writes an attribute of each kind as
# (FbxExporter._USER_ATTR_TYPE_MAP)
_WRITTEN_AS = {
    "string":       "eFbxString",
    "stringArray":  "eFbxString",
    "bool":         "eFbxBool",
    "short":        "eFbxShort",
    "int":          "eFbxInt",
    "long":         "eFbxInt",
    "byte":         "eFbxUChar",
    "char":         "eFbxChar",
    "enum":         "eFbxEnum",
    "float":        "eFbxDouble",
    "double":       "eFbxDouble",
    "doubleAngle":  "eFbxDouble",
    "doubleLinear": "eFbxDouble",
    "double3":      "eFbxDouble3",
    "float3":       "eFbxDouble3",
}

# the kind of attribute Maya's importer makes of a property of each value type
_INFERRED = {
    "eFbxDouble":  "double",
    "eFbxFloat":   "float",
    "eFbxInt":     "long",
    "eFbxShort":   "short",
    "eFbxUChar":   "byte",
    "eFbxChar":    "char",
    "eFbxBool":    "bool",
    "eFbxEnum":    "enum",
    "eFbxString":  "string",
    "eFbxDouble3": "double3",
}

_FLOATS = ("double", "float", "doubleAngle", "doubleLinear")


def _text(value) -> str:
    """a string of the file; UnicodeDecodeError for one that is not UTF-8,
    which the records hold with its odd bytes escaped"""
    text = str(value)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise UnicodeDecodeError("utf-8", text.encode("utf-8", "surrogateescape"), 0, 1, "invalid start byte") from None
    return text


def _number(row, at: int = 4) -> float:
    """a double the row holds, 0.0 for none: the SDK reads a value as the
    property's type stores it, a number held as an int as 0.0"""
    held = row[at] if len(row) > at else 0.0
    return float(held) if isinstance(held, float) else 0.0


def _whole(row, value_type: str) -> int:
    """the whole number the row holds, as its value type stores it"""
    held = row[4] if len(row) > 4 else 0
    if isinstance(held, (bool, float)) or not isinstance(held, int):
        return 0
    if value_type == "eFbxChar" and held > 127:
        return held - 256
    return int(held)


def _value(row, kind: str, value_type: str):
    """a property's value, as a ``kind`` attribute holds it; raises
    UnicodeDecodeError for a string that is not UTF-8"""
    if kind in _FLOATS:
        return _number(row)
    if kind == "bool":
        return bool(_whole(row, value_type))
    if kind in ("string", "stringArray"):
        return _text(row[4]) if len(row) > 4 and isinstance(row[4], str) else ""
    if kind in ("double3", "float3"):
        return [_number(row, at) for at in (4, 5, 6)]
    # whole numbers, and an enum's position in its field list
    return _whole(row, value_type)


def _string_array(text: str):
    """the list a stringArray's string holds, None for any other string"""
    if not text.startswith(STRING_ARRAY_MARK):
        return None
    # save_fbx %-escapes the json
    try:
        items = json.loads(urllib.parse.unquote(text[len(STRING_ARRAY_MARK) :]))
    except ValueError:
        return None
    if isinstance(items, list) and all(isinstance(x, str) for x in items):
        return items
    return None


def _written_specs(node) -> dict:
    """the specs save_fbx kept on a node, by name; {} for one it did not write"""
    from cgmath.hierarchy.hierarchy import _user_attr_type

    row = node.rows.get(USER_ATTR_SPECS)
    if row is None or len(row) < 5:
        return {}
    try:
        specs = json.loads(urllib.parse.unquote(str(row[4])))
    except ValueError:
        return {}
    if not isinstance(specs, dict):
        return {}
    return {
        name: spec for name, spec in specs.items() if isinstance(spec, dict) and isinstance(_user_attr_type(spec), str)
    }


def _holds(spec: dict, value, raw) -> bool:
    """whether a property read as ``raw`` holds what save_fbx wrote for the
    attribute ``spec`` holding ``value``, binary or ASCII"""
    from cgmath.formats.fbx import _ascii_read_back, _user_property_value
    from cgmath.hierarchy.hierarchy import _user_attr_type

    held = _user_property_value(spec, value)
    return raw in (held, _ascii_read_back(held, _user_attr_type(spec)))


def _kept_attr(spec: dict, raw):
    """a spec save_fbx kept, with its value from a property read as ``raw``;
    None for a stringArray whose string is not one. A value the property
    cannot give back is kept in the spec as ``[value]``, and taken while
    the property still holds what save_fbx wrote for it: one changed since
    wins"""
    from cgmath.hierarchy.hierarchy import _enum_fields, _user_attr_type

    kept = spec.get("value")
    if isinstance(kept, list) and len(kept) == 1:
        if _holds(spec, kept[0], raw):
            return {**spec, "value": kept[0]}
    elif "value" not in spec and _holds(spec, None, raw):
        return dict(spec)  # a string Maya has not set, still empty

    kind  = _user_attr_type(spec)
    value = raw
    if kind == "stringArray":
        value = _string_array(raw)
        if value is None:
            return None
    elif kind == "enum":
        # fbx keeps the position in the field list, Maya its own index
        enum_name = spec.get("enumName")
        fields    = _enum_fields(enum_name) if isinstance(enum_name, str) else []
        if 0 <= raw < len(fields):
            value = fields[raw][1]
    return {**spec, "value": value}


def _written_attr(row, name: str, value_type: str, written: dict):
    """a property save_fbx wrote, as ``{name: spec}``, a double3 or float3
    with its three children; None when its spec is missing or no longer fits"""
    from cgmath.hierarchy.hierarchy import _user_attr_type

    spec = written.get(name)
    kind = _user_attr_type(spec) if spec else None
    want = _WRITTEN_AS.get(kind)
    if want is None or want != value_type:
        return None

    raw = _value(row, kind, value_type)
    if kind not in ("double3", "float3"):
        attr = _kept_attr(spec, raw)
        return None if attr is None else {name: attr}

    children = [child for child, entry in written.items() if entry.get("parent") == name]
    if len(children) != 3 or any(_user_attr_type(written[child]) not in _FLOATS for child in children):
        return None

    attrs = {name: dict(spec)}
    for child, number in zip(children, raw):
        attrs[child] = _kept_attr(written[child], number)
    if "value" in spec:
        attrs[name]["value"] = [attrs[child]["value"] for child in children]
    return attrs


def _inferred_attr(row, name: str, held, node) -> dict:
    """a user defined property with no spec, as ``{name: spec}`` the way
    Maya's own FBX importer reads it; {} for a type it makes no attribute
    of, and, with a warning, for an enum with a field an enumName cannot
    hold"""
    from cgmath.hierarchy.hierarchy import _NEW_DATA_TYPES, _enum_fields

    value_type, type_name = held
    kind = _INFERRED.get(value_type)
    if kind is None:
        return {}

    keyable = "A" in row[3]
    value   = _value(row, kind, value_type)

    def spec(attr_type, held, parent=None, **extra):
        """a spec laid out as the SDK path lays one out (``hierarchy._fbx_inferred_attr``)"""
        if attr_type in _NEW_DATA_TYPES:
            made = {"dataType": attr_type}
        else:
            made = {"attributeType": attr_type}
        if held is not None:
            made["value"] = held
        made.update(extra)
        if parent is not None:
            made["parent"] = parent
        made["keyable"]     = keyable
        made["channel_box"] = False
        return made

    if kind == "string":
        items = _string_array(value)
        if items is not None:
            return {name: spec("stringArray", items)}
    elif kind == "enum":
        joined = _text(row[5]) if len(row) > 5 and isinstance(row[5], str) else ""
        fields = joined.split("~") if joined else []

        # an enumName splits fields at ":" and reads "k=2", or "k==2", as field
        # k, index 2: a file's field like that would come back as other fields,
        # so its enum is left out
        lost = [field for field in fields if _enum_fields(field) != [(field, 0)]]
        if lost:
            warnings.warn(
                f"user defined enum {node.name}.{name} left out: its field "
                f"{lost[0]!r} holds ':' or reads as a field and its index, which "
                "an enumName can't hold"
            )
            return {}
        return {name: spec("enum", value, enumName=":".join(fields))}
    elif kind == "double3":
        # a color is a float3 of R, G and B, any other vector a double3 of 0, 1, 2
        if type_name == "Color":
            kind, child, suffixes = "float3", "float", "RGB"
        else:
            kind, child, suffixes = "double3", "double", "012"

        attrs = {name: spec(kind, None, numberOfChildren=3)}
        for suffix, number in zip(suffixes, value):
            attrs[name + suffix] = spec(child, number, parent=name)
        return attrs

    return {name: spec(kind, value)}


def user_attributes(node) -> dict:
    """the user defined attributes of a node, as specs, parents first. A
    property whose name, string or enum field is not UTF-8 is left out, and
    so is one whose type the SDK makes no property of"""
    rows    = node.rows
    written = None
    attrs   = {}
    for name, row in rows.items():
        if len(row) < 4 or "U" not in row[3]:
            continue
        held = data_type(row[1], row[2])
        if held is None:
            continue
        if written is None:
            written = _written_specs(node)
        try:
            name = _text(name)
            attrs.update(_written_attr(row, name, held[0], written) or _inferred_attr(row, name, held, node))
        except UnicodeDecodeError:
            pass
    return attrs
