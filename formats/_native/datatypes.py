"""
The data types of a property: what the SDK reads the type of a ``P``
record as, and the type it writes for each of its data types.

A property is a record ``P: name, type, label, flags, value ...``. The SDK
gives it a data type, which has a name (``Number``, ``Color``, ``Lcl
Translation`` ...) and a value type (an ``EFbxType``: ``eFbxDouble``,
``eFbxDouble3`` ...), and takes it from the label where the label names a
data type, else from the type: ``"double", "Vector"`` is a Vector, its
value read as (2.5, 0, 0) from a 2.5. A record whose type and label name
no data type makes no property at all, whatever its values: not even one
the object holds by its class, which keeps its default. A data type's own
name is found in either case (``NUMBER`` reads as ``Number``), a name for
files only as the SDK spells it (``double`` is a Number, ``Double`` and
``DOUBLE`` are none), and neither with a space more (``" Number"``).
:func:`data_type` follows those rules on :data:`TYPES`.

The SDK writes a property of its object's own class, and an animatable user
one, with its data type's name in ``type`` and an empty label (``"Lcl
Translation", ""``, ``"Number", ""``); any other user property with its
data type's name for files in ``type`` and the data type's own name in
``label``, unless the two spell one name: :data:`WRITTEN` (``"double",
"Number"``, ``"ColorRGB", "Lcl Translation"``, ``"bool", ""``).

Measured with SDK 2020.3.10 (its Python binding, in Maya 2025):

- reading: a user property of each of 868 type strings put into a file the
  SDK wrote, and the file read back by it. The strings: the SDK's 112 data
  type names, the 40 its writer puts in ``type`` (below), the 34 the sample
  files hold (object records and templates alike), 92 guesses (``Double``,
  ``Vector3``, ``FbxDouble``, ``Lcl_Translation``, ``" Number"`` ...) and
  up to five case variants of each. 524 made a property, each of the name
  and value type the manager's own lookup by name gives
  (``FbxManager.GetDataTypeFromName``); 344 made none, under any of five
  layouts of values. Then 87 pairs of a type and a label, and a second run
  of 694 strings and 234 pairs, which settle the rules above.
- writing: a user property of each of the binding's 112 data types
  (``fbx.Fbx*DT``; a property of ``FbxUndefinedDT`` crashes the SDK),
  once plain and once animatable, and properties holding each flag, a
  range, enum fields, a curve; exported, and their records read back.

The names the SDK reads are its 112 data types' own and 13 names for files
(``fbx.FbxGetDataTypeNameForIO``) that are none of them, each read as the
first data type that bears it: ``double`` is a Number, not a Real.
"""

__all__ = ["TYPES", "WRITTEN", "data_type", "type_name", "value_type"]

# What a property's record holds after its flags, by value type, as the SDK
# writes it. The SDK reads a value as its value type stores it, whatever the
# record holds: a Number held as an int reads 0.0.
#
#   eFbxChar, eFbxUChar          a byte (Z)
#   eFbxShort, eFbxUShort        16 bits (Y)
#   eFbxInt, eFbxUInt            32 bits (I)
#   eFbxBool                     32 bits (I), 0 or 1, never a C; an Action reads False whatever it holds
#   eFbxLongLong, eFbxULongLong  64 bits (L)
#   eFbxFloat, eFbxHalfFloat     a float (F)
#   eFbxDouble                   a double (D); 2, 3, 4 and 16 for eFbxDouble2, eFbxDouble3, eFbxDouble4, eFbxDouble4x4
#   eFbxEnum, eFbxEnumM          its index (I), then a user one its fields joined by "~" (S, "" for none); one
#                                of its object's class its index alone. eFbxEnumM is -17, which the binding
#                                leaves unnamed ("stringlist")
#   eFbxString, eFbxDateTime     a string (S), "" for a date never set
#   eFbxTime                     64 bits (L), a count of 1/46186158000 s; the SDK's FbxTime counts 1/141120000 s
#                                and converts
#   eFbxDistance                 a float (F), then its unit (S, "cm")
#   eFbxBlob                     its size in bytes (I), 0 for an empty one (the binding cannot set one's bytes)
#   eFbxReference, eFbxUndefined nothing; a reference's object is tied to it by a connection "OP"
#
# An animatable user number (eFbxChar to eFbxULongLong, eFbxHalfFloat and
# eFbxDouble; not eFbxBool nor eFbxFloat) holds its value, then its minimum
# and maximum, of its own type but doubles for an eFbxHalfFloat; a limit
# never set is written as the other one, both as the value when neither is.
# The SDK reads a second and a third value as the limits of any user
# number, an eFbxFloat and one not animatable too.
#
# The flags are letters, written in this order (read in any order, upper
# case alone):
#
#   A   animatable (eAnimatable)
#   +   animated: written where a curve node drives the property, whatever eAnimated says; read as eAnimated
#   U   user defined (eUserDefined)
#   H   hidden (eHidden)
#   L   locked: alone, all four members (eLockedAll); else followed by the mask of the members locked, 1 the
#       first (eLockedMember0), 2 the second, 4 the third, 8 the fourth: "L7" the first three
#   M   muted (eMutedMember0 to 3, eMutedAll), its digits as L's
#
# eStatic, eImported and the UI flags are not written; a property flagged
# eNotSavable is not written at all.

# {type string: (value type, data type name)} of every type the SDK reads:
# the data types' own names, found in either case, then the names for files
TYPES = {
    "Byte":                      ("eFbxChar", "Byte"),
    "UByte":                     ("eFbxUChar", "UByte"),
    "Short":                     ("eFbxShort", "Short"),
    "UShort":                    ("eFbxUShort", "UShort"),
    "UInteger":                  ("eFbxUInt", "UInteger"),
    "LongLong":                  ("eFbxLongLong", "LongLong"),
    "ULongLong":                 ("eFbxULongLong", "ULongLong"),
    "HalfFloat":                 ("eFbxHalfFloat", "HalfFloat"),
    "Bool":                      ("eFbxBool", "Bool"),
    "Integer":                   ("eFbxInt", "Integer"),
    "Float":                     ("eFbxFloat", "Float"),
    "Number":                    ("eFbxDouble", "Number"),
    "Vector2":                   ("eFbxDouble2", "Vector2"),
    "Vector":                    ("eFbxDouble3", "Vector"),
    "Vector4":                   ("eFbxDouble4", "Vector4"),
    "Matrix":                    ("eFbxDouble4x4", "Matrix"),
    "Enum":                      ("eFbxEnum", "Enum"),
    "stringlist":                ("eFbxEnumM", "stringlist"),
    "Time":                      ("eFbxTime", "Time"),
    "TimeCode":                  ("eFbxDouble3", "TimeCode"),
    "Reference":                 ("eFbxReference", "Reference"),
    "KString":                   ("eFbxString", "KString"),
    "charptr":                   ("eFbxString", "charptr"),
    "Action":                    ("eFbxBool", "Action"),
    "event":                     ("eFbxUndefined", "event"),
    "Compound":                  ("eFbxUndefined", "Compound"),
    "Blob":                      ("eFbxBlob", "Blob"),
    "Distance":                  ("eFbxDistance", "Distance"),
    "DateTime":                  ("eFbxDateTime", "DateTime"),
    "Color":                     ("eFbxDouble3", "Color"),
    "ColorAndAlpha":             ("eFbxDouble4", "ColorAndAlpha"),
    "object":                    ("eFbxReference", "object"),
    "ReferenceProperty":         ("eFbxReference", "ReferenceProperty"),
    "Real":                      ("eFbxDouble", "Real"),
    "Translation":               ("eFbxDouble3", "Translation"),
    "Rotation":                  ("eFbxDouble3", "Rotation"),
    "Scaling":                   ("eFbxDouble3", "Scaling"),
    "Quaternion":                ("eFbxDouble4", "Quaternion"),
    "Lcl Translation":           ("eFbxDouble3", "Lcl Translation"),
    "Lcl Rotation":              ("eFbxDouble3", "Lcl Rotation"),
    "Lcl Scaling":               ("eFbxDouble3", "Lcl Scaling"),
    "Lcl Quaternion":            ("eFbxDouble4", "Lcl Quaternion"),
    "Matrix Transformation":     ("eFbxDouble4x4", "Matrix Transformation"),
    "Matrix Translation":        ("eFbxDouble4x4", "Matrix Translation"),
    "Matrix Rotation":           ("eFbxDouble4x4", "Matrix Rotation"),
    "Matrix Scaling":            ("eFbxDouble4x4", "Matrix Scaling"),
    "Emissive":                  ("eFbxDouble3", "Emissive"),
    "EmissiveFactor":            ("eFbxDouble", "EmissiveFactor"),
    "Ambient":                   ("eFbxDouble3", "Ambient"),
    "AmbientFactor":             ("eFbxDouble", "AmbientFactor"),
    "Diffuse":                   ("eFbxDouble3", "Diffuse"),
    "DiffuseFactor":             ("eFbxDouble", "DiffuseFactor"),
    "NormalMap":                 ("eFbxDouble3", "NormalMap"),
    "Bump":                      ("eFbxDouble", "Bump"),
    "Transparent":               ("eFbxDouble3", "Transparent"),
    "TransparencyFactor":        ("eFbxDouble", "TransparencyFactor"),
    "Specular":                  ("eFbxDouble3", "Specular"),
    "SpecularFactor":            ("eFbxDouble", "SpecularFactor"),
    "Shininess":                 ("eFbxDouble", "Shininess"),
    "Reflection":                ("eFbxDouble3", "Reflection"),
    "ReflectionFactor":          ("eFbxDouble", "ReflectionFactor"),
    "Displacement":              ("eFbxDouble3", "Displacement"),
    "VectorDisplacement":        ("eFbxDouble3", "VectorDisplacement"),
    "Unknown Factor":            ("eFbxDouble", "Unknown Factor"),
    "Unknown texture":           ("eFbxDouble3", "Unknown texture"),
    "Url":                       ("eFbxString", "Url"),
    "XRefUrl":                   ("eFbxString", "XRefUrl"),
    "LayerElementUndefined":     ("eFbxUndefined", "LayerElementUndefined"),
    "LayerElementNormal":        ("eFbxDouble4", "LayerElementNormal"),
    "LayerElementBinormal":      ("eFbxDouble4", "LayerElementBinormal"),
    "LayerElementTangent":       ("eFbxDouble4", "LayerElementTangent"),
    "LayerElementMaterial":      ("eFbxReference", "LayerElementMaterial"),
    "LayerElementTexture":       ("eFbxReference", "LayerElementTexture"),
    "LayerElementPolygonGroup":  ("eFbxInt", "LayerElementPolygonGroup"),
    "LayerElementUV":            ("eFbxDouble2", "LayerElementUV"),
    "LayerElementVertexColor":   ("eFbxDouble4", "LayerElementVertexColor"),
    "LayerElementSmoothing":     ("eFbxInt", "LayerElementSmoothing"),
    "LayerElementCrease":        ("eFbxDouble", "LayerElementCrease"),
    "LayerElementHole":          ("eFbxBool", "LayerElementHole"),
    "LayerElementUserData":      ("eFbxReference", "LayerElementUserData"),
    "LayerElementVisibility":    ("eFbxBool", "LayerElementVisibility"),
    "Intensity":                 ("eFbxDouble", "Intensity"),
    "Cone angle":                ("eFbxDouble", "Cone angle"),
    "Fog":                       ("eFbxDouble", "Fog"),
    "Shape":                     ("eFbxDouble", "Shape"),
    "FieldOfView":               ("eFbxDouble", "FieldOfView"),
    "FieldOfViewX":              ("eFbxDouble", "FieldOfViewX"),
    "FieldOfViewY":              ("eFbxDouble", "FieldOfViewY"),
    "OpticalCenterX":            ("eFbxDouble", "OpticalCenterX"),
    "OpticalCenterY":            ("eFbxDouble", "OpticalCenterY"),
    "Roll":                      ("eFbxDouble", "Roll"),
    "Camera Index":              ("eFbxInt", "Camera Index"),
    "TimeWarp":                  ("eFbxDouble", "TimeWarp"),
    "Visibility":                ("eFbxDouble", "Visibility"),
    "Visibility Inheritance":    ("eFbxBool", "Visibility Inheritance"),
    "Translation UV":            ("eFbxDouble3", "Translation UV"),
    "Scaling UV":                ("eFbxDouble3", "Scaling UV"),
    "TextureRotation":           ("eFbxDouble3", "TextureRotation"),
    "HSB":                       ("eFbxDouble3", "HSB"),
    "Orientation":               ("eFbxDouble3", "Orientation"),
    "Look at":                   ("eFbxDouble3", "Look at"),
    "Occlusion":                 ("eFbxDouble", "Occlusion"),
    "Weight":                    ("eFbxDouble", "Weight"),
    "IK Reach Translation":      ("eFbxDouble", "IK Reach Translation"),
    "IK Reach Rotation":         ("eFbxDouble", "IK Reach Rotation"),
    "Presets":                   ("eFbxEnum", "Presets"),
    "Statistics":                ("eFbxString", "Statistics"),
    "Units":                     ("eFbxString", "Units"),
    "Warning":                   ("eFbxString", "Warning"),
    "Web":                       ("eFbxString", "Web"),
    "TextLine":                  ("eFbxString", "TextLine"),
    "Alias":                     ("eFbxEnum", "Alias"),
    # the names for files that are no data type's own, found only as spelled here
    "bool":      ("eFbxBool", "Bool"),
    "int":       ("eFbxInt", "Integer"),
    "float":     ("eFbxFloat", "Float"),
    "double":    ("eFbxDouble", "Number"),
    "Vector2D":  ("eFbxDouble2", "Vector2"),
    "Vector3D":  ("eFbxDouble3", "Vector"),
    "Vector4D":  ("eFbxDouble4", "Vector4"),
    "matrix4x4": ("eFbxDouble4x4", "Matrix"),
    "enum":      ("eFbxEnum", "Enum"),
    "KTime":     ("eFbxTime", "Time"),
    "KTimeCode": ("eFbxDouble3", "TimeCode"),
    "ColorRGB":  ("eFbxDouble3", "Color"),
    "ColorRGBA": ("eFbxDouble4", "ColorAndAlpha"),
}

# {data type name: (type, label)} the SDK writes a user property of that
# data type with, one not animatable
WRITTEN = {
    "Byte":                      ("Byte", ""),
    "UByte":                     ("UByte", ""),
    "Short":                     ("Short", ""),
    "UShort":                    ("UShort", ""),
    "UInteger":                  ("UInteger", ""),
    "LongLong":                  ("LongLong", ""),
    "ULongLong":                 ("ULongLong", ""),
    "HalfFloat":                 ("HalfFloat", ""),
    "Bool":                      ("bool", ""),
    "Integer":                   ("int", "Integer"),
    "Float":                     ("float", ""),
    "Number":                    ("double", "Number"),
    "Vector2":                   ("Vector2D", "Vector2"),
    "Vector":                    ("Vector3D", "Vector"),
    "Vector4":                   ("Vector4D", "Vector4"),
    "Matrix":                    ("matrix4x4", "Matrix"),
    "Enum":                      ("enum", ""),
    "stringlist":                ("stringlist", ""),
    "Time":                      ("KTime", "Time"),
    "TimeCode":                  ("KTimeCode", "TimeCode"),
    "Reference":                 ("ReferenceProperty", "Reference"),
    "KString":                   ("KString", ""),
    "charptr":                   ("charptr", ""),
    "Action":                    ("Action", ""),
    "event":                     ("event", ""),
    "Compound":                  ("Compound", ""),
    "Blob":                      ("Blob", ""),
    "Distance":                  ("Distance", ""),
    "DateTime":                  ("DateTime", ""),
    "Color":                     ("ColorRGB", "Color"),
    "ColorAndAlpha":             ("ColorRGBA", "ColorAndAlpha"),
    "object":                    ("object", ""),
    "ReferenceProperty":         ("ReferenceProperty", ""),
    "Real":                      ("double", "Real"),
    "Translation":               ("ColorRGB", "Translation"),
    "Rotation":                  ("ColorRGB", "Rotation"),
    "Scaling":                   ("ColorRGB", "Scaling"),
    "Quaternion":                ("ColorRGBA", "Quaternion"),
    "Lcl Translation":           ("ColorRGB", "Lcl Translation"),
    "Lcl Rotation":              ("ColorRGB", "Lcl Rotation"),
    "Lcl Scaling":               ("ColorRGB", "Lcl Scaling"),
    "Lcl Quaternion":            ("ColorRGBA", "Lcl Quaternion"),
    "Matrix Transformation":     ("matrix4x4", "Matrix Transformation"),
    "Matrix Translation":        ("matrix4x4", "Matrix Translation"),
    "Matrix Rotation":           ("matrix4x4", "Matrix Rotation"),
    "Matrix Scaling":            ("matrix4x4", "Matrix Scaling"),
    "Emissive":                  ("ColorRGB", "Emissive"),
    "EmissiveFactor":            ("double", "EmissiveFactor"),
    "Ambient":                   ("ColorRGB", "Ambient"),
    "AmbientFactor":             ("double", "AmbientFactor"),
    "Diffuse":                   ("ColorRGB", "Diffuse"),
    "DiffuseFactor":             ("double", "DiffuseFactor"),
    "NormalMap":                 ("ColorRGB", "NormalMap"),
    "Bump":                      ("double", "Bump"),
    "Transparent":               ("ColorRGB", "Transparent"),
    "TransparencyFactor":        ("double", "TransparencyFactor"),
    "Specular":                  ("ColorRGB", "Specular"),
    "SpecularFactor":            ("double", "SpecularFactor"),
    "Shininess":                 ("double", "Shininess"),
    "Reflection":                ("ColorRGB", "Reflection"),
    "ReflectionFactor":          ("double", "ReflectionFactor"),
    "Displacement":              ("ColorRGB", "Displacement"),
    "VectorDisplacement":        ("ColorRGB", "VectorDisplacement"),
    "Unknown Factor":            ("double", "Unknown Factor"),
    "Unknown texture":           ("ColorRGB", "Unknown texture"),
    "Url":                       ("KString", "Url"),
    "XRefUrl":                   ("KString", "XRefUrl"),
    "LayerElementUndefined":     ("event", "LayerElementUndefined"),
    "LayerElementNormal":        ("ColorRGBA", "LayerElementNormal"),
    "LayerElementBinormal":      ("ColorRGBA", "LayerElementBinormal"),
    "LayerElementTangent":       ("ColorRGBA", "LayerElementTangent"),
    "LayerElementMaterial":      ("ReferenceProperty", "LayerElementMaterial"),
    "LayerElementTexture":       ("ReferenceProperty", "LayerElementTexture"),
    "LayerElementPolygonGroup":  ("int", "LayerElementPolygonGroup"),
    "LayerElementUV":            ("Vector2D", "LayerElementUV"),
    "LayerElementVertexColor":   ("ColorRGBA", "LayerElementVertexColor"),
    "LayerElementSmoothing":     ("int", "LayerElementSmoothing"),
    "LayerElementCrease":        ("double", "LayerElementCrease"),
    "LayerElementHole":          ("Action", "LayerElementHole"),
    "LayerElementUserData":      ("ReferenceProperty", "LayerElementUserData"),
    "LayerElementVisibility":    ("Action", "LayerElementVisibility"),
    "Intensity":                 ("double", "Intensity"),
    "Cone angle":                ("double", "Cone angle"),
    "Fog":                       ("double", "Fog"),
    "Shape":                     ("double", "Shape"),
    "FieldOfView":               ("double", "FieldOfView"),
    "FieldOfViewX":              ("double", "FieldOfViewX"),
    "FieldOfViewY":              ("double", "FieldOfViewY"),
    "OpticalCenterX":            ("double", "OpticalCenterX"),
    "OpticalCenterY":            ("double", "OpticalCenterY"),
    "Roll":                      ("double", "Roll"),
    "Camera Index":              ("int", "Camera Index"),
    "TimeWarp":                  ("double", "TimeWarp"),
    "Visibility":                ("double", "Visibility"),
    "Visibility Inheritance":    ("Visibility Inheritance", ""),
    "Translation UV":            ("ColorRGB", "Translation UV"),
    "Scaling UV":                ("ColorRGB", "Scaling UV"),
    "TextureRotation":           ("ColorRGB", "TextureRotation"),
    "HSB":                       ("ColorRGB", "HSB"),
    "Orientation":               ("ColorRGB", "Orientation"),
    "Look at":                   ("ColorRGB", "Look at"),
    "Occlusion":                 ("double", "Occlusion"),
    "Weight":                    ("double", "Weight"),
    "IK Reach Translation":      ("double", "IK Reach Translation"),
    "IK Reach Rotation":         ("double", "IK Reach Rotation"),
    "Presets":                   ("Presets", ""),
    "Statistics":                ("Statistics", ""),
    "Units":                     ("Units", ""),
    "Warning":                   ("Warning", ""),
    "Web":                       ("Web", ""),
    "TextLine":                  ("TextLine", ""),
    "Alias":                     ("Alias", ""),
}

# the data types by their own names in lower case
_FOLDED = {held[1].lower(): held for held in TYPES.values()}


def _named(name):
    """(value type, data type name) of a name as the SDK finds it, None for none"""
    if not name or type(name) is not str:
        return None
    held = TYPES.get(name)
    return _FOLDED.get(name.lower()) if held is None else held


def data_type(type_string: str, label: str = ""):
    """(value type, data type name) of a property whose record holds that
    type and label: the label's where it names a data type, else the
    type's; None where neither does, a record the SDK makes no property of"""
    held = _named(label)
    return _named(type_string) if held is None else held


def value_type(type_string: str, label: str = ""):
    """the name of the ``EFbxType`` the SDK reads a property of that type and
    label as ("eFbxDouble", "eFbxDouble3" ...; "eFbxUndefined" for a
    Compound); None for one it makes no property of"""
    held = data_type(type_string, label)
    return None if held is None else held[0]


def type_name(type_string: str, label: str = ""):
    """the name of the data type the SDK reads a property of that type and
    label as ("Number", "Color" ...); None for one it makes no property of"""
    held = data_type(type_string, label)
    return None if held is None else held[1]
