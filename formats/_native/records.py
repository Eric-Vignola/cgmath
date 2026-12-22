"""
The container of a binary fbx file, version 7.1 to 7.7: read and written
with numpy and zlib alone.

A file is a header, a list of records and a footer; a record is a name, a
list of values and a list of records. Nothing here knows what a record
means: :mod:`cgmath.formats._native.document` does.

A file read is not parsed through: a :class:`Record` parses its values and
its children the first time they are asked for, a record nobody asks for is
stepped over by the end offset its header holds, and an :class:`Array` stays
the bytes of the file until :meth:`Array.get`.

A file written is a list of :class:`Node`, or of records read off another
file, which go out as they came in, byte for byte.

The layout, measured on files of each version (Blender's write-up of 2013
covers the records, not the footer nor the ``Z`` value):

- 23 bytes ``Kaydara FBX Binary  \\0\\x1a\\0``, then the version, a uint32;
- a record: the offset of its end in the file, the count of its values and
  their size in bytes (three uint32, three uint64 from version 7500), the
  length of its name in one byte, the name, the values, the children;
- a list of records ends with an empty record, all zeros; a record's own
  list is there when it holds a child, or no value;
- a value: one byte of type, then ``Y`` int16, ``C`` one byte (a bool; a
  small number or a letter in a few records, read as its number), ``I`` int32,
  ``F`` float32, ``D`` float64, ``L`` int64, ``Z`` one byte, ``S`` a string
  and ``R`` raw bytes behind a uint32 length, and the arrays ``f d l i b c``
  behind a count, a packing (1 is zlib) and a byte size, three uint32;
- the footer: 16 bytes tied to the file's creation time (:data:`CLOSING`),
  zeros up to a multiple of 16 (16 of them when already there), 4 zeros,
  the version again, 120 zeros and 16 fixed bytes.

The SDK reads a file of version 7100, 7200 ... 7700 alone (:data:`TAKEN`;
"None of the registered readers can process the file" for any other
number between, measured on each), and reads nothing of one whose records
run outside the list they are in ("File is corrupted"). It reads a file
cut anywhere past the 16 bytes after the last record, and one whose footer
holds other bytes than these. An array that does not unpack, or is packed
in a way of no number known, it reads as one of no value (measured on a
mesh's points, polygons and normals and a curve's keys). An array that
unpacks to another count of values than it says the SDK reads too: it is
read here as its count of values, zeros after them where they fall short.
"""

import re
import struct
import zlib

import numpy as np

from cgmath.formats._fbx_io import FbxReadError

__all__ = [
    "Array",
    "Byte",
    "CLOSING",
    "Char",
    "CREATION_TIME",
    "FILE_ID",
    "FbxFormatError",
    "File",
    "Float",
    "Leaf",
    "Long",
    "Node",
    "Record",
    "Short",
    "TAKEN",
    "closing_of",
    "is_binary",
    "reads",
    "read_file",
    "to_bytes",
    "write_file",
]

MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"

# the versions read and written
OLDEST = 7100
NEWEST = 7700

# the versions between them a file is read at: the SDK refuses every other
TAKEN = (7100, 7200, 7300, 7400, 7500, 7600, 7700)

# the version from which a record's header holds 64-bit numbers
WIDE = 7500

# the last 16 bytes of every file
_TAIL = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")

# The SDK refuses a file ("File is corrupted") whose ``FileId`` record,
# ``CreationTime`` record and the 16 bytes after its last record do not
# agree (measured, SDK 2020.3): :func:`closing_of`. These three do, and are
# the ones every file written here holds: the creation time they spell is
# no real one.
CREATION_TIME = "1970-01-01 10:00:00:000"
FILE_ID       = bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")
CLOSING       = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")

# what the closing bytes are worked out with (:func:`closing_of`)
_KEY = bytes.fromhex("e24f7b5fcde4c86ddbd8fbd74058c678")

# a creation time's numbers as C's sscanf reads them by "%d-%d-%d %d:%d:%d:%d"
_SPACE  = re.compile(r"[ \t\n\r\f\v]*")
_NUMBER = re.compile(r"[ \t\n\r\f\v]*([+-]?[0-9]+)")
_TIME   = ("", "-", "-", " ", ":", ":", ":")

# the least and the most each of them may be: year, month, day, hour,
# minute, second, millisecond
_RANGES = ((0, 9999), (1, 12), (1, 31), (0, 23), (0, 59), (0, 59), (0, 999))

# an array of this many bytes or more is packed when written, as the SDK's
# exporter and Maya's pack theirs (measured: 1,020 bytes plain, 1,024 packed,
# whatever the type; zlib level 1)
PACK_FROM = 1024

_HEAD32   = struct.Struct("<III")
_HEAD64   = struct.Struct("<QQQ")
_U32      = struct.Struct("<I")
_I16      = struct.Struct("<h")
_I32      = struct.Struct("<i")
_I64      = struct.Struct("<q")
_F32      = struct.Struct("<f")
_F64      = struct.Struct("<d")
_ARRAY    = struct.Struct("<III")

# an array's type code -> its numpy type, and back
_DTYPES = {
    102: np.dtype("<f4"),
    100: np.dtype("<f8"),
    108: np.dtype("<i8"),
    105: np.dtype("<i4"),
    98:  np.dtype("?"),
    99:  np.dtype("u1"),
}
_CODES = {dtype: bytes([code]) for code, dtype in _DTYPES.items()}

# a value's type code -> the bytes it takes with its code, 0 for a string or
# raw bytes (a 32-bit size first), -1 for an array (its count, packing and size)
_STEPS = {89: 3, 67: 2, 73: 5, 70: 5, 68: 9, 76: 9, 90: 2, 83: 0, 82: 0, **{code: -1 for code in _DTYPES}}

# a record's name by its bytes, decoded once
_NAMES = {}


class FbxFormatError(FbxReadError, ValueError):
    """the bytes are no binary fbx file of a version read here; an
    ``FbxReadError``, as the SDK path raises for a file it does not read"""


class Long(int):
    """an int written as 64 bits (``L``): an object's id, a time"""

    __slots__ = ()


class Short(int):
    """an int written as 16 bits (``Y``)"""

    __slots__ = ()


class Byte(int):
    """an int written as one byte (``Z``), 0 to 255"""

    __slots__ = ()


class Float(float):
    """a float written as 32 bits (``F``)"""

    __slots__ = ()


class Char(int):
    """the byte behind a ``C`` where it is no plain bool: ``Shading`` holds
    the letter ``Y`` or ``T`` there (89, 84), a curve's extrapolation
    ``Type`` the letter of its kind"""

    __slots__ = ()


class Array:
    """an array among a record's values, the bytes of the file until asked for"""

    __slots__ = ("_buf", "_at", "count", "_packed", "_size", "dtype")

    def __init__(self, buf, at, count, packed, size, dtype):
        self._buf    = buf
        self._at     = at
        self.count   = count
        self._packed = packed
        self._size   = size
        self.dtype   = dtype

    def get(self) -> np.ndarray:
        """the values, (count,), read only: a view of the file's bytes where
        the file stores them plain, which may not be aligned. An array that
        does not unpack, or is packed in a way of no number known, holds no
        value; one whose bytes hold another count of values than it says is
        cut to its count, zeros after the values where they fall short, as
        the SDK reads such a file whole (measured)"""
        want = self.count * self.dtype.itemsize
        if self._packed:
            if self._packed > 1:
                return np.empty(0, self.dtype)
            try:
                raw = zlib.decompress(self._buf[self._at:self._at + self._size])
            except zlib.error:
                return np.empty(0, self.dtype)
        elif self._at + want <= len(self._buf):
            return np.frombuffer(self._buf, self.dtype, self.count, self._at)
        else:
            raw = self._buf[self._at:self._at + want]
        if len(raw) != want:
            raw = raw[:want].ljust(want, b"\x00")
        return np.frombuffer(raw, self.dtype, self.count)

    def __array__(self, dtype=None, copy=None):
        values = self.get()
        return values if dtype is None else values.astype(dtype)

    def __len__(self):
        return self.count

    def __repr__(self):
        return f"<Array {self.dtype.str} x {self.count}>"


class Record:
    """a record read off a file: ``name``, ``values`` and ``kids``, its
    children, each parsed the first time it is asked for"""

    __slots__ = ("name", "_buf", "_wide", "_at", "_count", "_kids_at", "_end", "_values", "_kids")

    def __init__(self, name, buf, wide, at, count, kids_at, end):
        self.name     = name
        self._buf     = buf
        self._wide    = wide
        self._at      = at
        self._count   = count
        self._kids_at = kids_at
        self._end     = end
        self._values  = None
        self._kids    = None

    @property
    def values(self) -> list:
        if self._values is None:
            self._values = _values(self._buf, self._at, self._count, self._kids_at)
        return self._values

    @property
    def kids(self) -> list:
        if self._kids is None:
            self._kids = _records(self._buf, self._kids_at, self._end, self._wide)
        return self._kids

    def first(self, name: str):
        """the first child of that name, None for none"""
        for kid in self.kids:
            if kid.name == name:
                return kid
        return None

    def all(self, name: str) -> list:
        """the children of that name, in the file's order"""
        return [kid for kid in self.kids if kid.name == name]

    def value(self, name: str, default=None):
        """the first value of the first child of that name, ``default`` for
        no such child or one holding no value"""
        for kid in self.kids:
            if kid.name == name:
                return kid.values[0] if kid._count else default
        return default

    def array(self, name: str):
        """the array the first child of that name holds, None for no such child"""
        for kid in self.kids:
            if kid.name == name:
                held = kid.values[0] if kid._count else None
                return held.get() if type(held) is Array else None
        return None

    def thaw(self) -> "Node":
        """the record and everything below it as :class:`Node`, to change and
        write: every value keeps the type the file stores it as, and an
        array stays the file's own bytes"""
        node        = Node(self.name, block=self._end > self._kids_at)
        node.values = _values(self._buf, self._at, self._count, self._kids_at, typed=True)
        node.kids   = [kid.thaw() for kid in self.kids]
        return node

    def __repr__(self):
        return f"<Record {self.name!r} {self._count} values>"


class Node:
    """a record to write: ``name``, ``values`` and ``kids``. A value goes out
    by its type: a str as a string, bytes raw, a bool as ``C``, an int as 32
    bits and a float as a double, unless it is a :class:`Long`, a
    :class:`Short`, a :class:`Byte`, a :class:`Char` or a :class:`Float`; a numpy array by its
    dtype (float32, float64, int32, int64, bool, uint8). ``block`` closes the
    record's list of children even when it holds values and no child, as an
    object's record is"""

    __slots__ = ("name", "values", "kids", "block")

    def __init__(self, name: str, *values, kids=None, block: bool = False):
        self.name   = name
        self.values = list(values)
        self.kids   = [] if kids is None else kids
        self.block  = block

    def add(self, name: str, *values, block: bool = False):
        """a new child, which is handed back"""
        kid = Node(name, *values, block=block)
        self.kids.append(kid)
        return kid

    def first(self, name: str):
        """the first child of that name, None for none"""
        for kid in self.kids:
            if kid.name == name:
                return kid
        return None

    def __repr__(self):
        return f"<Node {self.name!r} {len(self.values)} values, {len(self.kids)} kids>"


class Leaf:
    """a record to write that holds values and no child, its values already
    in their bytes: what a writer makes once and files many times (the key
    times every curve of a take shares), or makes for speed. ``name``,
    ``count`` its values, ``size`` their bytes, ``body`` the name's length,
    the name and the values as the file holds them"""

    __slots__ = ("name", "count", "size", "body")

    kids = ()

    def __init__(self, name: str, *values):
        if not values:
            raise ValueError("a record of no value and no child is no leaf: it is closed as a list is")
        packed     = _packed_values(values)
        self.name  = name
        self.count = len(values)
        self.size  = len(packed)
        self.body  = (_NAMED.get(name) or _named(name)) + packed

    def __repr__(self):
        return f"<Leaf {self.name!r} {self.count} values>"


def _values(buf, at: int, count: int, end: int, typed: bool = False) -> list:
    """the ``count`` values of a record that start at byte ``at`` and end at
    ``end``; ``typed`` hands a 64-bit int back as a :class:`Long`, a 16-bit
    one as a :class:`Short`, a byte as a :class:`Byte`, a 32-bit float as a
    :class:`Float` and a bool as the :class:`Char` it is stored as, so the
    values are written again as they were"""
    out = []
    add = out.append
    try:
        for _ in range(count):
            code = buf[at]
            at += 1
            if code == 83:                                  # S, a string
                size = _U32.unpack_from(buf, at)[0]
                at += 4
                add(str(buf[at:at + size], "utf-8", "surrogateescape"))
                at += size
            elif code == 68:                                # D, a double
                add(_F64.unpack_from(buf, at)[0])
                at += 8
            elif code == 73:                                # I, 32 bits
                add(_I32.unpack_from(buf, at)[0])
                at += 4
            elif code == 76:                                # L, 64 bits
                add(Long(_I64.unpack_from(buf, at)[0]) if typed else _I64.unpack_from(buf, at)[0])
                at += 8
            elif code == 67:                                # C, a bool, or a byte's number
                byte = buf[at]
                add(Char(byte) if typed else (byte if byte > 1 else byte == 1))
                at += 1
            elif code == 70:                                # F, a float
                add(Float(_F32.unpack_from(buf, at)[0]) if typed else _F32.unpack_from(buf, at)[0])
                at += 4
            elif code == 89:                                # Y, 16 bits
                add(Short(_I16.unpack_from(buf, at)[0]) if typed else _I16.unpack_from(buf, at)[0])
                at += 2
            elif code == 90:                                # Z, one byte
                add(Byte(buf[at]) if typed else buf[at])
                at += 1
            elif code == 82:                                # R, raw bytes
                size = _U32.unpack_from(buf, at)[0]
                at += 4
                add(buf[at:at + size])
                at += size
            else:
                dtype = _DTYPES.get(code)
                if dtype is None:
                    raise FbxFormatError(f"a value of unknown type {chr(code)!r} at byte {at - 1}")
                number, packed, size = _ARRAY.unpack_from(buf, at)
                at += 12
                add(Array(buf, at, number, packed, size, dtype))
                at += size
    except (struct.error, IndexError):
        raise FbxFormatError(f"a record's values run past the end of the file at byte {at}") from None
    if at != end:
        raise FbxFormatError(f"a record's values end at byte {at}, not at byte {end} as its header says")
    return out


def _records(buf, at: int, end: int, wide: bool) -> list:
    """the records from byte ``at`` up to ``end``, or to the empty record
    that closes their list"""
    out   = []
    add   = out.append
    head  = _HEAD64 if wide else _HEAD32
    step  = 24 if wide else 12
    names = _NAMES
    try:
        while at < end:
            stop, count, size = head.unpack_from(buf, at)
            if stop == 0:
                break
            start = at
            at += step
            named = buf[at]
            at += 1
            raw = buf[at:at + named]
            at += named
            name = names.get(raw)
            if name is None:
                name = names.setdefault(raw, raw.decode("ascii", "replace"))
            if not start < at + size <= stop <= end:
                raise FbxFormatError(f"the record {name!r} at byte {start} ends at byte {stop}, outside the list it is in")
            add(Record(name, buf, wide, at, count, at + size, stop))
            at = stop
    except (struct.error, IndexError):
        raise FbxFormatError(f"a record's header runs past the end of the file at byte {at}") from None
    return out


def is_binary(path) -> bool:
    """whether the file at ``path`` starts as a binary fbx file does"""
    with open(path, "rb") as stream:
        return stream.read(len(MAGIC)) == MAGIC


def reads(path) -> bool:
    """whether the file at ``path`` is one this module answers for: a
    binary fbx file of version 7100 to 7700, which it reads, or refuses as
    the SDK refuses it (:class:`File`)"""
    with open(path, "rb") as stream:
        head = stream.read(27)
    return len(head) == 27 and head[:len(MAGIC)] == MAGIC and OLDEST <= _U32.unpack_from(head, 23)[0] <= NEWEST


class File:
    """a binary fbx file: its ``version``, ``kids``, its top records, and
    ``closing``, the 16 bytes after them that are tied to its creation time
    (fewer where the file is cut short of them). FbxFormatError for bytes
    that are no binary fbx file, of a version outside 7100 to 7700, or of
    one the SDK refuses between them (:data:`TAKEN`)"""

    __slots__ = ("version", "wide", "kids", "closing", "_buf")

    def __init__(self, buf: bytes):
        if buf[:len(MAGIC)] != MAGIC:
            raise FbxFormatError("not a binary fbx file")
        if len(buf) < 27:
            raise FbxFormatError("a binary fbx file cut short in its header")
        self.version = _U32.unpack_from(buf, 23)[0]
        if not OLDEST <= self.version <= NEWEST:
            raise FbxFormatError(
                f"a binary fbx file of version {self.version}: versions {OLDEST} to {NEWEST} are read"
            )
        if self.version not in TAKEN:
            raise FbxFormatError(
                f"the file's first bytes name version {self.version}: no fbx reader takes it, only versions "
                f"{', '.join(map(str, TAKEN[:-1]))} and {TAKEN[-1]}"
            )
        self._buf    = buf
        self.wide    = self.version >= WIDE
        self.kids    = _records(buf, 27, len(buf), self.wide)
        after        = (self.kids[-1]._end if self.kids else 27) + (25 if self.wide else 13)
        self.closing = buf[after:after + 16]

    def first(self, name: str):
        """the first top record of that name, None for none"""
        for kid in self.kids:
            if kid.name == name:
                return kid
        return None

    def parse(self) -> None:
        """every record's header read, to the deepest, in the file's order,
        and the type of each value looked at: FbxFormatError for the first
        record that runs outside the list it is in, or holds a value of a
        type of no number known, as the SDK reads nothing of such a file
        (measured, in records it reads and in records it does not). Nothing
        is kept: the read still parses what it reads. A record whose header
        counts more values than its bytes hold is not judged past them: the
        SDK reads such a value off whatever bytes follow"""
        buf    = self._buf
        unpack = (_HEAD64 if self.wide else _HEAD32).unpack_from
        head   = 24 if self.wide else 12
        steps  = _STEPS.get
        u32    = _U32.unpack_from
        # the lists still to walk, (from, to), the next one last
        lists = [(27, len(buf))]
        while lists:
            at, end = lists.pop()
            try:
                while at < end:
                    stop, count, size = unpack(buf, at)
                    if stop == 0:
                        break
                    start = at
                    at += head + 1 + buf[at + head]
                    last = at + size
                    if not start < last <= stop <= end:
                        name = str(buf[start + head + 1:at], "ascii", "replace")
                        raise FbxFormatError(
                            f"the record {name!r} at byte {start} ends at byte {stop}, outside the list it is in"
                        )
                    try:
                        for _ in range(count):
                            if at >= last:
                                break
                            code = buf[at]
                            step = steps(code)
                            if step is None:
                                named = start + head + 1
                                name  = str(buf[named:named + buf[start + head]], "ascii", "replace")
                                raise FbxFormatError(
                                    f"a value of unknown type {code:#04x} at byte {at}, in a record {name!r}: no fbx "
                                    "reader takes it"
                                )
                            if step > 0:
                                at += step
                            elif step == 0:
                                at += 5 + u32(buf, at + 1)[0]
                            else:
                                at += 13 + u32(buf, at + 9)[0]
                    except struct.error:
                        pass
                    if stop > last:
                        # its children before the records after it
                        lists.append((stop, end))
                        lists.append((last, stop))
                        break
                    at = stop
            except (struct.error, IndexError):
                raise FbxFormatError(f"a record's header runs past the end of the file at byte {at}") from None

    def __repr__(self):
        return f"<File version {self.version}, {len(self.kids)} records>"


def read_file(path) -> File:
    """the binary fbx file at ``path``; :class:`FbxFormatError` for a file
    that is none, or of a version outside 7100 to 7700"""
    with open(path, "rb") as stream:
        return File(stream.read())


def _time(text: str):
    """the year, month, day, hour, minute, second and millisecond of a
    creation time ``"YYYY-MM-DD HH:MM:SS:mmm"`` as the SDK reads them: C's
    sscanf of ``"%d-%d-%d %d:%d:%d:%d"``, the string cut at a NUL, a number
    it does not get to 0. None for a time any of them puts out of its range
    (:data:`_RANGES`), as for one whose day is not read"""
    text   = text.partition("\x00")[0]
    fields = [0] * 7
    at     = 0
    for index, before in enumerate(_TIME):
        if before == " ":
            at = _SPACE.match(text, at).end()
        elif before:
            if not text.startswith(before, at):
                break
            at += 1
        found = _NUMBER.match(text, at)
        if found is None:
            break
        fields[index] = int(found.group(1))
        at            = found.end()
    if all(low <= field <= high for field, (low, high) in zip(fields, _RANGES)):
        return fields
    return None


def _chained(data: bytes, key: bytes) -> bytes:
    """each byte of ``data`` and ``key`` xored, and with the byte made before
    it (64 before the first)"""
    out  = bytearray(16)
    last = 64
    for at in range(16):
        last    = data[at] ^ key[at] ^ last
        out[at] = last
    return bytes(out)


def closing_of(file_id: bytes, creation_time: str):
    """the 16 bytes the SDK wants after a file's last record for its
    ``FileId`` (16 bytes) and ``CreationTime`` (measured on 467 files of
    Maya, the SDK and Unreal, and on creation times of every form and range
    written by hand): ``file_id`` chained with a key, then with the time's
    numbers as the digits ``SSMMHHDDmmYYYYNN`` (second, month, hour, day,
    tens of milliseconds, year, minute). None for a creation time the SDK
    reads as none (:func:`_time`), which no closing agrees with"""
    fields = _time(creation_time)
    if fields is None or len(file_id) != 16:
        return None
    year, month, day, hour, minute, second, millisecond = fields
    digits = b"%02d%02d%02d%02d%02d%04d%02d" % (second, month, hour, day, millisecond // 10, year, minute)
    return _chained(_chained(file_id, _KEY), digits)


# --------------------------------------------------------------- writing


def _packed_array(values) -> bytes:
    """an array value's bytes: its type, count, packing, size and data"""
    if type(values) is Array:
        # an array read off a file goes out as it is stored
        head = _CODES[values.dtype] + _ARRAY.pack(values.count, values._packed, values._size)
        return head + values._buf[values._at:values._at + values._size]
    dtype = values.dtype
    if dtype.byteorder == ">":
        values = values.astype(dtype.newbyteorder("<"))
        dtype  = values.dtype
    code = _CODES.get(dtype)
    if code is None:
        raise TypeError(f"an array of dtype {dtype} is no fbx array: float32, float64, int32, int64, bool or uint8")
    raw = np.ascontiguousarray(values).tobytes()
    if len(raw) >= PACK_FROM:
        packed = zlib.compress(raw, 1)
        return code + _ARRAY.pack(values.size, 1, len(packed)) + packed
    return code + _ARRAY.pack(values.size, 0, len(raw)) + raw


# the bytes of the short strings written so far, and of the records' names:
# a file says the same few hundred over and over
_STRINGS = {}
_NAMED   = {}


def _named(name: str) -> bytes:
    """a record's name as its record holds it: its length, then its bytes"""
    raw = name.encode("ascii")
    if len(raw) > 255:
        raise ValueError(f"a record's name is 255 bytes at most, not {len(raw)}")
    out = bytes((len(raw),)) + raw
    if len(_NAMED) < 4096:
        _NAMED[name] = out
    return out


def _packed_values(values) -> bytes:
    """the bytes of a :class:`Node`'s values"""
    out = []
    add = out.append
    for value in values:
        kind = type(value)
        if kind is str:
            held = _STRINGS.get(value)
            if held is None:
                raw  = value.encode("utf-8", "surrogateescape")
                held = b"S" + _U32.pack(len(raw)) + raw
                if len(raw) < 48:
                    if len(_STRINGS) >= 8192:
                        _STRINGS.clear()
                    _STRINGS[value] = held
            add(held)
        elif kind is float:
            add(b"D" + _F64.pack(value))
        elif kind is int:
            add(b"I" + _I32.pack(value))
        elif kind is Long:
            add(b"L" + _I64.pack(value))
        elif kind is bool:
            add(b"C\x01" if value else b"C\x00")
        elif kind is np.ndarray or kind is Array:
            add(_packed_array(value))
        elif kind is Float:
            add(b"F" + _F32.pack(value))
        elif kind is Short:
            add(b"Y" + _I16.pack(value))
        elif kind is Byte:
            add(b"Z" + bytes((value,)))
        elif kind is Char:
            add(b"C" + bytes((value,)))
        elif kind is bytes:
            add(b"R" + _U32.pack(len(value)) + value)
        elif isinstance(value, (bool, np.bool_)):
            add(b"C\x01" if value else b"C\x00")
        elif isinstance(value, (int, np.integer)):
            add(b"I" + _I32.pack(int(value)))
        elif isinstance(value, (float, np.floating)):
            add(b"D" + _F64.pack(float(value)))
        else:
            raise TypeError(f"a value of type {kind.__name__} is no fbx value")
    return b"".join(out)


def _emit(node, at: int, wide: bool, parts: list) -> int:
    """the bytes of ``node`` and of what is below it, appended to ``parts``,
    its record starting at file offset ``at``: the offset it ends at"""
    head = _HEAD64 if wide else _HEAD32
    step = 24 if wide else 12
    if type(node) is Leaf:
        at += step + len(node.body)
        parts.append(head.pack(at, node.count, node.size))
        parts.append(node.body)
        return at
    if type(node) is Record:
        # a record read off a file: its values go out as they are stored
        body   = node._buf[node._at:node._kids_at]
        count  = node._count
        closed = node._end > node._kids_at
    else:
        body   = _packed_values(node.values)
        count  = len(node.values)
        closed = bool(node.kids) or not count or node.block
    name  = _NAMED.get(node.name) or _named(node.name)
    index = len(parts)
    add   = parts.append
    add(None)
    add(name)
    add(body)
    at += step + len(name) + len(body)
    pack = head.pack
    for kid in node.kids:
        kind = type(kid)
        if kind is Leaf:
            at += step + len(kid.body)
            add(pack(at, kid.count, kid.size))
            add(kid.body)
        elif kind is Node and kid.values and not kid.kids and not kid.block:
            # a record of values alone, the most of a file: no call of its own
            values = _packed_values(kid.values)
            name   = _NAMED.get(kid.name) or _named(kid.name)
            at += step + len(name) + len(values)
            add(pack(at, len(kid.values), len(values)))
            add(name)
            add(values)
        else:
            at = _emit(kid, at, wide, parts)
    if closed:
        add(bytes(step + 1))
        at += step + 1
    parts[index] = pack(at, count, len(body))
    return at


def to_bytes(kids, version: int = NEWEST, closing: bytes = CLOSING) -> bytes:
    """a whole file's bytes: ``kids`` its top records, each a :class:`Node`
    or a :class:`Record` read off a file of the same header width;
    ``closing`` the 16 bytes that must agree with the ``FileId`` and
    ``CreationTime`` records among them (:data:`CLOSING` with
    :data:`FILE_ID` and :data:`CREATION_TIME`)"""
    if not OLDEST <= version <= NEWEST:
        raise ValueError(f"version {version}: versions {OLDEST} to {NEWEST} are written")
    if len(closing) != 16:
        raise ValueError("closing is 16 bytes")
    wide  = version >= WIDE
    parts = [MAGIC, _U32.pack(version)]
    at    = 27
    for kid in kids:
        if type(kid) is Record and kid._wide != wide:
            raise ValueError(
                f"the record {kid.name!r} was read off a file whose headers are not as wide as version {version}'s"
            )
        try:
            at = _emit(kid, at, wide, parts)
        except struct.error:
            raise ValueError(
                f"the file grows past what version {WIDE - 100} and older hold (4 GB): write version {WIDE} or newer"
            ) from None
    at += 25 if wide else 13
    parts.append(bytes(25 if wide else 13))
    parts.append(closing)
    at += 16
    parts.append(bytes((-at % 16 or 16) + 4))
    parts.append(_U32.pack(version))
    parts.append(bytes(120))
    parts.append(_TAIL)
    return b"".join(parts)


def write_file(path, kids, version: int = NEWEST, closing: bytes = CLOSING) -> None:
    """:func:`to_bytes` of ``kids``, written to ``path``"""
    data = to_bytes(kids, version, closing)
    with open(path, "wb") as stream:
        stream.write(data)
