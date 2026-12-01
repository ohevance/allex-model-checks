"""Minimal reader for a USD crate file (binary .usd / .usdc): tokens, paths, specs and field values.

Pure Python + numpy, for looking into usd/ALLEX.usd on a machine without the USD libraries.
It reads the crate tables (TOKENS, STRINGS, FIELDS, FIELDSETS, PATHS, SPECS) and decodes
scalars, vectors, quaternions, tokens, strings, token/path vectors and token/path list
operations. Arrays are returned as placeholders. Used by check_usd.py.

    from usdc_reader import Crate
    crate = Crate("usd/ALLEX.usd")
    crate.get("/ALLEX/Geometry/Base_Link.physics:mass", "default")
"""
import struct

import numpy as np


def lz4_block(src, uncompressed_size):
    """LZ4 block format decoder."""
    dst = bytearray()
    i, n = 0, len(src)
    while i < n:
        token = src[i]; i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]; i += 1
                lit += b
                if b != 255:
                    break
        dst += src[i:i + lit]; i += lit
        if i >= n:
            break
        offset = src[i] | (src[i + 1] << 8); i += 2
        mlen = token & 15
        if mlen == 15:
            while True:
                b = src[i]; i += 1
                mlen += b
                if b != 255:
                    break
        mlen += 4
        start = len(dst) - offset
        if offset >= mlen:
            dst += dst[start:start + mlen]
        else:
            for k in range(mlen):
                dst.append(dst[start + k])
    assert uncompressed_size is None or len(dst) <= uncompressed_size, (len(dst), uncompressed_size)
    return bytes(dst)


def fast_decompress(buf, uncompressed_size):
    """TfFastCompression: one leading byte with the chunk count (0 = a single LZ4 block)."""
    nchunks = buf[0]
    if nchunks == 0:
        return lz4_block(buf[1:], uncompressed_size)
    out = bytearray(); pos = 1
    for _ in range(nchunks):
        (csize,) = struct.unpack_from("<i", buf, pos); pos += 4
        chunk = buf[pos:pos + csize]; pos += csize
        out += lz4_block(chunk, None)
    return bytes(out)


def decode_ints(encoded, count, width=4):
    """Usd_IntegerCompression: common value, 2-bit codes, then deltas of 1/2/4 (or 2/4/8) bytes."""
    if count == 0:
        return np.zeros(0, np.int64)
    fmt_common = "<i" if width == 4 else "<q"
    (common,) = struct.unpack_from(fmt_common, encoded, 0)
    pos = width
    ncode_bytes = (count * 2 + 7) // 8
    codes = encoded[pos:pos + ncode_bytes]; pos += ncode_bytes
    sizes = (1, 2, 4) if width == 4 else (2, 4, 8)
    fmts = ("<b", "<h", "<i") if width == 4 else ("<h", "<i", "<q")
    out = np.empty(count, np.int64); prev = 0
    for i in range(count):
        code = (codes[i // 4] >> (2 * (i % 4))) & 3
        if code == 0:
            delta = common
        else:
            (delta,) = struct.unpack_from(fmts[code - 1], encoded, pos); pos += sizes[code - 1]
        prev += delta
        out[i] = prev
    return out


def encoded_buffer_size(count, width=4):
    return width + (count * 2 + 7) // 8 + count * width if count else 0


TYPES = {1: "bool", 2: "uchar", 3: "int", 4: "uint", 5: "int64", 6: "uint64", 7: "half", 8: "float", 9: "double",
         10: "string", 11: "token", 12: "asset", 13: "matrix2d", 14: "matrix3d", 15: "matrix4d", 16: "quatd", 17: "quatf",
         18: "quath", 19: "vec2d", 20: "vec2f", 21: "vec2h", 22: "vec2i", 23: "vec3d", 24: "vec3f", 25: "vec3h",
         26: "vec3i", 27: "vec4d", 28: "vec4f", 29: "vec4h", 30: "vec4i", 31: "dictionary", 32: "tokenlistop",
         33: "stringlistop", 34: "pathlistop", 35: "referencelistop", 36: "intlistop", 37: "int64listop",
         38: "uintlistop", 39: "uint64listop", 40: "pathvector", 41: "tokenvector", 42: "specifier", 43: "permission",
         44: "variability", 45: "variantselectionmap", 46: "timesamples", 47: "payload", 48: "doublevector",
         49: "layeroffsetvector", 50: "stringvector", 51: "valueblock", 52: "value", 53: "unregisteredvalue",
         54: "unregisteredvaluelistop", 55: "payloadlistop", 56: "timecode", 57: "pathexpression"}
VEC = {"vec2d": ("<d", 2), "vec2f": ("<f", 2), "vec2h": ("<e", 2), "vec2i": ("<i", 2), "vec3d": ("<d", 3), "vec3f": ("<f", 3),
       "vec3h": ("<e", 3), "vec3i": ("<i", 3), "vec4d": ("<d", 4), "vec4f": ("<f", 4), "vec4h": ("<e", 4), "vec4i": ("<i", 4),
       "quatd": ("<d", 4), "quatf": ("<f", 4), "quath": ("<e", 4)}
SCALAR = {"bool": "<?", "uchar": "<B", "int": "<i", "uint": "<I", "int64": "<q", "uint64": "<Q", "half": "<e", "float": "<f",
          "double": "<d", "timecode": "<d"}


class Array:
    def __init__(self, kind, count, offset, compressed):
        self.kind, self.count, self.offset, self.compressed = kind, count, offset, compressed

    def __repr__(self):
        return f"<{self.kind}[{self.count}]>"


class Crate:
    def __init__(self, path):
        self.data = open(path, "rb").read()
        d = self.data
        assert d[:8] == b"PXR-USDC"
        self.version = tuple(d[8:11])
        (toc,) = struct.unpack_from("<q", d, 16)
        (nsec,) = struct.unpack_from("<Q", d, toc)
        self.sections = {}
        for i in range(nsec):
            raw = d[toc + 8 + 32 * i: toc + 40 + 32 * i]
            name = raw[:16].split(b"\0")[0].decode()
            self.sections[name] = struct.unpack("<qq", raw[16:32])
        self._tokens(); self._strings(); self._fields(); self._fieldsets(); self._paths(); self._specs()

    # ---- sections
    def _read_cints(self, pos, count):
        (csize,) = struct.unpack_from("<Q", self.data, pos); pos += 8
        enc = fast_decompress(self.data[pos:pos + csize], encoded_buffer_size(count)) if count else b""
        # the encoded buffer may be shorter than the worst case: lz4_block asserted the size, so decode leniently
        return decode_ints(enc, count), pos + csize

    def _tokens(self):
        start, _ = self.sections["TOKENS"]
        n, usize, csize = struct.unpack_from("<QQQ", self.data, start)
        raw = fast_decompress(self.data[start + 24:start + 24 + csize], usize)
        self.tokens = [t.decode("utf-8", "replace") for t in raw.split(b"\0")[:n]]

    def _strings(self):
        start, _ = self.sections["STRINGS"]
        (n,) = struct.unpack_from("<Q", self.data, start)
        self.strings = list(struct.unpack_from(f"<{n}I", self.data, start + 8))

    def _fields(self):
        start, _ = self.sections["FIELDS"]
        (n,) = struct.unpack_from("<Q", self.data, start)
        tok, pos = self._read_cints(start + 8, n)
        (csize,) = struct.unpack_from("<Q", self.data, pos); pos += 8
        reps = np.frombuffer(fast_decompress(self.data[pos:pos + csize], 8 * n), dtype="<u8")
        self.fields = [(self.tokens[t], int(r)) for t, r in zip(tok, reps)]

    def _fieldsets(self):
        start, _ = self.sections["FIELDSETS"]
        (n,) = struct.unpack_from("<Q", self.data, start)
        self.fieldsets, _ = self._read_cints(start + 8, n)

    def _paths(self):
        start, _ = self.sections["PATHS"]
        (npaths,) = struct.unpack_from("<Q", self.data, start)
        (nenc,) = struct.unpack_from("<Q", self.data, start + 8)
        pidx, pos = self._read_cints(start + 16, nenc)
        etok, pos = self._read_cints(pos, nenc)
        jumps, pos = self._read_cints(pos, nenc)
        self.paths = [None] * npaths
        stack = [(0, None)]
        while stack:
            cur, parent = stack.pop()
            while True:
                this = cur; cur += 1
                if parent is None:
                    path = "/"
                else:
                    t = int(etok[this])
                    name = self.tokens[abs(t)]
                    if t < 0:
                        path = parent + "." + name
                    else:
                        path = (parent if parent != "/" else "") + "/" + name
                self.paths[int(pidx[this])] = path
                j = int(jumps[this])
                has_child = j > 0 or j == -1
                has_sibling = j >= 0
                if has_child:
                    if has_sibling:
                        stack.append((this + j, parent))
                    parent = path
                elif not has_sibling:
                    break

    def _specs(self):
        start, _ = self.sections["SPECS"]
        (n,) = struct.unpack_from("<Q", self.data, start)
        pidx, pos = self._read_cints(start + 8, n)
        fset, pos = self._read_cints(pos, n)
        stype, pos = self._read_cints(pos, n)
        self.specs = {}
        for p, f, t in zip(pidx, fset, stype):
            names = {}
            k = int(f)
            while self.fieldsets[k] >= 0 and self.fieldsets[k] != 0xFFFFFFFF:
                name, rep = self.fields[int(self.fieldsets[k])]
                names[name] = rep
                k += 1
            self.specs[self.paths[int(p)]] = (int(t), names)

    # ---- values
    def value(self, rep):
        is_array = bool(rep >> 63 & 1); inlined = bool(rep >> 62 & 1); compressed = bool(rep >> 61 & 1)
        kind = TYPES.get(rep >> 48 & 0xFF, f"type{rep >> 48 & 0xFF}")
        payload = rep & ((1 << 48) - 1)
        d = self.data
        if is_array:
            if payload == 0:
                return Array(kind, 0, 0, compressed)
            (count,) = struct.unpack_from("<Q", d, payload)
            return Array(kind, count, payload + 8, compressed)
        if kind in ("token",):
            return self.tokens[payload] if inlined else None
        if kind == "string":
            return self.tokens[self.strings[payload]]
        if kind == "asset":
            return "@" + self.tokens[payload] + "@"
        if kind in ("specifier", "permission", "variability"):
            return (kind, payload)
        if kind in SCALAR:
            fmt = SCALAR[kind]
            if inlined:
                if kind in ("double", "timecode"):
                    return float(struct.unpack("<f", struct.pack("<I", payload & 0xFFFFFFFF))[0])
                if kind == "float":
                    return float(struct.unpack("<f", struct.pack("<I", payload & 0xFFFFFFFF))[0])
                if kind == "half":
                    return float(np.frombuffer(struct.pack("<H", payload & 0xFFFF), dtype="<f2")[0])
                if kind in ("int", "int64"):
                    return struct.unpack("<i", struct.pack("<I", payload & 0xFFFFFFFF))[0]
                if kind == "bool":
                    return bool(payload & 1)
                return payload & 0xFFFFFFFF
            return struct.unpack_from(fmt, d, payload)[0]
        if kind in VEC:
            fmt, n = VEC[kind]
            if inlined:
                b = struct.pack("<Q", payload)[:n]
                return tuple(float(x) for x in struct.unpack(f"<{n}b", b))
            size = struct.calcsize(fmt)
            return tuple(struct.unpack_from(f"<{n}{fmt[1]}", d, payload))
        if kind in ("matrix4d", "matrix3d", "matrix2d"):
            n = int(kind[6])
            if inlined:
                b = struct.unpack(f"<{n}b", struct.pack("<Q", payload)[:n])
                return np.diag([float(x) for x in b])
            return np.array(struct.unpack_from(f"<{n * n}d", d, payload)).reshape(n, n)
        if kind == "tokenvector":
            (count,) = struct.unpack_from("<Q", d, payload)
            return [self.tokens[i] for i in struct.unpack_from(f"<{count}I", d, payload + 8)]
        if kind == "pathvector":
            (count,) = struct.unpack_from("<Q", d, payload)
            return [self.paths[i] for i in struct.unpack_from(f"<{count}I", d, payload + 8)]
        if kind in ("tokenlistop", "pathlistop"):
            pos = payload
            header = d[pos]; pos += 1
            out = {}
            look = self.tokens if kind == "tokenlistop" else self.paths
            for bit, label in ((1, "explicit"), (2, "added"), (5, "prepended"), (6, "appended"), (3, "deleted"), (4, "ordered")):
                if header >> bit & 1:
                    (count,) = struct.unpack_from("<Q", d, pos); pos += 8
                    out[label] = [look[i] for i in struct.unpack_from(f"<{count}I", d, pos)]; pos += 4 * count
            if header & 1 and "explicit" not in out:
                out["explicit"] = []
            return out
        return f"<{kind}{' inlined' if inlined else ''} payload={payload}>"

    def get(self, path, name, default=None):
        spec = self.specs.get(path)
        if spec is None or name not in spec[1]:
            return default
        return self.value(spec[1][name])
