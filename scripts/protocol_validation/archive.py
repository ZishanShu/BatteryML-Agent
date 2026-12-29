"""Read the three pinned v3 artifacts without unpickling executable objects."""

import hashlib
import io
import pickletools
import struct

import numpy as np

EXPECTED = [
    "34830f1832d6997165a87cacbb368bfb9ef3bc47b63142e89e5bc4a2e64fe54f",
    "c0ac5576ad739dbace630613c36d5aa7371a3fd54b5afcc77b3b0f03fe53e0bd",
    "87001972feae8b1c175469ab5fb2ddf7ec56bf04d86e39622ff764c90762d729",
]


def require(ok):
    if not ok:
        raise ValueError(
            "Input format, fingerprint or consistency check failed. Use the exact v3 archive."
        )


def digest(b):
    return hashlib.sha256(b).hexdigest()


def tensor(raw, shape):
    # These specific legacy Torch storage blobs contain five header pickles,
    # an unsigned 64-bit length and the contiguous little-endian CPU data.
    f = io.BytesIO(raw)
    for _ in range(5):
        list(pickletools.genops(f))
    size = struct.unpack("<Q", f.read(8))[0]
    header = raw[: f.tell()]
    dt = "<f8" if b"DoubleStorage" in header else "<f4"
    require((dt == "<f8" or b"FloatStorage" in header) and b"cpu" in header)
    require(size == np.prod(shape))
    return np.frombuffer(f.read(), dtype=dt).reshape(shape).astype(np.float64)


def indices(ops):
    # Read the literal cell-ID and cycle tuples using protocol-4 memo references.
    memo, vals = [], []
    for j, (op, a, _) in enumerate(ops):
        if op.name == "MEMOIZE":
            memo.append(
                ops[j - 1][1] if ops[j - 1][0].name == "SHORT_BINUNICODE" else None
            )
        if op.name in ("BINGET", "LONG_BINGET"):
            a = memo[a]
        if op.name not in ("MEMOIZE", "FRAME"):
            vals.append((op.name, a))
    result = []
    for j, (_, a) in enumerate(vals):
        if a not in ("cell_ids", "cycle_indices") or vals[j + 1][0] != "MARK":
            continue
        group = []
        for tag, value in vals[j + 2 :]:
            if tag == "TUPLE":
                break
            group.append(value)
        result.append(group)
    return result


def parse(binary, i):
    require(digest(binary) == EXPECTED[i])
    ops = list(pickletools.genops(binary))
    blobs = [a for o, a, p in ops if o.name in ("BINBYTES", "SHORT_BINBYTES")]
    n, m, d = (5570, 6116, 37) if i == 2 else (41, 42, 1000)
    dims = [(m,), (d,), (d,), (1,), (1,), (n,), (n, d), (m,), (m, d)]
    require(len(blobs) == len(dims))
    ar = [tensor(b, s) for b, s in zip(blobs, dims)]
    require(all(np.isfinite(x).all() for x in ar))
    ids = indices(ops)
    if i != 1:
        require(list(map(len, ids)) == [n, n, m, m])
        require(
            len(set(ids[0])) == 41
            and len(set(ids[2])) == 42
            and set(ids[0]).isdisjoint(ids[2])
        )
        require(all(len(set(zip(ids[j], ids[j + 1]))) == len(ids[j]) for j in [0, 2]))
    else:
        require(not ids)
    return ar, ids


def ridge(x, y, xt):
    # Minimize ||y - Xw - b||^2 + ||w||^2 in float64. Intercept unpenalized.
    a = x - x.mean(0)
    b = y - y.mean()
    if a.shape[0] < a.shape[1]:
        w = a.T @ np.linalg.solve(a @ a.T + np.eye(len(a)), b)
    else:
        w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ b)
    return (xt - x.mean(0)) @ w + y.mean()


def read_v3(path):
    """Reject repacked or modified inputs before inspecting binary layouts."""
    import json
    from zipfile import ZipFile

    require(
        digest(path.read_bytes())
        == "4fd20ba1c5939ad9bc21aa8510f1dd69e253bea486afaa77e93925948c2f5d37"
    )
    with ZipFile(path) as z:
        paths = sorted(
            p for p in z.namelist() if p.startswith("runs/") and p.endswith(".pkl")
        )
        require(len(paths) == 3)
        (a, ids), (other, _), (s, sids) = [
            parse(z.read(p), i) for i, p in enumerate(paths)
        ]
        require(all(np.array_equal(x, y) for x, y in zip(a, other)))
        require(all(set(ids[j]) == set(sids[j]) for j in (0, 2)))
        require(all(np.unique(a[j], axis=0).shape[0] == a[j].shape[0] for j in (6, 8)))
        runs = [json.loads(z.read(p.rsplit("/", 1)[0] + "/run.json")) for p in paths]
        require(runs[0]["metrics"] == runs[1]["metrics"])
    return a, ids, s, sids, runs
