"""Save numeric pytrees without pickle; large arrays remain on HPC."""
import json
from pathlib import Path
import numpy as np


def save_tree(path, tree):
    path = Path(path)
    leaves = {}

    def encode(value):
        if isinstance(value, dict):
            return {"kind": "dict", "items": [[k, encode(v)] for k,v in value.items()]}
        if isinstance(value, (tuple,list)):
            return {"kind": "tuple" if isinstance(value,tuple) else "list",
                    "items": [encode(v) for v in value]}
        array = np.asarray(value)
        if array.dtype.kind not in "biufc":
            raise TypeError("Only numeric runtime leaves are allowed")
        key = f"array_{len(leaves):04d}"
        leaves[key] = array
        return {"kind": "array", "key": key}

    schema = encode(tree)
    np.savez(path, **leaves)
    path.with_suffix(".schema.json").write_text(json.dumps(schema, indent=2)+"\n")


def load_tree(path):
    path = Path(path)
    schema = json.loads(path.with_suffix(".schema.json").read_text())
    with np.load(path, allow_pickle=False) as source:
        def decode(node):
            kind = node["kind"]
            if kind == "array":
                return source[node["key"]].copy()
            if kind == "dict":
                return {k:decode(v) for k,v in node["items"]}
            if kind in ("list", "tuple"):
                values = [decode(v) for v in node["items"]]
                return tuple(values) if kind == "tuple" else values
            raise ValueError("Unsupported array-tree schema")
        return decode(schema)
