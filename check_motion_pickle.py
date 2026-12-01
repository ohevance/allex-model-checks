"""Do the motion files shipped with ALLEX need pickle to load?

    python3 check_motion_pickle.py <path to allex_model>

Needs numpy only.
"""
import pathlib
import sys

import numpy as np


def main(root):
    root = pathlib.Path(root)
    for path in sorted((root / "examples" / "motions").glob("*.npz")):
        with np.load(path, allow_pickle=False) as z:          # raises ValueError if an array needs pickle
            arrays = {k: z[k] for k in z.files}
        kinds = sorted({a.dtype.kind for a in arrays.values()})
        print(f"{path.name}: {len(arrays)} arrays loaded with allow_pickle=False; dtype kinds {kinds}; object arrays: {sum(a.dtype == object for a in arrays.values())}")
        for k, a in arrays.items():
            print(f"    {k:12s} {str(a.dtype):8s} {a.shape}")
    print("\nnp.load calls in the examples:")
    for path in sorted((root / "examples").rglob("*.py")):
        for no, line in enumerate(path.read_text().splitlines(), 1):
            if "np.load(" in line:
                print(f"  {path.relative_to(root)}:{no}: {line.strip()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
