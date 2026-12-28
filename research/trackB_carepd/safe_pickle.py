"""Load CARE-PD pickles without running arbitrary code.
A plain pickle.load can call any importable function; this unpickler only lets
numpy arrays, numpy scalars/dtypes and plain containers through and refuses
everything else, so a tampered file fails instead of executing.
Usage: data = safe_load(path)"""
import pickle

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("collections", "OrderedDict"), ("builtins", "set"), ("builtins", "frozenset"),
    ("builtins", "complex"), ("builtins", "slice"),
}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name}")


def safe_load(path):
    with open(path, "rb") as f:
        return _Restricted(f).load()


if __name__ == "__main__":
    import io, sys, numpy as np
    good = pickle.dumps({"s1": {"w1": {"pose": np.zeros((5, 72), np.float32), "UPDRS_GAIT": 1, "fps": 30}}})
    assert _Restricted(io.BytesIO(good)).load()["s1"]["w1"]["pose"].shape == (5, 72)

    class Evil:
        def __reduce__(self):
            return (print, ("this must not run",))
    try:
        _Restricted(io.BytesIO(pickle.dumps(Evil()))).load(); sys.exit("FAILED: unsafe object loaded")
    except pickle.UnpicklingError as e:
        print("ok, refused:", e)
