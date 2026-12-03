"""Seed rai's global C++ random generator (rai::rnd).

NLP_Solver.solve() draws from rai::rnd, and robotic has no Python binding to seed it. So every KOMO solve
changes the result of the next one in the same process: an environment built after another one (or after any
KOMO solve) got different keyframes than the same environment built in a fresh process. rai seeds rai::rnd
with 0 at start-up; reseed() restores that state through the symbols librai.so exports.
"""
import ctypes
from pathlib import Path

_seed = None


def _bind():
    global _seed
    import robotic

    lib = ctypes.CDLL(str(Path(robotic.__file__).parent / "librai.so"))
    rnd = ctypes.c_char.in_dll(lib, "rnd")
    fn = lib._ZN3rai3Rnd4seedEj  # rai::Rnd::seed(unsigned)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    fn.restype = None
    addr = ctypes.addressof(rnd)
    _seed = lambda n: fn(addr, n)


def reseed(seed: int = 0) -> bool:
    """Seed rai::rnd; False if this robotic build does not export the generator (nothing is changed then)."""
    if _seed is None:
        try:
            _bind()
        except (OSError, AttributeError, ValueError, ImportError):
            return False
    _seed(int(seed) & 0xFFFFFFFF)
    return True
