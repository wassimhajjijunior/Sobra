"""Hybrid-CPU topology (P-cores vs E-cores) and process pinning on Windows."""

import ctypes
import struct
import sys
from functools import lru_cache

import psutil

CoreKind = str  # "P", "E" or "all"


@lru_cache(maxsize=1)
def logical_cpus_by_kind() -> dict[CoreKind, list[int]]:
    """Map core kind -> logical processor indices, from GetSystemCpuSetInformation.

    EfficiencyClass is higher for more performant cores (P-cores) on hybrid Intel CPUs.
    """
    all_cpus = list(range(psutil.cpu_count(logical=True) or 1))
    if not sys.platform.startswith("win"):
        return {"P": all_cpus, "E": [], "all": all_cpus}
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    needed = ctypes.c_ulong(0)
    kernel32.GetSystemCpuSetInformation(None, 0, ctypes.byref(needed), None, 0)
    buf = ctypes.create_string_buffer(needed.value)
    if not kernel32.GetSystemCpuSetInformation(buf, needed.value, ctypes.byref(needed), None, 0):
        raise OSError(ctypes.get_last_error(), "GetSystemCpuSetInformation failed")
    raw = buf.raw[: needed.value]
    classes: dict[int, int] = {}
    offset = 0
    while offset < len(raw):
        size, _type = struct.unpack_from("<II", raw, offset)
        _id, _group, logical, _core, _llc, _numa, efficiency = struct.unpack_from(
            "<IHBBBBB", raw, offset + 8
        )
        classes[logical] = efficiency
        offset += size
    top = max(classes.values())
    p_cores = sorted(i for i, c in classes.items() if c == top)
    e_cores = sorted(i for i, c in classes.items() if c != top)
    return {"P": p_cores, "E": e_cores, "all": sorted(classes)}


def pin_current_process(kind: CoreKind) -> list[int]:
    cpus = logical_cpus_by_kind()[kind]
    if not cpus:
        raise ValueError(f"no logical CPU of kind {kind!r} on this machine")
    psutil.Process().cpu_affinity(cpus)
    return cpus
