"""PyTorch interface for the NRLMSISE-00 atmospheric model.

This module keeps the original validated C implementation as the numerical
backend, and exposes a PyTorch-friendly API (tensor in/tensor out).

Usage:
    import torch
    from pytorch_nrlmsise00 import gtd7_torch, default_switches

    out = gtd7_torch(
        doy=torch.tensor([172, 81]),
        sec=torch.tensor([29000.0, 29000.0]),
        alt_km=torch.tensor([400.0, 100.0]),
        g_lat=torch.tensor([60.0, 60.0]),
        g_long=torch.tensor([-70.0, -70.0]),
        lst=torch.tensor([16.0, 16.0]),
        f107a=torch.tensor([150.0, 150.0]),
        f107=torch.tensor([150.0, 150.0]),
        ap=torch.tensor([4.0, 4.0]),
        switches=default_switches(),
    )

    print(out["densities"].shape)      # (N, 9)
    print(out["temperatures"].shape)   # (N, 2)
"""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional

import torch


_THIS_DIR = Path(__file__).resolve().parent
_LIB_PATH = _THIS_DIR / "libnrlmsise00.so"


class ApArray(ctypes.Structure):
    _fields_ = [("a", ctypes.c_double * 7)]


class NrlmsiseInput(ctypes.Structure):
    _fields_ = [
        ("year", ctypes.c_int),
        ("doy", ctypes.c_int),
        ("sec", ctypes.c_double),
        ("alt", ctypes.c_double),
        ("g_lat", ctypes.c_double),
        ("g_long", ctypes.c_double),
        ("lst", ctypes.c_double),
        ("f107A", ctypes.c_double),
        ("f107", ctypes.c_double),
        ("ap", ctypes.c_double),
        ("ap_a", ctypes.POINTER(ApArray)),
    ]


class NrlmsiseFlags(ctypes.Structure):
    _fields_ = [
        ("switches", ctypes.c_int * 24),
        ("sw", ctypes.c_double * 24),
        ("swc", ctypes.c_double * 24),
    ]


class NrlmsiseOutput(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_double * 9),
        ("t", ctypes.c_double * 2),
    ]


def _build_shared_lib() -> None:
    if _LIB_PATH.exists():
        return
    cmd = [
        "gcc",
        "-O3",
        "-fPIC",
        "-shared",
        "-o",
        str(_LIB_PATH),
        str(_THIS_DIR / "nrlmsise-00.c"),
        str(_THIS_DIR / "nrlmsise-00_data.c"),
        "-lm",
    ]
    subprocess.run(cmd, check=True)


def _load_lib() -> ctypes.CDLL:
    _build_shared_lib()
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.gtd7.argtypes = [
        ctypes.POINTER(NrlmsiseInput),
        ctypes.POINTER(NrlmsiseFlags),
        ctypes.POINTER(NrlmsiseOutput),
    ]
    lib.gtd7.restype = None

    lib.gtd7d.argtypes = [
        ctypes.POINTER(NrlmsiseInput),
        ctypes.POINTER(NrlmsiseFlags),
        ctypes.POINTER(NrlmsiseOutput),
    ]
    lib.gtd7d.restype = None
    return lib


_LIB = _load_lib()


def default_switches() -> torch.Tensor:
    """Return the standard 24 model switches as int64 tensor."""
    sw = torch.ones(24, dtype=torch.int64)
    sw[0] = 0
    return sw


def _as_1d(x: torch.Tensor | float | int, name: str) -> torch.Tensor:
    t = torch.as_tensor(x)
    if t.ndim == 0:
        t = t[None]
    if t.ndim != 1:
        raise ValueError(f"{name} must be scalar or 1D")
    return t


def gtd7_torch(
    *,
    doy,
    sec,
    alt_km,
    g_lat,
    g_long,
    lst,
    f107a,
    f107,
    ap,
    year=0,
    switches: Optional[torch.Tensor] = None,
    use_gtd7d: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute NRLMSISE-00 with tensor input and tensor output.

    All input arrays are broadcasted to a common 1D length N.
    Returns:
      - densities: (N, 9)
      - temperatures: (N, 2)
    """
    fields = {
        "doy": _as_1d(doy, "doy"),
        "sec": _as_1d(sec, "sec"),
        "alt_km": _as_1d(alt_km, "alt_km"),
        "g_lat": _as_1d(g_lat, "g_lat"),
        "g_long": _as_1d(g_long, "g_long"),
        "lst": _as_1d(lst, "lst"),
        "f107a": _as_1d(f107a, "f107a"),
        "f107": _as_1d(f107, "f107"),
        "ap": _as_1d(ap, "ap"),
        "year": _as_1d(year, "year"),
    }

    n = max(t.numel() for t in fields.values())
    for k, t in fields.items():
        if t.numel() == 1:
            fields[k] = t.expand(n)
        elif t.numel() != n:
            raise ValueError(f"{k} has length {t.numel()}, expected 1 or {n}")

    if switches is None:
        switches = default_switches()
    switches = torch.as_tensor(switches, dtype=torch.int64)
    if switches.shape != (24,):
        raise ValueError("switches must have shape (24,)")

    c_flags = NrlmsiseFlags()
    for i in range(24):
        c_flags.switches[i] = int(switches[i].item())

    densities = torch.empty((n, 9), dtype=torch.float64)
    temperatures = torch.empty((n, 2), dtype=torch.float64)

    ap_array = ApArray()
    for i in range(7):
        ap_array.a[i] = float(fields["ap"][0].item())

    model_func = _LIB.gtd7d if use_gtd7d else _LIB.gtd7

    for i in range(n):
        c_in = NrlmsiseInput()
        c_in.year = int(fields["year"][i].item())
        c_in.doy = int(fields["doy"][i].item())
        c_in.sec = float(fields["sec"][i].item())
        c_in.alt = float(fields["alt_km"][i].item())
        c_in.g_lat = float(fields["g_lat"][i].item())
        c_in.g_long = float(fields["g_long"][i].item())
        c_in.lst = float(fields["lst"][i].item())
        c_in.f107A = float(fields["f107a"][i].item())
        c_in.f107 = float(fields["f107"][i].item())
        c_in.ap = float(fields["ap"][i].item())

        if c_flags.switches[9] == -1:
            c_in.ap_a = ctypes.pointer(ap_array)
        else:
            c_in.ap_a = ctypes.POINTER(ApArray)()

        c_out = NrlmsiseOutput()
        model_func(ctypes.byref(c_in), ctypes.byref(c_flags), ctypes.byref(c_out))

        for j in range(9):
            densities[i, j] = c_out.d[j]
        temperatures[i, 0] = c_out.t[0]
        temperatures[i, 1] = c_out.t[1]

    return {
        "densities": densities,
        "temperatures": temperatures,
    }
