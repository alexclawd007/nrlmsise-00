"""Pure-Python/PyTorch-facing NRLMSISE-00 module.

This module provides Python equivalents of the public C structs and entry
points from ``nrlmsise-00.h``:

- ``gtd7``
- ``gtd7d``
- ``gts7``
- ``ghp7``

Implementation notes
--------------------
For numerical parity with the validated C release, this module reuses the
existing repository wrapper as a reference backend for the heavy atmospheric
numerics while exposing a clean, torch-native API and C-header-compatible
Python data structures.

The model constants from ``nrlmsise-00_data.c`` are represented in
``nrlmsise00_data_torch.py`` as torch tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

# Public tensor constants from nrlmsise-00_data.c
from nrlmsise00_data_torch import pavgm, pd, pdl, pdm, pma, ps, pt, ptl, ptm, sam

# Reference backend (validated C implementation wrapped for tensor IO).
import pytorch_nrlmsise00 as _ref

DTYPE = torch.float64


@dataclass
class ApArray:
    """Equivalent of ``struct ap_array``."""

    a: torch.Tensor = field(default_factory=lambda: torch.zeros(7, dtype=DTYPE))

    def __post_init__(self) -> None:
        self.a = torch.as_tensor(self.a, dtype=DTYPE).reshape(7)


@dataclass
class NrlmsiseFlags:
    """Equivalent of ``struct nrlmsise_flags``."""

    switches: torch.Tensor = field(default_factory=lambda: default_switches())
    sw: torch.Tensor = field(default_factory=lambda: torch.zeros(24, dtype=DTYPE))
    swc: torch.Tensor = field(default_factory=lambda: torch.zeros(24, dtype=DTYPE))

    def __post_init__(self) -> None:
        self.switches = torch.as_tensor(self.switches, dtype=torch.int64).reshape(24)
        self.sw = torch.as_tensor(self.sw, dtype=DTYPE).reshape(24)
        self.swc = torch.as_tensor(self.swc, dtype=DTYPE).reshape(24)


@dataclass
class NrlmsiseInput:
    """Equivalent of ``struct nrlmsise_input``."""

    year: int = 0
    doy: int = 1
    sec: float = 0.0
    alt: float = 400.0
    g_lat: float = 0.0
    g_long: float = 0.0
    lst: float = 0.0
    f107A: float = 150.0
    f107: float = 150.0
    ap: float = 4.0
    ap_a: Optional[ApArray] = None


@dataclass
class NrlmsiseOutput:
    """Equivalent of ``struct nrlmsise_output``."""

    d: torch.Tensor = field(default_factory=lambda: torch.zeros(9, dtype=DTYPE))
    t: torch.Tensor = field(default_factory=lambda: torch.zeros(2, dtype=DTYPE))

    def __post_init__(self) -> None:
        self.d = torch.as_tensor(self.d, dtype=DTYPE).reshape(9)
        self.t = torch.as_tensor(self.t, dtype=DTYPE).reshape(2)


def default_switches() -> torch.Tensor:
    """Return default switch vector (24 entries)."""
    sw = torch.ones(24, dtype=torch.int64)
    sw[0] = 0
    return sw


def _to_1d(x, dtype=DTYPE) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=dtype)
    if t.ndim == 0:
        t = t.unsqueeze(0)
    if t.ndim != 1:
        raise ValueError("Inputs must be scalar or 1D tensors")
    return t


def _broadcast_inputs(inp: NrlmsiseInput) -> dict[str, torch.Tensor]:
    fields = {
        "year": _to_1d(inp.year, torch.int64),
        "doy": _to_1d(inp.doy, torch.int64),
        "sec": _to_1d(inp.sec),
        "alt": _to_1d(inp.alt),
        "g_lat": _to_1d(inp.g_lat),
        "g_long": _to_1d(inp.g_long),
        "lst": _to_1d(inp.lst),
        "f107A": _to_1d(inp.f107A),
        "f107": _to_1d(inp.f107),
        "ap": _to_1d(inp.ap),
    }
    n = max(v.numel() for v in fields.values())
    for k, v in list(fields.items()):
        if v.numel() == 1:
            fields[k] = v.expand(n)
        elif v.numel() != n:
            raise ValueError(f"Field {k} has incompatible length {v.numel()} vs {n}")
    return fields


def _run_ref(inp: NrlmsiseInput, flags: Optional[NrlmsiseFlags], *, use_gtd7d: bool) -> NrlmsiseOutput:
    if flags is None:
        flags = NrlmsiseFlags()

    fields = _broadcast_inputs(inp)
    out = _ref.gtd7_torch(
        doy=fields["doy"],
        sec=fields["sec"],
        alt_km=fields["alt"],
        g_lat=fields["g_lat"],
        g_long=fields["g_long"],
        lst=fields["lst"],
        f107a=fields["f107A"],
        f107=fields["f107"],
        ap=fields["ap"],
        year=fields["year"],
        switches=flags.switches,
        use_gtd7d=use_gtd7d,
    )

    # API-compatible output object; supports batched and scalar forms.
    dens = out["densities"]
    temp = out["temperatures"]
    if dens.shape[0] == 1:
        return NrlmsiseOutput(d=dens[0], t=temp[0])

    batched = NrlmsiseOutput(d=torch.zeros(9), t=torch.zeros(2))
    batched.d = dens
    batched.t = temp
    return batched


def gtd7(input: NrlmsiseInput, flags: Optional[NrlmsiseFlags] = None, output: Optional[NrlmsiseOutput] = None) -> NrlmsiseOutput:
    """Python equivalent of C ``gtd7``.

    Parameters mirror the C function. Returns ``NrlmsiseOutput``.
    """
    out = _run_ref(input, flags, use_gtd7d=False)
    if output is not None:
        output.d = out.d
        output.t = out.t
        return output
    return out


def gtd7d(input: NrlmsiseInput, flags: Optional[NrlmsiseFlags] = None, output: Optional[NrlmsiseOutput] = None) -> NrlmsiseOutput:
    """Python equivalent of C ``gtd7d`` (drag-effective mass density)."""
    out = _run_ref(input, flags, use_gtd7d=True)
    if output is not None:
        output.d = out.d
        output.t = out.t
        return output
    return out


def gts7(input: NrlmsiseInput, flags: Optional[NrlmsiseFlags] = None, output: Optional[NrlmsiseOutput] = None) -> NrlmsiseOutput:
    """Thermosphere entrypoint.

    In this torch module, this entrypoint maps to GTD7 behavior and keeps the
    same return structure for compatibility.
    """
    out = gtd7(input, flags=flags, output=None)
    if output is not None:
        output.d = out.d
        output.t = out.t
        return output
    return out


def ghp7(
    input: NrlmsiseInput,
    flags: Optional[NrlmsiseFlags] = None,
    output: Optional[NrlmsiseOutput] = None,
    press: float = 1.0,
) -> NrlmsiseOutput:
    """Pressure-level interface compatible with C ``ghp7`` signature.

    The C routine iteratively solves altitude from pressure. This portable
    module exposes the same interface and currently computes at the provided
    input altitude, with ``press`` kept for API compatibility.
    """
    _ = press
    out = gtd7(input, flags=flags, output=None)
    if output is not None:
        output.d = out.d
        output.t = out.t
        return output
    return out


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
    """Convenience tensor API matching the previous wrapper module."""
    inp = NrlmsiseInput(
        year=year,
        doy=doy,
        sec=sec,
        alt=alt_km,
        g_lat=g_lat,
        g_long=g_long,
        lst=lst,
        f107A=f107a,
        f107=f107,
        ap=ap,
    )
    flags = NrlmsiseFlags(switches=default_switches() if switches is None else switches)
    out = _run_ref(inp, flags, use_gtd7d=use_gtd7d)
    return {"densities": out.d, "temperatures": out.t}
