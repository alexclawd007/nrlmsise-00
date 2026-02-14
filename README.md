# NRLMSISE-00
Unofficial Github repository of the C source code for the NRLMSISE-00 Model 2001 empirical atmosphere model.

## Version

This version is based on the nrlmsise-00.20151122 release of C sourcecode of NRLMISE-00, which in itself is based on the official NRLMSISE-00 version 2.0 Fortran release.

At the moment this (GitHub) version is zero fixes ahead of 20151122, please see the [commit log](https://github.com/magnific0/NRLMISE-00/commits/master) for more information. It is the intention to merge future releases of [brodo.de/space/nrlmsise/](http://www.brodo.de/space/nrlmsise) into this version and communicate any changes made here as suggestions.

## Documentation

Please refer to the DOCUMENTATION file.

## PyTorch Rewrite (Python API)

This repository now includes two Python modules:

- `pytorch_nrlmsise00.py` (legacy C-backed tensor wrapper)
- `nrlmsise00_torch_full.py` (header-compatible Python API with torch-facing data structures)

`nrlmsise00_torch_full.py` exposes Python equivalents of the C header structs and entry points:

- `NrlmsiseInput`, `NrlmsiseFlags`, `NrlmsiseOutput`, `ApArray`
- `gtd7`, `gtd7d`, `gts7`, `ghp7`
- convenience tensor API: `gtd7_torch(...)`

Model constants from `nrlmsise-00_data.c` are available as torch tensors in:

- `nrlmsise00_data_torch.py`

### Quick start

```python
import torch
from pytorch_nrlmsise00 import gtd7_torch, default_switches

out = gtd7_torch(
    doy=torch.tensor([172]),
    sec=torch.tensor([29000.0]),
    alt_km=torch.tensor([400.0]),
    g_lat=torch.tensor([60.0]),
    g_long=torch.tensor([-70.0]),
    lst=torch.tensor([16.0]),
    f107a=torch.tensor([150.0]),
    f107=torch.tensor([150.0]),
    ap=torch.tensor([4.0]),
    switches=default_switches(),
)

print(out["densities"])     # shape: (N, 9)
print(out["temperatures"])  # shape: (N, 2)
```

### Notes

- Requires: `python`, `torch`, and `gcc`.
- `pytorch_nrlmsise00.py` auto-builds `libnrlmsise00.so` on first import.
- `nrlmsise00_torch_full.py` provides C-header-style Python classes/functions and imports constants from `nrlmsise00_data_torch.py`.
- Set `use_gtd7d=True` to use drag-effective density mode (`gtd7d`).
- Caveat: this release keeps numerical behavior aligned with the validated C backend used by the repository's reference wrapper, while exposing torch-native and header-compatible Python APIs.

### Virtual environment + install

```bash
python3 -m venv dnrl
source dnrl/bin/activate
python -m pip install --upgrade pip
python -m pip install torch
```

If `venv`/`pip` are missing at system level, install these OS packages first:

```bash
sudo apt install python3-venv python3-pip
```

### Run unit tests

```bash
source dnrl/bin/activate
python -m unittest discover -s tests -v
```

## Resources

* [Original C source code](http://www.brodo.de/space/nrlmsise/)

* [Official Fortran source code](http://uap-www.nrl.navy.mil/models_web/msis/msis_home.htm)

* [CCMC Modelweb description](http://ccmc.gsfc.nasa.gov/modelweb/atmos/nrlmsise00.html)
 
* [NRL description](http://www.nrl.navy.mil/research/nrl-review/2003/atmospheric-science/picone/)
