# Installation

## 1. System Dependency: ngspice

PySpice (the Python frontend) needs the `ngspice` SPICE simulator backend.

| OS | Command |
|----|---------|
| Ubuntu / Debian | `sudo apt-get install ngspice libngspice0-dev` |
| macOS (Homebrew) | `brew install ngspice` |
| Conda (any OS) | `conda install -c conda-forge ngspice-lib` |

Verify:
```bash
python3 -c "from PySpice.Spice.NgSpice.Shared import NgSpiceShared; \
            ng = NgSpiceShared.new_instance(); print('ngspice OK')"
```
Should print `ngspice OK`.  If you instead see
`OSError: cannot load library 'libngspice.so'`, the system package is missing.

## 2. Python Environment

Tested with Python 3.8 – 3.11.

```bash
git clone https://github.com/<your-org>/ZOAF.git
cd ZOAF
pip install -r requirements.txt
```

## 3. Quickstart

Add the repo root to `PYTHONPATH` once per shell, or install editable:

```bash
# Option A: env var (good for development)
export PYTHONPATH=$(pwd)

# Option B: editable install (good for scripting)
pip install -e .          # if a setup.py / pyproject.toml is added later
```

Then run a 30-second example:

```bash
python -m zoaf.zoaf_10param --objective gain --candidates 10 \
       --sgd_iterations 5 --cgd_iterations 1 --seed 1
```

Expected: a `Best objective` line with a positive DC-gain value (>1e5).
