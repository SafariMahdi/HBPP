# HBPP

Code for the paper *HBPP: A Transformer-Informed Neural Operator for
Physics-Informed Learning of Parametric PDEs*.

Each script is self-contained: it builds the model, trains it with the
physics-informed loss, and writes the figures and logs into a timestamped
output folder. Run one with

```
python burgers.py
```

## What each file does

| File | Problem |
|------|---------|
| `kdv_burgers.py` | KdV-Burgers equation, fixed + learnable basis (Variant A) |
| `burgers.py` | Viscous Burgers, learnable basis (experiment 1) |
| `burgers_ortho.py` | Same as above, with orthogonality loss and curriculum (experiment 2) |
| `burgers_fast.py` | Experiment 1 again, batched/compiled version used for the timing runs |
| `burgers_ortho_fast.py` | Experiment 2, faster version |
| `burgers_2d.py` | 2D Burgers system, vector-valued (u, v) |
| `harmonic_oscillator.py` | Damped harmonic oscillator |
| `hbpp_operator.py` | Operator version (HBPP-Op): maps a new initial condition to its solution, compared against DeepONet |

## Requirements

Python 3, PyTorch, NumPy, SciPy, Matplotlib, tqdm. A GPU helps a lot but the
code falls back to CPU/MPS.
