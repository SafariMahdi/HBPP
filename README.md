# HBPP: A transformer-inspired architecture for physics-informed learning of parametric PDEs

Code for the paper *HBPP: A transformer-inspired architecture for physics-informed learning of parametric PDEs*.
Official PyTorch implementation of HBPP, published in Neurocomputing (2026).

Mahdi Safari, Zahed Rahmati, Mostafa Abbaszadeh, Mostafa Shamsi.

[Published paper](https://doi.org/10.1016/j.neucom.2026.134601)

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

## Paper and Cite


@article{SAFARI2026134601,
title = {HBPP: A transformer-inspired architecture for physics-informed learning of parametric PDEs},
journal = {Neurocomputing},
volume = {702},
pages = {134601},
year = {2026},
issn = {0925-2312},
doi = {https://doi.org/10.1016/j.neucom.2026.134601},
url = {https://www.sciencedirect.com/science/article/pii/S0925231226019995},
author = {Mahdi Safari and Zahed Rahmati and Mostafa Abbaszadeh and Mostafa Shamsi},
keywords = {Physics-informed neural networks, DeepONets, Parametric PDEs, Transformer-inspired physics-informed},
abstract = {The numerical solution of parametric partial differential equations (PDEs) often demands significant computational resources, especially when evaluations must be repeated across a wide parameter space. Neural operator frameworks such as DeepONet offer a viable solution through learning mappings between infinite-dimensional function spaces. However, their general-purpose design is not always well-suited for solving PDEs within a restricted but well-defined family of problems. To overcome this challenge, we present HBPP, a Transformer-inspired physics-informed architecture that adapts operator learning into a specialized, problem-aware solver. Unlike standard architectures, which suffer from issues such as the spectral bias of MLPs and rigid mechanisms for coupling function representations with spatial queries, HBPP reinterprets operator learning through attention-based interactions. Building on the DeepONet framework, HBPP replaces its basic dot-product structure with a richer, transformer-like formulation: a branch component processes the input function to produce key vectors, while a trunk network encodes query coordinates into a query. A third transformation network generates dynamic value vectors conditioned jointly on the input function and query location. Additionally, a scaling sub-network normalizes query coordinates based on global properties of the input, improving both training stability and expressive power. We introduce and analyze two variants of the HBPP framework. The first employs a diverse but fixed set of basis functions (e.g., Gaussian random fields, Fourier modes, wavelets) to approximate the input function space, showing strong performance on challenging PDEs such as the KdV–Burgers equation. The second variant abandons fixed bases in favor of learnable basis functions, realized as small neural networks that adapt to the underlying problem structure. Applied to Burgers’ equation and the damped harmonic oscillator, this approach discovers efficient, problem-specific representations. Both versions are trained end-to-end using a physics-informed loss that requires only boundary and initial conditions, avoiding reliance on precomputed solution data. We further present HBPP-Op, a minimal architectural extension that restores a standard operator interface, enabling generalization to unseen input functions; theoretical analysis establishes universal approximation, consistency, and a posteriori error bounds for the framework. All the codes are available at https://github.com/SafariMahdi/HBPP.}
}
