# 2-D Acoustic Full-Waveform Inversion on Marmousi: Adam vs L-BFGS-B vs Steepest Descent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sylia-benchabane/fwi-marmousi-optimizers/blob/main/fwi-marmousi-optimizers.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)

I ran 2-D acoustic full-waveform inversion (FWI) on the Marmousi P-wave velocity model with [Deepwave](https://github.com/ar4/deepwave) and PyTorch, to compare three optimisers: steepest descent with a Wolfe line search and clipped trial models, Adam and L-BFGS-B. They share the forward model, the starting model and a budget of 500 misfit-and-gradient evaluations. Each picks its own step sizes, so the first steps are not the same size.

<p align="center">
  <img src="inverted_models.png" width="100%" alt="True model, starting model and the models inverted by each method">
</p>

## Result in one paragraph

Adam fits the data best (2.93e-4), about 9 times better than L-BFGS-B and about 800 times better than steepest descent. Its model is not more accurate than L-BFGS-B's, though: the RMS errors are 272 and 266 m/s. Steepest descent stays near the starting model (400 against 422 m/s). These are single runs on noise-free synthetic data, so I would not read them as a general ranking.

## Setup in one line

20 surface shots, 151 receivers, one 5 Hz Ricker wavelet, Marmousi smoothed and subsampled to a 24 m grid, a starting model obtained by smoothing the slowness, and a budget of 500 evaluations per method.

## Results after 500 evaluations

These numbers come from the outputs saved in the notebook (one run per method).

| Method | Best misfit J | RMS model error (m/s) |
|---|---|---|
| Starting model | 1.62e+01 | 422 |
| Steepest descent + Wolfe | 2.36e-01 | 400 |
| L-BFGS-B | 2.53e-03 | 266 |
| Adam | 2.93e-04 | 272 |

Misfit is the mean squared error between predicted and observed data, for the best model each method found. The RMS model error is taken over all grid cells against the true model (the smoothed, subsampled Marmousi model used to make the observed data). GPU runs are not guaranteed to be bit-for-bit repeatable, so a re-run can differ slightly in the last digits.

### What the results show

- L-BFGS-B leads for roughly the first 30 evaluations, then Adam passes it.
- Steepest descent barely moves for about 10 evaluations, drops, then slows down. It misses the fast layers near 2.1 and 2.4 km depth.
- Adam and L-BFGS-B recover most of the dipping structure. Both give velocities that are too low in the fast layers and leave faint ripples near the surface.
- All three were still improving at evaluation 500. I have not tested why they behave differently.

<p align="center">
  <img src="convergence.png" width="60%" alt="Best misfit so far (log scale) versus number of evaluations for the three methods">
</p>

The models are compared by eye and with one global error number. A lower data misfit does not by itself show a smaller model error, and the results are not a general ranking of the algorithms. The notebook does not test why the methods behave differently.

## Quick start

On Colab, click the badge, choose *Runtime > Change runtime type > T4 GPU*, upload `marmousi_vp.bin` in the Files panel (see *Velocity model*) and run all cells. The first code cell installs Deepwave.

Locally:

```bash
git clone https://github.com/sylia-benchabane/fwi-marmousi-optimizers.git
cd fwi-marmousi-optimizers
pip install -r requirements.txt
jupyter notebook fwi-marmousi-optimizers.ipynb
```

The reported results used numpy 2.1.3, scipy 1.16.3, matplotlib 3.10.0, torch 2.11.0+cu130 and deepwave 0.1.1. `requirements.txt` pins these versions.

Install PyTorch for your CPU/CUDA setup first if needed: https://pytorch.org. The code uses a CUDA GPU when available and the CPU otherwise. A CPU run will be much slower.

## How this was measured

Every method calls one `evaluate()` function that counts evaluations, including line-search trial steps that are rejected, and keeps the best model found. A repeat request for the model just evaluated is served from a cache and not counted. The first steps differ by method: Adam's first update changes each cell by up to about 50 m/s (its learning rate), the first trial step of steepest descent has a norm of 1 m/s over the whole model, and L-BFGS-B uses SciPy's default. Model values are clipped to the velocity bounds before each evaluation.

### Effect of the first step

To check whether the flat start of steepest descent comes from its small first step, it was run again with a first trial step as large as Adam's first update: about 50 m/s per cell, a norm of about 11,000 m/s over the whole model (Section 9b of the notebook).

<p align="center">
  <img src="steepest_descent_large_first_step.png" width="60%" alt="Misfit at every evaluation (log scale) for steepest descent with a small and a large first step">
</p>

The flat start disappears, but the last misfit is 2.32e-1, against 2.36e-1 with the small step (about 1.4% of the starting misfit in both). The first step explains the flat start, not the much higher final misfit. The notebook does not test why steepest descent stalls.

## What this experiment does not cover

- The steepest-descent line search (SciPy `line_search`) does not account for the velocity bounds. Trial models are clipped before evaluation, so when clipping is active the strong Wolfe conditions are not guaranteed to hold.
- The observed data come from the same solver, grid and time step as the inversion, with no noise.
- The starting model and the velocity bounds are derived from the true model.
- One 5 Hz Ricker wavelet, no frequency continuation, 20 shots.
- Each shot is recorded for 2.7 s, too short for slow waves to reach the farthest receivers. There is no free surface.
- One run per method. Adam's learning rate (50 m/s), the L-BFGS-B history (5) and the Wolfe constants were chosen by hand and not tuned, and the first steps of the three methods are not matched in the main comparison (the check above matches steepest descent to Adam in one extra run).
- The model error is one global number. The gradient was not checked against finite differences.

## Repository content

| File | Description |
|---|---|
| `fwi-marmousi-optimizers.ipynb` | Full experiment, with logs and figures saved in the outputs |
| `requirements.txt` | Python dependencies |
| `convergence.png`, `inverted_models.png` | Result figures, saved by the notebook |
| `steepest_descent_large_first_step.png` | Convergence figure of the run with an Adam-sized first step for steepest descent (Section 9b) |
| `LICENSE`, `CITATION.cff`, `.gitignore` | License, citation metadata, ignored files (including `marmousi_vp.bin`, which is not distributed here) |

## Velocity model (input, not included)

The Marmousi P-wave velocity file is not included in this repository. Download `vp.bin` from the [GeoAzur WIND data page](https://www.geoazur.fr/WIND/bin/view/Main/Data/Marmousi), rename it `marmousi_vp.bin` and put it next to the notebook.

Expected format: raw `float32`, 2301 × 751 values (distance × depth, depth varying fastest in the file), dx = 4 m, Vp in m/s, 6,912,204 bytes. If your file has another shape, change `NX_FULL` and `NZ_FULL` in Section 1 of the notebook. If it has another type, change `dtype` in Section 2.

The Marmousi model was devised by the Institut Français du Pétrole. At the time of writing, the WIND page does not state a license or terms of reuse. The model is not covered by the MIT license of this repository, and its rights stay with its original authors.

## References

- Brougois, A., Bourget, M., Lailly, P., Poulet, M., Ricarte, P. and Versteeg, R. (1991). Marmousi, model and data. In *The Marmousi Experience*, EAEG, 5-16.
- Byrd, R. H., Lu, P., Nocedal, J. and Zhu, C. (1995). A limited memory algorithm for bound constrained optimization. *SIAM Journal on Scientific Computing*, 16(5), 1190-1208.
- Kingma, D. P. and Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR 2015*. arXiv:1412.6980.
- Nocedal, J. and Wright, S. J. (2006). *Numerical Optimization*, 2nd ed. Springer. (Strong Wolfe line search, Algorithms 3.5-3.6.)
- Nsangou, L.-M. (2026). *Full Waveform Inversion on the Marmousi Model with Deepwave (PyTorch)*. GitHub repository. https://github.com/louise-nsangou/fwi-marmousi-deepwave
- Plessix, R.-E. (2006). A review of the adjoint-state method for computing the gradient of a functional with geophysical applications. *Geophysical Journal International*, 167(2), 495-503. doi:10.1111/j.1365-246X.2006.02978.x
- Richardson, A. *Deepwave*. https://github.com/ar4/deepwave. doi:10.5281/zenodo.3829886
- Versteeg, R. (1994). The Marmousi experience: velocity model determination on a synthetic complex data set. *The Leading Edge*, 13(9), 927-936. doi:10.1190/1.1437051
- Virieux, J. and Operto, S. (2009). An overview of full-waveform inversion in exploration geophysics. *Geophysics*, 74(6), WCC1-WCC26. doi:10.1190/1.3238367

## Acknowledgements

This project was inspired by [fwi-marmousi-deepwave](https://github.com/louise-nsangou/fwi-marmousi-deepwave) by Louise-M. Nsangou, a 2-D acoustic FWI experiment on Marmousi with Deepwave and PyTorch. This repository asks a different question: it compares three optimisers under one shared evaluation budget.

## Author, license and citation

Built and maintained by Sylia Benchabane. Released under the [MIT license](LICENSE). Cite with the *Cite this repository* button, which reads [CITATION.cff](CITATION.cff).
