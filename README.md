# Generalizing the interacting dilatonic ghost condensate as a dark energy model

[![arXiv](https://img.shields.io/badge/arXiv-2606.28288-b31b1b.svg)](https://arxiv.org/abs/2606.28288)
![Wolfram Mathematica](https://img.shields.io/badge/Wolfram-Mathematica-BE202E)
![Python](https://img.shields.io/badge/Python-3-3776AB)
[![Cobaya](https://img.shields.io/badge/Bayesian%20inference-Cobaya-31764B)](https://cobaya.readthedocs.io/)

**Manuel Gonzalez-Espinoza · Ramon Herrera · Johan Casimiro**

[Read the paper](https://arxiv.org/abs/2606.28288) | [PDF](https://arxiv.org/pdf/2606.28288) | [BibTeX](citation.bib)

## Overview

This repository accompanies the article *Generalizing the interacting dilatonic ghost condensate as a dark energy model* (arXiv:2606.28288). It provides symbolic and numerical research code for studying a generalized dark energy scalar field with linear and higher-order kinetic terms, including its interaction with dark matter.

The study combines phase-space analysis and observational constraints for three interaction scenarios: $Q=0$, $Q\propto\rho_m\dot{\phi}$ and $Q\propto H\rho_m$. The observational analysis considers $n=3$ and $n=5$ using Cosmic Chronometers, PantheonPlus and DESI observations.

## Repository contents

| File | Purpose |
| --- | --- |
| [`dynamical_system_gd_Xn.nb`](dynamical_system_gd_Xn.nb) | Mathematica notebook for dynamical system analysis. |
| [`rdrag_recom_f.py`](rdrag_recom_f.py) | Sound-horizon-related numerical calculations. |
| [`calibrar_IC_gd.py`](calibrar_IC_gd.py) | Calibration of cosmological initial conditions. |
| [`cosmo_functions_gdXn.py`](cosmo_functions_gdXn.py) | Numerical cosmological functions. |
| [`cobaya_theory_gd.py`](cobaya_theory_gd.py) | Custom cosmological theory implementation for Cobaya. |

## Software

- Wolfram Mathematica for symbolic calculations.
- Python 3 for numerical computations.
- [Cobaya](https://cobaya.readthedocs.io/) for Bayesian inference.

Consult the code for additional dependencies and configuration requirements. Full reproduction of the observational analysis may require additional likelihoods, datasets and run configurations.

## Citation

If you use this work, please cite the accompanying article:

```bibtex
@article{Gonzalez-Espinoza:2026lbh,
    author = "Gonzalez-Espinoza, Manuel and Herrera, Ramon and Casimiro, Johan",
    title = "{Generalizing the interacting dilatonic ghost condensate as a dark energy model}",
    eprint = "2606.28288",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "6",
    year = "2026"
}
```

The paper DOI is [10.48550/arXiv.2606.28288](https://doi.org/10.48550/arXiv.2606.28288).

## Questions and feedback

Please use the repository's Issues section for questions and reports related to the code.
