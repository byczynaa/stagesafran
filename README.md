# Constrained Mixed-Integer Bayesian Optimization for MHD Electric Arc Chambers

Research engineering codebase developed during an internship at **GERAD (Polytechnique Montréal)** in collaboration with **SAFRAN**.

This repository implements an end-to-end surrogate modeling and constrained Bayesian optimization workflow to optimize 9D mixed-integer design parameters (continuous geometry/magnetic field, integer fin count, and categorical electrode/fin materials) for magnetohydrodynamic (MHD) electric arc breaking chambers.

## Key Highlights

- **Surrogate Acceleration**: Replaced 7-hour finite-volume MHD arc simulations with 9D mixed-integer Gaussian Process (Kriging / SMT) surrogates achieving **2.9% mean relative error** with predictions in seconds.
- **Constrained & Multi-Objective Bayesian Optimization**: Deployed an automated SEGO / MFSEGO optimization loop under geometric and expensive wall-pressure constraints, converging in **50 iterations** and extending to multi-objective Pareto trade-offs.
- **Bayesian Hyperparameter Uncertainty (MCMC)**: Custom adaptive Random-Walk Metropolis-Hastings sampler over GP hyperparameters to mitigate low-data overfitting, alongside categorical kernel benchmarks (Gower vs. Continuous Relaxation) evaluated by RMSE and Negative Log-Likelihood.
- **Interpretability & Parallelism**: Global sensitivity and interaction analysis with **KernelSHAP**, plus parallel batch simulation orchestration across **14 workers**.

## Repository Structure

```text
stagesafran/
├── simu/
│   ├── final.py          # Design of Experiments (DoE) generation & parallel batch runner
│   ├── main9.py          # 9D simulation driver & single-arc animation runner
│   ├── surrogate9.py     # Mixed-integer Kriging (SMT), MCMC, kernel benchmarks & KernelSHAP
│   ├── optim1.py         # 9D constrained & multi-objective Bayesian optimization (SEGO)
│   ├── tension.py        # Physics solver interface & post-processing metrics
│   ├── config.py         # Path & external solver configuration
│   └── tables/           # Plasma & material property lookup tables
├── optim/
│   └── optimulti.py      # Minimal multi-objective optimization example with smt_optim
└── framework/            # Modular oracle/function prototypes for optimization testing
```

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy matplotlib shap smt smt-optim
```

> **Note**: Update local paths in `simu/config.py` and the directory constants at the top of `simu/optim1.py` / `simu/final.py` if running on a new machine.

### 2. Generate Design of Experiments & Run Simulations

```bash
cd simu

# Generate geometrically valid 9D DoE samples
python3 final.py --mode gen --filename train_inputs9.csv --run_name doe_01 --seed 42

# Run parallel batch simulations on generated inputs
python3 final.py --mode batch --filename train_inputs9.csv --run_name batch_01
```

### 3. Train Surrogates, Run MCMC & Explainability (SHAP)

```bash
cd simu

# Train mixed-integer Kriging surrogate (Continuous Relaxation / Gower)
python3 surrogate9.py --mode train --tinput inputs.csv --toutput outputs.csv --obj arc_voltage
python3 surrogate9.py --mode train_gower --tinput inputs.csv --toutput outputs.csv --obj arc_voltage

# Compare categorical kernels & evaluate NLL / RMSE
python3 surrogate9.py --mode compare_cont_relax --tinput inputs.csv --toutput outputs.csv --vinput vinputs.csv --voutput voutputs.csv

# Run adaptive Metropolis-Hastings MCMC over GP hyperparameters
python3 surrogate9.py --mode mcmc --tinput inputs.csv --toutput outputs.csv --obj arc_voltage

# Compute KernelSHAP global sensitivity & feature interactions
python3 surrogate9.py --mode shap --tinput inputs.csv --toutput outputs.csv --vinput vinputs_shap.csv --obj arc_voltage
```

### 4. Run 9D Constrained & Multi-Objective Bayesian Optimization

```bash
cd simu

# Single-objective constrained SEGO
python3 optim1.py --mode constrained --run_name exp_constrained --max_iter 50

# Multi-objective constrained optimization (arc voltage vs. max wall temperature under pressure limit)
python3 optim1.py --mode multi_obj_constrained --run_name exp_mo_9d --max_iter 50

# Exploration/exploitation acquisition trade-off study (LHS vs. Random DoE)
python3 optim1.py --mode tradeoff_run --run_name study1 --doe_type lhs --doe_size 50 --xi 1.732 --max_iter 40
python3 optim1.py --mode compare_tradeoff --run_name study1 --doe_type lhs
python3 optim1.py --mode compare_doe --run_name study1
```
