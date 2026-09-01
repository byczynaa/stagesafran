import os
import argparse
import time as t
import datetime as dt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configuration centralisée pour les imports externes
import config

from smt.applications import EGO, ego
import smt.design_space as ds
from smt.sampling_methods import LHS, Random

from smt_optim import minimize
from smt_optim.core import Driver, ObjectiveConfig, ConstraintConfig, DriverConfig, Problem
from smt_optim.acquisition_strategies import MFSEGO
from smt_optim.surrogate_models.smt import SmtGPX

from tension import compute

LOG_KEYS = [
    "B", "fin_thickness", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material",
    "I", "Lx", "Ly", 
    "arc_voltage", "arc_voltage_resistive", "n_fins_crossed", "therm_voltage", 
    "wall_temp_max", "wall_temp_mean", "arc_velocity_mean", "arc_x_final", 
    "thermal_gradient_max", "energy_dissipated", "arc_quench_time_est", 
    "fin_utilization", "chamber_aspect_ratio", "wall_pressure_max"
]

# Espace de recherche 9D avec Lx et M_Ly
X_KEYS = (
    "B", "fin_thickness", "N_fins", "fin_width", "fin_spacing", 
    "fin_material", "electrode_material", "Lx", "M_Ly"
)

material = dict(zip((0, 1, 2), ["copper", "tungsten", "steel"]))
mat_reverse = {"copper": 0, "tungsten": 1, "steel": 2}

LOGS = "/Users/eliocairoli/codes/stagesafran/simu"
TABLES = '/Users/eliocairoli/codes/stagesafran/simu'
GAWAIN_TMP = "/Users/eliocairoli/codes/stagesafran/gawain_tmp"

if os.path.exists(LOGS):
    os.chdir(LOGS)

I = 300
PRESSURE_LIMIT_MO = 3.6  # Contrainte de pression fixée à 3.6 bar

# Définition de l'Espace de Recherche 9D
design_space = ds.DesignSpace(
    [
        ds.FloatVariable(0.005, 0.05),     # 0: B [T]
        ds.FloatVariable(0.01, 0.02),      # 1: fin_thickness [m]
        ds.IntegerVariable(1, 15),         # 2: N_fins
        ds.FloatVariable(0.0005, 0.005),   # 3: fin_width [m]
        ds.FloatVariable(0.001, 0.01),     # 4: fin_spacing [m]
        ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 5: fin_material
        ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 6: electrode_material
        ds.FloatVariable(0.04, 0.10),      # 7: Lx [m] - Longueur de la chambre
        ds.FloatVariable(1.0, 3.0),        # 8: M_Ly - Facteur multiplicatif sur Ly
    ]
)

# --- HELPER D'EXTRACTION DE PARAMÈTRES 9D ---

def extract_params_9d(x: np.array):
    params = dict(zip(X_KEYS, x))
    params["I"] = I
    
    # Calcul de Ly en fonction des ailettes et du facteur M_Ly
    ly_base = (params["N_fins"] * params["fin_thickness"]) + (params["N_fins"] + 1) * params["fin_spacing"]
    params["Ly"] = params["M_Ly"] * ly_base
    
    params["fin_material"] = material[params["fin_material"]]
    params["electrode_material"] = material[params["electrode_material"]]
    return params


# --- OBJECTIFS & CONTRAINTES ---

def objective_continuous(filename, run_name):    
    def wrapper(x : np.array):
        params = extract_params_9d(x)
        return -compute(params, run_name, filename)["arc_voltage"]
    return wrapper

def objective_scalarized_mo(filename, run_name, w_v=1.0, w_t=0.001):
    """
    Objectif combiné pour l'optimisation multi-objectif :
    Minimiser (-w_v * Arc_Voltage + w_t * Wall_Temp_Max)
    """
    def wrapper(x : np.array):
        params = extract_params_9d(x)
        res = compute(params, run_name, filename)
        return -w_v * res["arc_voltage"] + w_t * res["wall_temp_max"]
    return wrapper

def pressure_constraint_mo(filename, run_name, limit=PRESSURE_LIMIT_MO):
    """
    Contrainte de pression 9D : P_max <= limit (g(x) >= 0)
    """
    def wrapper(x : np.array):
        params = extract_params_9d(x)
        res = compute(params, run_name, filename)["wall_pressure_max"]
        return limit - float(res)
    return wrapper

def pressure_constraint_with_margin(filename, run_name, safety_margin=0.0):
    def wrapper(x : np.array):
        params = extract_params_9d(x)
        target_limit = 2.7 - safety_margin
        return target_limit - compute(params, run_name, filename)["wall_pressure_max"]
    return wrapper

def build_tradeoff_acq_func(xi: float):
    def custom_acq(mu, s2, fmin):
        sigma = np.sqrt(s2)
        return -(mu + xi * sigma)
    return custom_acq


# --- CHARGEMENT DES FICHIERS DE DONNÉES ENTRÉE/SORTIE (tinputs9 / toutputs9) ---

def load_pretraining_data():
    p_in = os.path.join(LOGS, "tinputs9.csv")
    p_out = os.path.join(LOGS, "toutputs9.csv")

    if not os.path.exists(p_in) or not os.path.exists(p_out):
        print(f"⚠️ Fichiers tinputs9.csv / toutputs9.csv introuvables dans {LOGS}. Lancement sans pré-entraînement.")
        return None, None, None

    try:
        df_in = pd.read_csv(p_in)
        df_out = pd.read_csv(p_out)

        x_mat = []
        for _, row in df_in.iterrows():
            fin_thick = row.get("runner_thickness", row.get("fin_thickness", 0.015))
            lx_val = row.get("Lx", 0.050)
            m_ly_val = row.get("M_Ly", 1.5)
            
            vec = [
                float(row["B"]),
                float(fin_thick),
                float(row["N_fins"]),
                float(row["fin_width"]),
                float(row["fin_spacing"]),
                float(mat_reverse.get(str(row["fin_material"]), row["fin_material"])),
                float(mat_reverse.get(str(row["electrode_material"]), row["electrode_material"])),
                float(lx_val),
                float(m_ly_val)
            ]
            x_mat.append(vec)

        X0 = np.array(x_mat)
        
        v = df_out["arc_voltage"].values.reshape(-1, 1)
        t_max = df_out["wall_temp_max"].values.reshape(-1, 1)
        p_max = df_out["wall_pressure_max"].values.reshape(-1, 1)

        Y0 = np.hstack([-v, t_max])
        
        print(f"✅ {len(X0)} points de pré-entraînement 9D chargés depuis {LOGS}")
        return X0, Y0, p_max
    except Exception as e:
        print(f"⚠️ Erreur lors de la lecture des CSV de pré-entraînement : {e}")
        return None, None, None


# --- CALCUL DU FRONT DE PARETO ---

def is_pareto_efficient(costs):
    is_efficient = np.ones(costs.shape[0], dtype=bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            is_efficient[is_efficient] = np.any(costs[is_efficient] < c, axis=1) | np.all(costs[is_efficient] == c, axis=1)
            is_efficient[i] = True
    return is_efficient


# --- FONCTIONS DE GRAPHIQUES ET PARSING ---

def parse_log_file(filename):
    if not os.path.exists(filename):
        return None, None, None, None

    tensions = []
    X_list = []
    with open(filename, "r") as f:
        for line in f:
            parts = line.strip().split(";")
            if len(parts) >= len(LOG_KEYS):
                dic = dict(zip(LOG_KEYS, parts))
                try:
                    tensions.append(float(dic["arc_voltage"]))
                    X_list.append([
                        float(dic["B"]), float(dic["fin_thickness"]), float(dic["N_fins"]),
                        float(dic["fin_width"]), float(dic["fin_spacing"])
                    ])
                except ValueError:
                    continue

    tensions = np.array(tensions)
    X = np.array(X_list)
    
    if len(tensions) == 0:
        return None, None, None, None

    best_tensions = np.maximum.accumulate(tensions)
    n_iter = len(tensions)

    if len(X) > 1:
        x_min, x_max = X.min(axis=0), X.max(axis=0)
        denom = np.where((x_max - x_min) == 0, 1.0, x_max - x_min)
        X_norm = (X - x_min) / denom
        
        d_prev = np.linalg.norm(np.diff(X_norm, axis=0), axis=1)
        d_prev = np.insert(d_prev, 0, 0.0)

        d_nearest = np.zeros(n_iter)
        for i in range(1, n_iter):
            d_nearest[i] = np.min(np.linalg.norm(X_norm[:i] - X_norm[i], axis=1))
    else:
        d_prev = np.zeros(n_iter)
        d_nearest = np.zeros(n_iter)

    return tensions, best_tensions, d_prev, d_nearest

def plot_multi_objective_analysis(filename):
    if not os.path.isfile(filename):
        print(f"Fichier de log introuvable : {filename}")
        return

    tensions = []
    temps = []
    pressures = []

    with open(filename, "r") as f:
        for line in f:
            parts = line.strip().split(";")
            if len(parts) < len(LOG_KEYS):
                continue
            dic = dict(zip(LOG_KEYS, parts))
            try:
                tensions.append(float(dic["arc_voltage"]))
                temps.append(float(dic["wall_temp_max"]))
                pressures.append(float(dic["wall_pressure_max"]))
            except ValueError:
                continue

    tensions = np.array(tensions)
    temps = np.array(temps)
    pressures = np.array(pressures)

    n_iter = len(tensions)
    if n_iter == 0:
        print("Aucune donnée valide trouvée dans le log.")
        return

    iterations = np.arange(1, n_iter + 1)
    is_feasible = pressures <= PRESSURE_LIMIT_MO

    # --- FIGURE 1 (Subplots 1x2) : Espace des Objectifs & Front de Pareto ---
    fig1, (ax1_left, ax1_right) = plt.subplots(1, 2, figsize=(13, 5), num="MO Analysis - Objective Space & Pareto")
    
    # Titre corrigé (P <= limit sans TeX \le)
    fig1.suptitle(f"Multi-Objective Optimization (9D): Arc Voltage vs. Max Wall Temperature (P <= {PRESSURE_LIMIT_MO} bar)", fontsize=13, fontweight='bold')

    ax1_left.scatter(temps[~is_feasible], tensions[~is_feasible], c="crimson", marker="x", alpha=0.7, label=f"Infeasible (P > {PRESSURE_LIMIT_MO} bar)")
    ax1_left.scatter(temps[is_feasible], tensions[is_feasible], c="#1f77b4", marker="o", alpha=0.8, label="Feasible Evaluated Points")
    ax1_left.set_xlabel("Max Wall Temperature [K]", fontweight='bold')
    ax1_left.set_ylabel("Arc Voltage [V]", fontweight='bold')
    ax1_left.set_title("Evaluated Sample Points Distribution", fontsize=11, fontweight='bold')
    ax1_left.grid(True, linestyle=":", alpha=0.6)
    ax1_left.legend(loc="upper left")

    if np.any(is_feasible):
        feas_tensions = tensions[is_feasible]
        feas_temps = temps[is_feasible]
        
        obj_costs = np.column_stack([-feas_tensions, feas_temps])
        pareto_mask = is_pareto_efficient(obj_costs)

        pareto_tensions = feas_tensions[pareto_mask]
        pareto_temps = feas_temps[pareto_mask]

        sort_idx = np.argsort(pareto_temps)
        pareto_temps_sorted = pareto_temps[sort_idx]
        pareto_tensions_sorted = pareto_tensions[sort_idx]

        ax1_right.plot(pareto_temps_sorted, pareto_tensions_sorted, 'o--', color='#2ca02c', lw=1.8, ms=7, label="Pareto Optimal Front")
        ax1_right.scatter(feas_temps[~pareto_mask], feas_tensions[~pareto_mask], c="gray", alpha=0.4, label="Dominated Feasible Points")
        ax1_right.set_xlabel("Max Wall Temperature [K]", fontweight='bold')
        ax1_right.set_ylabel("Arc Voltage [V]", fontweight='bold')
        ax1_right.set_title("Identified Pareto Trade-off Front", fontsize=11, fontweight='bold')
        ax1_right.grid(True, linestyle=":", alpha=0.6)
        ax1_right.legend(loc="upper right")
    else:
        ax1_right.text(0.5, 0.5, "Aucun point faisable trouvé", ha="center", va="center")

    plt.tight_layout()

    # --- FIGURE 2 (Subplots 1x2) : Historique Temporel & Respect de la Contrainte ---
    fig2, (ax2_left, ax2_right) = plt.subplots(1, 2, figsize=(13, 5), num="MO Analysis - Time History & Constraint")
    fig2.suptitle("Optimization Trajectory & Feasibility Dynamics", fontsize=13, fontweight='bold')

    ax2_left.plot(iterations, tensions, '.-', color='darkorange', label="Arc Voltage [V]")
    ax2_left_twin = ax2_left.twinx()
    ax2_left_twin.plot(iterations, temps, '.-', color='purple', label="Wall Temp Max [K]")
    
    ax2_left.set_xlabel("Optimization Iterations", fontweight='bold')
    ax2_left.set_ylabel("Arc Voltage [V]", color='darkorange', fontweight='bold')
    ax2_left_twin.set_ylabel("Max Wall Temp [K]", color='purple', fontweight='bold')
    ax2_left.set_title("Objectives Progression History", fontsize=11, fontweight='bold')
    ax2_left.grid(True, linestyle=":", alpha=0.6)

    pressure_margin = PRESSURE_LIMIT_MO - pressures
    ax2_right.plot(iterations, pressure_margin, 'o-', color='#1E88E5', lw=1.2, ms=5, label=f"Pressure Margin ({PRESSURE_LIMIT_MO} bar)")
    ax2_right.axhline(0, color="red", linestyle="--", lw=1.5, label="Feasibility Limit (g(x) = 0)")
    ax2_right.set_xlabel("Optimization Iterations", fontweight='bold')
    ax2_right.set_ylabel("Margin [bar]", fontweight='bold')
    ax2_right.set_title("Pressure Constraint Satisfaction History", fontsize=11, fontweight='bold')
    ax2_right.grid(True, linestyle=":", alpha=0.6)
    ax2_right.legend(loc="lower left")

    plt.tight_layout()
    plt.show()

def plot_single_strategy_doe_comparison(run_prefix, xi_val, strategy_title):
    f_scratch = f"logs_{run_prefix}_scratch_xi_{xi_val}.txt"
    f_random  = f"logs_{run_prefix}_random_xi_{xi_val}.txt"
    f_lhs     = f"logs_{run_prefix}_lhs_xi_{xi_val}.txt"

    _, best_scratch, d_scratch, _ = parse_log_file(f_scratch)
    _, best_random,  d_random,  _ = parse_log_file(f_random)
    _, best_lhs,     d_lhs,     _ = parse_log_file(f_lhs)

    valid_runs = []
    if best_scratch is not None: valid_runs.append(len(best_scratch))
    if best_random is not None: valid_runs.append(len(best_random))
    if best_lhs is not None: valid_runs.append(len(best_lhs))

    if len(valid_runs) == 0:
        print(f"⚠️ Aucun fichier valide trouvé pour la stratégie {strategy_title} (xi={xi_val}).")
        return

    n_iter = min(valid_runs)
    its = np.arange(1, n_iter + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), num=f"DoE Impact - {strategy_title}")
    fig.suptitle(f"Initial DoE Influence: {strategy_title} (\\xi={xi_val})", fontsize=13, fontweight='bold')

    if best_scratch is not None:
        ax1.plot(its, best_scratch[:n_iter], '+-', color='#D32F2F', lw=1.2, ms=6, label="No Initial DoE (Scratch)")
        ax2.plot(its[1:], d_scratch[1:n_iter], '+--', color='#D32F2F', lw=1.2, ms=6, alpha=0.7, label=r"Scratch $d_{\mathrm{prev}}$")

    if best_random is not None:
        ax1.plot(its, best_random[:n_iter], 'x-', color='#F57C00', lw=1.2, ms=5, label="Random DoE")
        ax2.plot(its[1:], d_random[1:n_iter], 'x--', color='#F57C00', lw=1.2, ms=5, alpha=0.7, label=r"Random $d_{\mathrm{prev}}$")

    if best_lhs is not None:
        ax1.plot(its, best_lhs[:n_iter], 'o-', color='#388E3C', lw=1.2, ms=4, label="LHS DoE")
        ax2.plot(its[1:], d_lhs[1:n_iter], 'o--', color='#388E3C', lw=1.2, ms=4, alpha=0.7, label=r"LHS $d_{\mathrm{prev}}$")

    ax1.set_xlabel("Optimization Iterations", fontweight='bold')
    ax1.set_ylabel("Best Arc Voltage Found [V]", fontweight='bold')
    ax1.set_title("Convergence Rate Across Initial DoE", fontsize=11, fontweight='bold')
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right")

    ax2.set_xlabel("Optimization Iterations", fontweight='bold')
    ax2.set_ylabel(r"Normalized Jump Distance ($d_{\mathrm{prev}}$)", fontweight='bold')
    ax2.set_title("Trajectory Dynamics Across Initial DoE", fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")

    plt.tight_layout()

def plot_tradeoff_comparison(run_prefix, doe_type="lhs"):
    eta_std = np.round(np.sqrt(3), 3)
    f_exploit = f"logs_{run_prefix}_{doe_type}_xi_0.01.txt"
    f_neutral = f"logs_{run_prefix}_{doe_type}_xi_{eta_std}.txt"
    f_explore = f"logs_{run_prefix}_{doe_type}_xi_3.0.txt"

    _, best_exploit, d_exploit, _ = parse_log_file(f_exploit)
    _, best_neutral, d_neutral, _ = parse_log_file(f_neutral)
    _, best_explore, d_explore, _ = parse_log_file(f_explore)

    valid_runs = []
    if best_exploit is not None: valid_runs.append(len(best_exploit))
    if best_neutral is not None: valid_runs.append(len(best_neutral))
    if best_explore is not None: valid_runs.append(len(best_explore))

    if len(valid_runs) == 0:
        print(f"⚠️ Aucun fichier valide trouvé pour la comparaison de trade-off ({run_prefix}).")
        return

    n_iter = min(valid_runs)
    its = np.arange(1, n_iter + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), num=f"Tradeoff Analysis - {run_prefix}")
    fig.suptitle(f"Acquisition Strategy Trade-off Comparison (DoE: {doe_type.upper()})", fontsize=13, fontweight='bold')

    if best_exploit is not None:
        ax1.plot(its, best_exploit[:n_iter], 'v-', color='#E53935', lw=1.2, ms=5, label="Pure Exploitation (\\xi=0.01)")
        ax2.plot(its[1:], d_exploit[1:n_iter], 'v--', color='#E53935', lw=1.2, ms=5, alpha=0.7, label="Exploitation $d_{\\mathrm{prev}}$")

    if best_neutral is not None:
        ax1.plot(its, best_neutral[:n_iter], 'o-', color='#1E88E5', lw=1.2, ms=5, label=f"Neutral (\\xi=\\sqrt{{3}}\\approx {eta_std})")
        ax2.plot(its[1:], d_neutral[1:n_iter], 'o--', color='#1E88E5', lw=1.2, ms=5, alpha=0.7, label="Neutral $d_{\\mathrm{prev}}$")

    if best_explore is not None:
        ax1.plot(its, best_explore[:n_iter], '^-', color='#43A047', lw=1.2, ms=5, label="High Exploration (\\xi=3.0)")
        ax2.plot(its[1:], d_explore[1:n_iter], '^--', color='#43A047', lw=1.2, ms=5, alpha=0.7, label="Exploration $d_{\\mathrm{prev}}$")

    ax1.set_xlabel("Optimization Iterations", fontweight='bold')
    ax1.set_ylabel("Best Arc Voltage Found [V]", fontweight='bold')
    ax1.set_title("Best Objective Found Trajectory", fontsize=11, fontweight='bold')
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right")

    ax2.set_xlabel("Optimization Iterations", fontweight='bold')
    ax2.set_ylabel(r"Normalized Jump Distance ($d_{\mathrm{prev}}$)", fontweight='bold')
    ax2.set_title("Jump Distance Dynamics", fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.show()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=[
        'unconstrained', 'constrained', 'continuous_unconstrained', 
        'multi_obj_constrained', 'clean', 'plot', 'tradeoff_run', 
        'compare_tradeoff', 'doe_run', 'compare_doe'
    ])
    parser.add_argument("--run_name", type=str, default="mo_test_9d")
    parser.add_argument("--doe_type", type=str, choices=['scratch', 'random', 'lhs'], default='lhs')
    parser.add_argument("--doe_size", type=int, default=50, help="Nombre de points dans le DoE initial (par défaut: 50)")
    parser.add_argument("--max_iter", type=int, default=40, help="Nombre maximal d'itérations d'optimisation")
    parser.add_argument("--safety_margin", type=float, default=0.0)
    parser.add_argument("--xi", type=float, default=1.732)
    args, _ = parser.parse_known_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    mode = args.mode
    run_name = args.run_name
    max_iter = args.max_iter
    safety_margin = args.safety_margin
    xi_val = args.xi
    doe_type = args.doe_type
    doe_size = args.doe_size

    logs = "logs_" + run_name + ".txt" if run_name else "logs_default.txt"

    if mode == "plot":
        print(f"Génération des graphiques d'analyse pour : {logs}")
        plot_multi_objective_analysis(logs)

    elif mode in ["unconstrained", "continuous_unconstrained"]:
        if os.path.isfile(logs):
            raise FileExistsError(f"Le fichier log {logs} existe déjà.")
        with open(logs, "w") as f:
            pass
        print(f"🚀 Lancement Optimisation Mono-Objectif Non Contrainte (9D) -> Log: {logs}")
        state = minimize(
            [objective_continuous(logs, run_name)],
            design_space,
            method="sego",
            max_iter=max_iter,
            driver_kwargs={"seed": 0}
        )

    elif mode == "constrained":
        if os.path.isfile(logs):
            raise FileExistsError(f"Le fichier log {logs} existe déjà.")
        with open(logs, "w") as f:
            pass
        print(f"🚀 Lancement Optimisation Mono-Objectif Contrainte (P_max <= 2.7 - {safety_margin} bar) -> Log: {logs}")
        constraint = [
            {
                "fun": [pressure_constraint_with_margin(logs, run_name, safety_margin=safety_margin)],
                "lower": 0.0,
            }
        ]
        state = minimize(
            [objective_continuous(logs, run_name)],
            design_space,
            method="sego",
            constraints=constraint,
            max_iter=max_iter,
            driver_kwargs={"seed": 0}
        )

    elif mode == "multi_obj_constrained":
        if os.path.isfile(logs):
            raise FileExistsError(f"Le fichier log {logs} existe déjà, choisis un autre run_name.")

        with open(logs, "w") as f:
            pass

        print(f"🚀 Lancement de l'Optimisation Multi-Objectif 9D sous contrainte (P_max <= {PRESSURE_LIMIT_MO} bar)...")

        # Objectif combiné/scalarisé unique pour éviter la confusion avec le multi-fidélité dans smt_optim
        obj_scalarized = objective_scalarized_mo(logs, run_name, w_v=1.0, w_t=0.001)

        constraint = [
            {
                "fun": [pressure_constraint_mo(logs, run_name, limit=PRESSURE_LIMIT_MO)],
                "lower": 0.0,
            }
        ]

        state = minimize(
            [obj_scalarized],
            design_space,
            method="sego",
            constraints=constraint,
            max_iter=max_iter,
            driver_kwargs={"seed": 0}
        )

        print("\n✅ Optimisation Multi-Objectif 9D terminée !")
        print(f"Analyse les résultats avec : python3 optim.py --mode plot --run_name {run_name}")

    elif mode in ["tradeoff_run", "doe_run"]:
        log_run = f"logs_{run_name}_{doe_type}_xi_{xi_val}.txt"
        if os.path.isfile(log_run):
            raise FileExistsError(f"Le fichier {log_run} existe déjà.")

        print(f"🚀 Lancement Run : DoE={doe_type}, xi={xi_val}, max_iter={max_iter} -> Log: {log_run}")

        if doe_type in ['random', 'lhs']:
            bounds = design_space.get_num_bounds()
            if doe_type == 'random':
                sampler = Random(xlimits=bounds)
            else:
                sampler = LHS(xlimits=bounds, criterion="m")
            
            x_raw = sampler(doe_size)
            x_samples = []
            for point in x_raw:
                point_corr = point.copy()
                point_corr[2] = int(np.round(point_corr[2]))  # N_fins
                point_corr[5] = int(np.clip(np.round(point_corr[5]), 0, 2))  # fin_material
                point_corr[6] = int(np.clip(np.round(point_corr[6]), 0, 2))  # electrode_material
                x_samples.append(point_corr)

            x_init = np.array(x_samples)
            obj_func = objective_continuous(log_run, run_name)
            for x in x_init:
                obj_func(x)

        custom_acq = build_tradeoff_acq_func(xi_val)

        state = minimize(
            [objective_continuous(log_run, run_name)],
            design_space,
            method="sego",
            max_iter=max_iter,
            strategy_kwargs={"acq_func": custom_acq},
            driver_kwargs={"seed": 0}
        )

    elif mode == "compare_tradeoff":
        print(f"📊 Génération du graphique de comparaison des trade-offs d'acquisition pour : {run_name}")
        plot_tradeoff_comparison(run_name, doe_type=doe_type)

    elif mode == "compare_doe":
        print(f"📊 Génération des 3 figures comparatives simultanées de DoE pour : {run_name}")
        eta_std = np.round(np.sqrt(3), 3)
        plot_single_strategy_doe_comparison(run_name, eta_std, "Neutral Strategy (eta = sqrt(3))")
        plot_single_strategy_doe_comparison(run_name, 0.01, "Pure Exploitation Strategy (xi = 0.01)")
        plot_single_strategy_doe_comparison(run_name, 3.0, "High Exploration Strategy (xi = 3.0)")
        plt.show()

    
    