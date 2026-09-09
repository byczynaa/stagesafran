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
from smt_optim.core import Driver, ObjectiveConfig, ConstraintConfig, DriverConfig, Problem, Sample
from smt_optim.acquisition_strategies import MFSEGO
from smt_optim.acquisition_strategies.mosego import MOSEGO
from smt_optim.utils.constraints import compute_rscv
from smt_optim.utils.multi_obj import get_pf_from_dataset

from smt_optim.acquisition_functions import init_ehvi_2o, init_mpi
from smt_optim.surrogate_models.smt import SmtGPX

from tension import compute

RANDOM_DOE = "doe_random_outputs.csv"
LHS_DOE = "doe_lhs_outputs.csv"

LOG_KEYS = [
    "B", "runner_thickness", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material",
    "I", "Lx", "Ly", 
    "arc_voltage", "arc_voltage_resistive", "n_fins_crossed", "therm_voltage", 
    "wall_temp_max", "wall_temp_mean", "arc_velocity_mean", "arc_x_final", 
    "thermal_gradient_max", "energy_dissipated", "arc_quench_time_est", 
    "fin_utilization", "chamber_aspect_ratio", "wall_pressure_max"
]

# Espace de recherche 9D avec Lx et Ly
X_KEYS = (
    "B", "runner_thickness", "N_fins", "fin_width", "fin_spacing", 
    "fin_material", "electrode_material", "Lx", "Ly"
)

pos_keys = {"B":0, "runner_thickness":1, "N_fins":2, "fin_width":3, "fin_spacing":4, "fin_material":5, "electrode_material":6, "Lx":7, "Ly":8}

material = dict(zip((0, 1, 2), ["copper", "tungsten", "steel"]))
material_reverse = {"copper": 0, "tungsten": 1, "steel": 2}

LOGS = "/Users/eliocairoli/codes/stagesafran/simu"
TABLES = '/Users/eliocairoli/codes/stagesafran/simu'
GAWAIN_TMP = "/Users/eliocairoli/codes/stagesafran/gawain_tmp"

if os.path.exists(LOGS):
    os.chdir(LOGS)

I = 200
PRESSURE_LIMIT_MO = 3.6  # Contrainte de pression fixée à 3.6 bar

# Définition de l'Espace de Recherche 9D
design_space = ds.DesignSpace(
    [
        ds.FloatVariable(0.005, 0.05),     # 0: B [T]
        ds.FloatVariable(0.01, 0.02),      # 1: fin_thickness [m]
        ds.IntegerVariable(1, 7),         # 2: N_fins
        ds.FloatVariable(0.0005, 0.005),   # 3: fin_width [m]
        ds.FloatVariable(0.001, 0.01),     # 4: fin_spacing [m]
        ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 5: fin_material
        ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 6: electrode_material
        ds.FloatVariable(0.005, 0.05),      # 7: Lx [m]
        ds.FloatVariable(0.005, 0.05),        # 8: Ly [m]
    ]
)

#fonctions pour le calcul de la tension d'arc et de la température au murs
#on utilise un wrapper pour indiquer le nom du fichier de log et le run_name puis faire une fonction de x

def arc_voltage(logs, run_name):
    def wrapper(x):
        
        params = dict(zip(X_KEYS, x))
        params["electrode_material"] = material[x[pos_keys["electrode_material"]]] 
        params["fin_material"] = material[x[pos_keys["fin_material"]]]
        params["I"] = I
        return -compute(params, run_name, logs)["arc_voltage"]

    return wrapper

def wall_temp(logs, run_name):
    def wrapper(x):
        
        params = dict(zip(X_KEYS, x))
        params["electrode_material"] = material[x[pos_keys["electrode_material"]]] 
        params["fin_material"] = material[x[pos_keys["fin_material"]]]
        params["I"] = I 
        return compute(params, run_name, logs)["wall_temp_max"]

    return wrapper

def pressure(logs, run_name):
    def wrapper(x):
        
        params = dict(zip(X_KEYS, x))
        params["electrode_material"] = material[x[pos_keys["electrode_material"]]] 
        params["fin_material"] = material[x[pos_keys["fin_material"]]]
        params["I"] = I
        return compute(params, run_name, logs)["wall_pressure_max"]

    return wrapper

def plot_logs_doe(data_scratch, data_random, data_lhs):

        df_random = pd.read_csv(RANDOM_DOE)
        df_lhs = pd.read_csv(LHS_DOE)

        #print(df_lhs["arc_voltage"].to_numpy())
        #print(data_lhs["obj"])

        arr = np.concatenate((df_lhs["arc_voltage"].to_numpy(),data_lhs["obj"]))
        print(arr)

        #récupération des valeurs de la fonction objectif et de la contrainte
        obj_scratch, cstr_scratch = np.array(data_scratch["obj"], dtype=float).flatten(),  np.array(data_scratch["cstr"], dtype=float).flatten()
        obj_random, cstr_random =  np.concatenate((df_random["arc_voltage"].to_numpy(), data_random["obj"])), np.concatenate((df_random["wall_pressure_max"].to_numpy(), data_random["cstr"]))
        obj_lhs, cstr_lhs = np.concatenate((df_lhs["arc_voltage"].to_numpy(), data_lhs["obj"])), np.concatenate((df_lhs["wall_pressure_max"].to_numpy(), data_lhs["cstr"]))

        #pour les feasible comme pour le reste on met toutes les valeurs du DoE pour comprendre quelle valeurs sont données au modèle
        best_scratch_list, best_feasible_scratch_list = list(obj_scratch[0:10]), list(obj_scratch[0:10])
        best_random_list, best_feasible_random_list =  list(obj_random[0:10]), list(obj_random[0:10])
        best_lhs_list, best_feasible_lhs_list =  list(obj_lhs[0:10]), list(obj_lhs[0:10])

        print("#####SCRATCH LIST#####")
        print(len(best_scratch_list))

        #filtre pour les points qui respectent la contrainte
        cstr_scratch_arr = np.array(data_scratch["cstr"], dtype=float).flatten()
        cstr_random_arr = np.array(data_random["cstr"], dtype=float).flatten()
        cstr_lhs_arr = np.array(data_lhs["cstr"], dtype=float).flatten()

        def cstr_mask_scratch(idx1, idx2):
            return cstr_scratch_arr[idx1:idx2] < PRESSURE_LIMIT_MO
        def cstr_mask_random(idx1, idx2):
            return cstr_random_arr[idx1:idx2] < PRESSURE_LIMIT_MO
        def cstr_mask_lhs(idx1, idx2):
            return cstr_lhs_arr[idx1:idx2] < PRESSURE_LIMIT_MO

        #remplissage des meilleures valeurs pour le graphe de convergence
        doe_scratch =  np.array(data_scratch["obj"][0:10], dtype=float).flatten()
        print("#########")
        print(best_scratch_list)
        best_scratch = np.max(best_scratch_list)
        fea_scratch = np.array(best_feasible_scratch_list)[cstr_mask_scratch(0,10)]
        best_feasible_scratch = np.max(fea_scratch) if fea_scratch.size > 0 else 0.0

        doe_random =  np.array(data_random["obj"][0:10], dtype=float).flatten()
        best_random = np.max(best_random_list)
        fea_random = np.array(best_feasible_random_list)[cstr_mask_random(0,10)]
        best_feasible_random = np.max(fea_random) if fea_random.size > 0 else 0.0

        doe_lhs =  np.array(data_lhs["obj"][0:10], dtype=float).flatten()
        best_lhs = np.max(best_lhs_list)
        fea_lhs = np.array(best_feasible_lhs_list)[cstr_mask_lhs(0,10)]
        best_feasible_lhs = np.max(fea_lhs) if fea_lhs.size > 0 else 0.0


        for el_obj_scratch, el_cstr_scratch in zip(obj_scratch[10:], cstr_scratch[10:]):
            #on regarde si on a un meilleur point si oui il devient la dernière valeur ajoutée dans le tableau, sinon on ajoute la dernière valeur en date
            if el_obj_scratch > best_scratch:
                best_scratch = el_obj_scratch
            best_scratch_list.append(best_scratch)

            #pareil pour la meilleure valeur sous contrainte 
            if el_obj_scratch > best_feasible_scratch and el_cstr_scratch < PRESSURE_LIMIT_MO:
                best_feasible_scratch = el_obj_scratch
            best_feasible_scratch_list.append(best_feasible_scratch)

        for el_obj_random, el_cstr_random in zip(obj_random[10:], cstr_random[10:]):
            if el_obj_random > best_random:
                best_random = el_obj_random
            best_random_list.append(best_random)

            if el_obj_random > best_feasible_random and el_cstr_random < PRESSURE_LIMIT_MO:
                best_feasible_random = el_obj_random
            best_feasible_random_list.append(best_feasible_random)

        for el_obj_lhs, el_cstr_lhs in zip(obj_lhs[10:], cstr_lhs[10:]):            
            if el_obj_lhs > best_lhs:
                best_lhs = el_obj_lhs
            best_lhs_list.append(best_lhs)

            if el_obj_lhs > best_feasible_lhs and el_cstr_lhs < PRESSURE_LIMIT_MO:
                best_feasible_lhs = el_obj_lhs
            best_feasible_lhs_list.append(best_feasible_lhs)

        print("#####BEST LIST COMPLETED#####")
        print(len(best_random_list))
        
        print("#####AND FEASIBLE#####")
        print(len(best_feasible_random_list))

        fig, ax = plt.subplots(figsize=(10,7))
        fig_fea, ax_fea = plt.subplots(figsize=(10,7))
        fig_it, ax_it = plt.subplots(figsize=(10,7))



        x = np.linspace(1, 100, 100)

        print(len(x[0:10]))

        # #affichage des solutions sans regard de la contrainte
        # #ici on affiche les 10 premiers points
        ax.plot(x[:10], best_scratch_list[:10], '-o',color="C0", alpha=0.5)
        ax.plot(x[:10], best_random_list[:10], '-o', color="C1", alpha=0.5)
        ax.plot(x[:10], best_lhs_list[:10],'-o', color="C2", alpha=0.5)
        
        ax.plot(x[10:len(best_scratch_list)], best_scratch_list[10:len(best_scratch_list)], '-o',color="C0", label="scratch")
        ax.plot(x[10:len(best_random_list)], best_random_list[10:len(best_random_list)], '-o', color="C1", label="random")
        ax.plot(x[10:len(best_lhs_list)], best_lhs_list[10:len(best_lhs_list)],'-o', color="C2", label="lhs")

        ax.set_title("Best solutions")

        #ligne de support des 10 premiers poitns (le DoE inital)
        ax_fea.plot(x[:10], best_feasible_scratch_list[:10], color="C0", linestyle='--', alpha=0.5, label="scratch")
        ax_fea.plot(x[:10], best_feasible_random_list[:10], color="C1", linestyle='--', alpha=0.5, label="random")
        ax_fea.plot(x[:10], best_feasible_lhs_list[:10], color="C2", linestyle='--', alpha=0.5, label="lhs")

        #affichage des points qui respectent la contrainte

        best_feasible_scratch_arr = np.array(best_feasible_scratch_list)
        best_feasible_random_arr = np.array(best_feasible_random_list)
        best_feasible_lhs_arr = np.array(best_feasible_lhs_list)

        ax_fea.scatter(x[:10][cstr_mask_scratch(0,10)],best_feasible_scratch_arr[:10][cstr_mask_scratch(0,10)], marker=".", color="green", label="feasible solution")
        ax_fea.scatter(x[:10][cstr_mask_random(0,10)], best_feasible_random_arr[:10][cstr_mask_random(0,10)], marker=".", color="green")
        ax_fea.scatter(x[:10][cstr_mask_lhs(0,10)], best_feasible_lhs_arr[:10][cstr_mask_lhs(0,10)], marker=".", color="green")

        #affichage des points qui ne respectent pas la contrainte 
        
        ax_fea.scatter(x[:10][~cstr_mask_scratch(0,10)],best_feasible_scratch_arr[:10][~cstr_mask_scratch(0,10)], marker="x", color="grey", label="unfeasible solution")
        ax_fea.scatter(x[:10][~cstr_mask_random(0,10)], best_feasible_random_arr[:10][~cstr_mask_random(0,10)], marker="x", color="grey")
        ax_fea.scatter(x[:10][~cstr_mask_lhs(0,10)], best_feasible_lhs_arr[:10][~cstr_mask_lhs(0,10)], marker="x", color="grey")

        #affichage des solutions qui respectent la contrainte
        ax_fea.plot(x[10:len(best_feasible_scratch_list)], best_feasible_scratch_arr[10:len(best_feasible_scratch_list)], '-o', color="C0")
        ax_fea.plot(x[10:len(best_feasible_random_list)], best_feasible_random_arr[10:len(best_feasible_random_list)], '-o', color="C1")
        ax_fea.plot(x[10:len(best_feasible_lhs_list)], best_feasible_lhs_arr[10:len(best_feasible_lhs_list)], '-o', color="C2")

        ax_it.plot(x[:len(obj_scratch)], list(obj_scratch), marker=".", color="C0", label="scratch")
        ax_it.plot(x[:len(obj_random)], list(obj_random), marker=".", color="C1", label="random")
        ax_it.plot(x[:len(obj_lhs)], list(obj_lhs), marker=".", color="C2", label="lhs")
        
        ax_fea.set_title("Best feasible points")
        ax_fea.legend(loc="upper right")

        plt.legend()
        plt.show()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=[
        'does','plot_does', 'mono_obj_constrained', 'plot', 'multi_obj_constrained', 'clean'
    ])
    parser.add_argument("--run_name", type=str, default="test_default")
    parser.add_argument("--doe_type", type=str, choices=['scratch', 'random', 'lhs'], default='lhs')
    parser.add_argument("--doe_size", type=int, default=50, help="Nombre de points dans le DoE initial (par défaut: 50)")
    parser.add_argument("--max_iter", type=int, default=40, help="Nombre maximal d'itérations d'optimisation")
    parser.add_argument("--safety_margin", type=float, default=0.0)
    parser.add_argument("--xi", type=float, default=1.732)
    parser.add_argument("--cstr", type=float, default=3.6)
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
    cstr = args.cstr

    logs = "logs_" + run_name + ".txt"

    #mode de comparaison des différents doe initiaux
    if mode == "does": 
        run_name_scratch = run_name + "_scratch"
        run_name_random = run_name + "_random"
        run_name_lhs= run_name + "_lhs"


        logs_scratch = "logs_" + run_name_scratch + ".txt"
        logs_random = "logs_" + run_name_random + ".txt"
        logs_lhs = "logs_" + run_name_lhs + ".txt"
        
        arc_voltage_config_scratch = ObjectiveConfig(
            [arc_voltage(logs_scratch, run_name_scratch)],
            type="minimize",
            surrogate=SmtGPX,
            
        )

        arc_voltage_config_random = ObjectiveConfig(
            [arc_voltage(logs_random, run_name_random)],
            type="minimize",
            surrogate=SmtGPX,
            
        )

        arc_voltage_config_lhs = ObjectiveConfig(
            [arc_voltage(logs_lhs, run_name_lhs)],
            type="minimize",
            surrogate=SmtGPX,
            
        )

        cstr_pressure_config  = ConstraintConfig(
            [pressure(logs, run_name)],
            upper = 3.6,
            surrogate=SmtGPX
        )

        prob_definition_scratch = Problem(
            obj_configs=[arc_voltage_config_scratch],
            design_space=design_space,
            cstr_configs=[cstr_pressure_config]
        )

        prob_definition_random = Problem(
            obj_configs=[arc_voltage_config_random],
            design_space=design_space,
            cstr_configs=[cstr_pressure_config]
        )

        prob_definition_lhs = Problem(
            obj_configs=[arc_voltage_config_lhs],
            design_space=design_space,
            cstr_configs=[cstr_pressure_config]
        )

        opt_config_scratch = DriverConfig(
            max_iter = 27,
            nt_init = 3,
            verbose = True, 
            scaling = True,
            seed=42
        )

        opt_config_random = DriverConfig(
            max_iter = 20,
            nt_init = 0, #on force nt_init = 0, la config utilisera les données du DoE initial pour l'entraînement du modèle 
            verbose = True, 
            scaling = True,
            seed=42
        )

        opt_config_lhs = DriverConfig(
            max_iter = 20,
            nt_init = 0, #pareil ici
            verbose = True, 
            scaling = True,
            seed=42
        )

        #définition des drivers
        driver_scratch = Driver(prob_definition_scratch, opt_config_scratch, MFSEGO)
        driver_random = Driver(prob_definition_random, opt_config_random, MFSEGO)
        driver_lhs = Driver(prob_definition_lhs, opt_config_lhs, MFSEGO)

        #chargement des doe initiaux

        df_random = pd.read_csv("doe_random_outputs.csv")
        df_lhs = pd.read_csv("doe_lhs_outputs.csv")
        
        df_random_x = df_random.loc[:, X_KEYS]
        df_lhs_x = df_lhs.loc[:, X_KEYS]

        df_random_obj = df_random.loc[:, ["arc_voltage"]]
        df_lhs_obj = df_lhs.loc[:, ["arc_voltage"]]

        df_random_cstr = df_random.loc[:, ["wall_pressure_max"]]
        df_lhs_cstr = df_lhs.loc[:, ["wall_pressure_max"]]

        random_x = df_random_x.to_numpy()
        lhs_x = df_lhs_x.to_numpy()

        random_obj = df_random_obj.to_numpy()
        lhs_obj = df_lhs_obj.to_numpy()

        random_cstr = df_random_cstr.to_numpy()
        lhs_cstr = df_lhs_cstr.to_numpy()


        lhs_x_final = []
        random_x_final = []

        #conversion du nom des variables catégorielles vers les int qui correspondent
        for el_lhs, el_random  in zip(lhs_x, random_x):

            el_lhs = list(el_lhs)
            el_random = list(el_random)

            el_lhs[pos_keys["electrode_material"]] =  int(material_reverse[str(el_lhs[pos_keys["electrode_material"]])])
            el_lhs[pos_keys["fin_material"]] =  int(material_reverse[str(el_lhs[pos_keys["fin_material"]])])

            el_random[pos_keys["electrode_material"]] =  int(material_reverse[str(el_random[pos_keys["electrode_material"]])])
            el_random[pos_keys["fin_material"]] =  int(material_reverse[str(el_random[pos_keys["fin_material"]])])

            lhs_x_final.append(el_lhs)
            random_x_final.append(el_random)
            
        print(lhs_x_final)
        print(random_x_final)
    

        for x_lhs, x_random, obj_lhs, obj_random, cstr_lhs, cstr_random in zip(lhs_x_final, random_x_final, lhs_obj, random_obj, lhs_cstr, random_cstr):
            

            #on doit convertir les contraintes en tableau 2d pour rentrer dans le format de donnée demandé
            cstr_random_2d = np.atleast_2d(cstr_random)
            cstr_lhs_2d = np.atleast_2d(cstr_lhs)       
            
            #création des samples à ajouter dans le dataset
            sample_random = Sample(
                x=x_random,
                obj=obj_random,
                fidelity=0,
                cstr=cstr_random, 
                eval_time=np.array([0.0]), 
                #ajout nécessaire de l'argument metadata nécessaire notamment pour le calcul du rscv qui évalue la violation de la contrainte
                metadata={
                    "rscv":compute_rscv(cstr_values=cstr_random_2d, cstr_configs=[cstr_pressure_config]).item()
                }
                )

            sample_lhs = Sample(
                x=x_lhs,
                obj=obj_lhs,
                fidelity=0,
                cstr=cstr_lhs,
                eval_time=np.array([0.0]),
                metadata={
                    "rscv":compute_rscv(cstr_values=cstr_lhs_2d, cstr_configs=[cstr_pressure_config]).item()
                }
                )
            


            #ajout des doe initiaux
            driver_random.state.dataset.add(sample_random)
            driver_lhs.state.dataset.add(sample_lhs)

        print(driver_random.state.dataset.samples)

        #on lance l'optimisation
        state_scratch = driver_scratch.optimize()
        state_random = driver_random.optimize()
        state_lhs = driver_lhs.optimize()

        length_doe = 10

        '''''
        #on récupère les logs
        data_scratch = state_scratch.dataset.export_as_dict()
        data_random = state_random.dataset.export_as_dict()
        data_lhs = state_lhs.dataset.export_as_dict()

        #récupération des valeurs de la fonction objectif et de la contrainte
        obj_scratch, cstr_scratch = -data_scratch["obj"], data_scratch["cstr"]
        obj_random, cstr_random = -data_random["obj"], data_random["cstr"]
        obj_lhs, cstr_lhs = -data_lhs["obj"], data_lhs["cstr"]

        best_scratch_list, best_feasible_scratch_list = data_scratch["obj"][0:10].flatten().tolist(), data_scratch["obj"][0:10].flatten().tolist()
        best_random_list, best_feasible_random_list = data_random["obj"][0:10].flatten().tolist(), data_random["obj"][0:10].flatten().tolist()
        best_lhs_list, best_feasible_lhs_list = data_lhs["obj"][0:10].flatten().tolist(), data_lhs["obj"][0:10].flatten().tolist()

        #remplissage des meilleures valeurs pour le graphe de convergence

        doe_scratch = data_scratch["obj"][0:10].flatten()
        best_scratch = 0
        best_feasible_scratch = 0

        doe_random = data_random["obj"][0:10].flatten()
        best_random = 0
        best_feasible_random = 0

        doe_lhs = data_lhs["obj"][0:10].flatten()
        best_lhs = 0
        best_feasible_lhs = 0

        for el_obj_scratch, el_cstr_scratch in zip(obj_scratch, cstr_scratch):
            #on regarde si on a un meilleur point si oui il devient la dernière valeur ajoutée dans le tableau, sinon on ajoute la dernière valeur en date
            if el_obj_scratch > best_scratch:
                best_scratch = el_obj_scratch
            best_scratch_list.append(best_scratch)

            #pareil pour la meilleure valeur sous contrainte 
            if el_obj_scratch > best_feasible_scratch and el_cstr_scratch < PRESSURE_LIMIT_MO:
                best_feasible_scratch = el_obj_scratch
            best_feasible_scratch_list.append(best_feasible_scratch)

        for el_obj_random, el_cstr_random in zip(obj_random, cstr_random):
            if el_obj_random > best_random:
                best_random = el_obj_random
            best_random_list.append(best_random)

            if el_obj_random > best_feasible_random and el_cstr_random < PRESSURE_LIMIT_MO:
                best_feasible_random = el_obj_random
            best_feasible_random_list.append(best_feasible_random)

        for el_obj_lhs, el_cstr_lhs in zip(obj_lhs, cstr_lhs):            
            if el_obj_lhs > best_lhs:
                best_lhs = el_obj_lhs
            best_lhs_list.append(best_lhs)

            if el_obj_lhs > best_feasible_lhs and el_cstr_lhs < PRESSURE_LIMIT_MO:
                best_feasible_lhs = el_obj_lhs
            best_feasible_lhs_list.append(best_feasible_lhs)

            


        fig, ax = plt.subplots()
        fig_fea, ax_fea = plt.subplots()

        x = np.linspace(1, 100, 100)

        #affichage des solutions sans regard de la contrainte
        #ici on affiche les 10 premiers points
        ax.plot(x[:10], best_scratch_list[:10], '-o',color="C0", alpha=0.5)
        ax.plot(x[:10], best_random_list[:10], '-o', color="C1", alpha=0.5)
        ax.plot(x[:10], best_lhs_list[:10],'-o', color="C2", alpha=0.5)
        
        ax.plot(x[10:len(best_feasible_scratch_list)], best_scratch_list[10:len(best_feasible_scratch_list)], '-o',color="C0")
        ax.plot(x[10:len(best_feasible_random_list)], best_random_list[10:len(best_feasible_random_list)], '-o', color="C1")
        ax.plot(x[10:len(best_feasible_lhs_list)], best_lhs_list[10:len(best_feasible_lhs_list)],'-o', color="C2")

        ax.set_title("Best solutions")

        #ligne de support des 10 premiers poitns (le DoE inital)
        ax_fea.plot(x[:10], best_feasible_scratch_list[:10], color="C0", linestyle='--', alpha=0.5)
        ax_fea.plot(x[:10], best_feasible_random_list[:10], color="C1", linestyle='--', alpha=0.5)
        ax_fea.plot(x[:10], best_feasible_lhs_list[:10], color="C2", linestyle='--', alpha=0.5)


        #filtre pour les points qui respectent la contrainte
        cstr_mask_scratch = data_scratch["cstr"] < PRESSURE_LIMIT_MO
        cstr_mask_random = data_random["cstr"] < PRESSURE_LIMIT_MO
        cstr_mask_lhs = data_lhs["cstr"] < PRESSURE_LIMIT_MO
        #affichage des points qui respectent la contrainte

        ax_fea.scatter(x[:10][cstr_mask_scratch],best_feasible_scratch_list[:10][cstr_mask_scratch], marker=".", color="green")
        ax_fea.scatter(x[:10][cstr_mask_random], best_feasible_random_list[:10][cstr_mask_random], marker=".", color="green")
        ax_fea.scatter(x[:10][cstr_mask_lhs], best_feasible_lhs_list[:10][cstr_mask_lhs], marker=".", color="green")

        #affichage des points qui ne respectent pas la contrainte 
        
        ax_fea.scatter(x[:10][~cstr_mask_scratch],best_feasible_scratch_list[:10][~cstr_mask_scratch], marker="x", color="grey")
        ax_fea.scatter(x[:10][~cstr_mask_random], best_feasible_random_list[:10][~cstr_mask_random], marker="x", color="grey")
        ax_fea.scatter(x[:10][~cstr_mask_lhs], best_feasible_lhs_list[:10][~cstr_mask_lhs], marker="x", color="grey")

        #affichage des solutions qui respectent la contrainte
        ax_fea.plot(x[10:len(best_feasible_scratch_list)], best_feasible_scratch_list[10:len(best_feasible_random_list)], '-o', color="C0")
        ax_fea.plot(x[10:len(best_feasible_random_list)], best_feasible_random_list[10:len(best_feasible_random_list)], '-o', color="C1")
        ax_fea.plot(x[10:len(best_feasible_lhs_list)], best_feasible_lhs_list[10:len(best_feasible_lhs_list)], '-o', color="C2")
        
        ax_fea.set_title("Best feasible points")


        plt.show()
        '''''

    elif mode == "plot_does":
        fig, ax = plt.subplots(figsize=(12,7))

        run_name_scratch = run_name + "_scratch"
        run_name_random = run_name + "_random"
        run_name_lhs= run_name + "_lhs"


        logs_scratch = "logs_" + run_name_scratch + ".txt"
        logs_random = "logs_" + run_name_random + ".txt"
        logs_lhs = "logs_" + run_name_lhs + ".txt"


        tensions_scratch = []
        tensions_random = []
        tensions_lhs = []

        pressures_scratch = []
        pressures_random = []
        pressures_lhs = []

        with open(logs_scratch) as file_scratch :
            for line in file_scratch:
                parts = line.strip().split(";")
                values = dict(zip(LOG_KEYS, parts))
                try:
                    tensions_scratch.append(float(values["arc_voltage"]))
                    pressures_scratch.append(float(values["wall_pressure_max"]))
                except:
                    ValueError
        
        with open(logs_random) as file_random : 
            for line in file_random:
                parts = line.strip().split(";")
                values = dict(zip(LOG_KEYS, parts))
                try:
                    tensions_random.append(float(values["arc_voltage"]))
                    pressures_random.append(float(values["wall_pressure_max"]))
                except:
                    ValueError

        with open(logs_lhs) as file_lhs : 
            for line in file_lhs:
                parts = line.strip().split(";")
                values = dict(zip(LOG_KEYS, parts))
                try:
                    tensions_lhs.append(float(values["arc_voltage"]))
                    pressures_lhs.append(float(values["wall_pressure_max"]))
                except:
                    ValueError
        
        data_scratch = {"obj":tensions_scratch, "cstr":pressures_scratch}
        data_random = {"obj":tensions_random, "cstr":pressures_random}
        data_lhs = {"obj":tensions_lhs, "cstr":pressures_lhs}

        plot_logs_doe(data_scratch=data_scratch, data_random=data_random, data_lhs=data_lhs)
        
    elif mode == "mono_obj_constrained":

        arc_voltage_config = ObjectiveConfig(
            [arc_voltage(logs, run_name)],
            type="minimize",
            surrogate=SmtGPX,
        )

        cstr_pressure_config  = ConstraintConfig(
            [pressure(logs, run_name)],
            upper = cstr,
            surrogate=SmtGPX
        )

        prob_definition = Problem(
            obj_configs=[arc_voltage_config],
            cstr_configs=[cstr_pressure_config],
            design_space=design_space
        )

        nt_init = 10

        opt_config = DriverConfig(
            max_iter = 30,
            nt_init = nt_init,
            verbose=True,
            scaling = True,
            seed=0,

        )

        driver = Driver(prob_definition, opt_config, MFSEGO)

        state = driver.optimize()

    elif mode == "plot":
        
        X_list = []
        tensions = []
        pressures = []

        # Lecture logs
        with open(logs, "r") as file:
            for line in file:
                parts = line.strip().split(";") #on split les lignes pour avoir chaque intput et output 
                if len(parts) >= len(LOG_KEYS): #bien vérifier qu'il n'y a pas de donnée qui manque
                    dic = dict(zip(LOG_KEYS, parts))
                    try:
                        tensions.append(float(dic["arc_voltage"]))
                        pressures.append(float(dic["wall_pressure_max"]))
                        X_list.append([
                            float(dic["B"]), float(dic["runner_thickness"]), float(dic["N_fins"]),
                            float(dic["fin_width"]), float(dic["fin_spacing"])
                        ])
                    except ValueError:
                        continue

        tensions = np.array(tensions)[:70]
        pressures = np.array(pressures)[:70]
        X = np.array(X_list)[:70]

        # Construction de la courbe de convergence cumulée (best-so-far)
        cstr = 3.6  # Seuil de contrainte sur la pression maximale

        arr_best = []
        arr_best_feasible = []

        best_tension = -np.inf
        best_feasible_tension = -np.inf

        for ten, pre in zip(tensions, pressures):
            if ten > best_tension:
                best_tension = ten
            arr_best.append(best_tension)
            
            if ten > best_feasible_tension and pre < cstr:
                best_feasible_tension = ten
            arr_best_feasible.append(best_feasible_tension if best_feasible_tension != -np.inf else np.nan)

        iterations = np.arange(1, len(tensions) + 1)

        # Tracé des figures
        plt.rcParams['svg.fonttype'] = 'none' 
        fig, ax = plt.subplots(1, 2, figsize=(16, 7))

        # Graphe 1 : Convergence de l'optimisation
        ax[0].plot(iterations, arr_best, "--", color="#1f77b4", lw=2, label="Meilleure tension")
        ax[0].plot(iterations, arr_best_feasible, "-", color="#2ca02c", lw=2.5, label=f"Meilleure tension admissible")
        ax[0].set_xlabel(r"$Nombre~d'it\acute{e}rations$", fontsize="large")
        ax[0].set_ylabel("Tension d'Arc (V)", fontsize="large")
        ax[0].set_title("Courbe de convergence", fontsize="large")
        ax[0].grid(True, linestyle=":", alpha=0.6)
        ax[0].legend(loc="lower right", fontsize="large")

        # Graphe 2 : Espace des objectifs & Respect des contraintes
        is_feasible = pressures < cstr

        ax[1].scatter(pressures[is_feasible], tensions[is_feasible], color="#2ca02c", alpha=0.8, edgecolors='k', label="Solutions admissibles")
        ax[1].scatter(pressures[~is_feasible], tensions[~is_feasible], color="#d62728", alpha=0.8, edgecolors='k', label="Solutions non admissible")
        ax[1].axvline(cstr, color="black", linestyle="--", lw=1.5, label=f"Seuil contrainte (3.6 Bar)")

        ax[1].set_xlabel("Pression maximale au mur (Bar)", fontsize="large")
        ax[1].set_ylabel("Tension d'arc (V)", fontsize="large")
        ax[1].set_title(r"$Distribution~tension/pression$")
        ax[1].grid(True, linestyle=":", alpha=0.6)
        ax[1].legend(loc="lower right", fontsize="large")

        os.chdir("../../../Desktop/plots/convergence")
        fig.savefig("convergence_" + run_name + ".svg", dpi=300, format="svg", bbox_inches="tight")
        plt.tight_layout()
        plt.show()



    elif mode == "multi_obj_constrained":
        
        arc_voltage_config = ObjectiveConfig(
            [arc_voltage(logs, run_name)],
            type="minimize",
            surrogate=SmtGPX,
        )

        wall_temp_config = ObjectiveConfig(
            [wall_temp(logs, run_name)],
            type="minimize",
            surrogate=SmtGPX,
        )

        cstr_pressure_config  = ConstraintConfig(
            [pressure(logs, run_name)],
            upper = 3.6,
            surrogate=SmtGPX
        )
    
        prob_definition = Problem(
            obj_configs=[wall_temp_config, arc_voltage_config],
            cstr_configs=[cstr_pressure_config],
            design_space=design_space
        )

        nt_init = 10

        opt_config = DriverConfig(
            max_iter = 30,
            nt_init = nt_init,
            verbose=True,
            scaling = True,
            seed=0,

        )

        driver = Driver(prob_definition, opt_config, MOSEGO, strategy_kwargs={"acq_init": init_ehvi_2o,})

        state = driver.optimize()

        data = driver.state.dataset.export_as_dict()
        #conversion de la tension en positif (on était en négitif pour l'optimisation)
        data["obj"][:,1] *= -1
        obj = data["obj"]
        feas_mask = data["rscv"] <= 1e-4

        obj_par = get_pf_from_dataset(state.dataset)
        sorted_idx = np.argsort(obj_par[:, 0])

        obj_par = obj_par[sorted_idx, :]
        #conversion de la tension en positif sur le front de pareto
        obj_par[:,1] *= -1

        fig, ax = plt.subplots()

        ax.scatter(obj[feas_mask, 0], obj[feas_mask, 1], 20, color="C0", label="Feasible DOE")
        ax.scatter(obj[~feas_mask, 0], obj[~feas_mask, 1], 20, color="C1", label="Unfeasible DOE")

        ax.step(obj_par[:,0], obj_par[:,1], where="post", color="C3", zorder=20, label="PF")

        ax.set_xlabel(r"$wall_temp_max$")
        ax.set_ylabel(r"$arc_voltage$")

        ax.legend()
        plt.show()      

    elif mode == "clean":
        if os.path.isfile(logs):
            os.remove(logs)
        h5name = run_name + ".h5" if run_name else ".h5"
        if os.path.exists(GAWAIN_TMP):
            os.chdir(GAWAIN_TMP)
            if os.path.isfile(h5name):
                os.remove(h5name)