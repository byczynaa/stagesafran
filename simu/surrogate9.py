import os
import time
import copy
import argparse
from dataclasses import dataclass
import pandas as pd
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from matplotlib import cm
from matplotlib.ticker import LinearLocator

import pickle

import smt
import smt.design_space as ds

from smt.applications.mixed_integer import (
    MixedIntegerKrigingModel,
)
from smt.design_space import (
    IntegerVariable,
    CategoricalVariable,
    DesignSpace,
    FloatVariable,
)
from smt.surrogate_models import KRG, MixIntKernelType
from smt.sampling_methods import LHS

from smt_explainability import ShapFeatureImportanceDisplay, ShapDisplay

from config import DIR, PLOTS



os.chdir(DIR)

# Passage à 9 dimensions : Ajout explicite de Lx et Ly
X_KEYS = ("B" , "runner_thickness" , "Lx", "Ly", "N_fins" , "fin_width" , "fin_spacing" , "fin_material" , "electrode_material")
material = {"copper":0, "tungsten":1, "steel":2}
material_names = ["copper", "tungsten", "steel"]

palette = ["#1E88E5", "#E53935", "#00897B"]

# design_space = ds.DesignSpace(
#     [
#         ds.FloatVariable(0.005, 0.05),     # 0: B [T]
#         ds.FloatVariable(0.01, 0.02),      # 1: runner_thickness [m]
#         ds.IntegerVariable(1, 15),         # 2: N_fins
#         ds.FloatVariable(0.0005, 0.005),   # 3: fin_width [m]
#         ds.FloatVariable(0.001, 0.01),     # 4: fin_spacing [m]
#         ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 5: fin_material
#         ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 6: electrode_material
#         ds.FloatVariable(0.005, 0.05),      # 7: Lx [m]
#         ds.FloatVariable(0.005, 0.05),        # 8: Ly [m]
#     ]
# )

design_space = ds.DesignSpace(
    [
        ds.FloatVariable(0.005, 0.05),     # 0: B [T]
        ds.FloatVariable(0.01, 0.02),      # 1: runner_thickness [m]
        ds.FloatVariable(0.015, 0.05),     # 7: Lx [m]
        ds.FloatVariable(0.005, 0.05),     # 8: Ly [m]
        ds.IntegerVariable(1, 7),         # 2: N_fins
        ds.FloatVariable(0.0005, 0.005),   # 3: fin_width [m]
        ds.FloatVariable(0.001, 0.01),     # 4: fin_spacing [m]
        ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 5: fin_material
        ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 6: electrode_material
    ]
)

def MSE(arr1 : np.array, arr2 : np.array)->float:
    return float(np.mean((arr1.ravel()-arr2.ravel())**2))

def MCMC(sm, xt, yt) -> MixedIntegerKrigingModel:
    sm.set_training_values(xt, yt)
    sm.train()
    
    log_theta_ini = np.log10(sm._surrogate.optimal_theta).ravel().astype(float)

    it = 500
    log_thetas = np.zeros((it, 13))
    log_theta = log_theta_ini.copy()

    s = 0.05
    accepted = 0

    for i in range(1, 201):
        log_theta_candidate = np.random.normal(log_theta, s).ravel().astype(float)
        likelihood = float(sm._surrogate._reduced_likelihood_function(log_theta)[0])
        likelihood_candidate = float(sm._surrogate._reduced_likelihood_function(log_theta_candidate)[0])
        
        threshold = np.random.uniform(0,1)
        diff = likelihood_candidate-likelihood
        prob = np.exp(diff) if diff < 700 else 1.0
        
        if prob>threshold:
            accepted+=1
            log_theta = log_theta_candidate
        
        if i % 20 == 0 :
            if(accepted/20<0.15):
                s*=0.9
            elif(accepted/20>0.4):
                s*=1.1
            accepted=0

    print(f"-----------------------------------s={s}-----------------------------------")
    
    log_thetas[0] = log_theta
    likelihood = float(sm._surrogate._reduced_likelihood_function(log_thetas[0])[0])
    for i in range(1, it):
        log_theta_candidate = np.random.normal(log_thetas[i-1], s)

        if np.any(log_theta_candidate < -3.0) or np.any(log_theta_candidate > 1.5):
            log_thetas[i] = log_thetas[i-1]
            continue
        else :
            likelihood_candidate = float(sm._surrogate._reduced_likelihood_function(log_theta_candidate)[0])
            threshold = np.random.uniform(0,1)
        
            diff = likelihood_candidate-likelihood
            prob = np.exp(diff) if diff < 700 else 1.0
            
            if prob>threshold:
                log_thetas[i] = log_theta_candidate
                likelihood = likelihood_candidate
            else:
                log_thetas[i] = log_thetas[i-1]
        
    log_theta_final = log_thetas[::70] 
    return log_theta_final

def plot_likelihood(sm : MixedIntegerKrigingModel, xt, yt, idx1, idx2=None):
    space = [-3.0, 1.0]
    num = 100

    sm.set_training_values(xt, yt)
    sm.train()
    
    theta_opt = sm._surrogate.optimal_theta.copy()
    log_theta_ini = np.log10(theta_opt).ravel().astype(float)

    x1_line = np.linspace(space[0], space[1], num)
    y_raw = []

    print(f"Évaluation du profil de vraisemblance pour l'axe {idx1}...")
    
    for val in x1_line:
        theta_test = theta_opt.copy()
        theta_test[idx1] = 10**val
        
        try:
            res = sm._surrogate._reduced_likelihood_function(theta_test)[0]
            if np.isinf(res) or res < -1e10:
                y_raw.append(np.nan)
            else:
                y_raw.append(float(res))
        except:
            y_raw.append(np.nan)
        
    y = np.array(y_raw)

    if np.all(np.isnan(y)):
        print(f"❌ SMT renvoie -inf sur tout l'intervalle pour l'axe {idx1}.")
        y_clean = np.zeros_like(x1_line)
    else:
        valeur_plancher = np.nanmin(y) - 10.0
        y_clean = np.where(np.isnan(y), valeur_plancher, y)

    plt.figure(figsize=(8, 5))
    plt.plot(x1_line, y_clean, label="Log-Likelihood réduite", color="#1f77b4", lw=2)
    plt.axvline(log_theta_ini[idx1], color='r', linestyle='--', label=f'Optimum Cobyla : {log_theta_ini[idx1]:.3f}')
    
    plt.title(f"Profil de la Log-Likelihood - Axe {idx1}")
    plt.xlabel(f"log10(theta_{idx1})")
    plt.ylabel("Reduced Log-Likelihood")
    plt.legend(fontsize="large")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.show()

class Var:
    def __init__(self, name: str, type: Literal['float', 'int', 'cat'], interval):
        self.name = name
        self.interval = interval
        self.type = type

    def space(self, n=100):
        match self.type:
            case "float":
                return np.linspace(self.interval[0], self.interval[1], n)
            case "int":
                return np.arange(self.interval[0], self.interval[1]+1)
            case "cat":
                return self.interval
    
    def map(self, conf : dict, n=100):
        map = []
        for i in self.space(n):
            conf[self.name] = i
            arr = np.array([conf[k] for k in X_KEYS]).astype(float)
            map.append(arr)
        return map
            
    def random(self):
        match self.type:
            case "float":
                return np.random.uniform(self.interval[0], self.interval[1])
            case "int":
                return np.random.randint(self.interval[0], self.interval[1])
            case "cat":
                return np.random.randint(0, len(self.interval) - 1)

@dataclass
class Space:
    B : Var = Var("B","float", [-0.01, 0.01])
    runner_thickness : Var = Var("runner_thickness", "float", [0.01, 0.02])
    Lx : Var = Var("Lx", "float", [0.005, 0.05])
    Ly : Var = Var("Ly", "float", [0.005, 0.05])
    N_fins : Var = Var("N_fins", "int", [1,10])
    fin_width : Var = Var("fin_width", "float", [0.0005, 0.005])
    fin_spacing : Var = Var("fin_spacing", "float", [0.001, 0.010])
    fin_material : Var = Var("fin_material", "cat", [material["copper"], material["tungsten"], material["steel"]])
    electrode_material : Var = Var("electrode_material", "cat", [material["copper"], material["tungsten"], material["steel"]])

class VarState():
    def __init__(self, variable : Var, axis : bool=0, value = None):
        self.variable=variable
        self.axis=axis
        self.value=value

        if axis == 0 and value == None : self.value = self.variable.random()
        else : self.value=value
    
    def set_random(self):
        self.value = self.variable.random()
    
    def build_arr(self, n):
        if self.axis == 0:
            return np.full(n, self.value)
        else : 
            return self.variable.space(n)

@dataclass
class State():
    space : Space
    B : VarState = None
    runner_thickness : VarState = None
    Lx : VarState = None
    Ly : VarState = None
    N_fins : VarState = None
    fin_width : VarState = None
    fin_spacing : VarState = None
    fin_material : VarState = None
    electrode_material : VarState = None

    def __post_init__(self):
        for key in X_KEYS:
            if getattr(self, key) is None:
                setattr(self, key, VarState(getattr(self.space, key)))

    def set_to_values(self, arr : np.array = None):
        it = 0
        for key in X_KEYS:
            obj = getattr(self, key)
            obj.axis = 0
            if arr is not None:
                obj.value = arr[it]
            elif obj.value is None:
                obj.set_random()
            it += 1

    def argument(self, n, attribute1, attribute2=None):
        self.set_to_values()

        att1 = getattr(self, attribute1)
        att1.axis = 1

        n1 = (att1.variable.interval[1] - att1.variable.interval[0] + 1) if attribute1 == "N_fins" else n 
        x1_line = att1.variable.space(n1)

        if not attribute2:
            columns = []
            for key in X_KEYS:
                obj = getattr(self, key)
                columns.append(obj.build_arr(n1).reshape(-1, 1))
            return np.concatenate(columns, axis=1).astype(float)
        
        else :
            att2 = getattr(self, attribute2)
            att2.axis = 1

            n2 = (att2.variable.interval[1] - att2.variable.interval[0] + 1) if attribute2 == "N_fins" else n
            x2_line = att2.variable.space(n2)

            X1, X2 = np.meshgrid(x1_line, x2_line)
            x1_flat = X1.ravel()
            x2_flat = X2.ravel()

            n_surface = len(x1_flat)

            columns = []
            for key in X_KEYS:
                if key == attribute1:
                    columns.append(x1_flat.reshape(-1, 1))
                elif key == attribute2:
                    columns.append(x2_flat.reshape(-1, 1))
                else:
                    obj = getattr(self, key)
                    columns.append(obj.build_arr(n_surface).reshape(-1, 1))
            xt_surface = np.concatenate(columns, axis=1).astype(float)
            return X1, X2, xt_surface

# Instanciation de l'espace à 9D
B = Var("B","float", [-0.01, 0.01])
runner_thickness = Var("runner_thickness", "float", [0.01, 0.02])
Lx = Var("Lx", "float", [0.005, 0.05])
Ly = Var("Ly", "float", [0.005, 0.05])
N_fins = Var("N_fins", "int", [1,7])
fin_width = Var("fin_width", "float", [0.0005, 0.005])
fin_spacing = Var("fin_spacing", "float", [0.001, 0.010])
fin_material = Var("fin_material", "cat", ["copper", "tungsten", "steel"])
electrode_material = Var("electrode_material", "cat", ["copper", "tungsten", "steel"])

space_obj = Space(B, runner_thickness, Lx, Ly, N_fins, fin_width, fin_spacing, fin_material, electrode_material)

design_space = DesignSpace(
    [
        FloatVariable(B.interval[0], B.interval[1]),
        FloatVariable(runner_thickness.interval[0], runner_thickness.interval[1]),
        FloatVariable(Lx.interval[0], Lx.interval[1]),
        FloatVariable(Ly.interval[0], Ly.interval[1]),
        IntegerVariable(N_fins.interval[0], N_fins.interval[1]),
        FloatVariable(fin_width.interval[0], fin_width.interval[1]),
        FloatVariable(fin_spacing.interval[0], fin_spacing.interval[1]),
        CategoricalVariable(fin_material.interval),
        CategoricalVariable(electrode_material.interval),
    ]
)

def from_file(input, output, obj=None, size=None):

    if not obj:
        obj = "arc_voltage"
    x_df = pd.read_csv(input, sep=",")
    y_df = pd.read_csv(output, sep=",")

    x_df = x_df.replace({"fin_material": material, "electrode_material": material})
    y_df = y_df.replace({"fin_material": material, "electrode_material": material})

    xt = x_df[list(X_KEYS)].to_numpy().astype(float)
    yt = y_df[obj].to_numpy().astype(float)

    if size and size < len(xt):
        indexes = np.random.choice(len(xt), size=size, replace=False)
        xt = xt[indexes]
        yt = yt[indexes]

    return xt, yt

def from_df(x_df, y_df, size=None):
    #mesure préventive au cas où les valeurs de variables catégorielles ne sont pas remplacées par leurs valeurs (int)
    x_df = x_df.replace({"fin_material": material, "electrode_material": material})
    y_df = y_df.replace({"fin_material": material, "electrode_material": material})

    x = x_df[list(X_KEYS)].to_numpy().astype(float)
    y = y_df["arc_voltage"].to_numpy().astype(float)

    if size and size < len(x):
        indexes = np.random.choice(len(x),size=size, replace=False)
        x = x[indexes]
        y = y[indexes]

    return x, y








def parse_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=['train', 'train_cont_relax_hyper', 'train_gower', 'n_starts', 'mcmc', 'cont_relax', 'compare_cont_relax', 'likelihood', 'threed','predict', 'loss', 'verify', 'sensibility', 'influence_electrode', 'influence_fin', 'shap', 'corr'])
    parser.add_argument("--tinput", type=str, default="inputs.csv")
    parser.add_argument("--toutput", type=str, default="outputs.csv")
    parser.add_argument("--vinput", type=str, default="vinputs.csv")
    parser.add_argument("--voutput", type=str, default="voutputs.csv")
    parser.add_argument("--sensinput", type=str, default="sensinputs.csv")
    parser.add_argument("--sensoutput", type=str, default="sensoutputs.csv")
    parser.add_argument("--prediction_file", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--obj", type=str, default="arc_voltage")
    parser.add_argument("--param", type=str)
    parser.add_argument("--axis", type=str)
    parser.add_argument("--bxis", type=str)
    args, _ = parser.parse_known_args()
    return args

if __name__ == "__main__":
    args = parse_arg()
    mode = args.mode
    tinput = args.tinput
    vinput = args.vinput
    toutput = args.toutput
    voutput = args.voutput
    sensinput = args.sensinput
    sensoutput = args.sensoutput
    model = args.model
    param = args.param
    obj = args.obj
    axis = args.axis
    bxis = args.bxis

    if mode == "train":
        sm = MixedIntegerKrigingModel(
            surrogate=KRG(
                design_space=design_space,
                categorical_kernel=MixIntKernelType.CONT_RELAX,
                n_start=20,
            )
        )
        
        xt, yt = from_file(tinput, toutput, obj=obj)

        print(len(xt))
        print(len(yt))

        print("--- Diagnostic SMT ---")
        print("Forme de xt :", xt.shape)

        sm.set_training_values(xt, yt)
        sm.train()

        with open(model, "wb") as file:
            pickle.dump(sm, file)

        print(f"Model saved in {model}")

        mean_vals = np.mean(xt, axis=0)
        baseline_conf = {k: mean_vals[i] for i, k in enumerate(X_KEYS)}
        baseline_conf["N_fins"] = int(np.round(baseline_conf["N_fins"]))
        baseline_conf["fin_material"] = int(np.round(baseline_conf["fin_material"]))
        baseline_conf["electrode_material"] = int(np.round(baseline_conf["electrode_material"]))

        n = 100

        fig, ax = plt.subplots(3, 3, figsize=(18, 12), constrained_layout=True)

        inp_B = np.array(B.map(baseline_conf.copy(), n)).astype(float)
        ax[0,0].set_xlabel("magnetic field")
        ax[0,0].plot(B.space(n), sm.predict_values(inp_B))
        ax[0,0].grid(True, linestyle=":", alpha=0.6)

        inp_rt = np.array(runner_thickness.map(baseline_conf.copy(), n)).astype(float)
        ax[0,1].set_xlabel("runner thickness")
        ax[0,1].plot(runner_thickness.space(n), sm.predict_values(inp_rt))
        ax[0,1].grid(True, linestyle=":", alpha=0.6)
        
        inp_lx = np.array(Lx.map(baseline_conf.copy(), n)).astype(float)
        ax[0,2].set_xlabel("Lx")
        ax[0,2].plot(Lx.space(n), sm.predict_values(inp_lx))
        ax[0,2].grid(True, linestyle=":", alpha=0.6)

        inp_ly = np.array(Ly.map(baseline_conf.copy(), n)).astype(float)
        ax[1,0].set_xlabel("Ly")
        ax[1,0].plot(Ly.space(n), sm.predict_values(inp_ly))
        ax[1,0].grid(True, linestyle=":", alpha=0.6)

        n_fins_steps = N_fins.interval[1] - N_fins.interval[0] + 1
        inp_nf = np.array(N_fins.map(baseline_conf.copy(), n_fins_steps)).astype(float)
        ax[1,1].set_xlabel("number of fin")
        ax[1,1].plot(N_fins.space(n_fins_steps), sm.predict_values(inp_nf), "o-")
        ax[1,1].grid(True, linestyle=":", alpha=0.6)

        inp_fw = np.array(fin_width.map(baseline_conf.copy(), n)).astype(float)
        ax[1,2].set_xlabel("width of the fins")
        ax[1,2].plot(fin_width.space(n), sm.predict_values(inp_fw))
        ax[1,2].grid(True, linestyle=":", alpha=0.6)
        
        inp_fs = np.array(fin_spacing.map(baseline_conf.copy(), n)).astype(float)
        ax[2,0].set_xlabel("spacing between the fins")
        ax[2,0].plot(fin_spacing.space(n), sm.predict_values(inp_fs))
        ax[2,0].grid(True, linestyle=":", alpha=0.6)

        ax[2,1].axis('off')
        ax[2,2].axis('off')

        plt.show()

        # Affiche les theta optimisés pour chaque variable
        print("Optimal thetas :", sm._surrogate.optimal_theta)
        print("Log10(thetas)  :", np.log10(sm._surrogate.optimal_theta))

    elif mode == "train_cont_relax_hyper":
        sm = MixedIntegerKrigingModel(
            surrogate=KRG(
                design_space=design_space,
                categorical_kernel=MixIntKernelType.CONT_RELAX,
                theta0 = np.full(13, 1e-2),
                n_start=20,
            )
        )
        
        xt, yt = from_file(tinput, toutput)

        print("--- Diagnostic SMT ---")
        print("Forme de xt :", xt.shape)

        sm.set_training_values(xt, yt)
        sm.train()

        with open(model, "wb") as file:
            pickle.dump(sm, file)

        print(f"Model saved in {model}")

    elif mode == "train_gower":
        sm = MixedIntegerKrigingModel(
            surrogate=KRG(
                design_space=design_space,
                categorical_kernel=MixIntKernelType.GOWER,
                n_start=20,
            )
        )
        
        xt, yt = from_file(tinput, toutput)

        print("--- Diagnostic SMT ---")
        print("Forme de xt :", xt.shape)

        sm.set_training_values(xt, yt)
        sm.train()

        with open(model, "wb") as file:
            pickle.dump(sm, file)

        print(f"Model saved in {model}")

    elif mode == "n_starts":
        n_starts = [10, 15, 20, 25, 30]
        lengths = [5, 10, 15, 20, 25, 30, 35, 40]
        sm_losses_mean = np.zeros((len(n_starts), len(lengths)))
        nmb_its = 10
        sm_losses_mean_its = np.zeros((len(n_starts), len(lengths)))

        for n_idx in range(len(n_starts)):
            for idx, l in enumerate(lengths):
                for it in range(nmb_its):
                    xt, yt = from_file(tinput, toutput, l)
                    xv, yv = from_file(vinput, voutput)

                    sm_classical = MixedIntegerKrigingModel(
                        surrogate=KRG(
                            design_space=design_space,
                            categorical_kernel=MixIntKernelType.GOWER,
                            theta0=[1e-2],
                            hyper_opt="Cobyla",
                            corr="squar_exp",
                            n_start=n_starts[n_idx],
                        )
                    )

                    sm_classical.set_training_values(xt, yt)
                    sm_classical.train()
                    sm_predictions = sm_classical.predict_values(xv)
                    mse_classical = float(np.mean(MSE(sm_predictions, yv)))

                    if it == 0:
                        sm_losses_mean[n_idx][idx] = mse_classical
                    sm_losses_mean_its[n_idx][idx] += mse_classical 

        sm_losses_mean_its /= nmb_its
        
        fig, axs = plt.subplots(1, 2, figsize=(14, 7))
        for n_idx, n_start in enumerate(n_starts):  
            axs[0].plot(lengths, sm_losses_mean[n_idx], "-o", label=f"n_starts = {n_start}")
            axs[1].plot(lengths, sm_losses_mean_its[n_idx], "-o", label=f"n_starts = {n_start}")
        axs[0].set_xlabel("Lengths")
        axs[0].set_ylabel("MSE")
        axs[0].legend(fontsize="large")
        axs[1].set_xlabel("Lengths")
        axs[1].set_ylabel("MSE")
        axs[1].legend(fontsize="large")
        plt.tight_layout()
        plt.show()

    elif mode == "mcmc":
        lengths = [5, 10, 15, 20, 25, 30, 35, 40]
        sm_losses_mean = np.zeros(len(lengths))
        sm_mcmc_losses_mean = np.zeros(len(lengths))
        nmb_its = 10 
        sm_losses_mean_its = np.zeros(len(lengths))
        sm_mcmc_losses_mean_its = np.zeros(len(lengths))

        for idx, l in enumerate(lengths):
            for it in range(nmb_its):
                xt, yt = from_file(tinput, toutput, l)
                xv, yv = from_file(vinput, voutput)

                sm_classical = MixedIntegerKrigingModel(
                    surrogate=KRG(
                        design_space=design_space,
                        categorical_kernel=MixIntKernelType.CONT_RELAX,
                        theta0=[1e-2],
                        hyper_opt="Cobyla",
                        corr="squar_exp",
                        n_start=20,
                    )
                )

                sm_classical.set_training_values(xt, yt)
                sm_classical.train()
                sm_predictions = sm_classical.predict_values(xv)

                log_values = MCMC(sm_classical, xt, yt)
                sm_mcmc = copy.deepcopy(sm_classical)
                sm_mcmc_predictions = 0

                for log in log_values:
                    log_safe = np.clip(log, -6.0, 2.0)
                    sm_mcmc._surrogate.optimal_theta = 10**log_safe
                    sm_mcmc._surrogate._new_train()
                    sm_mcmc_predictions += sm_mcmc.predict_values(xv)
                
                sm_mcmc_predictions /= len(log_values)
                mse_classical = float(np.mean(MSE(sm_predictions, yv)))
                mse_mcmc = float(np.mean(MSE(sm_mcmc_predictions, yv)))

                if it == 0:
                    sm_losses_mean[idx] = mse_classical
                    sm_mcmc_losses_mean[idx] = mse_mcmc

                sm_losses_mean_its[idx] += mse_classical 
                sm_mcmc_losses_mean_its[idx] += mse_mcmc

        sm_losses_mean_its /= nmb_its
        sm_mcmc_losses_mean_its /= nmb_its

        fig, axs = plt.subplots(1, 2, figsize=(14,7))
        axs[0].plot(lengths, sm_losses_mean, "-o")
        axs[0].plot(lengths, sm_mcmc_losses_mean, "-o")
        axs[0].legend(["classical model", "mcmc model"], fontsize="large")
        axs[0].set_title("MSE for one sample")
        axs[1].plot(lengths, sm_losses_mean_its, "-o")
        axs[1].plot(lengths, sm_mcmc_losses_mean_its, "-o")
        axs[1].legend(["classical model", "mcmc model"], fontsize="large")
        axs[1].set_title("average MSE over 10 samples")

        os.chdir("../../../Desktop/plots/mcmc")
        fig.savefig("mcmc_relax.eps", format="eps")
        plt.xlabel("Lenght of the training dataset")
        plt.ylabel("Mean Square Loss Value")
        plt.show()

    elif mode == "compare_cont_relax":
        #code révisé

        n_starts = [25]
        lengths = [10, 15, 20, 25, 30, 35, 40]
        sm_gower_losses_mean = np.zeros((len(n_starts), len(lengths)))
        sm_relax_losses_mean = np.zeros((len(n_starts), len(lengths)))
        nmb_its = 10
        sm_gower_losses_mean_its = np.zeros((len(n_starts), len(lengths)))
        sm_relax_losses_mean_its = np.zeros((len(n_starts), len(lengths)))

        var_gower_mean_its = np.zeros((len(n_starts), len(lengths)))
        var_relax_mean_its = np.zeros((len(n_starts), len(lengths)))

        mse_gower_electrode = np.zeros((len(n_starts), len(lengths), 3))
        mse_relax_electrode = np.zeros((len(n_starts), len(lengths), 3))

        nll_gower = np.zeros((len(n_starts), len(lengths)))
        nll_relax = np.zeros((len(n_starts), len(lengths)))

        for n_idx in range(len(n_starts)):
            for idx, l in enumerate(lengths):
                for it in range(nmb_its):
                    np.random.seed(it + 42)
                    xt, yt = from_file(tinput, toutput, l)
                    xv, yv = from_file(vinput, voutput)

                    #surrogate model qui utilise le noyau GOWER
                    sm_gower = MixedIntegerKrigingModel(
                        surrogate=KRG(
                            categorical_kernel=MixIntKernelType.GOWER,
                            design_space=design_space,
                        )
                    )

                    #surrogate model qui utilise la relaxation continue 
                    sm_relax = MixedIntegerKrigingModel(   
                        surrogate=KRG(
                            categorical_kernel=MixIntKernelType.CONT_RELAX,
                            design_space=design_space,
                        )
                    )
                    
                    #entraînement du modèle avec GOWER
                    sm_gower.set_training_values(xt, yt)
                    sm_gower.train()

                    #calcul des valeurs prédites et de l'incertitude pour chaque point
                    gower_preds = sm_gower.predict_values(xv)
                    gower_vars = sm_gower.predict_variances(xv)
                    
                    #calcul de la MSE, le premier élement de comparaison entre les deux modèles
                    mse_gower = float(np.mean(MSE(gower_preds, yv)))

                    #même chose pour la relaxation continue
                    sm_relax.set_training_values(xt, yt)
                    sm_relax.train()

                    relax_preds = sm_relax.predict_values(xv)
                    relax_vars = sm_relax.predict_variances(xv)
                    mse_relax = float(np.mean(MSE(relax_preds, yv)))

                    # On sécurise la variance (qui est déjà sigma^2) pour éviter les erreurs numériques
                    epsilon = 1e-5 * np.var(yt)

                    g_vars_safe = np.clip(gower_vars, epsilon, None)
                    r_vars_safe = np.clip(relax_vars, epsilon, None)

                    # Calcul vectoriel direct sur tout le tableau
                    nll_gower[n_idx][idx] += float(np.mean(0.5 * np.log(2 * np.pi * g_vars_safe) + ((yv - gower_preds)**2) / (2 * g_vars_safe)))
                    nll_relax[n_idx][idx] += float(np.mean(0.5 * np.log(2 * np.pi * r_vars_safe) + ((yv - relax_preds)**2) / (2 * r_vars_safe)))

                    #n_idx n'est ici plus très utile car on ne regarde qu'une valeur de n_starts
                    #on rappelle qu'ici idx est la taille du dataset d'entraînement
                    var_gower_mean_its[n_idx][idx] += float(np.mean(gower_vars))
                    var_relax_mean_its[n_idx][idx] += float(np.mean(relax_vars))

                    #calcul de la MSE pour chaque valeur de la variable catégorielle "electrode_material" (variable la plus influente)
                    for mat in [0, 1, 2]:
                        #on crée le mask qui va filtrer chaque matériau
                        mask_electrode = (xv[:, -1] == mat)
                        if np.any(mask_electrode):
                            #on ajoute 
                            mse_gower_electrode[n_idx][idx][mat] += float(np.mean(MSE(gower_preds[mask_electrode], yv[mask_electrode])))
                            mse_relax_electrode[n_idx][idx][mat] += float(np.mean(MSE(relax_preds[mask_electrode], yv[mask_electrode])))

                    if it == 0: #contenu enrgistré pour comparer les noyaux sur une seul itération
                        sm_gower_losses_mean[n_idx][idx] = mse_gower
                        sm_relax_losses_mean[n_idx][idx] = mse_relax

                    #
                    sm_gower_losses_mean_its[n_idx][idx] += mse_gower 
                    sm_relax_losses_mean_its[n_idx][idx] += mse_relax 
                                                

        #on prend la moyenne des MSE, prédictions et variances sur nmb_its échantillons
        mse_gower_electrode /= nmb_its
        mse_relax_electrode /= nmb_its
        sm_gower_losses_mean_its /= nmb_its
        sm_relax_losses_mean_its /= nmb_its
        var_gower_mean_its /= nmb_its
        var_relax_mean_its /= nmb_its
        nll_gower /= nmb_its
        nll_relax /= nmb_its

        #plots
        fig, axs = plt.subplots(1, 2, figsize=(14, 7), num="Global MSE Comparison")
        fig3, ax3 = plt.subplots(1, 1, figsize=(8, 6), num="Prediction Uncertainty Comparison")

        #graphes de la MSE pour chaque électrode
        fig_elec, axs_elec = plt.subplots(1, 3, figsize=(18, 5), num="GOWER vs RELAX per Electrode Material", sharey=True)
        
        #graphes de la NLL
        fig_nll, ax_nll = plt.subplots(figsize=(10,7))

    
        #affichage des courbes de MSE

        for n_idx, n_start in enumerate(n_starts):  
            axs[0].plot(lengths, sm_gower_losses_mean[n_idx], "-o", label=f"GOWER n_start={n_start}")
            axs[0].plot(lengths, sm_relax_losses_mean[n_idx], "-o", label=f"RELAX n_start={n_start}")
            axs[1].plot(lengths, sm_gower_losses_mean_its[n_idx], "-o", label=f"GOWER n_start={n_start}")
            axs[1].plot(lengths, sm_relax_losses_mean_its[n_idx], "-o", label=f"RELAX n_start={n_start}")

            ax3.plot(lengths, var_gower_mean_its[n_idx], "-o", color="#1f77b4", label="GOWER Mean Uncertainty")
            ax3.plot(lengths, var_relax_mean_its[n_idx], "-o", color="#ff7f0e", label="RELAX Mean Uncertainty")

            #affichage de la courbe pour les différents matériaux
            for mat in [0, 1, 2]:
                axs_elec[mat].plot(lengths, mse_gower_electrode[n_idx, :, mat], "-o", color="#1E88E5", lw=2, label="GOWER")
                axs_elec[mat].plot(lengths, mse_relax_electrode[n_idx, :, mat], "-o", color="#E53935", lw=2, label="CONT_RELAX")
                
                axs_elec[mat].set_title(f"Electrode: {material_names[mat].capitalize()}", fontsize=12, fontweight='bold')
                axs_elec[mat].set_xlabel("Dataset Length")
                axs_elec[mat].grid(True, linestyle=":", alpha=0.6)
                axs_elec[mat].legend(loc="best", fontsize="large")
        
            #affichage de la NLL
            ax_nll.plot(lengths, nll_gower[n_idx], "-o", color="#1E88E5", label="GOWER NLL")
            ax_nll.plot(lengths, nll_relax[n_idx], "-o", color="#E53935", label="Continuous Relaxation NLL")

        axs_elec[0].set_ylabel("MSE")

        axs[0].set_title("Single sample MSE")
        axs[1].set_title("Mean MSE (10 iterations)")
        ax3.set_title("Mean Prediction Variance (Kriging Uncertainty)")
        ax_nll.set_title("Negative Log_Likelihood Loss")

        #mise en forme des graphes
        for ax_item in [axs[0], axs[1], ax3, ax_nll]:
            ax_item.set_xlabel("Dataset Length")
            if ax_item == ax3 :
                ax_item.set_ylabel("Variance")
            elif ax_item == ax_nll :
                ax_item.set_ylabel("Negative Log-Likelihood")
            else :
                ax_item.set_ylabel("MSE")
            ax_item.grid(True, linestyle=":", alpha=0.6)
            ax_item.legend(fontsize="large")
        
        os.chdir("../../../Desktop/plots/RELAX")
        fig.savefig("MSE.eps", format="eps")
        fig.savefig("MSE.png", format="png")
        fig3.savefig("uncertainty.eps", format="eps")
        fig3.savefig("uncertainty.png", format="png")
        fig_elec.savefig("electrode_MSE.eps", format="eps")
        fig_elec.savefig("electrode_MSE.png", format="png")
        fig_nll.savefig("nll.eps", format="eps")
        fig_nll.savefig("nll.png", format="png")
        plt.tight_layout()
        plt.show()

    elif mode == "likelihood":
        sm = MixedIntegerKrigingModel(
            surrogate=KRG(
                design_space=design_space,
                categorical_kernel=MixIntKernelType.GOWER,
                theta0=[1e-2],
                hyper_opt="Cobyla",
                corr="squar_exp",
                n_start=20,
            )
        )
        xt, yt = from_file(tinput, toutput, 5)
        plot_likelihood(sm, xt, yt, 1)

    elif mode == "threed":
        state = State(space_obj)
        with open(model, "rb") as file:
            sm = pickle.load(file)

        fig, ax = plt.subplots(1, 1, subplot_kw={"projection": "3d"})
        n = 100
        X1, X2, xt_surface = state.argument(n, "B", "fin_spacing")
        y_flat = sm.predict_values(xt_surface)
        Y = y_flat.reshape(X1.shape)
        surf = ax.plot_surface(X1, X2, Y, cmap=cm.coolwarm, linewidth=0, antialiased=False)
        plt.show()

    elif mode == "loss":
        sizes = [55, 65, 75, 85, 95]

        losses = []
        losses_prc = []
        confs = []

        xt_full, yt_full = from_file("inputs.csv", "outputs.csv", "arc_voltage")
        xv, yv = from_file("vinputs.csv", "voutputs.csv", "arc_voltage")

        current_indices = list(np.random.choice(len(xt_full), size=sizes[0], replace=False))

        for idx, s in enumerate(sizes):

            sm = MixedIntegerKrigingModel(
                surrogate=KRG(
                    design_space=design_space,
                    categorical_kernel=MixIntKernelType.GOWER,
                    n_start=40,
                    eval_noise=True,
                )
            )

            if s != sizes[0]:
                nb_to_add = s - len(current_indices)
                remaining_indices = [i for i in range(len(xt_full)) if i not in current_indices]
                new_indices = np.random.choice(remaining_indices, size=nb_to_add, replace=False)
                current_indices.extend(new_indices)

            xt = xt_full[current_indices]
            yt = yt_full[current_indices]

            sm.set_training_values(xt, yt)
            sm.train()

            y_pred = sm.predict_values(xv)
            s2 = sm.predict_variances(xv)
            conf = np.mean(2 * 1.96 * np.sqrt(s2))

            for k, val in enumerate(yv):
                print(f"prédiction : {y_pred[k]} et valeur réelle : {val}")

            losses.append(MSE(y_pred, yv))
            losses_prc.append(np.mean(abs(yv - y_pred) / yv))
            confs.append(conf)


        fig, ax = plt.subplots()
        fig2, ax2 = plt.subplots()

        axprc = ax.twinx()

        ax.plot(sizes, losses, color="tab:red")
        ax.legend(["Erreur RMSE", "Pourcentage d'erreur"], loc="lower left", fontsize="large")
        ax.set_xlabel("Taille du data-set d'entraînement")
        ax.set_ylabel("RMSE")
        ax.tick_params(axis="y", labelcolor="tab:red")

        axprc.plot(sizes, losses_prc, color="tab:blue")
        axprc.set_ylabel("Pourcentage d'erreur")
        axprc.tick_params(axis="y", labelcolor="tab:blue")

        ax2.plot(sizes, confs)
        ax2.set_xlabel("Taille du data-set d'entraînement")
        ax2.set_ylabel("Taille de l'intervalle de confiance à 95% (V)", fontsize="large")
       
        plt.show()

    # elif mode == "loss":
    #     sizes = [55, 65, 75, 85, 95]
    #     max_s = max(sizes)
    #     n_repeats = 10

    #     # Chargement de la totalité des données disponibles
    #     xt_full, yt_full = from_file(tinput, toutput, "arc_voltage")
    #     xv, yv = from_file(vinput, voutput, "arc_voltage")

    #     # Tableaux pour accumuler les résultats (n_repeats, len(sizes))
    #     rep_rmse = np.zeros((n_repeats, len(sizes)))
    #     rep_prc = np.zeros((n_repeats, len(sizes)))
    #     rep_conf = np.zeros((n_repeats, len(sizes)))

    #     for it in range(n_repeats):
    #         # Tirage d'une permutation unique pour cette répétition
    #         rng = np.random.default_rng(seed=it + 42)
    #         perm_indices = rng.choice(len(xt_full), size=max_s, replace=False)

    #         for idx, s in enumerate(sizes):
    #             # On prend les s premiers indices : S_55 est strictement inclus dans S_65, etc.
    #             subset_idx = perm_indices[:s]
    #             xt = xt_full[subset_idx]
    #             yt = yt_full[subset_idx]

    #             sm = MixedIntegerKrigingModel(
    #                 surrogate=KRG(
    #                     design_space=design_space,
    #                     categorical_kernel=MixIntKernelType.GOWER,
    #                     theta0=[1e-1],
    #                     theta_bounds=[1e-3, 1e2],
    #                     hyper_opt="Cobyla",
    #                     n_start=20,
    #                     eval_noise=False,
    #                 )
    #             )

    #             sm.set_training_values(xt, yt)
    #             sm.train()

    #             y_pred = sm.predict_values(xv)
    #             s2 = sm.predict_variances(xv)

    #             rep_rmse[it, idx] = np.sqrt(MSE(y_pred, yv))
    #             rep_prc[it, idx] = np.mean(np.abs(yv - y_pred) / (np.abs(yv) + 1e-12)) * 100
    #             rep_conf[it, idx] = np.mean(2 * 1.96 * np.sqrt(np.maximum(s2, 1e-10)))

    #     # Moyenne sur l'ensemble des trajectoires emboîtées
    #     losses_rmse = np.mean(rep_rmse, axis=0)
    #     losses_prc = np.mean(rep_prc, axis=0)
    #     confs = np.mean(rep_conf, axis=0)

    #     fig, ax = plt.subplots(figsize=(8, 5))
    #     axprc = ax.twinx()

    #     l1 = ax.plot(sizes, losses_rmse, "-o", color="tab:red", label="RMSE (V)")
    #     l2 = axprc.plot(sizes, losses_prc, "-s", color="tab:blue", label="Erreur relative (%)")

    #     ax.set_xlabel(r"$Taille~~dataset~d'entrainement$")
    #     ax.set_ylabel("RMSE [V]", color="tab:red")
    #     ax.tick_params(axis="y", labelcolor="tab:red")

    #     axprc.set_ylabel("Erreur relative [%]", color="tab:blue")
    #     axprc.tick_params(axis="y", labelcolor="tab:blue")

    #     lines = l1 + l2
    #     labels = [l.get_label() for l in lines]
    #     ax.legend(lines, labels, loc="upper right")
    #     ax.grid(True, linestyle=":", alpha=0.6)

    #     fig2, ax2 = plt.subplots(figsize=(8, 5))
    #     ax2.plot(sizes, confs, "-o", color="tab:green")
    #     ax2.set_xlabel(r"$Taille~du~dataset~d'entrainement$")
    #     ax2.set_ylabel("Largeur moyenne de l'IC à 95 % [V]")
    #     ax2.grid(True, linestyle=":", alpha=0.6)

    #     plt.show()
    

    elif mode == "verify":
        state = State(space_obj)
        with open(model, "rb") as file:
            sm = pickle.load(file)
    
        xt, yt = from_file(vinput, voutput)
        prediction = sm.predict_values(xt)
        print(f"MSE : {MSE(yt.ravel(), prediction.ravel())}")

    elif mode == "sensibility":
        xt, yt = from_file(tinput, toutput,obj=obj)
        #xv, yv = from_file(sensinput, sensoutput)

        params = {"B":B, "runner_thickness":runner_thickness ,"Lx":Lx, "Ly":Ly, "N_fins":N_fins,"fin_width":fin_width,"fin_spacing":fin_spacing,"fin_material":fin_material,"electrode_material":electrode_material}

        if model:
            with open(model, "rb") as file:
                sm = pickle.load(file)
        else:
            sm = MixedIntegerKrigingModel(
                surrogate=KRG(
                    design_space=design_space,
                    categorical_kernel=MixIntKernelType.CONT_RELAX,
                    n_start=25,
                )
            )
        sm.set_training_values(xt, yt)
        sm.train()

        var = params[param]
        x_var = np.linspace(var.interval[0], var.interval[1], 100)

        axes = []
        for i in range(len(xt[0])): 
            if i==3: 
                axes.append(x_var)
            else:
                axes.append(np.full(100, xt[0][i]))

        x = np.array(axes).T
        y = sm.predict_values(x)
        s2 = sm.predict_variances(x)

        fig, ax = plt.subplots(1)
        ax.plot(x_var, y)
        ax.fill_between(x_var, np.ravel(y - 1.96 * np.sqrt(s2)), np.ravel(y + 1.96 * np.sqrt(s2)), color="lightgrey")

        ax.set_title(f"Valeur de l'objectif en fonction de {param}", fontsize='x-large')
        ax.set_xlabel(f"{param}", fontsize='x-large')
        ax.set_ylabel(f"{obj}", fontsize='x-large')

        os.chdir(PLOTS)

        fig.savefig("sensibility/sens_temp.svg", format="svg")

        plt.show()

    elif mode == "influence_electrode":
        with open(model, "rb") as file:
            sm = pickle.load(file)

        df = pd.read_csv(sensinput, nrows=1)
        df = df.replace({"fin_material": material, "electrode_material": material})
        
        dic = df.to_dict()
        base_conf = {k: dic[k][0] for k in dic.keys()}

        inv_material = {v: k for k, v in material.items()}
        colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}

        for elec_val, elec_name in inv_material.items():
            fig, ax = plt.subplots(3, 3, figsize=(18, 12), constrained_layout=True)
            fig.suptitle(f"Variables Influence Analysis --- Electrode Material: {elec_name.upper()}", 
                         fontsize=16, fontweight='bold')

            for fin_val, fin_name in inv_material.items():
                conf = base_conf.copy()
                conf["electrode_material"] = elec_val
                conf["fin_material"] = fin_val
                label_curve = f"Fin: {fin_name}"

                ax[0,0].plot(B.space(100), sm.predict_values(np.array(B.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2, label=label_curve)
                ax[0,1].plot(runner_thickness.space(100), sm.predict_values(np.array(runner_thickness.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2)
                ax[0,2].plot(Lx.space(100), sm.predict_values(np.array(Lx.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2)
                ax[1,0].plot(Ly.space(100), sm.predict_values(np.array(Ly.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2)
                
                n_fins_steps = N_fins.interval[1] - N_fins.interval[0] + 1
                ax[1,1].plot(N_fins.space(n_fins_steps), sm.predict_values(np.array(N_fins.map(conf, n_fins_steps)).astype(float)), "o-", color=colors[fin_val], lw=2)
                ax[1,2].plot(fin_width.space(100), sm.predict_values(np.array(fin_width.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2)
                ax[2,0].plot(fin_spacing.space(100), sm.predict_values(np.array(fin_spacing.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2)

            axes_flat = ax.flatten()
            labels_axes = ["Magnetic Field", "Runner Thickness", "Lx", "Ly", "Number of Fins", "Width of the Fins", "Spacing between the Fins"]
            for idx, label_text in enumerate(labels_axes):
                axes_flat[idx].set_xlabel(label_text)
                axes_flat[idx].grid(True, linestyle=":", alpha=0.6)
            axes_flat[0].legend(loc="best", fontsize="large")
            axes_flat[7].axis('off')
            axes_flat[8].axis('off')

        # Fenêtre comparative : B, fin_width, Ly (Une courbe par matériau d'ailette)
        fig_sub, ax_sub = plt.subplots(1, 3, figsize=(16, 5), sharey=True, num="Focused Comparison (Shared Y Scale)")
        fig_sub.suptitle("Focused Influence Comparison --- Sensitivity per Fin Material", fontsize=14, fontweight='bold')

        for fin_val, fin_name in inv_material.items():
            conf = base_conf.copy()
            conf["fin_material"] = fin_val
            label_curve = f"Fin Material: {fin_name}"

            ax_sub[0].plot(B.space(100) * 100, sm.predict_values(np.array(B.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2.5, label=label_curve)
            ax_sub[1].plot(fin_width.space(100) * 1000, sm.predict_values(np.array(fin_width.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2.5)
            # Remplacement de fin_spacing par Ly
            ax_sub[2].plot(Ly.space(100) * 100, sm.predict_values(np.array(Ly.map(conf, 100)).astype(float)), color=colors[fin_val], lw=2.5)

        ax_sub[0].set_xlabel(r"Magnetic Field $B$ [$\times 10^{-2}$ T]")
        ax_sub[0].set_ylabel("Arc Voltage [V]")
        ax_sub[0].grid(True, linestyle=":", alpha=0.6)
        ax_sub[0].legend(loc="best", fontsize="large")

        ax_sub[1].set_xlabel("Fin Width [mm]")
        ax_sub[1].grid(True, linestyle=":", alpha=0.6)

        ax_sub[2].set_xlabel("Chamber Height Ly [cm]")
        ax_sub[2].grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        plt.show()

    elif mode == "influence_fin":
        with open(model, "rb") as file:
            sm = pickle.load(file)

        df = pd.read_csv(vinput, nrows=1)
        df = df.replace({"fin_material": material, "electrode_material": material})
        
        dic = df.to_dict()
        base_conf = {k: dic[k][0] for k in dic.keys()}

        inv_material = {v: k for k, v in material.items()}
        colors = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c"}

        for fin_val, fin_name in inv_material.items():
            fig, ax = plt.subplots(3, 3, figsize=(18, 12), constrained_layout=True)
            fig.suptitle(f"Variables Influence Analysis --- Fin Material: {fin_name.upper()}", 
                         fontsize=16, fontweight='bold')

            for elec_val, elec_name in inv_material.items():
                conf = base_conf.copy()
                conf["fin_material"] = fin_val
                conf["electrode_material"] = elec_val
                label_curve = f"Electrode: {elec_name}"

                ax[0,0].plot(B.space(100) * 100, sm.predict_values(np.array(B.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2, label=label_curve)
                ax[0,1].plot(runner_thickness.space(100) * 100, sm.predict_values(np.array(runner_thickness.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2)
                ax[0,2].plot(Lx.space(100) * 100, sm.predict_values(np.array(Lx.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2)
                ax[1,0].plot(Ly.space(100) * 100, sm.predict_values(np.array(Ly.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2)
                
                n_fins_steps = N_fins.interval[1] - N_fins.interval[0] + 1
                ax[1,1].plot(N_fins.space(n_fins_steps), sm.predict_values(np.array(N_fins.map(conf, n_fins_steps)).astype(float)), "o-", color=colors[elec_val], lw=2)
                ax[1,2].plot(fin_width.space(100) * 1000, sm.predict_values(np.array(fin_width.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2)
                ax[2,0].plot(fin_spacing.space(100) * 1000, sm.predict_values(np.array(fin_spacing.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2)

            ax[0,0].set_xlabel(r"Magnetic Field $B$ [$\times 10^{-2}$ T]")
            ax[0,1].set_xlabel("Runner Thickness [cm]")
            ax[0,2].set_xlabel("Lx [cm]")
            ax[1,0].set_xlabel("Ly [cm]")
            ax[1,1].set_xlabel("Number of Fins")
            ax[1,2].set_xlabel("Width of the Fins [mm]")
            ax[2,0].set_xlabel("Spacing between the Fins [mm]")

            for i in range(7):
                ax.flatten()[i].grid(True, linestyle=":", alpha=0.6)
            ax[0,0].legend(loc="best", fontsize="large")
            ax[2,1].axis('off')
            ax[2,2].axis('off')

        # Fenêtre comparative : B, fin_width, Ly (Une courbe par matériau d'électrode)
        fig_sub, ax_sub = plt.subplots(1, 3, figsize=(16, 5), sharey=True, num="Focused Comparison (Shared Y Scale)")
        fig_sub.suptitle("Focused Influence Comparison --- Sensitivity per Electrode Material", fontsize=14, fontweight='bold')

        for elec_val, elec_name in inv_material.items():
            conf = base_conf.copy()
            conf["electrode_material"] = elec_val
            label_curve = f"Electrode Material: {elec_name}"

            ax_sub[0].plot(B.space(100) * 100, sm.predict_values(np.array(B.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2.5, label=label_curve)
            ax_sub[1].plot(fin_width.space(100) * 1000, sm.predict_values(np.array(fin_width.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2.5)
            # Remplacement de fin_spacing par Ly
            ax_sub[2].plot(Ly.space(100) * 100, sm.predict_values(np.array(Ly.map(conf, 100)).astype(float)), color=colors[elec_val], lw=2.5)

        ax_sub[0].set_xlabel(r"Magnetic Field $B$ [$\times 10^{-2}$ T]")
        ax_sub[0].set_ylabel("Arc Voltage [V]")
        ax_sub[0].grid(True, linestyle=":", alpha=0.6)
        ax_sub[0].legend(loc="best", fontsize="large")

        ax_sub[1].set_xlabel("Fin Width [mm]")
        ax_sub[1].grid(True, linestyle=":", alpha=0.6)

        ax_sub[2].set_xlabel("Chamber Height Ly [cm]")
        ax_sub[2].grid(True, linestyle=":", alpha=0.6)

        plt.tight_layout()
        plt.show()

    elif mode == "shap":
        print("--- Analyse d'Explicabilité par SHAP Values ---")
        
        loaded_model = None
        if model and os.path.exists(model): #si un modèle a été spécifié avec le flag --model on le charge
            print("Modèle chargé !")
            with open(model, "rb") as file:
                loaded_model = pickle.load(file)
        else: #sinon on entraîne un modèle avec les données habituelles
            sm = MixedIntegerKrigingModel(
                surrogate=KRG(
                    design_space=design_space,
                    categorical_kernel=MixIntKernelType.CONT_RELAX,
                    hyper_opt="Cobyla",
                    corr="squar_exp",
                    n_start=20,
                )
            )
            xt, yt = from_file(tinput, toutput)
            sm.set_training_values(xt, yt)
            sm.train()

            loaded_model = sm

        

        feature_names = [r"$B$", r"$runner-thickness$", r"$Lx$", r"$Ly$", r"$N-fins$", r"$fin-width$", r"$fin-spacing$", r"$fin-material$", r"$electrode-material$"]
        categorical_feature_idx = [7,8]

        # création d'un mapping pour les variables catégorielle (tiré du code de Paul Saves)
        categories_map = dict()
        inverse_categories_map = dict()

        #remplissage des maps des variables catégorielles
        for feature_idx in categorical_feature_idx:
            categories_map[feature_idx] = {
                i: value for i, value in enumerate(design_space._design_variables[feature_idx].values)
            }
            inverse_categories_map[feature_idx] = {
                value: i for value, i in enumerate(design_space._design_variables[feature_idx].values)
            }


        xt, yt = from_file(tinput, toutput)
        xv, yv = from_file(vinput, voutput)

        feature_importance = ShapFeatureImportanceDisplay.from_surrogate_model(
            loaded_model,
            xt, 
            feature_names=feature_names,
            categorical_feature_indices=categorical_feature_idx,
        )
        #individual plot
        explainer = ShapDisplay.from_surrogate_model(
            xv,
            loaded_model,
            xt, 
            feature_names=feature_names,
            categorical_feature_indices=categorical_feature_idx,
            categories_map=categories_map
        )
        os.chdir("../../../Desktop/plots/XIA")
        fig_individual = explainer.individual_plot(index=0)

        fig_individual.savefig("indi2.svg", format="svg")
        # fig_individual.savefig("individual.eps", format="eps")

        #dependence plot

        # features = [1, 5, 8]

        # fig_dependences = explainer.dependence_plot(
        #     features,
        #     sort_based_on_importance=True,
        #     figsize=(14,8)
        # )
        # #fig_dependences.savefig("dependences.eps", format="eps")

        # feature = [3]
        # fig_dependence = explainer.dependence_plot(
        #     feature,
        #     sort_based_on_importance=True,
        #     figsize=(14,8)
        # )
        
        #fig_dependence.savefig("dependence.eps", format="eps")
        

        #rappel de l'ordre des variables ("B" , "runner_thickness" , "Lx", "Ly", "N_fins" , "fin_width" , "fin_spacing" , "fin_material" , "electrode_material")
        # feature_pairs = [
        #     (1, 8),
        #     (5, 6) 
        #     ]
        
        # fig_interaction = explainer.interaction_plot(
        #     feature_pairs,
        #     n_color=5,
        #     figsize=(10,10)
        # )
        # fig_interaction.savefig("interaction.eps", format="eps")
        
        #fig_summary = explainer.summary_plot(figsize=(8,5), n_color=10, include_cat=True)
        # fig_summary.savefig("summary.eps", format="eps")
        
        plt.tight_layout()
        plt.show()
        plt.close("all")

