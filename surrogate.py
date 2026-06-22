import os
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

DIR = "/Users/eliocairoli/codes/stagesafran"

material = {"copper":0, "tungsten":1, "steel":2}

def MSE(arr1 : np.array, arr2 : np.array):
    assert(len(arr1)==len(arr2))
    sum = 0
    for i in range(len(arr1)):
        sum += (arr1[i] - arr2[i])**2
    return 1/len(arr1)*sum

def MCMC(sm, xt, yt) -> MixedIntegerKrigingModel:

    sm.set_training_values(xt, yt)
    sm.train()
    
    
    log_theta_ini = np.log10(sm._surrogate.optimal_theta).ravel().astype(float)
    
    

    it = 500
    log_thetas = np.zeros((it,7))
    log_theta = log_theta_ini.copy()

    s = 0.05
    accepted = 0

    #phase de chauffe du modèle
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
        
    #ici j'avais fait une erreur : ce n'est pas les valeurs d'hyperparamètres qu'il faut moyenner mais les prédicitions pour chaque hyperparamètres
    log_theta_final = log_thetas[::70] 
    
    return log_theta_final

def plot_likelihood(sm : MixedIntegerKrigingModel, xt, yt, idx1, idx2=None):
    space = [-3.0, 1.0]
    space_cat = [-2.0, 1.0]
    num = 100

    sm.set_training_values(xt, yt)
    sm.train()
    
    log_theta_ini = np.log10(sm._surrogate.optimal_theta).ravel().astype(float)
    print(log_theta_ini)
    print(sm._surrogate._reduced_likelihood_function(log_theta_ini)[0])

    # Récupération des hyperparamètres optimaux (MLE)
    theta_opt = sm._surrogate.optimal_theta.copy()
    log_theta_ini = np.log10(theta_opt).ravel().astype(float)

    x1_line = np.linspace(space[0], space[1], num)
    y_raw = []

    print(f"Évaluation du profil de vraisemblance pour l'axe {idx1}...")
    
    # On fait varier theta_idx1 tout en maintenant les autres STRICTEMENT à leur valeur optimale
    for val in x1_line:
        theta_test = theta_opt.copy()
        theta_test[idx1] = 10**val
        
        try:
            # On utilise la fonction de vraisemblance directe du modèle entraîné
            res = sm._surrogate._reduced_likelihood_function(theta_test)[0]
            # Si SMT renvoie une valeur aberrante ou -inf, on la marque comme NaN
            if np.isinf(res) or res < -1e10:
                y_raw.append(np.nan)
            else:
                y_raw.append(float(res))
        except:
            y_raw.append(np.nan)
        
    y = np.array(y_raw)

    # Nettoyage des NaN pour le tracé graphique
    if np.all(np.isnan(y)):
        print(f"❌ SMT renvoie -inf sur tout l'intervalle pour l'axe {idx1}.")
        print("Cela signifie que la matrice devient numériquement singulière dès qu'on s'éloigne de l'optimum.")
        # On crée une ligne artificielle pour éviter le crash du plot
        y_clean = np.zeros_like(x1_line)
    else:
        # On remplace les échecs numériques par une valeur plancher pour voir le relief
        valeur_plancher = np.nanmin(y) - 10.0
        y_clean = np.where(np.isnan(y), valeur_plancher, y)

    # Tracé du graphique
    plt.figure(figsize=(8, 5))
    plt.plot(x1_line, y_clean, label="Log-Likelihood réduite", color="#1f77b4", lw=2)
    plt.axvline(log_theta_ini[idx1], color='r', linestyle='--', label=f'Optimum Cobyla : {log_theta_ini[idx1]:.3f}')
    
    plt.title(f"Profil de la Log-Likelihood - Axe {idx1}")
    plt.xlabel(f"log10(theta_{idx1})")
    plt.ylabel("Reduced Log-Likelihood")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.show()
    # if idx2 :
    #     if(idx1 == 5 or idx1 == 6) : 
    #         x1_line = np.linspace(space_cat[0], space_cat[1], num) 
    #     else : np.linspace(space[0], space[1], num)
    #     if(idx2 == 5 or idx2 == 6) : 
    #         x2_line = np.linspace(space_cat[0], space_cat[1], num) 
    #     else : np.linspace(space[0], space[1], num)
    
    #     X1, X2 = np.meshgrid(x1_line, x2_line)
    #     x1_flat = X1.ravel()
    #     x2_flat = X2.ravel()

    #     #création de l'espace 2D
    #     columns = []
    #     for i in range(7):
    #         if i == idx1:
    #             columns.append(x1_flat.reshape(-1, 1))
    #         elif i == idx2:
    #             columns.append(x2_flat.reshape(-1, 1))
    #         else :
    #             columns.append(np.full(len(x1_flat), log_theta_ini[i]).reshape(-1, 1))
        
    #     xt_surface = np.concatenate(columns, axis=1).astype(float)
        
    #     y_flat = sm._surrogate._reduced_likelihood_function(xt_surface)[0]
    #     Y = y_flat.reshape(X1.shape)

    #     #construction des espaces 1D pour voir l'influence de chaque variable

    #     columns_x1 = []
    #     columns_x2 = []

    #     for i in range(7):
    #         if i == idx1:
    #             columns_x1.append(x1_line.reshape(-1, 1))
    #             columns_x2.append(np.full(num, log_theta_ini[i]).reshape(-1, 1))
    #         elif i == idx2:
    #             columns_x1.append(np.full(num, log_theta_ini[i]).reshape(-1, 1))
    #             columns_x2.append(x2_line.reshape(-1, 1))
    #         else :
    #             columns_x1.append(np.full(num, log_theta_ini[i]).reshape(-1, 1))
    #             columns_x2.append(np.full(num, log_theta_ini[i]).reshape(-1, 1))


    #     y1 = sm._surrogate._reduced_likelihood_function(np.concatenate(columns_x1, axis=1))[0]
    #     y2 = sm._surrogate._reduced_likelihood_function(np.concatenate(columns_x2, axis=1))[0]

    #     fig = plt.subplots(figsize=(10, 8))
    #     ax0 = plt.subplot(2, 2, (1, 2), projection='3d') # Surface en haut
    #     ax1 = plt.subplot(2, 2, 3)                       # Profil 1D de idx1
    #     ax2 = plt.subplot(2, 2, 4)                       # Profil 1D de idx2

    #     ax0.plot_surface(X1, X2, Y, cmap=cm.coolwarm, linewidth=0, antialiased=False)
    #     ax0.set_title(f"Log-Likelihood Surface (Axes {idx1} & {idx2})")
        
    #     ax1.plot(x1_line, y1)
    #     ax1.axvline(log_theta_ini[idx1], color='r', linestyle='--', label='MLE')
    #     ax1.set_title(f"Profile Axis {idx1}")
    #     ax1.legend()

    #     ax2.plot(x2_line, y2)
    #     ax2.axvline(log_theta_ini[idx2], color='r', linestyle='--', label='MLE')
    #     ax2.set_title(f"Profile Axis {idx2}")
    #     ax2.legend()

    #     plt.tight_layout()
    #     plt.show()


    # else : 
    #     if(idx1 == 5 or idx1 == 6) : 
    #         x1_line = np.linspace(space_cat[0], space_cat[1], num) 
    #     else :
    #         x1_line = np.linspace(space[0], space[1], num)

    #     columns = []
    #     for i in range(7):
    #         if i == idx1:
    #             columns.append(x1_line.reshape(-1, 1))
    #         else :
    #             columns.append(np.full(num, log_theta_ini[i]).reshape(-1, 1))

    #     x = np.concatenate(columns, axis=1).astype(float)

    #     y = [sm._surrogate._reduced_likelihood_function(row)[0] for row in x]
    #     y_max = np.max(y)
    #     # On élimine tout ce qui est plus bas que (Max - 500) pour éviter que l'axe Y n'explose
    #     y_clean = np.clip(y, y_max - 500.0, y_max)

    #     print(y)

    #     plt.figure(figsize=(7, 5))
    #     plt.plot(x1_line, y)
    #     plt.axvline(log_theta_ini[idx1], color='r', linestyle='--', label='MLE (Cobyla)')
    #     plt.title(f"Log-Likelihood Profile for Axis {idx1}")
    #     plt.xlabel(f"log10(theta_{idx1})")
    #     plt.ylabel("Reduced Log-Likelihood")
    #     plt.legend()
    #     plt.show()




class Var:
    def __init__(self, name: Literal['B','runner_thickness','N_fins','fin_width','fin_spacing','fin_material','electrode_material'], type:Literal['float', 'int', 'cat'], interval):
        self.name=name
        self.interval=interval
        self.type=type

    def space(self, n=100):
        match self.type:
            case "float":
                return np.linspace(self.interval[0], self.interval[1], n)
            case "int":
                return np.arange(self.interval[0], self.interval[1]+1)
            case "cat":
                return self.interval
            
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
    runner_thickness : Var = Var("Lx", "float", [0.01, 0.02])
    N_fins : Var = Var("N_fins", "int", [1,15])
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

            var = self.value[0] if isinstance(self.value, list) else self.value
            return np.full(n, self.value)
        else : 
            return self.variable.space(n)

    
@dataclass
class State():
    space : Space
    B : VarState = None
    runner_thickness : VarState = None
    N_fins : VarState = None
    fin_width : VarState = None
    fin_spacing : VarState = None
    fin_material : VarState = None
    electrode_material : VarState = None

    def __post_init__(self):
        if self.B is None: 
            self.B = VarState(self.space.B)
        if self.runner_thickness is None: 
            self.runner_thickness = VarState(self.space.runner_thickness)
        if self.N_fins is None: 
            self.N_fins = VarState(self.space.N_fins)
        if self.fin_width is None: 
            self.fin_width = VarState(self.space.fin_width)
        if self.fin_spacing is None: 
            self.fin_spacing = VarState(self.space.fin_spacing)
        if self.fin_material is None: 
            self.fin_material = VarState(self.space.fin_material)
        if self.electrode_material is None: 
            self.electrode_material = VarState(self.space.electrode_material)


    def set_to_values(self, arr : np.array = None):
        it = 0
        for key, obj in self.__dict__.items():
            if key != "space":
                obj.axis = 0
                if arr:
                    obj.values = arr[it]
                elif not obj.value:
                    obj.set_random()
                it += 1

    #construit un tableau de donnée du format des entrées du modèle
    def argument(self, n, attribute1, attribute2=None):
        self.set_to_values()

        att1 = getattr(self, attribute1)
        att1.axis = 1

        n1 = (att1.variable.interval[1] - att1.variable.interval[0] + 1) if attribute1 == "N_fins" else n 
        x1_line = att1.variable.space(n1)

    
        ordered_keys = [
            "B", 
            "runner_thickness", 
            "N_fins", 
            "fin_width", 
            "fin_spacing", 
            "fin_material", 
            "electrode_material"
        ]

        #pour un seul axe
        if not attribute2:
            columns = []
            for key in ordered_keys:
                obj = getattr(self, key)

                columns.append(obj.build_arr(n1).reshape(-1, 1))
            return np.concatenate(columns, axis=1).astype(float)
        
        else :
            att2 = getattr(self, attribute2)
            att2.axis = 1

            # x1_line = att1.space(n)
            # x2_line = att2.space(n)

            n2 = (att2.variable.interval[1] - att2.variable.interval[0] + 1) if attribute2 == "N_fins" else n
            x2_line = att2.variable.space(n2)

            X1, X2 = np.meshgrid(x1_line, x2_line)
            x1_flat = X1.ravel()
            x2_flat = X2.ravel()

            n_surface = len(x1_flat)

            columns = []
            for key in ordered_keys:
                if key == attribute1:
                    columns.append(x1_flat.reshape(-1, 1))
                elif key == attribute2:
                    columns.append(x2_flat.reshape(-1, 1))
                else:
                    obj = getattr(self, key)
                    columns.append(obj.build_arr(n_surface).reshape(-1, 1))
                xt_surface = np.concatenate(columns, axis=1).astype(float)

            return X1, X2, xt_surface
   



B = Var("B","float", [-0.01, 0.01])
runner_thickness = Var("Lx", "float", [0.01, 0.02])
N_fins = Var("N_fins", "int", [1,15])
fin_width = Var("fin_width", "float", [0.0005, 0.005])
fin_spacing = Var("fin_spacing", "float", [0.001, 0.010])
fin_material = Var("fin_material", "cat", ["copper", "tungsten", "steel"])
electrode_material = Var("electrode_material", "cat", ["copper", "tungsten", "steel"])



space = Space(B, runner_thickness, N_fins, fin_width, fin_spacing, fin_material, electrode_material)


design_space = DesignSpace(
    [
    FloatVariable(B.interval[0], B.interval[1]),#B
    FloatVariable(runner_thickness.interval[0], runner_thickness.interval[1]),#fin_thickness (absisse du début du runner)
    IntegerVariable(N_fins.interval[0], N_fins.interval[1]),#N_fin
    FloatVariable(fin_width.interval[0], fin_width.interval[1]),#fin_width (m)
    FloatVariable(fin_spacing.interval[0], fin_spacing.interval[1]),#fin_spacing (m)
    CategoricalVariable(fin_material.interval),#fin_material
    CategoricalVariable(electrode_material.interval),#electode_material
    ]
)

def build_dataset(input, output, size=None):
    x_df = pd.read_csv(input, sep=",")
    y_df = pd.read_csv(output, sep=",")

    x_df = x_df.replace({
        "fin_material":material,
        "electrode_material":material
    })

    y_df = y_df.replace({
        "fin_material":material,
        "electrode_material":material
    })

    xt = x_df[["B", "runner_thickness", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material"]].to_numpy().astype(float)
    yt = y_df["arc_voltage"].to_numpy().astype(float)

    if(size and size<len(xt)):
        indexes = np.random.choice(len(xt), size=size, replace=False)
        xt = xt[indexes]
        yt = yt[indexes]

    return xt, yt



def parse_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",type=str, choices=['train', 'mcmc', 'likelihood', 'threed','predict','verify', 'influence'])
    parser.add_argument("--tinput", type=str)
    parser.add_argument("--toutput", type=str)
    parser.add_argument("--vinput", type=str)
    parser.add_argument("--voutput", type=str)
    parser.add_argument("--prediction_file", type=str)
    parser.add_argument("--model", type=str)
    parser.add_argument("--model2", type=str)
    parser.add_argument("--axis", type=str, choices=["B", "fin_thickness", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material"])
    parser.add_argument("--bxis", type=str, choices=["B", "fin_thickness", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material"])
    args, _ = parser.parse_known_args()
    return args


if __name__=="__main__":
    args = parse_arg()
    mode = args.mode
    tinput = args.tinput
    vinput = args.vinput
    toutput = args.toutput
    voutput = args.voutput
    model = args.model
    axis = args.axis
    bxis = args.bxis


    if mode == "train":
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
        
        xt, yt = build_dataset(tinput, toutput)
        

        print("--- Diagnostic SMT ---")
        print("Forme de xt :", xt.shape)
        print("Type global de xt (dtype) :", xt.dtype)
        print("Première ligne de xt :", xt[0])
        print("Types des éléments de la première ligne :", [type(x) for x in xt[0]])

        sm.set_training_values(xt, yt)
        sm.train()

        with open(model, "wb") as file:
            pickle.dump(sm, file)

        print(f"Model saved in {model}")

        space = Space()
        state = State(space)
        n = 100

        fig, ax = plt.subplots(2, 3, figsize=(18,9), constrained_layout=True, sharey=True)

        ax[0,0].set_xlabel("magnetic field")
        ax[0,0].plot(B.space(n), sm.predict_values(state.argument(n, "B")))
        #ax[0,0].plot(B.space(len(yt)), yt, "o")

        ax[1,0].set_xlabel("runner thickness")
        ax[1,0].plot(runner_thickness.space(n), sm.predict_values(state.argument(n, "runner_thickness")))
        #ax[1,0].plot(runner_thickness.space(), yt, "o")
        
        ax[0,1].set_xlabel("number of fin")
        ax[0,1].plot(N_fins.space(n), sm.predict_values(state.argument(N_fins.interval[1]-N_fins.interval[0]+1, "N_fins")), "o")
        #ax[1,1].plot(N_fins.space(), yt, "o")

        ax[1,1].set_xlabel("width of the fins")
        ax[1,1].plot(fin_width.space(n), sm.predict_values(state.argument(n, "fin_width")))
        #ax[1,2].plot(fin_width.space(), yt, "o")
        
        ax[1,2].set_xlabel("spacing between the fins")
        ax[1,2].plot(fin_spacing.space(n), sm.predict_values(state.argument(n, "fin_spacing")))
        #ax[2,2].plot(fin_spacing.space(), yt, "o")

        

        plt.tight_layout()
        plt.show()

    elif mode == "mcmc":


        lengths = [5, 10, 15, 20, 25, 30, 35, 40]
        sm_losses_mean = np.zeros(len(lengths))
        sm_mcmc_losses_mean = np.zeros(len(lengths))
        sm_losses_s = np.zeros(len(lengths))
        sm_mcmc_losses_s = np.zeros(len(lengths))

        #tableaux pour les 10 itérations dont on prendra la moyenne
        nmb_its = 10 
        sm_losses_mean_its = np.zeros(len(lengths))
        sm_mcmc_losses_mean_its = np.zeros(len(lengths))
        sm_losses_s_its = np.zeros(len(lengths))
        sm_mcmc_losses_s_its = np.zeros(len(lengths))

        for idx, l in enumerate(lengths): #on va calculer la MSE pour chaque taille de set
            for it in range(nmb_its): #pour avoir des valeurs plus représentatives on prend
                xt, yt = build_dataset(tinput, toutput, l)
                xv, yv = build_dataset(vinput, voutput)

                sm_classical = MixedIntegerKrigingModel(
                    surrogate=KRG(
                        design_space=design_space,
                        categorical_kernel=MixIntKernelType.GOWER,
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
                    theta_fixe = 10**log_safe

                    sm_mcmc._surrogate.optimal_theta = theta_fixe

                    sm_mcmc._surrogate._new_train()

                    sm_mcmc_predictions += sm_mcmc.predict_values(xv)
                
                sm_mcmc_predictions /= len(log_values)

                print(f"---------------------{MSE(sm_predictions, yv)}---------------------")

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
        axs[0].set_title("comparaison of the MSE with a single sample")
        axs[0].plot(lengths, sm_losses_mean, "o")
        axs[0].plot(lengths, sm_mcmc_losses_mean, "o")
        axs[0].legend(["classical model", "mcmc model"])

        axs[1].set_title("comparaison of the MSE over 10 samples")
        axs[1].plot(lengths, sm_losses_mean_its, "o")
        axs[1].plot(lengths, sm_mcmc_losses_mean_its, "o")
        axs[1].legend(["classical model", "mcmc model"])

        plt.show()

    elif mode == "likelihood":

        lengths = [5, 10, 15, 20, 25, 30, 35, 40]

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
        
        xt, yt = build_dataset(tinput, toutput, 10)

        plot_likelihood(sm, xt, yt, 1)

    
    elif mode == "threed":

        space = Space()
        state = State(space)

        with open(model, "rb") as file:
            sm = pickle.load(file)

        fig, ax = plt.subplots(2, 2, subplot_kw={"projection": "3d"})

        n = 100

        X1, X2, xt_surface = state.argument(n, "B", "fin_spacing")
        y_flat = sm.predict_values(xt_surface)

        Y = y_flat.reshape(X1.shape)

        surf = ax[0,0].plot_surface(X1, X2, Y, cmap=cm.coolwarm, linewidth=0, antialiased=False)

        plt.tight_layout()
        plt.show()
    
    elif mode == "verify":

        space = Space()
        state = State(space)

        with open(model, "rb") as file:
            sm = pickle.load(file)
    
        xt, yt = build_dataset(vinput, voutput)

        prediction = sm.predict_values(xt)

        #calcul de l'erreur

        print(f"MSE : {MSE(yt.ravel(), prediction.ravel())}")
        #affichage des prédictions et des points de vérification

        

        

        #A VOIR L'UTILITÉ SI ON VEUT PLOT LES VALEURS DE VÉRIFICATIONS CONTRE LES PRÉDICTIONS
        # fig, ax = plt.subplots(2, 3, figsize=(18,9), constrained_layout=True)
        # num = 100

        # ax[0,0].set_xlabel("magnetic field")
        # ax[0,0].plot(state.argument(num, "B")), sm.predict_values(state.argument(num, "B"))
        # ax[0,0].plot(state.argument(num, "B"), yt, "o")

        # ax[1,0].set_xlabel("runner thickness")
        # ax[1,0].plot(state.argument(num, "runner_thickness"), sm.predict_values(state.argument(num, "runner_thickness")))
        # ax[1,0].plot(state.argument(len(yt), "runner_thickness"), yt, "o")
        
        # ax[1,1].set_xlabel("number of fin")
        # ax[1,1].plot(state.argument(num, "N_fins"), sm.predict_values(state.argument(num, "N_fins")))
        # ax[1,1].plot(state.argument(len(yt), "N_fins"), yt, "o")

        # ax[1,2].set_xlabel("width of the fins")
        # ax[1,2].plot(state.argument(num, "fin_width"), sm.predict_values(state.argument(num, "fin_width")))
        # ax[1,2].plot(state.argument(len(yt), "fin_width"), yt, "o")
        
        # ax[2,1].set_xlabel("spacing between the fins")
        # ax[2,1].plot(state.argument(num, "fin_spacing"), sm.predict_values(state.argument(num, "fin_spacing")))
        # ax[2,1].plot(state.argument(len(yt), "fin_spacing"), yt, "o")
        
        # ax[2,1].set_xlabel("spacing between the fins")
        # ax[2,1].plot(state.argument(num, "fin_spacing"), sm.predict_values(state.argument(num, "fin_spacing")))
        # ax[2,1].plot(state.argument(len(yt), "fin_spacing"), yt, "o")

    elif mode == "predict":
        fig, ax = plt.subplots(2, 3, figsize=(22,12))


        with open(model, "rb") as file:
            sm = pickle.load(file)

        try : df = pd.read_csv(os.path.join(DIR, input))
        except FileNotFoundError : print(".csv not found")

        with open(os.path.join(DIR, voutput)) as file :
            colums_input = list(df.columns)

    elif mode == "influence":
        
        with open(model, "rb") as file:
            sm = pickle.load(file)

        df = pd.read_csv(input, nrwos=1)

        fig, ax = plt.subplots(2, 3, figsize=(18,9), constrained_layout=True)

        ax[0,0].set_xlabel("magnetic field")
        ax[0,0].plot(B.space(), sm.predict_values(B.space()))
        

        ax[1,0].set_xlabel("runner thickness")
        ax[1,0].plot(runner_thickness.space(), sm.predict_values(runner_thickness.space()))
        
        
        ax[1,1].set_xlabel("number of fin")
        ax[1,1].plot(N_fins.space(), sm.predict_values(N_fins.space()))
        

        ax[1,2].set_xlabel("width of the fins")
        ax[1,2].plot(fin_width.space(), sm.predict_values(fin_width.space()))
        
        
        ax[2,2].set_xlabel("spacing between the fins")
        ax[2,2].plot(fin_spacing.space(), sm.predict_values(fin_spacing.space()))
        