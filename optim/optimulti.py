import sys

import numpy as np
import matplotlib.pyplot as plt
#from mpl_toolkits.mplot3d import proj2d

from smt import design_space as ds

from smt_optim import minimize
from smt_optim.benchmarks.registry import get_problem

#from smt_optim.utils.plot_2d import get_plot2d_data

SIMU = '/Users/eliocairoli/codes/stagesafran/simu'
sys.path.insert(0, SIMU)

from tension import compute

LX = 0.04
LY = 0.011
I = 200

keys = ("B" , "fin_thickness" , "N_fins" , "fin_width" , "fin_spacing" , "fin_material" , "electrode_material")
material = dict(zip((0, 1, 2), ["copper", "tungsten", "steel"]))

def objective_voltage(x : np.array):
    params = dict(zip(keys, x))
    params["I"]=I
    params["Lx"]=LX
    params["Ly"]=LY
    params["fin_material"] = material[params["fin_material"]]
    params["electrode_material"] = material[params["electrode_material"]]
    return -compute(params)["arc_voltage"]

def objective_temp(x : np.array):
    params = dict(zip(keys, x))
    params["I"]=I
    params["Lx"]=LX
    params["Ly"]=LY
    params["fin_material"] = material[params["fin_material"]]
    params["electrode_material"] = material[params["electrode_material"]]

    return -compute(params)["wall_temp_max"] 

def size_constraint(x : np.array):
    params = dict(zip(keys, x))
    return params["Ly"] - params["N_fins"]*params["fin_width"]



design_space = ds.DesignSpace(
    [
    ds.FloatVariable(-0.01, 0.01),#B
    ds.FloatVariable(0.01, 0.02),#fin_thickness (absisse du début du runner)
    ds.IntegerVariable(1, 15),#N_fin
    ds.FloatVariable(0.0005, 0.005),#fin_width (m)
    ds.FloatVariable(0.001, 0.01),#fin_spacing (m)
    ds.CategoricalVariable(["copper", "tungsten", "steel"]),#fin_material
    ds.CategoricalVariable(["copper", "tungsten", "steel"]),#electode_material
    ]
)

constraint = [
    {
        "fun": [size_constraint],
        "lower": 0.,
    }
]

state = minimize(
    [objective_voltage],
    design_space,
    constraints=constraint,
    max_iter=10,
    driver_kwargs={"seed": 0}
)

best_sample = state.get_best_sample()
print(f"La tension maximale est : {-best_sample.obj} V")