import os
import pandas as pd

import matplotlib.pyplot as plt
import numpy as np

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

design_space = DesignSpace(
    [
    IntegerVariable(1,15),#nombre d'ailettes
    FloatVariable(0.001,0.010),#distance entre deux ailettes (m)
    FloatVariable(0.0005,0.005),#épaisseur des ailettes (m)
    CategoricalVariable(["copper", "tungsten", "steel"]),#matériaux des ailettes
    FloatVariable(-0.01, 0.01),#champs magnétique externe (T)    
    FloatVariable(0.01, 0.02),#taille du runner
    CategoricalVariable(["copper", "tungsten", "steel"]),#matière des électrodes
    ]
)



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

x_df = pd.read_csv("inputs.csv")
y_df = pd.read_csv("outputs.csv")

x = x_df.to_dict()
y = y_df.to_dict()

print(x)
print(y)

# sm.set_training_values(xt, yt)
# sm.train()