import os
import enum

from oracle import oracle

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

#mode de lecture :
#mode == csv => les nouveaux points sont directement ajoutés dans un fichier .csv
#mode == func => on a une fonction qui prend la configuration en paramètre
class Mode(enum.Enum):
    csv = 1
    func = 2

#seule ligne à changer
mode_value = Mode.csv

mode = Mode(mode_value)

#définition des paramètres fixes

I = 200

#définition du design space : nombre et type de variables, interval de chaque variable

design_space = ds.DesignSpace(
    [
        ds.FloatVariable(0.005, 0.05),     # 0: B [T]
        ds.FloatVariable(0.01, 0.02),      # 1: runner_thickness [m]
        ds.FloatVariable(0.005, 0.05),     # 7: Lx [m]
        ds.FloatVariable(0.005, 0.05),     # 8: Ly [m]
        ds.IntegerVariable(1, 10),         # 2: N_fins
        ds.FloatVariable(0.0005, 0.005),   # 3: fin_width [m]
        ds.FloatVariable(0.001, 0.01),     # 4: fin_spacing [m]
        ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 5: fin_material
        ds.CategoricalVariable(["copper", "tungsten", "steel"]), # 6: electrode_material
    ]
)


#définition des contraintes

PRESSURE_LIMIT = 3.2

