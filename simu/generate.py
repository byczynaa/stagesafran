import os
import numpy as np
import pandas as pd


import smt.design_space as ds
from smt.sampling_methods import LHS

os.chdir("/Users/eliocairoli/codes/stagesafran/simu")


I = 200

# Espace de recherche 9D avec Lx et Ly
X_KEYS = ["B", "runner_thickness", "N_fins", "fin_width", "fin_spacing", 
    "fin_material", "electrode_material", "Lx", "Ly"]

pos_keys = {"B":0, "runner_thickness":1, "N_fins":2, "fin_width":3, "fin_spacing":4, "fin_material":5, "electrode_material":6, "Lx":7, "Ly":8}

material = dict(zip((0, 1, 2), ["copper", "tungsten", "steel"]))
material_reverse = {"copper": 0, "tungsten": 1, "steel": 2}

csv_keys = ["I"] + X_KEYS

# Fixer la graine pour la reproductibilité des données aléatoires
np.random.seed(42)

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
        ds.FloatVariable(0.005, 0.05),      # 7: Lx [m]
        ds.FloatVariable(0.005, 0.05),        # 8: Ly [m]
    ]
)

def generate_random_dataset(num_rows):
    data = {
        "I": np.full(num_rows, 200.0),  # Fixé à 200 A
        "B": np.round(
            np.random.uniform(-0.01, 1.0, num_rows), 4
        ),  # Champ magnétique (T)
        "Lx": np.full(num_rows, 0.040),  # Fixé à 40 mm
        "Ly": np.full(num_rows, 0.011),  # Fixé à 11 mm
        "runner_thickness": np.round(
            np.random.uniform(0.010, 0.025, num_rows), 4
        ),  # Position x de départ
        "N_fins": np.random.randint(
            1, 16, num_rows
        ),  # Nombre d'ailettes (1 à 15)
        "fin_width": np.round(
            np.random.uniform(0.0005, 0.005, num_rows), 5
        ),  # Épaisseur des ailettes (m)
        "fin_spacing": np.round(
            np.random.uniform(0.001, 0.010, num_rows), 5
        ),  # Distance entre ailettes (m)
        "fin_material": np.random.choice(
            ["copper", "tungsten", "steel"], num_rows
        ),
        "electrode_material": np.random.choice(
            ["copper", "tungsten", "steel"], num_rows
        ),
    }
    return pd.DataFrame(data)

def generate_lhs_data(num_rows):
    x_lhs, is_acting = design_space.sample_valid_x(10)
    
    x = []
    for el in x_lhs:
        el = list(el)

        el[pos_keys["electrode_material"]] =  str(material[int(el[pos_keys["electrode_material"]])])
        el[pos_keys["fin_material"]] =  str(material[int(el[pos_keys["fin_material"]])])
    
        x.append(el)

    return x

I = 200

def build_csv(x : np.array, name):

    df = pd.DataFrame(x, columns=X_KEYS)
    df.to_csv(name, index=False, sep=",")
    

    df = pd.read_csv(name)
    df.insert(loc=0, column="I", value=200)
    df.to_csv(name, index=False)

def genv(filename, n):
    df = pd.read_csv(filename)

    for idx, row in df.iterrows():
        print(row)

    xt_crude, _ = design_space.sample_valid_x(1000)

    rt_sampled = xt_crude[:, 1]
    Lx_sampled = xt_crude[:, 2]
    Ly_sampled = xt_crude[:, 3]
    N_fins = xt_crude[:, 4]
    fin_width = xt_crude[:, 5]
    fin_spacing = xt_crude[:, 6]

    mask_x = (N_fins)
    valid_geometry = (N_fins * fin_width + (N_fins - 1) * fin_spacing) < Ly_sampled
    valid_runner = rt_sampled < Lx_sampled
        
    valid_total = valid_geometry & valid_runner
    xt_filtered = xt_crude[valid_total]
    xt = xt_filtered[:100]

genv("inputs.csv")