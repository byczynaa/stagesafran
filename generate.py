import numpy as np
import pandas as pd

# Fixer la graine pour la reproductibilité des données aléatoires
np.random.seed(42)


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


# Génération des 20 lignes pour l'entraînement et 20 pour la validation
df_train = generate_random_dataset(20)
df_val = generate_random_dataset(20)

# Sauvegarde des fichiers en utilisant la virgule comme séparateur pour inputs
df_train.to_csv("train_inputs.csv", index=False, sep=",")
df_val.to_csv("validation_inputs.csv", index=False, sep=",")

print("Fichiers 'train_inputs.csv' et 'validation_inputs.csv' générés avec succès !")