import numpy as np
import pandas as pd
import pickle

# Charger le modèle entraîné
with open("model", "rb") as f:
    sm = pickle.load(f)

# Génération d'un grand ensemble de candidats (ex: 50 000 points aléatoires)
N_cand = 50000
B = np.random.uniform(-0.01, 0.01, N_cand)
runner_th = np.random.uniform(0.01, 0.02, N_cand)
Lx = np.random.uniform(0.015, 0.05, N_cand)
Ly = np.random.uniform(0.005, 0.05, N_cand)
N_fins = np.random.randint(1, 8, N_cand)
fin_width = np.random.uniform(0.0005, 0.005, N_cand)
fin_spacing = np.random.uniform(0.001, 0.010, N_cand)
fin_mat = np.random.randint(0, 3, N_cand)
elec_mat = np.random.randint(0, 3, N_cand)

# Application stricte de tes deux contraintes physiques
cond_lx = Lx >= runner_th
fins_span = N_fins * fin_width + (N_fins - 1) * fin_spacing
cond_ly = fins_span <= Ly

mask = cond_lx & cond_ly
candidates = np.column_stack([
    B[mask], runner_th[mask], Lx[mask], Ly[mask],
    N_fins[mask], fin_width[mask], fin_spacing[mask],
    fin_mat[mask], elec_mat[mask]
])

# Sélection itérative des 14 points à variance maximale
selected_points = []
pool = candidates.copy()

for _ in range(28):
    variances = sm.predict_variances(pool)
    best_idx = np.argmax(variances)
    selected_points.append(pool[best_idx])
    # Supprimer les candidats trop proches du point retenu pour éviter le regroupement
    dists = np.linalg.norm((pool - pool[best_idx]), axis=1)
    pool = pool[dists > 0.05]

cols = ["B", "runner_thickness", "Lx", "Ly", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material"]
df_next = pd.DataFrame(selected_points, columns=cols)
df_next.to_csv("next_28_points.csv", index=False)