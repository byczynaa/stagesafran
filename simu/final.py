import os
import argparse
import sys
import csv
import pandas as pd
import numpy as np

# Configuration centralisée pour les imports externes
import config

from surrogate9 import design_space, X_KEYS, material, Space, State
from tension import compute, plot

from concurrent.futures import ProcessPoolExecutor

DIR = "C:/Users/theel/prog/stagesafran/simu"
GAWAIN_TMP = "C:/Users/theel/prog/stagesafran/simu/gawain_tmp"

I_CONSTANT = 200  # Courant constant maintenu pour le batch

#def distance(p1, p2):
    

def pilot(name, run_name):
    try:
        df = pd.read_csv(name, dtype={'I': float, 'B': float})
    except FileNotFoundError:
        print(".csv not found please specify a valid file")
        return

    outname = name.replace("input", "output")

    if outname in os.listdir(DIR):
        an = input("File already exist, do you want to overwrite? [O]:yes, [N]:no")
        while an != 'O' and an != 'N':
            an = input("Not a valid option, type [O]:yes, [N]:no")
        if an == 'O':
            os.remove(os.path.join(DIR, outname))
        else:
            outname = "backup.csv"
            print("Un fichier backup vient d'être créé, pensez à le renommer.")

    with open(os.path.join(DIR, outname), mode='a', newline='') as file:
        columns_input = list(df.columns)
        columns_output = [
            "arc_voltage", "therm_voltage", "wall_temp_max", "wall_temp_mean", 
            "arc_velocity_mean", "arc_x_final", "thermal_gradient_max", 
            "energy_dissipated", "arc_quench_time_est", "fin_utilization", 
            "chamber_aspect_ratio", "n_fins_crossed", "arc_voltage_resistive", "wall_pressure_max"
        ]
        columns = columns_input + columns_output
        writer = csv.DictWriter(file, fieldnames=columns, delimiter=",")

        if file.tell() == 0:
            writer.writeheader()

        for i, row in df.iterrows():
            params = row.to_dict()
            out = compute(params, f"{run_name}_row{i}")
            writer.writerow(out)
            file.flush()

    #version 2 adaptée au parallélisme
def pilot2(df, run_name):
    rows_out = []
    df_reset = df.reset_index(drop=True)
    for i, row in df_reset.iterrows():
        params = row.to_dict()
        out = compute(params, f"{run_name}_row{i}")

        with open(f"sauvegarde_{run_name}.csv", "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(out.keys()))
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(out)
            f.flush()

        rows_out.append(out)

    return pd.DataFrame(rows_out)
        

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=['gen', 'genv', 'batch', 'anim'], default='anim')
    parser.add_argument("--filename", type=str, default="train_inputs9.csv")
    parser.add_argument("--run_name", type=str)
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    mode = args.mode
    filename = args.filename
    run_name = args.run_name

    if not os.path.isabs(filename):
        filename = os.path.join(DIR, filename)

    if mode == "batch":
        nb_workers = 14
        
        #chargement du fichier principal
        
        df = pd.read_csv(filename)

        
        chunk_size = int(np.ceil(len(df) / nb_workers))
        subs = [df.iloc[i:i + chunk_size].reset_index(drop=True) for i in range(0, len(df), chunk_size)] 
  
        run_names = [f"run_{i}" for i in range(nb_workers)]

        with ProcessPoolExecutor(max_workers=nb_workers) as executor:
            outputs = list(executor.map(pilot2, subs, run_names))

        df_final = pd.concat(outputs, ignore_index=True)
        filename_output = filename.replace("input", "output")
        df_final.to_csv(filename_output, index=False)

        

    if mode == "gen":
        # Génération d'échantillons valides selon les contraintes géométriques couplées
        xt_crude, is_var = design_space.sample_valid_x(5000)
        
        # Mapping explicite selon les nouveaux indices de X_KEYS :
        # 0:B, 1:Lx, 2:Ly, ws, 4:N_fins, 5:fin_width, 6:fin_spacing
        rt_sampled = xt_crude[:, 1]
        Lx_sampled = xt_crude[:, 2]
        Ly_sampled = xt_crude[:, 3]
        N_fins = xt_crude[:, 4]
        fin_width = xt_crude[:, 5]
        fin_spacing = xt_crude[:, 6]

        # Application simultanée des deux filtres de cohérence physique :
        # 1. Le encombrement vertical des ailettes par rapport à la hauteur Ly variable
        # 2. La cohérence du début du runner par rapport à la longueur Lx variable
        valid_geometry = (N_fins * fin_width + (N_fins - 1) * fin_spacing) < Ly_sampled
        valid_runner = rt_sampled < Lx_sampled
        
        valid_total = valid_geometry & valid_runner
        xt_filtered = xt_crude[valid_total]
        xt = xt_filtered[:100]

        df = pd.DataFrame(xt, columns=list(X_KEYS))
        size = len(xt)

        mat_map = {0.0: "copper", 1.0 : "steel", 2.0 : "tungsten"}
        df["fin_material"] = df["fin_material"].map(mat_map)
        df["electrode_material"] = df["electrode_material"].map(mat_map)
        df["N_fins"] = df["N_fins"].astype(int)

        # Ajout du paramètre de contrôle (courant) qui reste fixe
        df["I"] = np.full(size, I_CONSTANT)

        # Réorganisation pour correspondre au format d'entrée attendu par le solveur
        cols_output_format = ["I", "B", "Lx", "Ly", "runner_thickness", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material"]
        df = df[cols_output_format]

        df.to_csv(filename, index=False)
        print(f"Génération terminée : {size} échantillons valides enregistrés dans {filename}")

    if mode == "anim":
        if not run_name:
            run_name = "single_arc_sim"
        run_dir = os.path.join(GAWAIN_TMP, f"run_{run_name}")
        if os.path.isdir(run_dir):
            raise FileExistsError(f"Le run name '{run_name}' a déjà un dossier en cours.")
        
        h5filename = run_name + '.h5'
        h5_path = os.path.join(GAWAIN_TMP, h5filename + '.h5')
        if os.path.exists(h5_path):
            os.remove(h5_path)

        df = pd.read_csv(filename, nrows=1)
        params = df.iloc[0].to_dict()
        plot(params, h5filename)