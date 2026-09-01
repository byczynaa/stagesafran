import os
import argparse
import sys
import logging

# Configuration centralisée pour les imports externes
import config

import pandas as pd
import csv

import numpy as np

from smt.sampling_methods import LHS

from surrogate9 import design_space
from surrogate9 import Var, Space


from tension import compute
from tension import plot, plot_geometry

DIR = "/Users/eliocairoli/codes/stagesafran/simu"
TABLES = '/Users/eliocairoli/codes/stagesafran/simu/tables'
GAWAIN_TMP = "/Users/eliocairoli/codes/stagesafran/simu/gawain_tmp"

I = 200
LX = 0.04
LY = 0.011


def pilot(name):
    try: df = pd.read_csv(name, dtype={'I':float, 'B':float})
    except FileNotFoundError: print(".csv not found please specify a valid file")

    outname = name.replace("input", "output")

    if outname in os.listdir(DIR):
        an = input("File already exist, do you want to overwrite? [O]:yes, [N]:no")
        while(an!='O' and an!='N'):
            an = input("Not a valid option, type [O]:yes, [N]:no")

        if an=='O':
            os.remove(os.path.join(DIR, outname))
        else:
            outname = "backup.csv"
            print("Un fichier backup vient d'être créé, pensez à le renommer.")

    with open(os.path.join(DIR, outname), mode='a', newline='') as file:
        
        columns_input = list(df.columns)
        columns_output = ["arc_voltage", "therm_voltage", "wall_temp_max", "wall_temp_mean", "arc_velocity_mean", "arc_x_final", "thermal_gradient_max", "energy_dissipated", "arc_quench_time_est", "fin_utilization", "chamber_aspect_ratio", "n_fins_crossed", "arc_voltage_resistive", "wall_pressure_max"]
        columns = columns_input + columns_output
        writer = csv.DictWriter(file, fieldnames=columns, delimiter=",")

        if file.tell() == 0:
            writer.writeheader()

        for i, row in df.iterrows():
            
            params = row.to_dict()
            out =  compute(params)
            writer.writerow(out)
            file.flush()
    

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=['gen', 'batch', 'anim', 'geometry'], default='anim') #flag --mode : 0 -> afficher les stats d'un dataset, : 1 -> montrer l'animation 
    parser.add_argument("--filename", type=str, default="doe_lhs_inputs.csv")
    parser.add_argument("--out", type=str, default="arc_dataset_single.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nx", type=int, default=80)
    parser.add_argument("--ny", type=int, default=40)
    parser.add_argument("--size", type=int, default=50)
    args, _ = parser.parse_known_args()
    return args

if __name__ == "__main__":

    args = parse_args()
    mode = args.mode
    filename = args.filename
    nx = args.nx
    ny = args.ny

    if mode == "gen":
        
        xt_crude, is_var = design_space.sample_valid_x(1000)
        print(xt_crude)

        # Mappage explicite des colonnes de xt_crude pour éviter les erreurs d'indice
        # "B", "runner_thickness", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material"
        N_fins = xt_crude[:, 2]
        fin_width = xt_crude[:, 3]
        fin_spacing = xt_crude[:, 4]

        # Application de la contrainte géométrique réelle (avec les espacements des ailettes)
        # Formule : N_fins * fin_width + (N_fins - 1) * fin_spacing < LY
        valid = (N_fins * fin_width + (N_fins - 1) * fin_spacing) < LY
        
        xt_filtered = xt_crude[valid]
        xt = xt_filtered[:50]

        df = pd.DataFrame(xt, columns=["B","runner_thickness","N_fins","fin_width","fin_spacing","fin_material","electrode_material"])
        
        size = len(xt)

        mat = {0.0 : "copper", 1.0 : "steel", 2.0 : "tungsten"}

        df["fin_material"] = df["fin_material"].map(mat)
        df["electrode_material"] = df["electrode_material"].map(mat)
        df["N_fins"] = df["N_fins"].astype(int)

        df["I"] = np.full(size, I)
        df["Lx"] = np.full(size, LX)
        df["Ly"] = np.full(size, LY)

        cols = ["I", "B", "Lx", "Ly", "runner_thickness", "N_fins", "fin_width", "fin_spacing", "fin_material", "electrode_material"]
        df = df[cols]

        df.to_csv(filename, index=False)
        


    if mode == "batch":
        for file in os.listdir(GAWAIN_TMP):
            file_path = os.path.join(GAWAIN_TMP, file)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    import shutil
                    shutil.rmtree(file_path)
            except (FileNotFoundError, PermissionError) as e:
                print(f"Impossible de supprimer {file}: {e}")
        if not filename:
            print("Erreur: --filename est requis en mode batch.")
            sys.exit(1)
        try:
            df_in = pd.read_csv(filename)
        except FileNotFoundError:
            print(f"Erreur: fichier CSV introuvable: {filename}")
            sys.exit(1)

        # VERSION OU TOUT LE CSV EST CRÉÉ D'UN COUP
        #
        # params = load_dataset(df_in)
        # df_out = build_dataset(params)
        # filename = filename.replace("in", "out")
        # df_out.to_csv(filename, index='False', sep=';', encoding='utf-8')
        pilot(filename)
        print("batch_mode")
    
    if mode == "anim":
        h5filename = 'single_arc_sim'
        h5filename_full = h5filename + '.h5'
        h5_path = os.path.join(GAWAIN_TMP, h5filename_full)
        try:
            os.remove(h5_path)
        except FileNotFoundError:
            print(".h5 file not found")
        except Exception as e:
            print(f"Erreur lors de la suppression du fichier HDF5: {e}")
        if not filename:
            print("Erreur: --filename est requis en mode anim.")
            sys.exit(1)

        try:
            df = pd.read_csv(filename, nrows=1)
        except FileNotFoundError:
            print(f"Erreur: fichier CSV introuvable: {filename}")
            sys.exit(1)

        params = df.iloc[0].to_dict()
        plot(params, h5filename)

    if mode == "geometry":
        h5filename = 'single_arc_sim'
        h5filename_full = h5filename + '.h5'
        h5_path = os.path.join(GAWAIN_TMP, h5filename_full)
        try:
            os.remove(h5_path)
        except FileNotFoundError:
            print(".h5 file not found")
        except Exception as e:
            print(f"Erreur lors de la suppression du fichier HDF5: {e}")
        if not filename:
            print("Erreur: --filename est requis en mode anim.")
            sys.exit(1)

        try:
            df = pd.read_csv(filename, nrows=1)
        except FileNotFoundError:
            print(f"Erreur: fichier CSV introuvable: {filename}")
            sys.exit(1)

        params = df.iloc[0].to_dict()
        plot_geometry(params, h5filename)