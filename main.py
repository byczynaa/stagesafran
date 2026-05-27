import os
import argparse
import sys
import logging

import pandas as pd
import csv

import numpy as np

from tensionbis import compute
from tensionbis import plot

DIR = "/Users/eliocairoli/codes/stagesafran"
TABLES = '/Users/eliocairoli/codes/stagesafran/tables'
GAWAIN_TMP = "/Users/eliocairoli/codes/stagesafran/gawain_tmp"


# ANCIENNE MÉTHODE AVEC LE CALCUL
# 
# def load_dataset(df):
#     params = []
#     for i, row in df.iterrows():
#         params.append({
#             "I": float(row["I"]), 
#             "B": float(row["B"]), 
#             "Lx":row["Lx"], 
#             "Ly":row["Ly"], 
#             "N_fins":row["N_fins"], 
#             "fin_width":row["fin_width"], 
#             "fin_height":row["fin_height"], 
#             "fin_spacing":row["fin_spacing"], 
#             "fin_material":row['fin_material'], 
#             "electrode_material":row['electrode_material']
#             })
#     return params


# def build_dataset(params):
#     outputs = []
#     for i in params : 
#         try: 
#             results = compute(i)
#             outputs.append()
#         except logging : outputs.append("Nan")
        
    
#     df = pd.DataFrame(outputs)

#     return df


def pilot(name):
    try: df = pd.read_csv(name, dtype={'I':float, 'B':float})
    except FileNotFoundError: print(".csv not found please specify a valid file")

    outname = name.replace("in", "out")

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
        columns_output = ["arc_voltage", "therm_voltage", "wall_temp_max", "wall_temp_mean", "arc_velocity_mean", "arc_x_final", "thermal_gradient_max", "energy_dissipated", "arc_quench_time_est", "fin_utilization", "chamber_aspect_ratio"]
        columns = columns_input + columns_output
        writer = csv.DictWriter(file, fieldnames=columns, delimiter=";")

        if file.tell() == 0:
            writer.writeheader()

        for i, row in df.iterrows():
            
            params = row.to_dict()
            out =  compute(params)
            writer.writerow(out)
            file.flush()
    

        

    



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=['batch', 'anim'], default='anim') #flag --mode : 0 -> afficher les stats d'un dataset, : 1 -> montrer l'animation 
    parser.add_argument("--filename", type=str, default="arc_dataset_single.csv")
    parser.add_argument("--out", type=str, default="arc_dataset_single.csv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nx", type=int, default=80)
    parser.add_argument("--ny", type=int, default=40)
    args, _ = parser.parse_known_args()
    return args

if __name__ == "__main__":

    args = parse_args()
    mode = args.mode
    filename = args.filename
    nx = args.nx
    ny = args.ny

    if mode == "batch":
        os.chdir(GAWAIN_TMP)
        for file in os.listdir(GAWAIN_TMP):
            try: os.remove(file)
            except FileNotFoundError: print("No files were found in this directory")

        os.chdir(DIR)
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

        
        

