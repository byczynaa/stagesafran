import os
import argparse
import sys

import pandas as pd
import csv

import numpy as np

from tensionbis import arc_voltage
from tensionbis import plot

DIR = "/Users/eliocairoli/codes/stagesafran"
GAWAIN_TMP = "/Users/eliocairoli/codes/stagesafran/gawain_tmp"
# def load_dataset(filename):
#     params = []
#     try:
#         with pd.read_csv(filename) as df:
#             for i, row in df.iterrows():
#                 params[i] = {
#                     "I": row["I"], 
#                     "B": row["B"], 
#                     "Lx":row["Lx"], 
#                     "Ly":row["Ly"], 
#                     "N_fins":row["N_fins"], 
#                     "fin_width":row["fin_width"], 
#                     "fin_height":row["fin_height"], 
#                     "fin_spacing":row["fin_spacing"], 
#                     "fin_material":row['fin_material'], 
#                     "electrode_material":row['electrode_material']
#                     }
                
#     except FileNotFoundError:
#         print(".csv file not found")

#     return params

def load_dataset(df):
    params = []
    for i, row in df.iterrows():
        params.append({
            "I": row["I"], 
            "B": row["B"], 
            "Lx":row["Lx"], 
            "Ly":row["Ly"], 
            "N_fins":row["N_fins"], 
            "fin_width":row["fin_width"], 
            "fin_height":row["fin_height"], 
            "fin_spacing":row["fin_spacing"], 
            "fin_material":row['fin_material'], 
            "electrode_material":row['electrode_material']
            })
    return params


def build_dataset(params):
    output = []
    for i in params : 
        output.append(arc_voltage(i))
    
    df = pd.DataFrame(output)

    return df

    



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
        os.chdir("/Users/eliocairoli/codes/stagesafran")
        for file in os.listdir("/Users/eliocairoli/codes/stagesafran/gawain_tmp"):
            try: os.remove(file)
            except FileNotFoundError: print("No files were found in this directory")

        os.chdir("/Users/eliocairoli/codes/stagesafran")
        if not filename:
            print("Erreur: --filename est requis en mode batch.")
            sys.exit(1)
        try:
            df_in = pd.read_csv(filename)
        except FileNotFoundError:
            print(f"Erreur: fichier CSV introuvable: {filename}")
            sys.exit(1)


        params = load_dataset(df_in)
        df_out = build_dataset(params)
        filename = filename.replace("in", "out")
        df_out.to_csv(filename, index='False', sep=';', encoding='utf-8')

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

        
        

