import numpy as np
import pandas as pd

from config import Mode, mode

if mode == Mode.csv : 
    from configuration import inputs, outputs
elif mode == Mode.func : 
    #ici remplacer 
    from function import function

#définition de la fonction pour aller chercher la nouvelle valeur calculée

def oracle(x):
    if mode == Mode.csv:

    elif mode == Mode.func: 
    #return np.zeros(len(x))