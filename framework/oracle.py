import numpy as np
import pandas as pd

from config import Mode, mode

if mode == Mode.csv : 
    from config import inputs, outputs
elif mode == Mode.func : 
    #ici remplacer 
    from function import function

#définition de la fonction pour aller chercher la nouvelle valeur calculée

def oracle(x, file_input, file_output):
    if mode == Mode.csv:
        try : 
            dataset = pd.read_csv(file_output)
        except :
            raise FileNot
        input = dataset.to_dict()
        

    elif mode == Mode.func: 
        return function(x)