"""
Configuration centralisée pour les imports de bibliothèques externes.
Ajoute les chemins de smt_optim et gawain au sys.path.
"""

import sys
import os
import platform

# Chemins des bibliothèques externes
# smt_optim est dans src/smt_optim

_os_ = platform.system()

if _os_ =="Windows":
    SMT_OPTIM_PATH = r"/Users/eliocairoli/lib/smt-optim/src"
    # gawain est dans src/
    GAWAIN_PATH = r"C:\Users\theel\prog\lib\gawain\src"

    DIR = r'C:\Users\theel\prog\stagesafran\simu'
    PLOTS = r'C:\Users\theel\Desktop\plots'
    TABLES = r'C:\Users\theel\prog\stagesafran\simu\tables'
    GAWAIN_TMP = r'C:\Users\theel\prog\stagesafran\gawain_tmp'

elif _os_ == "Darwin":
    SMT_OPTIM_PATH = "/Users/eliocairoli/lib/smt-optim/src"
    # gawain est dans src/
    GAWAIN_PATH = "/Users/eliocairoli/lib/gawain/src"

    DIR = '/Users/eliocairoli/codes/stagesafran/simu'
    PLOTS = '/Users/eliocairoli/Desktop/plots'
    TABLES = '/Users/eliocairoli/codes/stagesafran/simu/tables'
    GAWAIN_TMP = '/Users/eliocairoli/codes/stagesafran/gawain_tmp'

# Ajouter les chemins au sys.path s'ils ne sont pas déjà présents
if SMT_OPTIM_PATH not in sys.path:
    sys.path.insert(0, SMT_OPTIM_PATH)

if GAWAIN_PATH not in sys.path:
    sys.path.insert(0, GAWAIN_PATH)

