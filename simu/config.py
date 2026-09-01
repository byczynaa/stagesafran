"""
Configuration centralisée pour les imports de bibliothèques externes.
Ajoute les chemins de smt_optim et gawain au sys.path.
"""

import sys
import os

# Chemins des bibliothèques externes
# smt_optim est dans src/smt_optim
SMT_OPTIM_PATH = "/Users/eliocairoli/lib/smt-optim/src"
# gawain est dans src/
GAWAIN_PATH = "/Users/eliocairoli/codes/gawain/src"

# Ajouter les chemins au sys.path s'ils ne sont pas déjà présents
if SMT_OPTIM_PATH not in sys.path:
    sys.path.insert(0, SMT_OPTIM_PATH)

if GAWAIN_PATH not in sys.path:
    sys.path.insert(0, GAWAIN_PATH)

DIR = '/Users/eliocairoli/codes/stagesafran/simu'
PLOTS = '/Users/eliocairoli/Desktop/plots/XIA'
TABLES = '/Users/eliocairoli/codes/stagesafran/simu/tables'
GAWAIN_TMP = "/Users/eliocairoli/codes/stagesafran/gawain_tmp"