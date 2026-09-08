import os
import matplotlib.pyplot as plt

import numpy as np
import numpy.polynomial.polynomial as nppol
from smt.surrogate_models import KRG

from config import DIR, PLOTS

dimension  = (10,6)

#données
xt = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
yt = np.array([0.0, 1.0, 1.5, 0.9, 1.0])

num = 100
x = np.linspace(0.0, 4.0, num)

#régression linéaire

a, b = np.polyfit(xt, yt, 1)

def func_lin(x, a, b):
    return nppol.Polynomial([b, a])(x) 

y_lin = func_lin(x, a, b)

fig_lin, axs_lin = plt.subplots(1, figsize=dimension )

axs_lin.plot(xt, yt, "o")
axs_lin.plot(x, y_lin)

axs_lin.set_xlabel("x", fontsize="x-large")
axs_lin.set_ylabel("y (prédiction)", fontsize="x-large")

axs_lin.legend(
    ["Points d'entraînement", "Modèle"],
    fontsize="x-large"
)

axs_lin.set_title("Modèle linéaire", fontsize="x-large")

#régression polynomiale

ap, bp, cp, dp, ep = np.polyfit(xt, yt, 4)

def func_pol(x, ap, bp, cp, dp, ep):
    return nppol.Polynomial([ep, dp, cp, bp, ap])(x)

y_pol = func_pol(x, ap, bp, cp, dp, ep)

fig_pol, axs_pol = plt.subplots(1, figsize=dimension )

axs_pol.plot(xt, yt, "o")
axs_pol.plot(x, y_pol)

axs_pol.set_xlabel("x", fontsize="x-large")
axs_pol.set_ylabel("y (prédiction)", fontsize="x-large")

axs_pol.set_title("Modèle polynomial", fontsize="x-large")


sm = KRG(theta0=[1e-2])
sm.set_training_values(xt, yt)
sm.train()


y = sm.predict_values(x)
s2 = sm.predict_variances(x)

fig, axs = plt.subplots(1, figsize=dimension )

axs.plot(xt, yt, "o")
axs.plot(x, y)
axs.fill_between(
    np.ravel(x), 
    np.ravel(y - 1.96 * np.sqrt(s2)), 
    np.ravel(y + 1.96 * np.sqrt(s2)),
    color="lightgrey",
    label="intervalle de confiance à 95%",
)

axs.set_xlabel("x", fontsize="x-large")
axs.set_ylabel("y (prédiction)", fontsize="x-large")

axs.set_title("Modèle gaussien", fontsize="x-large")
axs.legend()

fig_lin.savefig(os.path.join(PLOTS, "examples/lin.svg"), format="svg")
fig_pol.savefig(os.path.join(PLOTS, "examples/pol.svg"), format="svg")
fig.savefig(os.path.join(PLOTS, "examples/gauss.svg"), format="svg")

plt.legend()
plt.show()