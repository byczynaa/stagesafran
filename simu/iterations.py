from cProfile import label
import os
import numpy as np
import matplotlib.pyplot as plt


from smt.surrogate_models import KRG
from smt.sampling_methods import LHS

from surrogate9 import PLOTS

def function(x):
    return x*np.sin(x)

num = 4
xt = np.array([1.2, 1.7, 2.8, 3.6])
yt = function(xt)

sm = KRG(theta0=[1e-2])
sm.set_training_values(xt,yt)
sm.train()

x = np.linspace(0.0, 4.0, 100)
y = sm.predict_values(x)
s2 = sm.predict_variances(x)

fig, axs = plt.subplots(1)

axs.plot(xt, yt, "o")
axs.plot(x, y)
axs.fill_between(
    np.ravel(x),
    np.ravel(y - 1.96 * np.sqrt(s2)),
    np.ravel(y + 1.96 * np.sqrt(s2)),
    color="lightblue",
)

axs.set_xlabel(r"$x$", fontsize="large")
axs.set_ylabel(r"$y$", fontsize="large")
axs.legend(
    [r"$Donn\acute{e}es~d'entrainement$", r"$Pr\acute{e}diction$", r"$Intervalle~de~confiance~\grave{a}~95\%$"],
    loc="lower left",
    fontsize="large"
)

axs.set_title(r"$Mod\grave{e}le~initial$")

fig1, axs1 = plt.subplots(1)

axs1.fill_between(
    np.ravel(x),
    np.ravel(y - 1.96 * np.sqrt(s2)),
    np.ravel(y + 1.96 * np.sqrt(s2)),
    color="lightblue",
    alpha=0.7,
    label=r"$Ancien~intervalle~de~confiance$"
)

x1 = [0.0]
y1 = function(x1)

xt1 = np.concatenate((x1, xt), axis=0)
yt1 = np.concatenate((y1, yt), axis=0)

sm.set_training_values(xt1, yt1)
sm.train()

y = sm.predict_values(x)
s2 = sm.predict_variances(x)

axs1.plot(xt, yt, "o")
axs1.plot(x1, y1, "x",label=r"$Nouveau~point$")
axs1.plot(x, y)
axs1.fill_between(
    np.ravel(x),
    np.ravel(y - 1.96 * np.sqrt(s2)),
    np.ravel(y + 1.96 * np.sqrt(s2)),
    color="lightpink",
    label=r"$Nouvel~intervalle~de~confiance$"
)

axs1.set_xlabel(r"$x$", fontsize="large")
axs1.set_ylabel(r"$y$", fontsize="large")
axs1.legend(
    # ["Données d'entrainement", "Nouveau~point", "Prediction", "Intervalle de confiance à 95%"],
    loc="lower left",
    fontsize="large",
)

axs1.set_title(r"$Premier~point~d'am\acute{e}lioration$")

fig2, axs2 = plt.subplots(1)

axs2.fill_between(
    np.ravel(x),
    np.ravel(y - 1.96 * np.sqrt(s2)),
    np.ravel(y + 1.96 * np.sqrt(s2)),
    color="lightpink",
    alpha=0.7,
    label=r"$Ancien~intervalle~de~confiance$"
)

x2 = [2.2]
y2 = function(x2)

xt2 = np.concatenate((x2, xt1), axis=0)
yt2 = np.concatenate((y2, yt1), axis=0)

sm.set_training_values(xt2, yt2)
sm.train()

y = sm.predict_values(x)
s2 = sm.predict_variances(x)

axs2.plot(xt1, yt1, "o")
axs2.plot(x2, y2, "x", label=r"$Nouveau~point$")
axs2.plot(x, y)
axs2.fill_between(
    np.ravel(x),
    np.ravel(y - 1.96 * np.sqrt(s2)),
    np.ravel(y + 1.96 * np.sqrt(s2)),
    color="darkblue",
    label=r"$Nouvel~intervalle~de~confiance$"
)

axs2.set_xlabel(r"$x$", fontsize="large")
axs2.set_ylabel(r"$y$", fontsize="large")
axs2.legend(
    # ["Données d'entrainement", "Nouveau~point", "Prediction", "Intervalle de confiance à 95%"],
    loc="lower left",
    fontsize="large",
)

axs2.set_title(r"$Second~point~d'am\acute{e}lioration$")



fig.savefig(os.path.join(PLOTS, "iterations/model.svg"), format="svg")
fig1.savefig(os.path.join(PLOTS, "iterations/firstpoint.svg"), format="svg")
fig2.savefig(os.path.join(PLOTS, "iterations/secondpoint.svg"), format="svg")

plt.show()