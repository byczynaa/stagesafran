import os
import numpy as np
import matplotlib.pyplot as plt


from smt.surrogate_models import KRG
from smt.sampling_methods import LHS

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
    color="lightgrey",
)

axs.set_xlabel("x")
axs.set_ylabel("y")
axs.legend(
    ["Données d'entrainement", "Prediction", "Confidence Interval 95%"],
    loc="lower right",
)

plt.show()