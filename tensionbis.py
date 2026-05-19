import numpy as np
import os
from pathlib import Path
import pandas as pd
import logging
import warnings
import matplotlib.pyplot as plt
import matplotlib.animation
 
from gawain.main import run_gawain
from gawain.io import Reader

os.chdir('/Users/eliocairoli/codes/intern')
 
warnings.filterwarnings("ignore")
 
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
 
# ===================== CONSTANTES =====================
MU_0 = 4e-7 * np.pi
 
# ===================== MATERIAUX =====================
MATERIALS = {
    "copper": {"Vc": 12.0, "Va": 8.0, "k": 400.0, "sigma": 5.96e7},
    "tungsten": {"Vc": 18.0, "Va": 12.0, "k": 170.0, "sigma": 1.79e7},
    "steel": {"Vc": 10.0, "Va": 10.0, "k": 50.0, "sigma": 1.35e6},
}
 
# ===================== SIGMA(T) =====================
def load_sigma_table(filepath):
    data = np.loadtxt(filepath)
    # Le fichier a des températures et conductivités sur des lignes alternées
    T_vals = data[::2]  # températures (lignes paires)
    sigma_vals = data[1::2]  # conductivités (lignes impaires)
    
    def sigma_interp(T):
        return np.interp(T, T_vals, sigma_vals,
                         left=sigma_vals[0],
                         right=sigma_vals[-1])
    return sigma_interp# ===================== SIMULATION =====================
class ArcSimulation:
 
    def __init__(self, params, nx=80, ny=40):
        self.p = params
        self.nx = nx
        self.ny = ny

        self.Lx = params["Lx"]
        self.Ly = params["Ly"]
        self.dx = self.Lx / nx
        self.dy = self.Ly / ny

        self.mat_e = MATERIALS[params["electrode_material"]]

        #  chargement sigma(T)
        self.sigma_plasma = load_sigma_table("plasma_sigma.txt")  #modifier ici

        self._tmpdir = "gawain_tmp"
        os.makedirs(self._tmpdir, exist_ok=True)
        self._run_name = "arc_sim"

        self._T = None
        self._V = None
        self.reader = None
        self.config = {}    # ===================== INIT =====================
    def _build_initial_condition(self):
 
        nx, ny = self.nx, self.ny
 
        x = np.linspace(0, self.Lx, nx)
        y = np.linspace(0, self.Ly, ny)
        X, Y, _ = np.meshgrid(x, y, [0.0], indexing="ij")
 
        gamma = 5.0 / 3.0
        cv = 1e4
 
        rho = np.full((nx, ny, 1), 0.1)
        mx = np.zeros((nx, ny, 1))
        my = np.zeros((nx, ny, 1))
        mz = np.zeros((nx, ny, 1))
 
        # ===================== TEMPERATURE MODIFIEE =====================
        #  gaussienne uniquement en x (uniforme en y)
        x0 = 0.005
        sigma2 = 1e-6
 
        T = 300.0 + 12000.0 * np.exp(
            -((X - x0)**2) / (2 * sigma2)
        )
 
        pressure = rho * (gamma - 1.0) * cv * T
 
        e = pressure / (gamma - 1.0)
 
        Bx = np.zeros((nx, ny, 1))
        By = np.zeros((nx, ny, 1))
        Bz = np.full((nx, ny, 1), self.p["B"])
 
        return np.array([
            rho[..., 0], mx[..., 0], my[..., 0], mz[..., 0],
            e[..., 0], Bx[..., 0], By[..., 0], Bz[..., 0]
        ])
 
    # ===================== SOURCE MHD =====================
    def _make_source_function(self):
 
        def source_fn(state, X, Y, Z, t):
 
            dU = np.zeros_like(state)
 
            rho = state[0]
            e = state[4]
            Bx = state[5]
            By = state[6]
 
            gamma = 5.0 / 3.0
            cv = 1e4
 
            #  Température
            T = e / ((rho + 1e-30) * (gamma - 1.0) * cv)
 
            #  Conductivité
            sigma = self.sigma_plasma(T)
            eta = 1.0 / (sigma + 1e-12)
 
            # courant Jz (approx)
            dBy_dx = np.gradient(By[:, :, 0], self.dx, axis=0)
            dBx_dy = np.gradient(Bx[:, :, 0], self.dy, axis=1)
            Jz = dBy_dx - dBx_dy
 
            #  chauffage Joule
            Q = eta[:, :, 0] * Jz**2
            dU[4][:, :, 0] += Q
 
            return dU
 
        return source_fn
 
    # ===================== RUN =====================
    def run(self, t_end=5e-6):
 
        nx, ny = self.nx, self.ny
 
        x = np.linspace(0, self.Lx, nx)
        y = np.linspace(0, self.Ly, ny)
        z = np.array([0.0])
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
 
        IC = self._build_initial_condition()
        IC = IC[:, :, :, np.newaxis]
 
        config = {
            "run_name": self._run_name,
            "output_dir": self._tmpdir,
            "cfl": 0.4,
            "mesh_shape": (nx, ny, 1),
            "mesh_size": (self.Lx, self.Ly, self.Ly/ny),
            "mesh_grid": (X, Y, Z),
            "t_max": t_end,
            "n_dumps": 10,
            "initial_condition": IC,
            "boundary_type": ["fixed", "fixed", "periodic"],
            "adi_idx": 5.0/3.0,
            "integrator": "euler",
            "fluxer": "hll",
            "with_mhd": True,
            "source_function": self._make_source_function(),
        }
 
        self.config = config
        run_gawain(config)
        self._load()
        self.reader = Reader(os.path.join(self._tmpdir, f"{self._run_name}.h5"))
 
    def _load(self):
 
        data = Reader(os.path.join(self._tmpdir, f"{self._run_name}.h5"))
 
        rho = data.get_data("density")[0]
        mx = data.get_data("xmomentum")[0]
        my = data.get_data("ymomentum")[0]
        e = data.get_data("energy")[0]
 
        rho = np.array(rho)
        mx = np.array(mx)
        my = np.array(my)
        e = np.array(e)
 
        vx = mx / (rho + 1e-30)
        vy = my / (rho + 1e-30)
 
        self._V = np.stack([vx, vy], axis=-1)
 
        gamma = 5.0 / 3.0
        cv = 1e4
        self._T = e / ((rho + 1e-30) * (gamma - 1.0) * cv)
 
    def get_temperature_field(self):
        return self._T
 
    def get_velocity_field(self):
        return self._V
 
    def get_sigma_field(self):
        return self.sigma_plasma(self._T)
    
    def build_map(self):
        """Construit les frames de température pour l'animation et les statistiques."""
        n_snapshots = self.config["n_dumps"]
        t_total = self.config["t_max"]
        dt = t_total / n_snapshots

        all_temp_frames = []
        T_max = []
        map_max = np.zeros(shape=(self.nx, self.ny))
        map_int = np.zeros(shape=(self.nx, self.ny))

        gamma = 5.0 / 3.0
        cv = 1e4
        
        for n in range(n_snapshots):
            es = self.reader.get_data("energy").squeeze()
            rhos = self.reader.get_data("density").squeeze()
            e = es[n]
            rho = rhos[n]

            temp_grid = e / ((rho + 1e-30) * (gamma - 1.0) * cv)
        
            all_temp_frames.append(temp_grid)
            T_max.append(temp_grid.max())
            map_max = np.maximum(map_max, temp_grid)
            map_int += temp_grid * dt

        return all_temp_frames, T_max, map_max, map_int
 
# ===================== VISUALISATION =====================
def plot_animation(frames, list_max, map_max, map_int, t_max, n_dumps):
    """Affiche l'animation de la température avec statistiques."""
    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 8))
    t = np.linspace(0, t_max, n_dumps)
    
    def update(i):
        im00.set_data(frames[i])

    ani = matplotlib.animation.FuncAnimation(fig=fig, func=update, frames=len(frames), interval=1000)
    
    im00 = ax[0, 0].imshow(frames[0], vmin=300, vmax=20000, origin='lower')
    ax[0, 1].plot(t, list_max)
    im01 = ax[1, 0].imshow(map_max, vmin=300, vmax=20000, origin='lower')
    im11 = ax[1, 1].imshow(map_int, origin='lower')
  
    cbar00 = fig.colorbar(im00, ax=ax[0, 0])
    cbar10 = fig.colorbar(im00, ax=ax[1, 0])
    cbar11 = fig.colorbar(im00, ax=ax[1, 1])

    ax[0, 0].set_title("Heat map")
    ax[0, 1].set_title("Max temperature evolution")
    ax[1, 0].set_title("Max temperature map")
    ax[1, 1].set_title("Integral of the temperature")

    plt.tight_layout()
    plt.show()
 
# ===================== POST TRAITEMENT =====================
def extract_features(sim, params):
 
    T = sim.get_temperature_field()
    V = sim.get_velocity_field()

    sigma_unfiltered = sim.get_sigma_field()
    sigma = np.array([])

    sigma = sigma_unfiltered[T>3000]
 
    I = params["I"]
    Lx = params["Lx"]
    Ly = params["Ly"]
    

    sigma_mean = 1.0 / np.ma.mean(1.0 / (sigma + 1e-12))
    sigma_mean = max(sigma_mean, 1e-2)

    print(T[0][:])
    #print(f"température moyenne : {np.mean(T)}")
    print(f"{sigma_mean}")
 
    section = Ly * 0.002
    

    V_arc = (Lx * I * rho_plasma) / (sigma_mean * section)
 
    return {"arc_voltage": V_arc}
 
# ===================== MAIN =====================
if __name__ == "__main__":

    os.remove('gawain_tmp/arc_sim.h5')
 
    params = {
        "I": 200,
        "B": 0.1,
        "Lx": 0.05,
        "Ly": 0.02,
        "electrode_material": "copper"
    }
 
    sim = ArcSimulation(params)
    sim.run()
 
    feats = extract_features(sim, params)

 
    print("Arc voltage:", feats["arc_voltage"])

    frames, list_max, map_max, map_int = sim.build_map()
    plot_animation(frames, list_max, map_max, map_int, sim.config['t_max'], sim.config['n_dumps'])