import numpy as np
import math
import os
from pathlib import Path
import pandas as pd
import logging
import warnings
import matplotlib.pyplot as plt
import matplotlib.animation
import atexit
import time
 
from gawain.main import run_gawain
from gawain.io import Reader

DIR = '/Users/eliocairoli/codes/stagesafran'
TABLES = '/Users/eliocairoli/codes/stagesafran/tables'
GAWAIN_TMP = "/Users/eliocairoli/codes/stagesafran/gawain_tmp"

os.chdir(DIR)
 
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
def load_table(filepath, idx1, idx2):
    data = np.loadtxt(filepath)
    key_values = [i[idx1] for i in data]
    values = [i[idx2] for i in data]

    return dict(zip(key_values, values))

#tentative avant d'opter pour l'interpolation
# FILEPATH_RHO = "density.txt"
# RHO_PLASMA_TABLE = load_table(FILEPATH_RHO, 0, 2)

# def get_rho_plasma(T):
#     return RHO_PLASMA_TABLE[100*math.floor(T/100)]

# ===================== RHO(T) =====================
def load_rho_table(filepath):
    data = np.loadtxt(filepath)
    arr = np.atleast_2d(data)
    # Si plusieurs colonnes, première colonne = T, choisir colonne utile pour rho
    if arr.shape[1] >= 2:
        T_vals = arr[:, 0]
        # choisir la 3e colonne si présente (plusieurs matériaux), sinon la 2e
        rho_vals = arr[:, 2] if arr.shape[1] > 2 else arr[:, 1]
    else:
        # données en lignes alternées
        scalars = data.flatten()
        T_vals = scalars[::2]
        rho_vals = scalars[1::2]

    def rho_interp(T):
        return np.interp(T, T_vals, rho_vals,
                         left=rho_vals[0],
                         right=rho_vals[-1])

    return rho_interp

def load_nec_table(filepath):
    data = np.loadtxt(filepath)
    arr = np.atleast_2d(data)
    T_vals = arr[:,0]
    NEC_vals = arr[:,1]
    # # Si plusieurs colonnes, première colonne = T, choisir colonne utile pour rho
    # if arr.shape[1] >= 2:
    #     T_vals = arr[:, 0]
    #     # choisir la 3e colonne si présente (plusieurs matériaux), sinon la 2e
    #     rho_vals = arr[:, 2] if arr.shape[1] > 2 else arr[:, 1]
    # else:
    #     # données en lignes alternées
    #     scalars = data.flatten()
    #     T_vals = scalars[::2]
    #     rho_vals = scalars[1::2]

    def nec_interp(T):
        return np.interp(T, T_vals, NEC_vals,
                         left=NEC_vals[0],
                         right=NEC_vals[-1])

    return nec_interp

# ===================== SIGMA(T) =====================
def load_sigma_table(filepath):
    # On s'assure d'avoir un tableau 1D plat
    data = np.loadtxt(filepath).flatten()
    
    # On extrait les indices pairs (0, 2, 4...) pour la Température
    T_vals = data[::2]
    
    # On extrait les indices impairs (1, 3, 5...) pour la Conductivité
    sigma_vals = data[1::2]

    def sigma_interp(T):
        return np.interp(T, T_vals, sigma_vals,
                         left=sigma_vals[0],
                         right=sigma_vals[-1])

    return sigma_interp

# ===================== SIMULATION =====================
class ArcSimulation:
    def __init__(self, params, nx=80, ny=40, run_name="arc_sim"):
        self.p = params
        self.nx = nx
        self.ny = ny

        self.Lx = params["Lx"]
        self.Ly = params["Ly"]
        self.dx = self.Lx / nx
        self.dy = self.Ly / ny

        self.mat_e = MATERIALS[params["electrode_material"]]

        #  chargement sigma(T)
        self._tablesdir = TABLES

        self.sigma_plasma = load_sigma_table(os.path.join(self._tablesdir, "plasma_sigma.txt"))  #modifier ici
        self.rho_plasma = load_rho_table(os.path.join(self._tablesdir, "density.txt"))
        self.nec_plasma = load_nec_table(os.path.join(self._tablesdir, "NEC.txt"))

        self._tmpdir = "gawain_tmp"
        os.makedirs(self._tmpdir, exist_ok=True)
        self._run_name = run_name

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
 
            print(f"eta:{eta}")

            #  chauffage Joule
            Q = eta[:, :, 0] * Jz**2
            dU[4][:, :, 0] += Q

            # rayonnement

            Qr = 4 * np.pi * self.nec_plasma(T)
            dU[4][:, :, 0] -= Qr
            

            print(f"DEBUG - Max Chauffage Joule Q: {np.max(Q)}")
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
    
        try: os.remove(os.path.join(self._tmpdir, f"{self._run_name}.h5"))
        except FileNotFoundError: pass

        self.config = config
        run_gawain(config)
        # open Reader and keep it until we explicitly clean up
        h5_path = os.path.join(self._tmpdir, f"{self._run_name}.h5")
        self.reader = Reader(h5_path)
        # populate temperature/velocity from the latest dump
        self._load()
 
    def _load(self):
 
        # use already-opened reader if available
        if self.reader is not None:
            data = self.reader
        else:
            data = Reader(os.path.join(self._tmpdir, f"{self._run_name}.h5"))
 
        rho = data.get_data("density")[-1]
        mx = data.get_data("xmomentum")[-1]
        my = data.get_data("ymomentum")[-1]
        e = data.get_data("energy")[-1]
 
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

    def cleanup(self):
        """Close reader if possible and attempt to remove the HDF5 file.

        If removal fails (file in use or permission issue), rename with a timestamp.
        """
        h5_path = os.path.join(self._tmpdir, f"{self._run_name}.h5")
        # try to close reader
        try:
            if hasattr(self, "reader") and self.reader is not None:
                try:
                    # some Reader implementations expose a close() method
                    self.reader.close()
                except Exception:
                    pass
        except Exception:
            pass

        # attempt to remove the file
        try:
            if os.path.exists(h5_path):
                os.remove(h5_path)
        except Exception:
            # if cannot remove, attempt to rename with timestamp
            try:
                ts = int(time.time())
                new_name = h5_path + f".bak.{ts}"
                os.rename(h5_path, new_name)
            except Exception:
                pass
 
    def get_temperature_field(self):
        return self._T
 
    def get_velocity_field(self):
        return self._V
 
    def get_sigma_field(self):
        return self.sigma_plasma(self._T)
    
    def get_rho_field(self):
        return self.rho_plasma(self._T)
    
    def get_nec_field(self):
        return self.nec_plasma(self._T)
    
    def arc_x_final(self) -> float:
        """Retourne la position finale estimée de l'arc en x"""
        if self._T is None:
            raise RuntimeError("Simulation not run yet")
        # Position de la température maximale
        T_max_idx = np.unravel_index(np.argmax(self._T), self._T.shape)
        return float(T_max_idx[0] * self.dx)
    
    def build_map(self) -> list:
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
    
        # ===================== POST TRAITEMENT =====================
    def extract_features(self) -> dict:

        I = self.p["I"]
        N = self.p["N_fins"]
        Lx = self.p["Lx"]
        Ly = self.p["Ly"]
        fw = self.p["fin_width"]
    
        T = self.get_temperature_field()
        V = self.get_velocity_field()


        #ON UTILISE PLUS LES DONNÉES TROUVÉES DANS LA SIMU MAIS LES TABLES QU'ON RÉCUPÈRE CHEZ ANSYS
        sigma_unfiltered = self.get_sigma_field()
        rho = self.get_rho_field()
        nec = self.get_nec_field()
        v_mean     = np.mean(np.linalg.norm(V, axis=-1))
                             
        sigma_2d = sigma_unfiltered.squeeze()

        ep = 0.002
        section = self.dy * ep

        G_mailles = sigma_2d * section / self.dx #ici calcul des conductances à chaque maille
        G_tranches = np.sum(G_mailles, axis=1) #on somme les conductances sur une tranche (sur (y)), pour avoir la conductances totale
        R_tranches = 1.0 / (G_tranches + 1e-12) #on inverse pour trouver la résistance, + un petit terme pour éviter la division par zéro
        
        T_2d = T.squeeze()
        T_max_tranches = np.max(T_2d, axis=1)
        tranches_actives = (T_max_tranches > 3500)
        
        arc_voltage = np.sum(R_tranches[tranches_actives]) * I #loi des mailles
        arc_voltage += MATERIALS[self.p["electrode_material"]]["Vc"] + MATERIALS[self.p["electrode_material"]]["Va"]

        E = R_tranches * I / self.dx
        E_2d = E[:,np.newaxis]

        Qj = sigma_2d * (E_2d**2)

        P = np.sum(Qj[tranches_actives, :]) * self.dx * self.dy * ep
        therm_voltage = P/I

        #print(f"Tension calculée avec les contributions d'énergie de l'effet Joule : {V_therm}")
        # ── thermique paroi (paroi top & bottom) ──────────────────────────────────
        wall_top    = T[0, :]
        wall_bottom = T[-1, :]
        wall_all    = np.concatenate([wall_top, wall_bottom])

        wall_temp_max  = float(np.max(wall_all))
        wall_temp_mean = float(np.mean(wall_all))

        # ── gradient thermique ────────────────────────────────────────────────────
        gx = np.gradient(T, self.dx, axis=1)
        gy = np.gradient(T, self.dy, axis=0)
        grad_mag = np.sqrt(gx**2 + gy**2)
        thermal_gradient_max = float(np.max(grad_mag))

        # ── vitesse arc ───────────────────────────────────────────────────────────
        arc_velocity_mean = float(v_mean)
        arc_x_final       = float(self.arc_x_final())

        # ── énergie dissipée (intégrale P·dt ~ P * t_end) ─────────────────────────
        t_end = self.config.get("t_max", 5e-6)
        energy_dissipated = float(arc_voltage * I * t_end)

        # ── temps d'extinction estimé ─────────────────────────────────────────────
        # Heuristique : plus l'arc est rapide et la tension haute, plus vite il s'éteint
        arc_quench_time_est = float(Lx / (arc_velocity_mean + 1.0) / (arc_voltage / 100.0 + 1.0))

        # ── fraction volume ailettes ───────────────────────────────────────────────
        fin_volume   = N * fw * (self.p["fin_height"] * Ly)
        chamber_vol  = Lx * Ly
        fin_utilization = float(np.clip(fin_volume / chamber_vol, 0, 1))

        # ── ratio d'aspect chambre ────────────────────────────────────────────────
        chamber_aspect_ratio = float(Lx / Ly)

        return {
            "arc_voltage":           arc_voltage,
            "therm_voltage":         therm_voltage,
            "wall_temp_max":         wall_temp_max,
            "wall_temp_mean":        wall_temp_mean,
            "arc_velocity_mean":     arc_velocity_mean,
            "arc_x_final":           arc_x_final,
            "thermal_gradient_max":  thermal_gradient_max,
            "energy_dissipated":     energy_dissipated,
            "arc_quench_time_est":   arc_quench_time_est,
            "fin_utilization":       fin_utilization,
            "chamber_aspect_ratio":  chamber_aspect_ratio,
        }
    
    # ===================== VISUALISATION =====================
    def plot_animation(self, frames, list_max, map_max, map_int, t_max, n_dumps):
        """Affiche l'animation de la température avec statistiques."""
        fig, ax = plt.subplots(nrows=2, ncols=3, figsize=(10, 8))
        t = np.linspace(0, t_max, n_dumps)
        
        def update(i):
            im00.set_data(frames[i])

        ani = matplotlib.animation.FuncAnimation(fig=fig, func=update, frames=len(frames), interval=1000)
        
        im00 = ax[0, 0].imshow(frames[0], vmin=300, vmax=20000, origin='lower')
        ax[0, 1].plot(t, list_max)
        im01 = ax[1, 0].imshow(map_max, vmin=300, vmax=20000, origin='lower')
        im11 = ax[1, 1].imshow(map_int, origin='lower')
        sigma_unfiltered = self.get_sigma_field()
        mesh = ax[1, 2].pcolormesh(sigma_unfiltered[:, :, 0], cmap='viridis', edgecolors='white', linewidth=0.1)

        cbar00 = fig.colorbar(im00, ax=ax[0, 0])
        cbar10 = fig.colorbar(im00, ax=ax[1, 0])
        cbar11 = fig.colorbar(im00, ax=ax[1, 1])

        ax[0, 0].set_title("Heat map")
        ax[0, 1].set_title("Max temperature evolution")
        ax[1, 0].set_title("Max temperature map")
        ax[1, 1].set_title("Integral of the temperature")
        ax[1, 2].set_title("Display of the grid")

        plt.tight_layout()
        plt.show()
 
 # register atexit cleanup for convenience (will run if sim created as global later)
def _global_cleanup_on_exit():
    # try to find a global sim object and cleanup
    try:
        sim_obj = globals().get('sim', None)
        if sim_obj is not None and hasattr(sim_obj, 'cleanup'):
            sim_obj.cleanup()
    except Exception:
        pass

atexit.register(_global_cleanup_on_exit)


 


def compute(params):
    sim = ArcSimulation(params)
    sim.run()
    
    feats = sim.extract_features()
    sim.cleanup()
        
    return {**params, **feats}

def plot(params, run_name):
    sim = ArcSimulation(params, run_name=run_name)
    sim.run()
    frames, list_max, map_max, map_int = sim.build_map()

    sim.plot_animation(frames, list_max, map_max, map_int, sim.config['t_max'], sim.config['n_dumps'])


# ===================== MAIN =====================
if __name__ == "__main__":

    os.chdir(GAWAIN_TMP)
 
    params = {
        "I": 200,
        "B": 0.1,
        "Lx": 0.05,
        "Ly": 0.02,
        "electrode_material": "copper"
    }
 
    sim = ArcSimulation(params)
    sim.run()
    
    feats = sim.extract_features()

 
    print("Arc voltage:", feats["arc_voltage"])

    frames, list_max, map_max, map_int = sim.build_map()
    sim.plot_animation(frames, list_max, map_max, map_int, sim.config['t_max'], sim.config['n_dumps'])

