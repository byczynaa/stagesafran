import argparse
import logging
import sys
import warnings
from pathlib import Path 

import numpy as np
import pandas as pd
import csv
import os
import logging
import matplotlib.pyplot as plt
import matplotlib.animation

from gawain.main import run_gawain
from gawain.io import Reader

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

MU_0   = 4e-7 * np.pi
K_BOLT = 1.38e-23
SIGMA_STEFAN = 5.67e-8

MATERIALS = {
    "copper": {
        "Vc": 12.0, "Va": 8.0,
        "k": 400.0, "sigma": 5.96e7,
        "rho": 1.68e-8, "Tm": 1358.0, "emiss": 0.03,
    },
    "tungsten": {
        "Vc": 18.0, "Va": 12.0,
        "k": 170.0, "sigma": 1.79e7,
        "rho": 5.6e-8, "Tm": 3695.0, "emiss": 0.10,
    },
    "steel": {
        "Vc": 10.0, "Va": 10.0,
        "k": 50.0, "sigma": 1.35e6,
        "rho": 7.4e-7, "Tm": 1811.0, "emiss": 0.28,
    },
}


MATERIAL_KEYS = list(MATERIALS.keys())

PARAM_SPACE = {
    "I": (100.0, 3000.0),
    "B": (0.01, 0.30),
    "Lx": (0.020, 0.060),
    "Ly": (0.005, 0.020),
    "N_fins": (3, 30),
    "fin_width": (3e-4, 1.5e-3),
    "fin_height": (0.3, 0.95),
    "fin_spacing": (0.5, 2.0),
}

I = 200.0
B = 0.10
Ly = 0.10
fin_height = 0.5
 
class ArcSimulation:
    """
    Simulation MHD 2D d'un arc dans une chambre de coupure,
    adaptée à l'API réelle de Gawain (run_gawain + config dict).
    """

    def __init__(self, params: dict, h5filename: str, nx: int = 80, ny: int = 40):
        self.p = params
        self.nx = nx
        self.ny = ny

        self.Lx = params["Lx"]
        self.Ly = params["Ly"]
        self.dx = self.Lx / nx
        self.dy = self.Ly / ny

        self.mat_e = MATERIALS[params["electrode_material"]]
        self.mat_f = MATERIALS[params["fin_material"]]

        # Masque des ailettes (obstacles solides)
        self.solid = self._build_solid_mask()

        # Répertoire de sortie temporaire (HDF5)
        self._tmpdir = str(Path.cwd() / "gawain_tmp")
        os.makedirs(self._tmpdir, exist_ok=True)
        self._run_name = h5filename

        # Champs lus après run (initialement None)
        self._T = None
        self._V = None
        self._B = None

    # =========================================================
    # GÉOMÉTRIE AILETTES
    # =========================================================
    def _build_solid_mask(self) -> np.ndarray:
        N  = self.p["N_fins"]
        fw = self.p["fin_width"]
        fh = self.p["fin_height"]

        pitch     = fw * (1.0 + self.p["fin_spacing"])
        x0        = 0.01
        fin_h_cells = max(1, int(fh * self.ny))

        solid = np.zeros((self.ny, self.nx), dtype=bool)

        for i in range(N):
            xc = x0 + i * pitch
            if xc + fw > self.Lx:
                break
            ix0 = int(xc / self.dx)
            ix1 = int((xc + fw) / self.dx) + 1

            if i % 2 == 0:
                solid[:fin_h_cells, ix0:ix1] = True
            else:
                solid[self.ny - fin_h_cells:, ix0:ix1] = True

        return solid

    # =========================================================
    # CONDITIONS INITIALES — arrays NumPy 3D (nx, ny, nz=1)
    # =========================================================
    def _build_initial_condition(self) -> np.ndarray:
        nx, ny = self.nx, self.ny
        B0 = self.p["B"]

        x = np.linspace(0.0, self.Lx, nx)
        y = np.linspace(0.0, self.Ly, ny)
        X, Y, _ = np.meshgrid(x, y, [0.0], indexing="ij")  # shape (nx, ny, 1)

        adiabatic_idx = 5.0 / 3.0  # plasma monoatomique

        # ── densité plasma uniforme ──────────────────────────
        rho = np.full((nx, ny, 1), 0.1)

        # ── impulsions initiales nulles ───────────────────────
        mx = np.zeros((nx, ny, 1))
        my = np.zeros((nx, ny, 1))
        mz = np.zeros((nx, ny, 1))

        # ── champs magnétiques (Bz uniforme) ──────────────────
        # Gawain avec with_mhd=True attend [rho, mx, my, mz, e, Bx, By, Bz]
        Bx = np.zeros((nx, ny, 1))
        By = np.zeros((nx, ny, 1))
        Bz = np.full((nx, ny, 1), B0)

        # ── température : base 300 K + arc gaussien ───────────
        x0_arc = 0.005
        y0_arc = self.Ly / 2.0
        T_field = 300.0 + 12000.0 * np.exp(
            -((X - x0_arc)**2 + (Y - y0_arc)**2) / (2 * 1e-6)
        )

        # ── pression thermique : P = rho * (gamma-1) * u ──────
        # énergie interne spécifique : u = cv * T  (cv ~ 1e4 pour plasma)
        cv = 1e4
        pressure = rho * (adiabatic_idx - 1.0) * cv * T_field

        # ── énergie totale : e = P/(gamma-1) + 0.5*|m|²/rho + 0.5*|B|² ──
        e = (pressure / (adiabatic_idx - 1.0)
             + 0.5 * (mx**2 + my**2 + mz**2) / (rho + 1e-30)
             + 0.5 * (Bx**2 + By**2 + Bz**2))

        # ordre Gawain MHD : [rho, mx, my, mz, e, Bx, By, Bz]
        return np.array([
            rho[..., 0], mx[..., 0], my[..., 0], mz[..., 0],
            e[..., 0],   Bx[..., 0], By[..., 0], Bz[..., 0],
        ])  # shape (8, nx, ny)

    # =========================================================
    # SOURCE FUNCTION — simule les obstacles solides (ailettes)
    # =========================================================
    def _make_source_function(self):
        """
        Gawain ne supporte pas nativement les solid_mask.
        On utilise une source_function qui remet à zéro la vitesse
        et la température dans les cellules solides à chaque pas.

        La source_function reçoit (state, X, Y, Z, t) et retourne
        un array de même shape que state (termes sources dU/dt).
        """
        solid = self.solid  # (ny, nx) bool
        # transposer en (nx, ny) pour correspondre à l'indexing Gawain "ij"
        solid_ij = solid.T  # (nx, ny)

        adiabatic_idx = 5.0 / 3.0
        cv = 1e4

        def source_fn(state, X, Y, Z, t):
            # state shape : (8, nx, ny, 1)  [rho, mx, my, mz, e, Bx, By, Bz]
            # On retourne dU/dt = 0 partout sauf dans les cellules solides
            dU = np.zeros_like(state)

            mask = solid_ij[:, :, np.newaxis]  # (nx, ny, 1)

            # Force mx, my → 0 (no-slip)
            tau = 1e-8  # temps de relaxation très court
            dU[1] -= np.where(mask, state[1] / tau, 0.0)  # d(mx)/dt
            dU[2] -= np.where(mask, state[2] / tau, 0.0)  # d(my)/dt

            # Force T → 300 K (paroi froide)
            rho = state[0]
            T_wall = 300.0
            e_wall = rho * (adiabatic_idx - 1.0) * cv * T_wall
            dU[4] -= np.where(mask, (state[4] - e_wall) / tau, 0.0)

            # Amortit B dans les ailettes (paroi résistive)
            dU[5] -= np.where(mask, state[5] * 4.0, 0.0)  # dBx/dt
            dU[6] -= np.where(mask, state[6] * 4.0, 0.0)  # dBy/dt

            return dU

        return source_fn

    # =========================================================
    # ACCESSEURS DES CHAMPS
    # =========================================================
    def get_temperature_field(self) -> np.ndarray:
        """Retourne le champ de température (nx, ny)"""
        if self._T is None:
            raise RuntimeError("Simulation not run yet")
        return self._T
    
    def get_velocity_field(self) -> np.ndarray:
        """Retourne le champ de vitesse (nx, ny, 2)"""
        if self._V is None:
            raise RuntimeError("Simulation not run yet")
        return self._V
    
    def get_magnetic_field(self) -> np.ndarray:
        """Retourne le champ magnétique (nx, ny, 3)"""
        if self._B is None:
            return np.zeros((*self._T.shape, 3))
        return self._B
    
    def arc_x_final(self) -> float:
        """Retourne la position finale estimée de l'arc en x"""
        if self._T is None:
            raise RuntimeError("Simulation not run yet")
        # Position de la température maximale
        T_max_idx = np.unravel_index(np.argmax(self._T), self._T.shape)
        return float(T_max_idx[0] * self.dx)

    # =========================================================
    # RUN — construit config et appelle run_gawain
    # =========================================================
    def run(self, t_end: float = 5e-5, cfl: float = 0.4):
        nx, ny = self.nx, self.ny

        x = np.linspace(0.0, self.Lx, nx)
        y = np.linspace(0.0, self.Ly, ny)
        z = np.array([0.0])
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

        initial_condition = self._build_initial_condition()
        # shape attendue par Gawain : (n_vars, nx, ny, nz)
        # → on ajoute la dimension nz=1
        initial_condition = initial_condition[:, :, :, np.newaxis]

        self.config = {
            "run_name":          self._run_name,
            "output_dir":        self._tmpdir,
            "cfl":               cfl,
            "mesh_shape":        (nx, ny, 1),
            "mesh_size":         (self.Lx, self.Ly, self.Ly / ny),
            "mesh_grid":         (X, Y, Z),
            "t_max":             t_end,
            "n_dumps":           50,           # snapshots intermédiaires
            "initial_condition": initial_condition,
            "boundary_type":     ["fixed", "fixed", "periodic"],
            "adi_idx":           5.0 / 3.0,
            "integrator":        "euler",
            "fluxer":            "hll",
            "with_mhd":          True,
            "source_function":   self._make_source_function(),
        }

        run_gawain(self.config)

        # Charger le dernier snapshot
        self._load_final_state()

    # =========================================================
    # LECTURE DES RÉSULTATS HDF5
    # =========================================================
    def _load_final_state(self):
        hdf5_path = os.path.join(self._tmpdir, f"{self._run_name}.h5")
        self.reader =  Reader(hdf5_path)
        print("Available variables:", self.reader.run_config["variables"])

        # récupération des champs via API officielle
        rho = self.reader.get_data("density")[-1]
        mx  = self.reader.get_data("xmomentum")[-1]
        my  = self.reader.get_data("ymomentum")[-1]
        mz  = self.reader.get_data("zmomentum")[-1]
        e   = self.reader.get_data("energy")[-1]

        # dimensions supposées (nx, ny)
        rho = np.array(rho)
        mx  = np.array(mx)
        my  = np.array(my)
        mz  = np.array(mz)
        e   = np.array(e)

        # vitesse
        vx = mx / (rho + 1e-30)
        vy = my / (rho + 1e-30)

        self._V = np.stack([vx, vy], axis=-1)

        # ⚠️ température (approx si pas fournie directement)
        gamma = 5.0 / 3.0
        cv = 1e4

        e_int = e  # approximation Gawain (énergie déjà interne dans certains setups)
        self._T = e_int / ((rho + 1e-30) * (gamma - 1.0) * cv)

        self._B = None  # ⚠️ si Gawain ne simule pas MHD complet ici

    def extract_features(self) -> dict:
        """
        Extrait les grandeurs physiques représentatives de la performance
        de la chambre de coupure.

        Sorties
        -------
        arc_voltage          : tension d'arc totale [V]
        wall_temp_max        : température max paroi [K]
        wall_temp_mean       : température moyenne paroi [K]
        arc_velocity_mean    : vitesse moyenne arc [m/s]
        arc_x_final          : position finale de l'arc [m]
        thermal_gradient_max : gradient thermique max [K/m]
        energy_dissipated    : énergie dissipée estimée [J]
        arc_quench_time_est  : temps d'extinction estimé (heuristique) [s]
        fin_utilization      : fraction de volume ailettes utilisée
        chamber_aspect_ratio : Lx/Ly
        """
        T = self.get_temperature_field()
        V = self.get_velocity_field()

        mat_e = MATERIALS[self.p["electrode_material"]]
        mat_f = MATERIALS[self.p["fin_material"]]

        Vc   = mat_e["Vc"]
        Va   = mat_e["Va"]
        k_f  = mat_f["k"]
        N    = self.p["N_fins"]
        B    = self.p["B"]
        I    = self.p["I"]
        Lx   = self.p["Lx"]
        Ly   = self.p["Ly"]
        fw   = self.p["fin_width"]

        # ── tension d'arc (modèle de Cassie-Mayr simplifié) ──────────────────────
        # V_arc = V_cathode + V_anode + V_colonne
        # V_colonne ~ rho_plasma * L_arc / section  (Ohm)
        # Contribution magnétique : tension contre-électromotrice = v_arc * B * L
        rho_plasma = 0.1
        section    = Ly * 0.002
        L_arc      = Lx - self.arc_x_final()
        v_mean     = np.mean(np.linalg.norm(V, axis=-1))

        V_column   = (rho_plasma * L_arc * I) / (section * mat_e["sigma"] * 1e-6 + 1e-3)
        V_motional = v_mean * B * Ly
        V_fin_drop = (k_f / 400.0) * N * 1.5   # chute de tension par ailette (normalisée)

        arc_voltage = Vc + Va + V_column + V_motional + V_fin_drop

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
        t_end = 5e-5  # [s]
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
    
    def build_map(self):
        n_snapshots = self.config["n_dumps"]
        t_total = self.config["t_max"]
        dt = t_total/n_snapshots

        all_temp_frames = [] # Liste pour stocker nos grilles 2D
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
            map_int += temp_grid*dt


        return all_temp_frames, T_max, map_max, map_int

dir = "/Users/eliocairoli/codes/intern"
os.chdir(dir)

filename="arc_dataset_single.csv"



def build_dataset(df: pd.DataFrame, nx: int = 80, ny: int = 40) -> pd.DataFrame:
    nset, nparam = df.shape    

    data = []
    index = []
    it = 0
    
    for i, row in df.iterrows():
        params = {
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
                }
        
        name = f"arc_sim{i}"

        sim = ArcSimulation(params, name, nx=nx, ny=ny)
        sim.run(t_end=5e-6)

        feats = sim.extract_features()

        # dataset = {
        #     "I":[],
        #     "B":[],
        #     "Lx":[],
        #     "Ly":[],
        #     "N_fins":[],
        #     "fin_width":[], 
        #     "fin_height":[], 
        #     "fin_spacing":[],
        #     "arc_voltage":[],
        #     "wall_temp_max":[],         
        #     "wall_temp_mean":[],        
        #     "arc_velocity_mean":[],     
        #     "arc_x_final":[],           
        #     "thermal_gradient_max":[],  
        #     "energy_dissipated":[],     
        #     "arc_quench_time_est":[],   
        #     "fin_utilization":[],       
        #     "chamber_aspect_ratio":[], 
        # }

        dataset = {**params, **feats}
        data.append(dataset)
        index.append(f"set{it}")
        it+=1

    return pd.DataFrame(data, index=index)

def plot_animation(frames, list_max, map_max, map_int, t_max, n_dumps):
    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(10,8))
    t = np.linspace(0, t_max, n_dumps)
    
    
    def update(i):
        im00.set_data(frames[i])

    ani = matplotlib.animation.FuncAnimation(fig=fig, func=update, frames=len(frames), interval=100)
    
    im00 = ax[0,0].imshow(frames[0], vmin=300, vmax=20000, origin='lower')
    ax[0,1].plot(t, list_max)
    im01 = ax[1,0].imshow(map_max, vmin=300, vmax=20000, origin='lower')
    im11 = ax[1,1].imshow(map_int, origin='lower')
  
    cbar00 = fig.colorbar(im00, ax=ax[0,0])
    cbar10 = fig.colorbar(im00, ax=ax[1,0])
    cbar11 = fig.colorbar(im00, ax=ax[1,1])



    ax[0,0].set_title("Heat map")
    ax[0,1].set_title("Max temperature evolution")
    ax[1,0].set_title("Max temperature map")
    ax[1,1].set_title("Integral of the temperature")

    plt.tight_layout()
    plt.show()
    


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
    # try: os.remove("gawain_tmp/arc_sim6.h5")

    # except FileNotFoundError: print(".h5 file not found")

    args = parse_args()
    mode = args.mode
    filename = args.filename
    nx = args.nx
    ny = args.ny

    if mode == "batch":
        os.chdir("/Users/eliocairoli/codes/intern/gawain_tmp")
        for file in os.listdir("/Users/eliocairoli/codes/intern/gawain_tmp"):
            try: os.remove(file)
            except FileNotFoundError: print("No files were found in this directory")

        os.chdir("/Users/eliocairoli/codes/intern")
        if not filename:
            print("Erreur: --filename est requis en mode batch.")
            sys.exit(1)
        try:
            df = pd.read_csv(filename)
        except FileNotFoundError:
            print(f"Erreur: fichier CSV introuvable: {filename}")
            sys.exit(1)

        results = build_dataset(df)
        results.to_csv("outputs.csv",index=False)
        

        print("batch_mode")

    if mode == "anim":
        os.chdir("/Users/eliocairoli/codes/intern")
        try:
            os.remove("gawain_tmp/arc_sim6.h5")
        except FileNotFoundError:
            print(".h5 file not found")

        if not filename:
            print("Erreur: --filename est requis en mode anim.")
            sys.exit(1)

        try:
            df = pd.read_csv(filename, nrows=1)
        except FileNotFoundError:
            print(f"Erreur: fichier CSV introuvable: {filename}")
            sys.exit(1)


        h5filename = 'single_arc_sim'
        params = df.iloc[0].to_dict()
        sim = ArcSimulation(params, 'single_arc_sim')
        sim.run()
        frames, list_max, map_max, map_int = sim.build_map()

        plot_animation(frames, list_max, map_max, map_int, sim.config['t_max'], sim.config['n_dumps'])

    # df = build_dataset(nx=args.nx, ny=args.ny)

    # out_path = Path(args.out)
    # df.to_csv(out_path, index=False)

    # log.info(f"Dataset saved")