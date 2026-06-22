"""
Simulation d'arc électrique dans une chambre de coupure avec ailettes.

Modifications par rapport à la version précédente :
────────────────────────────────────────────────────
1. Utilise SolidMaskHLLFluxer (fluxes_masked.py) au lieu de HLLFluxer.
   → Condition de mur imperméable aux interfaces plasma/ailette directement
     dans le solveur de flux, pas en post-step. Les gradients MUSCL ne
     voient plus l'état solide comme voisin.

2. La création de l'intégrateur est faite à la main (bypass Parameters)
   pour injecter le fluxer personnalisé avec le masque d'ailettes.

3. Source function simplifiée (rebond corrigé comme en v1).

4. La réinitialisation post-step reste présente mais n'est plus le seul
   garde-fou — elle sert de filet de sécurité pour la densité/énergie.
"""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import os
import logging
import warnings
import matplotlib.pyplot as plt
import matplotlib.animation
import atexit
import time

import gawain.io as io
import gawain.numerics as nu
from gawain.io import Reader

# ── Import du fluxer modifié ───────────────────────────────────────────────
# Assurez-vous que fluxes_masked.py est dans le même répertoire que ce script
# OU dans gawain/ en le renommant et en l'important depuis le package.
# Option la plus simple : copier fluxes_masked.py dans gawain/ et l'importer.
from gawain.fluxes_masked import SolidMaskHLLFluxer
# Si vous l'avez placé dans gawain/fluxes_masked.py, sinon :
# from fluxes_masked import SolidMaskHLLFluxer
# ──────────────────────────────────────────────────────────────────────────

DIR = '/Users/eliocairoli/codes/stagesafran'
TABLES = '/Users/eliocairoli/codes/stagesafran/tables'
GAWAIN_TMP = "/Users/eliocairoli/codes/stagesafran/gawain_tmp"

os.chdir(DIR)
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

MU_0 = 4e-7 * np.pi

MATERIALS = {
    "copper":   {"Vc": 12.0, "Va": 8.0,  "k": 400.0, "sigma": 5.96e7, "rho_solid": 8900.0},
    "tungsten": {"Vc": 18.0, "Va": 12.0, "k": 170.0, "sigma": 1.79e7, "rho_solid": 19300.0},
    "steel":    {"Vc": 10.0, "Va": 10.0, "k": 50.0,  "sigma": 1.35e6, "rho_solid": 7800.0},
    "aluminium": {"Vc": 9.0, "Va": 6.0,  "k": 235.0, "sigma": 3.5e7, "rho_solid": 2700.0},
    "inox":      {"Vc": 11.0, "Va": 9.0,  "k": 16.0,  "sigma": 1.4e6, "rho_solid": 8000.0},
}


# ── Tables ────────────────────────────────────────────────────────────────

def load_rho_table(filepath):
    data = np.loadtxt(filepath)
    arr  = np.atleast_2d(data)
    if arr.shape[1] >= 2:
        T_vals   = arr[:, 0]
        rho_vals = arr[:, 2] if arr.shape[1] > 2 else arr[:, 1]
    else:
        s        = data.flatten()
        T_vals   = s[::2];  rho_vals = s[1::2]
    return lambda T: np.interp(T, T_vals, rho_vals, left=rho_vals[0], right=rho_vals[-1])

def load_nec_table(filepath):
    arr      = np.atleast_2d(np.loadtxt(filepath))
    T_vals   = arr[:, 0];  NEC_vals = arr[:, 1]
    return lambda T: np.interp(T, T_vals, NEC_vals, left=NEC_vals[0], right=NEC_vals[-1])

def load_sigma_table(filepath):
    d          = np.loadtxt(filepath).flatten()
    T_vals     = d[::2];  sigma_vals = d[1::2]
    return lambda T: np.interp(T, T_vals, sigma_vals, left=sigma_vals[0], right=sigma_vals[-1])


# ══════════════════════════════════════════════════════════════════════════════
class ArcSimulation:
# ══════════════════════════════════════════════════════════════════════════════

    def __init__(self, params, nx=80, ny=40, run_name="arc_sim"):
        self.p  = params
        self.nx = nx
        self.ny = ny
        self.Lx = params["Lx"]
        self.Ly = params["Ly"]
        self.dx = self.Lx / nx
        self.dy = self.Ly / ny
        self.ep = params.get("chamber_depth", 0.002)
        self.mat_e = MATERIALS[params["electrode_material"]]
        self.mat_f = MATERIALS[
            params.get("fin_material", params["electrode_material"])
        ]
        # runner_thickness : distance en x entre l'entrée (x=0) et le début des ailettes/électrodes.
        # Utilisé comme position de départ x_start dans le masque d'ailettes.
        self.runner_thickness = params.get("runner_thickness", params.get("fin_x_start", 0.020))
        self.SIG_ARC = 1e-3   # [m] largeur gaussienne Jz — UNE SEULE définition

        self.sigma_plasma = load_sigma_table(os.path.join(TABLES, "plasma_sigma.txt"))
        self.rho_plasma   = load_rho_table(  os.path.join(TABLES, "density.txt"))
        self.nec_plasma   = load_nec_table(  os.path.join(TABLES, "NEC.txt"))

        self._tmpdir   = "gawain_tmp"
        os.makedirs(self._tmpdir, exist_ok=True)
        self._run_name = run_name

        self._T         = None
        self._V         = None
        self.reader     = None
        self.config     = {}
        self._fin_mask    = None
        self._n_fins_crossed = 0
    
    def export_physics_log(self, filename="physics_log.txt"):


        # ----------------------------
        # Tempo
        # ----------------------------
        if not self._arc_t_history:
            return

        t = np.array(self._arc_t_history)
        x = np.array(self._arc_x_history)

        # ----------------------------
        # Velocidade do arco
        # ----------------------------
        v = np.gradient(x, t + 1e-12)

        # ----------------------------
        # Tensão de arco já calculada
        # ----------------------------
        t_v, V_arc = self._compute_arc_voltage_history()

        # interpolação para mesmo eixo
        V_interp = np.interp(t, t_v * 1e-6, V_arc)

        # ----------------------------
        # Temperatura nas paredes (eletrodos)
        # ----------------------------
        T = self._T.copy()
        wall_temp = None

        if T is not None:
            wall_temp = np.mean([
                np.nanmean(T[0, :]),
                np.nanmean(T[-1, :])
            ])
        else:
            wall_temp = 0.0

        # ----------------------------
        # Volume da câmara
        # ----------------------------
        volume = self.Lx * self.Ly * self.ep

        # ----------------------------
        # Pressão nas paredes (aprox)
        # p = rho * R * T  simplificado via energia
        # ----------------------------
        gamma = 5.0 / 3.0
        cv = 1e4

        rho_wall = 0.1

        if T is not None:
            T_wall = np.nanmean([
                np.nanmean(self._T[0, :]),
                np.nanmean(self._T[-1, :])
            ])
        else:
            T_wall = 300.0

        R_gas = 287.0

        pressure_pa = rho_wall * R_gas * T_wall
        pressure_bar = pressure_pa / 1e5

        # ----------------------------
        # EXPORT TXT
        # ----------------------------
        with open(filename, "w") as f:

            f.write("=== ARC PHYSICS LOG ===\n\n")

            f.write(f"Runner distance [m]: {self.runner_distance}\n")
            f.write(f"Runner thickness [m]: {self.runner_thickness}\n")
            f.write(f"Chamber volume [m3]: {volume}\n\n")
            f.write(f"Current [A]: {self.p['I']}\n")
            f.write(f"Magnetic field [T]: {self.p['B']}\n") 
            f.write(f"fin_width [m]: {self.p['fin_width']}\n") 
            f.write(f"electrode_material: {self.p['electrode_material']}\n")
            f.write(f"fin_material: {self.p.get('fin_material', self.p['electrode_material'])}\n\n")

            f.write("\n=== SUMMARY ===\n")
            f.write(f"Mean wall pressure [bar]: {pressure_bar:.6f}\n")
            f.write(f"Max velocity [m/s]: {np.max(v):.6f}\n")
            f.write(f"Max arc voltage [V]: {np.max(V_interp):.6f}\n")
            f.write(f"Min wall temperature [K]: {np.min(wall_temp):.6f}\n\n")

            f.write("\n=== Time Evolution ===\n")
            f.write("Time [us], ArcVoltage [V], ArcVelocity [m/s], WallTemp [K]\n")

            for i in range(len(t)):

                f.write(
                    f"{t[i]*1e6:.6e}, "
                    f"{V_interp[i]:.6e}, "
                    f"{v[i]:.6e}, "
                    f"{wall_temp:.6e}\n"
                )

    # ── Masque ailettes ───────────────────────────────────────────────────

    def _build_fin_mask(self, X, Y):
        # N = self.p.get("N_fins", 2)
        N = 2
        fw = self.p.get("fin_width", 0.002)
        # x_start : distance depuis l'entrée jusqu'au début des ailettes.
        # On accepte runner_thickness, fin_x_start ou runner_distance comme source.
        x_start = self.runner_thickness   # déjà résolu dans __init__
        self.runner_distance = x_start    # alias conservé pour export_physics_log
        Xp, Yp = X[:, :, 0], Y[:, :, 0]
        mask = np.zeros((self.nx, self.ny), dtype=bool)
        self._fin_y_centers = []
        for i in range(N):

            yc = self.Ly * (i + 1) / (N + 1)
            self._fin_y_centers.append(yc)

            condition_y = np.abs(Yp - yc) <= fw / 2.0
            print(f"Ailette {i} : nombre de mailles en y qui valident la condition : {np.sum(condition_y) / self.nx}")
            print(x_start)
            mask |= (np.abs(Yp - yc) <= fw / 2.0) & (Xp >= x_start)
            

        print("--- DIAGNOSTIC GEOMETRIE ---")
        print(f"Forme du masque : {mask.shape}")
        print(f"Nombre de mailles solides (True) : {np.sum(mask)} sur {mask.size}")  

        return mask



    # ── Condition initiale corrigée ───────────────────────────────────────────
    def _build_initial_condition(self, X, Y):
        gamma, cv, T_amb = 5.0 / 3.0, 1e4, 300.0
        rho_amb = 0.1
        sig = self.SIG_ARC

        # Position initiale de l'arc : 10 mm (0.01 m)
        x0_init = 0.01
        rho = np.full((self.nx, self.ny, 1), rho_amb)
        mz = np.zeros_like(rho)
        my = np.zeros_like(rho)

        # Température initiale : pic gaussien centré sur x0_init
        T = T_amb + 20000.0 * np.exp(-((X - x0_init)**2) / (2.0 * sig**2))
        fin3d = self._fin_mask[:, :, np.newaxis]
        T[fin3d] = T_amb

        # Pas de vitesse initiale artificielle : la force de Lorentz F = Jz×B
        # va accélérer naturellement le plasma depuis t=0.
        # Une vitesse initiale asymétrique crée un choc numérique qui
        # perturbe le barycentre thermique et fausse la localisation de l'arc.
        mx = np.zeros_like(rho)

        e = rho * (gamma - 1.0) * cv * T + 0.5 * (mx**2 + my**2 + mz**2) / (rho + 1e-30)
        e[fin3d] = rho_amb * (gamma - 1.0) * cv * T_amb

        Bz = np.full((self.nx, self.ny, 1), self.p["B"])
        Bx = np.zeros_like(Bz)
        By = np.zeros_like(Bz)

        return np.array([
            rho[..., 0], mx[..., 0], my[..., 0], mz[..., 0],
            e[..., 0],   Bx[..., 0], By[..., 0], Bz[..., 0]
        ])

    # ── Fonction source ───────────────────────────────────────────────────
    

    def _make_source_function(self):
        """
        Physique correcte du contacteur :
        ──────────────────────────────────
        Géométrie : domaine (x,y), courant électrique circulant en y entre
        les deux électrodes (y=0 → anode, y=Ly → cathode).
        Champ magnétique B extérieur selon z (hors-plan).

        Force de Lorentz :
            F = J × B  →  Fx = Jy · Bz     [N/m³]

        Cette force en +x propulse l'arc vers les ailettes.

        Poisson 2D :  ∇·(σ ∇φ) = 0
            φ = 1     en y = 0    (anode)
            φ = 0     en y = Ly   (cathode)
            ∂φ/∂x = 0 en x = 0 et x = Lx  (parois isolantes)

        Jy = σ · (-∂φ/∂y)   — courant en y
        Jx = σ · (-∂φ/∂x)   — courant en x (redistribution)
        """
        SIGMA_FLOOR = 1.0
        fin_mask    = self._fin_mask
        start_ratio = self.p.get("fins_start_ratio", 0.5)
        x_start     = start_ratio * self.Lx
        gamma, cv   = 5.0 / 3.0, 1e4
        I_arc       = self.p["I"]
        B_ext       = self.p["B"]
        ep          = self.ep
        dx, dy      = self.dx, self.dy
        nx, ny      = self.nx, self.ny

        _state = {"x0": 0.01, "t_prev": 0.0}
        self._arc_x_history = []
        self._arc_v_history = []
        self._arc_t_history = []

        def source_fn(state, X, Y, Z, t):
            dU = np.zeros_like(state)
            rho = state[0];  e = state[4]
            T   = e / ((rho + 1e-30) * (gamma - 1.0) * cv)
            T2  = T[:, :, 0]

            # ── 1. Conductivité σ(T) ─────────────────────────────────────
            sigma_3d = self.sigma_plasma(T)
            sigma_3d[fin_mask[:, :, np.newaxis]] = self.mat_f["sigma"]
            sigma2d  = np.maximum(sigma_3d[:, :, 0], SIGMA_FLOOR)

            # ── 2. Poisson ∇·(σ∇φ)=0, courant en y ──────────────────────
            #    BCs : φ=1 en j=0, φ=0 en j=ny-1
            #          ∂φ/∂x=0 en i=0 et i=nx-1  (Neumann)
            phi = self._poisson_phi_y(sigma2d)

            # ── 3. Densité de courant Jy = σ·(-∂φ/∂y) ───────────────────
            dphidy = np.zeros((nx, ny))
            dphidy[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2 * dy)
            dphidy[:, 0   ] = (phi[:, 1 ] - phi[:, 0  ]) / dy
            dphidy[:, -1  ] = (phi[:, -1] - phi[:, -2 ]) / dy

            Jy_unnorm = sigma2d * (-dphidy)
            Jy_unnorm[fin_mask] = 0.0

            # Normalisation : ∫ Jy dx ep = I  sur lignes y plasma
            plasma_rows = ~np.any(fin_mask, axis=0)        # (ny,) lignes sans ailette
            I_computed  = np.sum(Jy_unnorm, axis=0) * dx * ep   # (ny,)
            I_ref       = I_computed[plasma_rows]
            I_mean      = float(np.mean(np.abs(I_ref[np.abs(I_ref) > 1e-12]))) \
                          if np.any(np.abs(I_ref) > 1e-12) else 1.0
            scale = I_arc / (I_mean + 1e-12)
            Jy    = Jy_unnorm * scale

            # ── 4. Force de Lorentz Fx = Jy · Bz → propulsion en +x ─────
            Fx = Jy * B_ext
            dU[1][:, :, 0] += Fx
            dU[1][fin_mask, 0] = 0.0
            dU[2][fin_mask, 0] = 0.0

            # ── 5. Chauffage Joule Q = Jy²/σ ─────────────────────────────
            Q = Jy**2 / (sigma2d + 1e-12)
            Q[fin_mask] = 0.0
            dU[4][:, :, 0] += Q

            # ── 6. Rayonnement NEC ────────────────────────────────────────
            Qr = np.where(
                (T2 > 3000) & ~fin_mask,
                4.0 * np.pi * self.nec_plasma(T2), 0.0)
            dU[4][:, :, 0] -= Qr

            # ── 7. Localisation arc (barycentre de |Jy| en x) ────────────
            Jy_abs = np.abs(Jy)
            total  = Jy_abs.sum()
            if total > 1e-12:
                x0 = float(np.sum(Jy_abs * np.arange(nx)[:, np.newaxis])
                           / total) * dx
            else:
                x0 = _state["x0"]
            x0 = max(x0, _state["x0"])   # l'arc ne recule pas

            dt_loc = max(t - _state["t_prev"], 1e-9)
            v_arc  = (x0 - _state["x0"]) / dt_loc
            _state.update({"x0": x0, "t_prev": t})
            self._arc_x_history.append(x0)
            self._arc_v_history.append(v_arc)
            self._arc_t_history.append(t)

            if x0 > x_start and self._n_fins_crossed == 0:
                self._n_fins_crossed = 1

            return dU

        return source_fn
    

    def _poisson_phi_y(self, sigma2d):
        """Solveur ∇·(σ∇φ)=0 avec courant en y.

        BCs :
          φ = 1    en j=0    (anode, y=0)
          φ = 0    en j=ny-1 (cathode, y=Ly)
          ∂φ/∂x=0  en i=0 et i=nx-1  (parois isolantes)

        Assemblage FVM sparse vectorisé, résolution SuperLU directe.
        """
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import spsolve

        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        sigma  = sigma2d
        N      = nx * ny

        def hmean(a, b):
            return 2.0 * a * b / (a + b + 1e-30)

        sig_xp = hmean(sigma[:-1, :], sigma[1:, :])   # (nx-1, ny)
        sig_yp = hmean(sigma[:, :-1], sigma[:, 1:])   # (nx,   ny-1)

        ii = np.repeat(np.arange(nx), ny)
        jj = np.tile(np.arange(ny),   nx)
        nn = ii * ny + jj

        rows, cols, vals = [], [], []
        b = np.zeros(N)

        # Dirichlet j=0 (anode φ=1)
        m0 = (jj == 0)
        rows.append(nn[m0]); cols.append(nn[m0]); vals.append(np.ones(m0.sum()))
        b[nn[m0]] = 1.0

        # Dirichlet j=ny-1 (cathode φ=0)
        mL = (jj == ny - 1)
        rows.append(nn[mL]); cols.append(nn[mL]); vals.append(np.ones(mL.sum()))

        # Nœuds intérieurs
        mi   = ~m0 & ~mL
        ii_i = ii[mi]; jj_i = jj[mi]; nn_i = nn[mi]

        # Flux y (Dirichlet)
        an  = sig_yp[ii_i, jj_i]             / dy**2
        as_ = sig_yp[ii_i, jj_i - 1]         / dy**2

        # Flux x (Neumann aux bords → pas de contribution sur i=0 et i=nx-1)
        ae  = np.where(ii_i < nx-1, sig_xp[np.minimum(ii_i,   nx-2), jj_i] / dx**2, 0.0)
        aw  = np.where(ii_i > 0,   sig_xp[np.maximum(ii_i-1, 0),    jj_i] / dx**2, 0.0)

        ac = ae + aw + an + as_

        rows.append(nn_i);     cols.append(nn_i);     vals.append(ac)
        rows.append(nn_i);     cols.append(nn_i + 1); vals.append(-an)   # j+1
        rows.append(nn_i);     cols.append(nn_i - 1); vals.append(-as_)  # j-1
        me = (ii_i < nx-1)
        rows.append(nn_i[me]); cols.append(nn_i[me] + ny); vals.append(-ae[me])
        mw = (ii_i > 0)
        rows.append(nn_i[mw]); cols.append(nn_i[mw] - ny); vals.append(-aw[mw])

        r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
        A = csr_matrix((v, (r, c)), shape=(N, N))
        phi_flat = spsolve(A, b)
        phi = np.nan_to_num(phi_flat.reshape(nx, ny), nan=0.5)
        phi[:, 0]    = 1.0
        phi[:, -1]   = 0.0
        return phi

    def _compute_wall_pressure(self, rho, e, fin_mask):
        gamma = 5.0 / 3.0

        # pressão termodinâmica local
        p = (gamma - 1.0) * e  # Pa

        # paredes: topo + base
        wall_mask = np.zeros_like(fin_mask)
        wall_mask[:, 0] = True
        wall_mask[:, -1] = True

        p_wall = p[wall_mask]

        p_mean = np.mean(p_wall) if p_wall.size > 0 else 0.0
        return p_mean / 1e5  # bar
    
    def get_current_density_field(self, frame_idx=None):
        """Calcule Jy auto-cohérent (courant en y) à partir du dump demandé."""
        gamma, cv   = 5.0 / 3.0, 1e4
        SIGMA_FLOOR = 1.0
        try:
            rhos = self.reader.get_data("density").squeeze()
            es   = self.reader.get_data("energy").squeeze()
            rho2 = rhos[frame_idx] if (rhos.ndim == 3 and frame_idx is not None) else \
                   (rhos[-1] if rhos.ndim == 3 else rhos)
            e2   = es[frame_idx]   if (es.ndim   == 3 and frame_idx is not None) else \
                   (es[-1]   if es.ndim   == 3 else es)
        except Exception:
            rho2 = np.full((self.nx, self.ny), 0.1)
            e2   = rho2 * (gamma - 1.0) * cv * 300.0

        T2      = e2 / (np.maximum(rho2, 1e-8) * (gamma - 1.0) * cv)
        sigma2d = np.maximum(
            self.sigma_plasma(T2[:, :, np.newaxis])[:, :, 0], SIGMA_FLOOR)
        if self._fin_mask is not None:
            sigma2d[self._fin_mask] = self.mat_f["sigma"]

        phi    = self._poisson_phi_y(sigma2d)
        dphidy = np.zeros((self.nx, self.ny))
        dphidy[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2 * self.dy)
        dphidy[:, 0]    = (phi[:, 1]  - phi[:, 0])   / self.dy
        dphidy[:, -1]   = (phi[:, -1] - phi[:, -2])  / self.dy

        Jy_unnorm = sigma2d * (-dphidy)
        if self._fin_mask is not None:
            Jy_unnorm[self._fin_mask] = 0.0

        plasma_rows = ~np.any(self._fin_mask, axis=0) if self._fin_mask is not None \
                      else np.ones(self.ny, dtype=bool)
        I_computed  = np.sum(Jy_unnorm, axis=0) * self.dx * self.ep
        I_ref       = I_computed[plasma_rows]
        I_mean      = float(np.mean(np.abs(I_ref[np.abs(I_ref) > 1e-12]))) \
                      if np.any(np.abs(I_ref) > 1e-12) else 1.0
        return Jy_unnorm * (self.p["I"] / (I_mean + 1e-12))

    # ── Run ───────────────────────────────────────────────────────────────

    def run(self, t_end=5e-5):
        nx, ny = self.nx, self.ny
        x = np.linspace(0, self.Lx, nx)
        y = np.linspace(0, self.Ly, ny)
        z = np.array([0.0])
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        self._X, self._Y, self._Z = X, Y, Z

        self._fin_mask       = self._build_fin_mask(X, Y)   # inclut runner_mask via _build_runner_mask
        self._n_fins_crossed = 0
        self._arc_x_history  = []
        self._arc_v_history  = []
        self._arc_t_history  = []

        IC = self._build_initial_condition(X, Y)
        IC = IC[:, :, :, np.newaxis]

        config = {
            "run_name":          self._run_name,
            "output_dir":        self._tmpdir,
            "cfl":               0.5,
            "mesh_shape":        (nx, ny, 1),
            "mesh_size":         (self.Lx, self.Ly, self.Ly / ny),
            "mesh_grid":         (X, Y, Z),
            "t_max":             t_end,
            "n_dumps":           10,
            "initial_condition": IC,
            "boundary_type":     ["outflow", "reflective", "periodic"],
            "adi_idx":           5.0 / 3.0,
            "integrator":        "euler",
            "fluxer":            "hll",   # utilisé par Parameters pour la validation
            "with_mhd":          True,
        }
        self.config = config

        h5_path = os.path.join(self._tmpdir, f"{self._run_name}.h5")
        try:
            os.remove(h5_path)
        except FileNotFoundError:
            pass

        params   = io.Parameters(config)
        solution = nu.MHDSolutionVector()
        solution.set_state(params)

        # ── Intégrateur avec fluxer masqué ────────────────────────────────
        integrator = params.create_integrator()
        integrator.fluxer = SolidMaskHLLFluxer(self._fin_mask)
        integrator.fluxer.set_flux_function(with_mhd=True)
        # ──────────────────────────────────────────────────────────────────

        output = io.Output(params, solution)
        clock  = nu.Clock(params)
        # Source créée UNE SEULE fois — état cinématique partagé
        source_fn = self._make_source_function()

        # État cible pour réinitialisation post-pas des ailettes :
        # densité et pression identiques au plasma ambiant, vitesse nulle.
        # NE PAS utiliser rho_solid — cela recréerait la discontinuité à chaque pas.
        gamma, cv, T_amb = 5.0 / 3.0, 1e4, 300.0
        rho_amb = 0.1
        IC[0][self._fin_mask, :] = rho_amb
        IC[1][self._fin_mask, :] = 0.0
        IC[2][self._fin_mask, :] = 0.0
        IC[3][self._fin_mask, :] = 0.0
        IC[4][self._fin_mask, :] = rho_amb * (gamma - 1.0) * cv * T_amb

        IC_fin        = IC.copy()

        while not clock.is_end():
            if clock.is_output():
                output.dump(solution, time=clock.current_time)

            dt    = solution.calculate_timestep()
            t     = clock.current_time
            state = solution.data

            dU                = source_fn(state, self._X, self._Y, self._Z, t)
            integrator.source = dU
            solution          = integrator.integrate(solution)

            # ── Clamp thermique : évite les emballements numériques ──────────────
            rho_d = solution.data[0]
            e_d   = solution.data[4]
            T_d   = e_d / (np.maximum(rho_d, 1e-8) * (gamma - 1.0) * cv)
            T_clamped = np.clip(T_d, 300.0, 60000.0)
            solution.data[4] = T_clamped * np.maximum(rho_d, 1e-8) * (gamma - 1.0) * cv

            # Filet ailettes (NaN/négatifs seulement)
            rho_fin = solution.data[0][self._fin_mask, :]
            if np.any(np.isnan(rho_fin)) or np.any(rho_fin < 0):
                solution.data[0][self._fin_mask, :] = rho_amb
                solution.data[4][self._fin_mask, :] = rho_amb * (gamma-1.0)*cv*T_amb

            clock.tick(dt)
        
        self.reader = Reader(h5_path)
        self._load()
        self.export_physics_log()
        

    # ── Chargement résultats ──────────────────────────────────────────────

    def _load(self):
        d   = self.reader
        rho = np.array(d.get_data("density")[-1])
        mx  = np.array(d.get_data("xmomentum")[-1])
        my  = np.array(d.get_data("ymomentum")[-1])
        e   = np.array(d.get_data("energy")[-1])
        vx  = mx / (rho + 1e-30);  vy = my / (rho + 1e-30)
        self._V = np.stack([vx, vy], axis=-1)
        self._T = e / ((rho + 1e-30) * (5.0/3.0 - 1.0) * 1e4)

    # ── Nettoyage ─────────────────────────────────────────────────────────

    def cleanup(self):
        h5_path = os.path.join(self._tmpdir, f"{self._run_name}.h5")
        try:
            if self.reader is not None:
                self.reader.close()
        except Exception:
            pass
        try:
            if os.path.exists(h5_path):
                os.remove(h5_path)
        except Exception:
            try:
                os.rename(h5_path, h5_path + f".bak.{int(time.time())}")
            except Exception:
                pass

    # ── Accesseurs ────────────────────────────────────────────────────────

    def get_temperature_field(self): return self._T
    def get_velocity_field(self):    return self._V

    def get_sigma_field(self):
        s = self.sigma_plasma(self._T)
        if self._fin_mask is not None:
            m = self._fin_mask
            if s.ndim == 3: s[m, :] = self.mat_f["sigma"]
            else:            s[m]    = self.mat_f["sigma"]
        return s

    def get_rho_field(self):  return self.rho_plasma(self._T)
    def get_nec_field(self):  return self.nec_plasma(self._T)

    def arc_x_final(self):
        T = self._T.copy()
        if self._fin_mask is not None:
            if T.ndim == 3: T[self._fin_mask, :] = 0.0
            else:            T[self._fin_mask]    = 0.0
        idx = np.unravel_index(np.argmax(T), T.shape)
        return float(idx[0] * self.dx)

    # ── Build map ─────────────────────────────────────────────────────────

    def build_map(self):
        n  = self.config["n_dumps"]
        dt = self.config["t_max"] / n
        gamma, cv = 5.0 / 3.0, 1e4

        es   = self.reader.get_data("energy").squeeze()
        rhos = self.reader.get_data("density").squeeze()
        mxs  = self.reader.get_data("xmomentum").squeeze()
        mys  = self.reader.get_data("ymomentum").squeeze()

        frames, vxf, vyf, Tmax = [], [], [], []
        map_int = np.zeros((self.nx, self.ny))

        for k in range(n):
            rho = rhos[k];  e = es[k];  mx = mxs[k];  my = mys[k]
            T   = e / ((rho + 1e-30) * (gamma - 1.0) * cv)
            vx  = mx / (rho + 1e-30);  vy = my / (rho + 1e-30)
            if self._fin_mask is not None:
                vx[self._fin_mask] = np.nan
                vy[self._fin_mask] = np.nan
                Tp = T.copy();  Tp[self._fin_mask] = np.nan
            else:
                Tp = T
            frames.append(Tp);  vxf.append(vx);  vyf.append(vy)
            Tmax.append(np.nanmax(Tp))
            map_int += np.nan_to_num(Tp) * dt

        return frames, vxf, vyf, Tmax, map_int

    # ── Extract features ──────────────────────────────────────────────────

    def extract_features(self):
        I, Lx, Ly = self.p["I"], self.Lx, self.Ly
        fw, ep    = self.p["fin_width"], self.ep

        T  = self.get_temperature_field()
        V  = self.get_velocity_field()
        s2 = np.squeeze(self.get_sigma_field())
        T2 = np.squeeze(T)

        G  = np.sum(s2 * self.dy * ep / self.dx, axis=1)
        R  = 1.0 / (G + 1e-12)

        active = (np.max(T2, axis=1) > 3500.0) & (np.mean(s2, axis=1) > 1e3)
        V_res  = np.sum(R[active]) * I

        n_pairs  = 1 + max(self._n_fins_crossed, 0)
        arc_voltage = V_res + n_pairs * (self.mat_e["Vc"] + self.mat_e["Va"])

        E2   = (R * I / self.dx)[:, np.newaxis]
        P    = np.sum(s2[active, :] * E2[active]**2) * self.dx * self.dy * ep
        V_th = P / (I + 1e-12)

        wall = np.concatenate([T2[0, :], T2[-1, :]])
        gx   = np.gradient(T2, self.dx, axis=0)
        gy   = np.gradient(T2, self.dy, axis=1)

        v_mean     = float(np.mean(np.linalg.norm(V, axis=-1)))
        arc_x      = float(self.arc_x_final())
        t_end      = self.config.get("t_max", 5e-6)
        start_ratio = self.p.get("fins_start_ratio", 0.35)
        fin_vol    = self.p["N_fins"] * fw * Lx * (1 - start_ratio)

        return {
            "arc_voltage":           arc_voltage,
            "arc_voltage_resistive": V_res,
            "n_fins_crossed":        self._n_fins_crossed,
            "therm_voltage":         V_th,
            "wall_temp_max":         float(np.max(wall)),
            "wall_temp_mean":        float(np.mean(wall)),
            "arc_velocity_mean":     v_mean,
            "arc_x_final":           arc_x,
            "thermal_gradient_max":  float(np.max(np.sqrt(gx**2 + gy**2))),
            "energy_dissipated":     float(arc_voltage * I * t_end),
            "arc_quench_time_est":   float(Lx / (v_mean + 1.0) / (arc_voltage / 100.0 + 1.0)),
            "fin_utilization":       float(np.clip(fin_vol / (Lx * Ly), 0, 1)),
            "chamber_aspect_ratio":  float(Lx / Ly),
            "runner_thickness":      self.runner_thickness,
        }


    def _compute_arc_voltage_history(self):

        if not self._arc_t_history:
            return np.array([0.0]), np.array([0.0])

        I = self.p["I"]

        # ─────────────────────────────────────────────
        # Materiais
        # ─────────────────────────────────────────────

        Va_e = self.mat_e["Va"]
        Vc_e = self.mat_e["Vc"]

        Va_f = self.mat_f["Va"]
        Vc_f = self.mat_f["Vc"]

        ep = self.ep

        # ─────────────────────────────────────────────
        # Géométrie
        # ─────────────────────────────────────────────

        x_start = self.p.get("fins_start_ratio", 0.5) * self.Lx

        n_fins = self.p.get("N_fins", 1)

        # ─────────────────────────────────────────────
        # Plasma conductivity
        # ─────────────────────────────────────────────

        T_arc_typ = 20000.0

        sig_arc = float(
            self.sigma_plasma(np.array([T_arc_typ]))[0]
        )

        sig_gauss = 1e-3

        A_arc = np.sqrt(2.0 * np.pi) * sig_gauss * ep

        # ─────────────────────────────────────────────
        # Historiques
        # ─────────────────────────────────────────────

        t_arr = np.array(self._arc_t_history)

        x_arr = np.array(self._arc_x_history)

        V_arc_hist = []

        x0_initial = 0.01

        # ─────────────────────────────────────────────
        # Calcul tension
        # ─────────────────────────────────────────────

        for x0 in x_arr:

            # Longueur arc
            L_arc = max(x0 - x0_initial, 1e-4)

            # Résistance plasma
            R_arc = L_arc / (sig_arc * A_arc + 1e-12)

            # Tension colonne
            V_col = I * R_arc

            # =========================================================
            # CAS 1 : arc avant les ailettes
            # =========================================================

            if x0 <= x_start:

                # électrode ↔ plasma ↔ électrode

                V_sheath = Va_e + Vc_e

            # =========================================================
            # CAS 2 : arc dans la zone ailettes
            # =========================================================

            else:

                # Interface haute :
                # plasma ↔ électrode

                V_top = Va_e + Vc_f

                # Interface basse :
                # plasma ↔ électrode

                V_bottom = Va_e + Vc_f

                # Entre ailettes :
                # plasma ↔ ailette

                V_between = (n_fins - 1) * (Va_f + Vc_f)

                V_sheath = (
                    V_top
                    + V_bottom
                    + V_between
                )

            # Tension totale

            V_arc = V_col + V_sheath

            V_arc_hist.append(V_arc)

        return t_arr * 1e6, np.array(V_arc_hist)


    # ── Visualisation ─────────────────────────────────────────────────────

    def plot_animation(self, frames, vxf, vyf, Tmax, map_int, t_max, n_dumps):


        fig, ax = plt.subplots(2, 4, figsize=(22, 10), constrained_layout=True)

        t   = np.linspace(0, t_max, n_dumps)
        xmm = np.linspace(0, self.Lx * 1e3, self.nx)
        ymm = np.linspace(0, self.Ly * 1e3, self.ny)
        step = max(1, self.nx // 16)
        xq, yq = xmm[::step], ymm[::step]

        fin_ov = np.zeros((self.nx, self.ny))
        if self._fin_mask is not None:
            fin_ov[self._fin_mask] = 1.0

        # ── Échelle dynamique : calculée sur frames[1:] pour ignorer le pic t=0 ──
        # On garde 300 K comme plancher ; le plafond est le max global hors t=0
        # pour que la colorbar reste stable pendant toute l'animation.
        T_all_dynamic = np.stack(frames[1:])   # shape (n_dumps-1, nx, ny)
        vmin = 300
        vmax = float(np.nanmax(T_all_dynamic))
        vmax = max(vmax, vmin + 1)   # sécurité si tout est plat

        # ── Panneau température : initialisé à frames[1] (premier vrai instant) ──
        im00 = ax[0, 0].imshow(
            frames[1].T, origin='lower',
            extent=[0, self.Lx * 1e3, 0, self.Ly * 1e3],
            vmin=vmin, vmax=vmax, aspect='auto', cmap='plasma'
        )
        ax[0, 0].contour(xmm, ymm, fin_ov.T, levels=[0.5], colors='white', linewidths=1.5)

        vx0 = np.nan_to_num(vxf[1][::step, ::step]).T
        vy0 = np.nan_to_num(vyf[1][::step, ::step]).T
        sp0 = np.sqrt(vx0**2 + vy0**2) + 1e-6

        qv = ax[0, 0].quiver(
            xq, yq, vx0 / sp0, vy0 / sp0, sp0,
            cmap='cool', scale=30, width=0.004, alpha=0.8
        )

        fig.colorbar(im00, ax=ax[0, 0], label='T [K]')
        ax[0, 0].set(xlabel="x [mm]", ylabel="y [mm]",
                     title=f"Temperature + velocity — t={t[1]*1e6:.2f} µs")

        ax[0, 1].plot(t * 1e6, Tmax, marker='o', color='tomato')
        ax[0, 1].set(xlabel="t [µs]", ylabel="T_max [K]", title="Max temperature evolution")
        ax[0, 1].grid(True, alpha=0.3)

        sp_full0 = np.sqrt(np.nan_to_num(vxf[1])**2 + np.nan_to_num(vyf[1])**2)
        im02 = ax[0, 2].imshow(
            sp_full0.T, origin='lower',
            extent=[0, self.Lx * 1e3, 0, self.Ly * 1e3],
            aspect='auto', cmap='cool',
            vmin=0, vmax=max(sp_full0.max(), 1.0)
        )
        ax[0, 2].contour(xmm, ymm, fin_ov.T, levels=[0.5], colors='gray', linewidths=1.5)
        fig.colorbar(im02, ax=ax[0, 2], label='|v| [m/s]')
        ax[0, 2].set(xlabel="x [mm]", ylabel="y [mm]", title="|v| [m/s]")

        # ── Arc voltage ─────────────────────────────────────────────
        t_v, V_arc = self._compute_arc_voltage_history()
        ax[1, 0].plot(t_v, V_arc, color='darkorange', linewidth=2, drawstyle='steps-post')
        ax[1, 0].set(xlabel="t [µs]", ylabel="V_arc [V]", title="Arc voltage evolution")
        ax[1, 0].grid(True, alpha=0.3)

        x_start_val = self.p.get("fins_start_ratio", 0.35) * self.Lx
        n_fins_val  = self.p.get("N_fins", 0)
        Vc_a        = self.mat_e["Vc"] + self.mat_e["Va"]

        x_arr_v   = np.array(self._arc_x_history)
        cross_idx = np.searchsorted(x_arr_v, x_start_val)

        if 0 < cross_idx < len(t_v):
            ax[1, 0].axvline(
                t_v[cross_idx],
                color='steelblue',
                linestyle='--',
                linewidth=1.2,
                alpha=0.8
            )

        im11 = ax[1, 1].imshow(
            map_int.T, origin='lower',
            extent=[0, self.Lx * 1e3, 0, self.Ly * 1e3],
            aspect='auto', cmap='plasma'
        )
        ax[1, 1].contour(xmm, ymm, fin_ov.T, levels=[0.5], colors='white', linewidths=1.5)
        fig.colorbar(im11, ax=ax[1, 1], label='T·dt [K·s]')
        ax[1, 1].set_title("Temperature integral over time")

        # ============================================================
        # GEOMETRIE + MAILLAGE + CONDITIONS LIMITES
        # ============================================================

        ax_geom = ax[1, 2]
        

        # Fond du domaine fluide
        geom = np.zeros((self.nx, self.ny))

        # Ailettes
        if self._fin_mask is not None:
            geom[self._fin_mask] = 1.0

        # Affichage domaine
        im_geom = ax_geom.imshow(
            geom.T,
            origin='lower',
            extent=[0, self.Lx * 1e3, 0, self.Ly * 1e3],
            aspect='equal',
            cmap='Greys'
        )

        # ============================================================
        # DESSIN DU MAILLAGE ELEMENTS FINIS
        # ============================================================

        # lignes verticales
        for i in range(self.nx + 1):
            xg = i * self.dx * 1e3
            ax_geom.plot(
                [xg, xg],
                [0, self.Ly * 1e3],
                color='lightgray',
                linewidth=0.4,
                alpha=0.6
            )

        # lignes horizontales
        for j in range(self.ny + 1):
            yg = j * self.dy * 1e3
            ax_geom.plot(
                [0, self.Lx * 1e3],
                [yg, yg],
                color='lightgray',
                linewidth=0.4,
                alpha=0.6
            )

        # ============================================================
        # CONDITIONS LIMITES
        # ============================================================

        # Gauche : entrée / électrode
        ax_geom.plot(
            [0, 0],
            [0, self.Ly * 1e3],
            color='red',
            linewidth=4,
            label='Electrode / Inlet'
        )

        # Droite : sortie
        ax_geom.plot(
            [self.Lx * 1e3, self.Lx * 1e3],
            [0, self.Ly * 1e3],
            color='blue',
            linewidth=4,
            label='Outflow'
        )

        # Haut : paroi réfléchissante
        ax_geom.plot(
            [0, self.Lx * 1e3],
            [self.Ly * 1e3, self.Ly * 1e3],
            color='green',
            linewidth=4,
            label='Reflective wall'
        )

        # Bas : paroi réfléchissante
        ax_geom.plot(
            [0, self.Lx * 1e3],
            [0, 0],
            color='green',
            linewidth=4
        )

        # ============================================================
        # CONTOUR DES AILETTES
        # ============================================================

        if self._fin_mask is not None:
            ax_geom.contour(
                xmm,
                ymm,
                self._fin_mask.T,
                levels=[0.5],
                colors='black',
                linewidths=2.0
            )

        # ============================================================
        # TITRES
        # ============================================================

        ax_geom.set_title("Geometry + finite elements + BCs")

        ax_geom.set_xlabel("x [mm]")
        ax_geom.set_ylabel("y [mm]")

        ax_geom.legend(loc='upper right', fontsize=8)

        # --- Plot Jz (densité de courant) — initialisé à frame 1, échelle dynamique ---
        # Précalcul du Jz_max global sur tous les dumps hors t=0 pour une
        # colorbar stable (évite les sauts de couleur dus à la convergence initiale).
        Jz_frames = [self.get_current_density_field(frame_idx=i) for i in range(1, n_dumps)]
        Jz_global_max = max(
            float(np.nanmax(np.where(jz > 0, jz, np.nan))) if np.any(jz > 0) else 1.0
            for jz in Jz_frames
        )
        Jz_global_min = max(Jz_global_max * 1e-5, 1e2)

        Jz_field = Jz_frames[0]   # frame 1 (indice 0 dans la liste)
        Jz_plot  = np.where(Jz_field > 0, Jz_field, np.nan)
        im_jz = ax[0, 3].imshow(
            Jz_plot.T, origin='lower',
            extent=[0, self.Lx * 1e3, 0, self.Ly * 1e3],
            aspect='auto', cmap='hot',
            norm=matplotlib.colors.LogNorm(vmin=Jz_global_min, vmax=Jz_global_max)
        )
        ax[0, 3].contour(xmm, ymm, fin_ov.T, levels=[0.5], colors='cyan', linewidths=1.5)
        fig.colorbar(im_jz, ax=ax[0, 3], label='Jy [A/m²]')
        ax[0, 3].set(xlabel="x [mm]", ylabel="y [mm]",
                     title=f"Current Density Jy — t={t[1]*1e6:.2f} µs")

        # --- Panneau position de l'arc vs temps (ax[1, 3]) ---
        if self._arc_t_history and self._arc_x_history:
            t_arc = np.array(self._arc_t_history) * 1e6
            x_arc = np.array(self._arc_x_history) * 1e3
            ax[1, 3].plot(t_arc, x_arc, color='crimson', linewidth=2)
            ax[1, 3].axhline(
                self.p.get("fins_start_ratio", 0.5) * self.Lx * 1e3,
                color='gray', linestyle='--', linewidth=1, alpha=0.7,
                label='Fin start'
            )
            ax[1, 3].set(xlabel="t [µs]", ylabel="x_arc [mm]", title="Arc position vs time")
            ax[1, 3].legend(fontsize=8)
            ax[1, 3].grid(True, alpha=0.3)
        else:
            ax[1, 3].set_visible(False)

        # ── animation update ─────────────────────────────────────────
        # L'animation commence à i=1 (frame index 1) pour ignorer t=0.
        # La colorbar de température est fixe sur [vmin, vmax] calculé hors t=0.
        # La colorbar de Jz est fixe sur [Jz_global_min, Jz_global_max] idem.
        def update(i):
            # i parcourt 1..n_dumps-1
            im00.set_data(frames[i].T)
            # Échelle T dynamique : recalcule vmax sur le frame courant seulement
            T_cur = frames[i]
            cur_max = float(np.nanmax(T_cur))
            cur_max = max(cur_max, vmin + 1)
            im00.set_clim(vmin, cur_max)

            # Jz : utiliser la liste précalculée (index décalé de 1)
            Jz_cur = Jz_frames[i - 1]
            Jz_clipped = np.where(Jz_cur > 0, Jz_cur, np.nan)
            im_jz.set_data(Jz_clipped.T)

            vxi = np.nan_to_num(vxf[i][::step, ::step]).T
            vyi = np.nan_to_num(vyf[i][::step, ::step]).T
            spi = np.sqrt(vxi**2 + vyi**2) + 1e-6

            qv.set_UVC(vxi / spi, vyi / spi, spi)

            spf = np.sqrt(np.nan_to_num(vxf[i])**2 + np.nan_to_num(vyf[i])**2)
            im02.set_data(spf.T)
            im02.set_clim(0, max(spf.max(), 1.0))

            ax[0, 0].set_title(f"Temperature + velocity — t={t[i]*1e6:.2f} µs")
            ax[0, 2].set_title(f"|v| [m/s] — t={t[i]*1e6:.2f} µs")
            ax[0, 3].set_title(f"Current Density Jy — t={t[i]*1e6:.2f} µs")

        ani = FuncAnimation(
            fig,
            update,
            frames=range(1, len(frames)),   # démarre à 1, ignore t=0
            interval=200,
            blit=False
        )

        # ── SAVE GIF ────────────────────────────────────────────────
        gif_path = f"animation_{self._run_name}_{int(time.time())}.gif"
        writer = PillowWriter(fps=2)
        ani.save(gif_path, writer=writer, dpi=120)

        print(f"Saved GIF to: {gif_path}")

        plt.show()


# ── Utilitaires ───────────────────────────────────────────────────────────

def _cleanup():
    sim = globals().get('sim')
    if sim and hasattr(sim, 'cleanup'):
        sim.cleanup()

atexit.register(_cleanup)


def compute(params):
    sim   = ArcSimulation(params)
    sim.run()
    feats = sim.extract_features()
    sim.cleanup()
    return {**params, **feats}


def plot(params, run_name):
    sim = ArcSimulation(params, run_name=run_name)
    sim.run()
    frames, vxf, vyf, Tmax, map_int = sim.build_map()
    sim.plot_animation(frames, vxf, vyf, Tmax, map_int,
                       sim.config['t_max'], sim.config['n_dumps'])


# ── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.chdir(GAWAIN_TMP)

    params = {
        "I":             50,
        "B":             0.02,
        "Lx":            0.040,
        "Ly":            0.011,
        "chamber_depth": 0.0025,
        "runner_thickness": 0.020,   # x_start des ailettes (milieu de la chambre, 20 mm)
        "N_fins":    2,
        "fin_width": 0.001,          # 1 mm — cas 2 splitters
        "electrode_material": "copper",
        "fin_material":       "steel",
    }

    sim = ArcSimulation(params)
    sim.run()

    feats = sim.extract_features()
    print("\n=== Résultats de la simulation ===")
    for k, v in feats.items():
        print(f"  {k:30s} = {v:.4g}")

    frames, vxf, vyf, Tmax, map_int = sim.build_map()
    sim.plot_animation(frames, vxf, vyf, Tmax, map_int,
                       sim.config['t_max'], sim.config['n_dumps'])