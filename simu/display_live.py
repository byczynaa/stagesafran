import os
import argparse
import time as t
import matplotlib.pyplot as plt

PRESSURE_MAX = 2.8

LOGS = "/Users/eliocairoli/codes/stagesafran/simu"
if os.path.exists(LOGS):
    os.chdir(LOGS)

keys = [
    "B","runner_thickness","N_fins","fin_width","fin_spacing","fin_material","electrode_material",
    "I","Lx","Ly","arc_voltage","therm_voltage","wall_temp_max","wall_temp_mean",
    "arc_velocity_mean","arc_x_final","thermal_gradient_max","energy_dissipated",
    "arc_quench_time_est","fin_utilization","chamber_aspect_ratio","n_fins_crossed",
    "arc_voltage_resistive","wall_pressure_max"
]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str)
    parser.add_argument("--size", type=int, default=None, help="Nombre maximal de points/itérations à afficher")
    args, _ = parser.parse_known_args()
    return args

args = parse_args()
run_name = args.run_name if args.run_name else "default"
max_size = args.size

filename = "logs_" + run_name + ".txt"

plt.ion()

# --- FIGURE 1 : Historique Temporel ---
fig1, (ax1_left, ax1_right) = plt.subplots(1, 2, figsize=(12, 5), num=f"{run_name} - Time History")
fig1.suptitle(f"Sequential History: {run_name}", fontsize=13, fontweight='bold')

line_tension, = ax1_left.plot([], [], '.-', color='darkorange', label="Arc Voltage (V)")
ax1_left.set_xlabel("Optimization Iterations", fontweight='bold')
ax1_left.set_ylabel("Arc Voltage [V]", fontweight='bold')
ax1_left.grid(True, linestyle=":", alpha=0.6)
ax1_left.legend(loc="upper left")

line_pression, = ax1_right.plot([], [], '.-', color='crimson', label="Max Pressure (bar)")
ax1_right.axhline(PRESSURE_MAX, color="red", linestyle="--", lw=1.2, label=f"Limit ({PRESSURE_MAX} bar)")
ax1_right.set_xlabel("Optimization Iterations", fontweight='bold')
ax1_right.set_ylabel("Pressure [bar]", fontweight='bold')
ax1_right.grid(True, linestyle=":", alpha=0.6)
ax1_right.legend(loc="upper left")


# --- FIGURE 2 : Performance & Faisabilité ---
fig2, (ax2_left, ax2_right) = plt.subplots(1, 2, figsize=(12, 5), num=f"{run_name} - Performance & Feasibility")
fig2.suptitle(f"Optimization Analysis: {run_name}", fontsize=13, fontweight='bold')

line_best_tension, = ax2_left.plot([], [], '.-', color='gray', alpha=0.7, label="Best Overall Voltage")
line_best_tension_feasible, = ax2_left.plot([], [], '.-', color='green', lw=2, label="Best Feasible Voltage")
ax2_left.set_xlabel("Optimization Iterations", fontweight='bold')
ax2_left.set_ylabel("Max Voltage [V]", fontweight='bold')
ax2_left.grid(True, linestyle=":", alpha=0.6)
ax2_left.legend(loc="lower right")

points, = ax2_right.plot([], [], 'o', color='#1f77b4', alpha=0.8, label="Evaluated Sample")
ax2_right.axvspan(0.0, PRESSURE_MAX, color='lightblue', alpha=0.4, label="Feasible Region")
ax2_right.axvline(PRESSURE_MAX, color='red', linestyle='--', lw=1.5, label="Max Pressure Limit")
ax2_right.set_xlabel("Max Pressure [bar]", fontweight='bold')
ax2_right.set_ylabel("Arc Voltage [V]", fontweight='bold')
ax2_right.grid(True, linestyle=":", alpha=0.6)
ax2_right.legend(loc="upper left")

try:
    fig1.canvas.manager.window.move(50, 100)
    fig2.canvas.manager.window.move(700, 100)
except Exception:
    pass

its = []
tensions = []
pressures = []
arr_best_tension = []
arr_best_tension_feasible = []

best_tension = 0.0
best_tension_feasible = 0.0

print(f"En attente de données dans {filename}...")

while not os.path.exists(filename):
    plt.pause(0.5)

plt.show(block=False)

def update_plots():
    """Met à jour les données et rafraîchit le canevas GUI proprement."""
    line_tension.set_data(its, tensions)
    line_pression.set_data(its, pressures)
    
    line_best_tension.set_data(its, arr_best_tension)
    line_best_tension_feasible.set_data(its, arr_best_tension_feasible)
    points.set_data(pressures, tensions)

    for ax in (ax1_left, ax1_right, ax2_left, ax2_right):
        ax.relim()
        ax.autoscale_view()

    fig1.canvas.draw()
    fig2.canvas.draw()
    fig1.canvas.flush_events()
    fig2.canvas.flush_events()

with open(filename, "r") as f:
    it = 0
    while True:
        if max_size is not None and it >= max_size:
            print(f"Limite atteinte : {max_size} points affichés.")
            break

        current_pos = f.tell()
        line = f.readline()
        
        # Si pas de nouvelle ligne complète, on met à jour les événements GUI et on attend
        if not line or not line.endswith('\n'):
            f.seek(current_pos)
            fig1.canvas.flush_events()
            fig2.canvas.flush_events()
            plt.pause(0.2)
            continue
        
        try: 
            parts = line.strip().split(";")
            if len(parts) < len(keys):
                continue

            dic = dict(zip(keys, parts))
            
            it += 1
            its.append(it)
            v = float(dic["arc_voltage"])
            p = float(dic["wall_pressure_max"])
            
            tensions.append(v) 
            pressures.append(p)

            if v > best_tension:
                best_tension = v

            if p <= PRESSURE_MAX and v > best_tension_feasible: 
                best_tension_feasible = v
            
            arr_best_tension.append(best_tension)
            arr_best_tension_feasible.append(best_tension_feasible if best_tension_feasible > 0 else None)

            # Mise à jour graphique
            update_plots()
            
        except (ValueError, IndexError, KeyError):
            continue

# Une fois la lecture terminée ou interrompue, on passe en mode blocage interactif
plt.ioff()
plt.show()