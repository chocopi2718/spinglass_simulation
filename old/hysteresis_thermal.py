import numpy as np
import mlx.core as mx
import os
import multiprocessing as mp
import plotly.express as px
import pandas as pd
from scipy.stats import linregress
from tqdm import tqdm
import time
import gc
import matplotlib.pyplot as plt

from spin_sim_core import (
    compute_dipolar_matrices_all_axes,
    run_mc_step,
    update_ddi_fields_dense,
    compute_observables,
    get_unique_filename,
    generate_disordered_system,
    get_paramagnetic_pstate
)

# -----------------------------------------------------------------------------
# 0. Safety & Optimization Flags
# -----------------------------------------------------------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


# -----------------------------------------------------------------------------
# 1. Sweep Logic (Thermal Hysteresis & Susceptibility)
# -----------------------------------------------------------------------------
def compute_chi(Bprobe, spins, occupied_indices, mu_s, T, K_aniso, n_aniso, iterations_per_step_chi, dense_matrices, ddi_scale_val, gamma, mcsteps_after_ddi_calculation):
    
    H_ext_vec = np.array([0.0, 0.0, 0.0])

    spins_probe = spins.copy()

    for i in range(iterations_per_step_chi):
        compressed_ddi = update_ddi_fields_dense(spins_probe, dense_matrices, occupied_indices, ddi_scale_val)
        run_mc_step(spins_probe, mcsteps_after_ddi_calculation, T, H_ext_vec, K_aniso, n_aniso, compressed_ddi, mu_s, occupied_indices, True, gamma)
        
    M_avg = np.mean(spins_probe[occupied_indices], axis=0) * mu_s if len(occupied_indices) > 0 else np.zeros(3)
    noprobe = M_avg[2]

    Blong = np.random.choice([1, -1]) * Bprobe
    H_ext_vec = np.array([0.0, 0.0, Blong])
    
    for i in range(iterations_per_step_chi):
        compressed_ddi = update_ddi_fields_dense(spins_probe, dense_matrices, occupied_indices, ddi_scale_val)
        run_mc_step(spins_probe, mcsteps_after_ddi_calculation, T, H_ext_vec, K_aniso, n_aniso, compressed_ddi, mu_s, occupied_indices, True, gamma)
        
    M_avg = np.mean(spins_probe[occupied_indices], axis=0) * mu_s if len(occupied_indices) > 0 else np.zeros(3)
    yesprobe = M_avg[2]

    chi1 = (yesprobe - noprobe) / Blong
    return chi1

def compute_thermal_loop(args):
    Tmax, Tmin, Tstep, T_relax, dim, relax_steps_aging, concentration, gamma, anisotropy_magnitude, iterations_per_step, iterations_per_step_chi, relax_steps_0, Bprobe, run_id, ddi_scale, mcsteps_after_ddi_calculation = args
    
    try:
        mu_s = 7.0
        anisotropy_normal = np.array([0.0, 0.0, 1.0])
        unique_seed = 2006 + run_id
        positions_angstrom, types, vacancies_bool = generate_disordered_system(dim, concentration, seed=unique_seed)
        occupied_indices = np.where(~vacancies_bool)[0]
        occupied_positions_angstrom = positions_angstrom[occupied_indices]
        
        lattice_dims_nm = np.array([dim*5.175, dim*5.175, dim*10.75]) * 0.1
        occupied_positions_nm = occupied_positions_angstrom * 0.1
        raw_x, raw_y, raw_z = compute_dipolar_matrices_all_axes(occupied_positions_nm, lattice_dims_nm)
        
        MX_DDI_x = mx.array(raw_x)
        MX_DDI_y = mx.array(raw_y)
        MX_DDI_z = mx.array(raw_z)
        MX_DDI_x_T = mx.array(raw_x.T)
        MX_DDI_y_T = mx.array(raw_y.T)
        mx.eval(MX_DDI_x, MX_DDI_y, MX_DDI_z, MX_DDI_x_T, MX_DDI_y_T)
        dense_matrices = (MX_DDI_x, MX_DDI_y, MX_DDI_z, MX_DDI_x_T, MX_DDI_y_T)
        
        nos = len(positions_angstrom)
        spins = np.zeros((nos, 3))
        
        H_ext_vec = np.array([0.0, 0.0, 0.0])
        
        get_paramagnetic_pstate(spins, relax_steps_0, occupied_indices, Tmax, anisotropy_magnitude, anisotropy_normal, mu_s, dense_matrices, ddi_scale, H_ext_vec, gamma, mcsteps_after_ddi_calculation)
        
        results = []
        step_index = 0 

        # --- COOLING SWEEP (Tmax to Tmin) ---
        Tts_down = np.round(np.arange(Tmax, Tmin - 1e-5, -Tstep), decimals=3)
        for T in Tts_down:
            
            if T_relax is not None and np.isclose(T, T_relax) and relax_steps_aging > 0:
                for _ in range(relax_steps_aging):
                    compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)
                    run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
            
            total_accepted = 0
            total_trials = 0
            for _ in range(iterations_per_step):
                compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)
                acc_count = run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                total_accepted += acc_count
                total_trials += mcsteps_after_ddi_calculation 
            
            acceptance_rate = total_accepted / total_trials if total_trials > 0 else 0.0

            current_spins = spins[occupied_indices].copy()
            current_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale) 

            chi1 = compute_chi(Bprobe, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
            
            mx_val, mz, e_zeeman, e_ddi, gamma_e = compute_observables(spins, current_ddi, H_ext_vec, occupied_indices, mu_s, gamma)
            
            results.append((T_relax, relax_steps_aging, T, chi1, 'Cooling', mx_val, mz, e_zeeman, e_ddi, gamma_e, step_index, current_spins, current_ddi, acceptance_rate))
            step_index += 1

        # --- HEATING SWEEP (Tmin to Tmax) ---
        Tts_up = np.round(np.arange(Tmin, Tmax + 1e-5, Tstep), decimals=3)
        for T in Tts_up:
            total_accepted = 0
            total_trials = 0
            for _ in range(iterations_per_step):
                compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)
                acc_count = run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                total_accepted += acc_count
                total_trials += mcsteps_after_ddi_calculation
            
            acceptance_rate = total_accepted / total_trials if total_trials > 0 else 0.0

            current_spins = spins[occupied_indices].copy()
            current_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)

            chi1 = compute_chi(Bprobe, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
            
            mx_val, mz, e_zeeman, e_ddi, gamma_e = compute_observables(spins, current_ddi, H_ext_vec, occupied_indices, mu_s, gamma)
            
            results.append((T_relax, relax_steps_aging, T, chi1, 'Heating', mx_val, mz, e_zeeman, e_ddi, gamma_e, step_index, current_spins, current_ddi, acceptance_rate))
            step_index += 1
            
        return results

    finally:
        if 'MX_DDI_x' in locals(): del MX_DDI_x
        if 'MX_DDI_y' in locals(): del MX_DDI_y
        if 'MX_DDI_z' in locals(): del MX_DDI_z
        if 'MX_DDI_x_T' in locals(): del MX_DDI_x_T
        if 'MX_DDI_y_T' in locals(): del MX_DDI_y_T
        if 'dense_matrices' in locals(): del dense_matrices
        try: mx.clear_cache()
        except: pass
        gc.collect()


def save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, ddi_scale, iterations_per_step_chi, sim_params):
    all_results = []
    ht_map = {}
    spins_map = {}
    fields_map = {}

    for batch in results_pack:
        for row in batch:
            T_relax_val = row[0] if row[0] is not None else 'None'
            Relax_Steps_Val = row[1]
            T_val = row[2]
            
            step_idx = row[10]
            spin_config = row[11]
            field_config = row[12]
            acc_rate = row[13] 

            all_results.append((
                T_relax_val, Relax_Steps_Val, round(T_val, 2), 
                row[3], row[4], row[5], row[6], row[7], row[8], row[9], gamma, acc_rate
            ))
            
            if step_idx not in ht_map:
                ht_map[step_idx] = T_val
                spins_map[step_idx] = []
                fields_map[step_idx] = []
                
            spins_map[step_idx].append(spin_config)
            fields_map[step_idx].append(field_config)

    cols = ["T_relax", "Relax_Steps", "Temperature", "chi_1_val", "direction", "Mx", "Mz", "Abs_E_Zeeman", "Abs_E_DDI", "Gamma_E", "gamma", "Acceptance_Rate"]
    
    df_all = pd.DataFrame(all_results, columns=cols)
    
    def assign_base_state(row):
        t_val = str(row['T_relax'])
        steps_val = row['Relax_Steps']
        if t_val == 'None':
            return "Standard Cooling/Heating"
        else:
            return f"Aged ({t_val} K, {steps_val} steps)"

    df_all['base_state'] = df_all.apply(assign_base_state, axis=1)
    
    obs_cols = ["chi_1_val", "Mx", "Mz", "Abs_E_Zeeman", "Abs_E_DDI", "Gamma_E", "Acceptance_Rate"]

    df_avg = (
        df_all.groupby(["base_state", "T_relax", "Relax_Steps", "Temperature", "direction"], as_index=False)
        .agg(**{f"{c}_mean": (c, "mean") for c in obs_cols},
             **{f"{c}_std": (c, lambda x: x.std(ddof=1) / np.sqrt(n_cycles)) for c in obs_cols})
    )
    
    df_avg.sort_values(by=["base_state", "Temperature"], inplace=True)
    
    os.makedirs("results/hysteresis_thermal", exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    fname_base = f'QuantumThermal_dim{dim}_{n_cycles}cyc_{concentration}conc_gamma{gamma}_aniso{anisotropy}_ddi{ddi_scale}_MC{iterations_per_step}_Bprobe{Bprobe}_chiStep{iterations_per_step_chi}'
    
    params_file = get_unique_filename(f"results/hysteresis_thermal/{timestamp}_sim_params_{fname_base}.txt")
    with open(params_file, 'w') as f:
        f.write("Simulation Parameters:\n" + "-"*30 + "\n")
        for k, v in sim_params.items():
            f.write(f"{k}: {v}\n")
    print(f"Saved Simulation Parameters to: {params_file}")

    agg_npz_name = get_unique_filename(f"results/hysteresis_thermal/{timestamp}_Aggregated_Curves_{fname_base}.npz")
    np.savez(agg_npz_name, data_matrix=df_avg.to_numpy())
    print(f"Saved Aggregated Curves to: {agg_npz_name}")

    plot_configs = [
        ("chi_1_val", "Susceptibility \u03c71", "Linear Susceptibility (chi1) vs Temperature"),
        ("Mz", "Magnetization Z", "Magnetization Z vs Temperature"),
        ("Mx", "Magnetization X", "Magnetization X vs Temperature"),
        ("Abs_E_DDI", "Energy (meV)", "Absolute Dipolar Energy vs Temperature"),
        ("Gamma_E", "Energy (meV)", "Gamma Tunneling Energy vs Temperature"),
        ("Acceptance_Rate", "Acceptance Rate", "Spin Flip Acceptance Rate")
    ]

    base_states = df_avg['base_state'].unique()
    
    cmap = plt.get_cmap('tab10')
    state_colors = {}
    color_idx = 0
    for state in base_states:
        if "Standard" in state:
            state_colors[state] = "black"
        else:
            state_colors[state] = cmap(color_idx % 10)
            color_idx += 1

    for col_base, y_label, title_text in plot_configs:
        safe_filename_png = get_unique_filename(f"results/hysteresis_thermal/{timestamp}_{col_base}.png")
        
        plt.figure(figsize=(10, 6))
        
        for state in base_states:
            state_df = df_avg[df_avg['base_state'] == state]
            color = state_colors[state]
            
            for direction in state_df['direction'].unique():
                sub_df = state_df[state_df['direction'] == direction]
                
                ls = '-' if direction == 'Cooling' else '--'
                label = f"{state} {direction}"
                
                plt.errorbar(sub_df['Temperature'], sub_df[f"{col_base}_mean"], yerr=sub_df[f"{col_base}_std"],
                             label=label, color=color, linestyle=ls, marker='o', capsize=4, markersize=6)
                
        plt.title(title_text, fontsize=16)
        plt.xlabel("Temperature (K)", fontsize=14)
        plt.ylabel(y_label, fontsize=14)
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.legend(fontsize=10, loc='best')
        plt.tight_layout()
        
        plt.savefig(safe_filename_png, dpi=300)
        plt.close()

if __name__ == '__main__':
    import random
    mp.set_start_method("spawn", force=True)
    
    n_cycles = 100
    dim = 10
    concentration = 20
    gamma = 1e-3
    anisotropy = 1.5
    Bprobe = 0.1
    iterations_per_step = 100
    iterations_per_step_chi = 3
    relax_steps_0 = 10
    mcsteps_after_ddi_calculation = dim**3
    DDI_SCALE = 1e-4

    Tmax = 1.5
    Tmin = 0.0
    Tstep = 0.05
    
    T_relax_list = [None, 0.3]
    T_relax_steps_list = [100]

    sim_params = {
        "n_cycles": n_cycles, "dim": dim, "concentration": concentration, 
        "gamma": gamma, "anisotropy": anisotropy, "Bprobe": Bprobe, 
        "iterations_per_step": iterations_per_step, "iterations_per_step_chi": iterations_per_step_chi, 
        "relax_steps_0": relax_steps_0, "mcsteps_after_ddi_calculation": mcsteps_after_ddi_calculation, 
        "DDI_SCALE": DDI_SCALE, "Tmax": Tmax, "Tmin": Tmin, "Tstep": Tstep, 
        "T_relax_list": T_relax_list, "T_relax_steps_list": T_relax_steps_list
    }

    task_args = []
    run_id = 0


    for T_relax in T_relax_list:
        if T_relax is None:
            for _ in range(n_cycles):
                 task_args.append((Tmax, Tmin, Tstep, T_relax, dim, 0, concentration, gamma,
                                   anisotropy, iterations_per_step, iterations_per_step_chi, 
                                   relax_steps_0, Bprobe, run_id, DDI_SCALE, mcsteps_after_ddi_calculation))
                 run_id += 1
        else:
            for steps in T_relax_steps_list:
                for _ in range(n_cycles):
                    task_args.append((Tmax, Tmin, Tstep, T_relax, dim, steps, concentration, gamma,
                                      anisotropy, iterations_per_step, iterations_per_step_chi, 
                                      relax_steps_0, Bprobe, run_id, DDI_SCALE, mcsteps_after_ddi_calculation))
                    run_id += 1
                    
    random.shuffle(task_args)

    print(f"Starting {len(task_args)} thermal hysteresis simulations with quantum tunneling...")
    
    with mp.Pool(processes=8) as pool:
        results_pack = list(tqdm(pool.imap_unordered(compute_thermal_loop, task_args), total=len(task_args)))

    save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, DDI_SCALE, iterations_per_step_chi, sim_params)

    