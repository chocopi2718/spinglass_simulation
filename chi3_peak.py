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
    compute_observables,
    generate_disordered_system,
    get_paramagnetic_pstate,
    get_unique_filename,
    run_mc_step,
    update_ddi_fields_dense,
)

# -----------------------------------------------------------------------------
# 0. Safety & Optimization Flags
# -----------------------------------------------------------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# -----------------------------------------------------------------------------
# 1. Sweep Logic
# -----------------------------------------------------------------------------

def get_Hts(Hmax, H_step):
    Hts = np.arange(Hmax, -1e-5, -H_step)
    return np.round(Hts, decimals=3)

def get_last_indices(Hts):
    last_indices = []
    for i in range(len(Hts)):
        if i == len(Hts) - 1:
            last_indices.append(i)
        elif not np.isclose(Hts[i], Hts[i+1]):
            last_indices.append(i)
    return np.array(last_indices)

def compute_chi(Bfields, Ht, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale_val, gamma, mcsteps_after_ddi_calculation):
    
    mz_list = []
    
    for HzB in Bfields:
        spins_probe = spins.copy()
        H_ext_vec = np.array([Ht, 0.0, HzB])
        
        for i in range(iterations_per_step_chi):
            compressed_ddi = update_ddi_fields_dense(spins_probe, dense_matrices, occupied_indices, ddi_scale_val)
            run_mc_step(spins_probe, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
            
        M_avg = np.mean(spins_probe[occupied_indices], axis=0) * mu_s if len(occupied_indices) > 0 else np.zeros(3)
        mz_list.append(M_avg[2])

    y = np.array(mz_list)
    x = Bfields
    
    ones = np.ones_like(x)
    A = np.vstack([x**3, x, ones]).T
    
    c, residuals, rank, s = np.linalg.lstsq(A, y, rcond=None)
    
    chi3 = c[0]
    chi1 = c[1]
    
    return chi1, chi3, mz_list

def compute_chi_vs_Ht(args):
    gamma, Hmax, H_step, dim, concentration, anisotropy_magnitude, T, iterations_per_step, iterations_per_step_chi, relax_steps_0, Bfields, run_id, ddi_scale, mcsteps_after_ddi_calculation, H_t_sample = args
    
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
        H_ext_relax = np.array([Hmax, 0.0, 0.0])
        get_paramagnetic_pstate(
            spins,
            relax_steps_0,
            occupied_indices,
            T,
            anisotropy_magnitude,
            anisotropy_normal,
            mu_s,
            dense_matrices,
            ddi_scale,
            H_ext_relax,
            gamma,
            mcsteps_after_ddi_calculation,
        )
        
        results = []
        mz_hl_data = [] # To collect Mz vs Hl measurements
        Hts_down = get_Hts(Hmax, H_step)
        last_indices_down = get_last_indices(Hts_down)
        
        step_index = 0 

        # --- DOWN SWEEP ---
        for i, Ht in enumerate(Hts_down):
            H_ext_vec = np.array([Ht, 0.0, 0.0])
            
            total_accepted = 0
            total_trials = 0

            for j in range(iterations_per_step):
                compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)
                acc_count = run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                
                total_accepted += acc_count
                total_trials += mcsteps_after_ddi_calculation 
            
            acceptance_rate = total_accepted / total_trials if total_trials > 0 else 0.0

            if i in last_indices_down:
                current_spins = spins[occupied_indices].copy()
                current_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale) 

                chi1, chi3, mz_list = compute_chi(Bfields, Ht, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
                
                # Check if this Ht is one of the requested sampling points
                if any(np.isclose(Ht, ht_samp, atol=1e-3) for ht_samp in H_t_sample):
                    mz_hl_data.append((Ht, 'Down', mz_list))

                mx_val, mz, e_zeeman, e_ddi, gamma_e = compute_observables(spins, current_ddi, H_ext_vec, occupied_indices, mu_s, gamma)
                
                results.append((Ht, chi1, chi3, 'Down', mx_val, mz, e_zeeman, e_ddi, gamma_e, step_index, current_spins, current_ddi, acceptance_rate))
                step_index += 1

        # --- UP SWEEP ---
        Hts_up = np.arange(0, Hmax + 1e-5, H_step)
        for Ht in Hts_up:
            H_ext_vec = np.array([Ht, 0.0, 0.0])
            
            total_accepted = 0
            total_trials = 0
            
            for j in range(iterations_per_step):
                compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)
                acc_count = run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                
                total_accepted += acc_count
                total_trials += mcsteps_after_ddi_calculation
            
            acceptance_rate = total_accepted / total_trials if total_trials > 0 else 0.0

            current_spins = spins[occupied_indices].copy()
            current_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)

            chi1, chi3, mz_list = compute_chi(Bfields, Ht, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
            
            if any(np.isclose(Ht, ht_samp, atol=1e-3) for ht_samp in H_t_sample):
                mz_hl_data.append((Ht, 'Up', mz_list))
            
            mx_val, mz, e_zeeman, e_ddi, gamma_e = compute_observables(spins, current_ddi, H_ext_vec, occupied_indices, mu_s, gamma)
            
            results.append((Ht, chi1, chi3, 'Up', mx_val, mz, e_zeeman, e_ddi, gamma_e, step_index, current_spins, current_ddi, acceptance_rate))
            step_index += 1
            
        return results, mz_hl_data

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


def save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bfields, Temperature, iterations_per_step_chi, ddi_scale, sim_params):
    all_results = []
    mz_hl_aggregated = []
    
    ht_map = {}
    spins_map = {}
    fields_map = {}

    for batch_tuple in results_pack:
        batch, mz_hl = batch_tuple
        
        mz_hl_aggregated.extend(mz_hl)

        for row in batch:
            Ht_val = row[0]
            chi1_val = row[1]
            chi3_val = row[2]
            dir_val = row[3]
            mx_val = row[4]
            mz_val = row[5]
            ez_val = row[6]
            eddi_val = row[7]
            gamma_e = row[8]
            step_idx = row[9]
            spin_config = row[10]
            field_config = row[11]
            acc_rate = row[12]

            all_results.append((
                round(Ht_val, 2), 
                chi1_val, chi3_val, dir_val, mx_val, mz_val, ez_val, eddi_val, gamma_e, gamma, acc_rate
            ))
            
            if step_idx not in ht_map:
                ht_map[step_idx] = Ht_val
                spins_map[step_idx] = []
                fields_map[step_idx] = []
                
            spins_map[step_idx].append(spin_config)
            fields_map[step_idx].append(field_config)

    cols = ["Ht", "chi_1_val", "chi_3_val", "direction", "Mx", "Mz", "Abs_E_Zeeman", "Abs_E_DDI", "Gamma_E", "gamma", "Acceptance_Rate"]
    
    df_all = pd.DataFrame(all_results, columns=cols)
    
    chi_cols = ["chi_1_val", "chi_3_val"]
    obs_cols = ["Mx", "Mz", "Abs_E_Zeeman", "Abs_E_DDI", "Gamma_E", "Acceptance_Rate"]
    all_numeric = chi_cols + obs_cols

    df_avg = (
        df_all.groupby(["Ht", "direction"], as_index=False)
        .agg(**{f"{c}_mean": (c, "mean") for c in all_numeric},
             **{f"{c}_std": (c, lambda x: x.std(ddof=1) / np.sqrt(n_cycles)) for c in all_numeric})
    )
    
    df_avg.sort_values(by=["Ht"], inplace=True)
    
    os.makedirs("results/chi3", exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    max_Bprobe = Bfields[-1] if len(Bfields) > 0 else 0
    fname_base = f'dim{dim}_{n_cycles}cycles_{concentration}conc_gamma{gamma}_aniso{anisotropy}_ddi{ddi_scale}_MCsteps{iterations_per_step}_Bprobe{max_Bprobe}_T{Temperature}_chiStep{iterations_per_step_chi}'

    params_file = get_unique_filename(f"results/chi3/{timestamp}_sim_params_{fname_base}.txt")
    with open(params_file, "w") as f:
        f.write("Simulation Parameters:\n" + "-"*30 + "\n")
        for k, v in sim_params.items():
            f.write(f"{k}: {v}\n")
    print(f"Saved Simulation Parameters to: {params_file}")
    
    agg_npz_name = get_unique_filename(f"results/chi3/{timestamp}_Aggregated_Curves_{fname_base}.npz")
    np.savez(agg_npz_name, data_matrix=df_avg.to_numpy())
    
    print(f"Saved Aggregated Curves to: {agg_npz_name}")

    plot_configs = [
        ("chi_1_val", "Susceptibility chi1", "Linear Susceptibility (chi1)"),
        ("chi_3_val", "Susceptibility chi3", "Nonlinear Susceptibility (chi3)"),
        ("Mz", "Magnetization Z", "Magnetization Z (Normalized)"),
        ("Mx", "Magnetization X", "Magnetization X (Normalized)"),
        ("Abs_E_DDI", "Energy (meV)", "Absolute Dipolar Energy (Normalized)"),
        ("Gamma_E", "Energy (meV)", "Gamma Tunneling Energy (Normalized)"),
        ("Acceptance_Rate", "Acceptance Rate", "Spin Flip Acceptance Rate")
    ]

    # Standard Observable Plots
    for col_base, y_label, title_text in plot_configs:
        safe_filename_png = get_unique_filename(f"results/chi3/{timestamp}_{col_base}.png")
        
        plt.figure(figsize=(10, 6))
        
        for direction in df_avg['direction'].unique():
            sub_df = df_avg[df_avg['direction'] == direction]
            
            ls = '-' if direction == 'Down' else '--'
            label = f"Unaged {direction}"
            color = 'blue' if direction == 'Down' else 'red'
            
            plt.errorbar(sub_df['Ht'], sub_df[f"{col_base}_mean"], yerr=sub_df[f"{col_base}_std"],
                         label=label, color=color, linestyle=ls, marker='o', capsize=4, markersize=6)
                
        plt.title(f"{title_text} (Gamma={gamma}, DDI={ddi_scale})", fontsize=16)
        plt.xlabel("Ht (T)", fontsize=14)
        plt.ylabel(y_label, fontsize=14)
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.legend(fontsize=10, loc='best')
        plt.tight_layout()
        
        plt.savefig(safe_filename_png, dpi=300)
        plt.close()

    # --- Mz vs H_l PLOTS ---
    if mz_hl_aggregated:
        # Group runs by Ht and direction
        grouped_mz = {}
        for Ht_val, direction, mz_list in mz_hl_aggregated:
            Ht_round = round(Ht_val, 3)
            key = (Ht_round, direction)
            if key not in grouped_mz:
                grouped_mz[key] = []
            grouped_mz[key].append(mz_list)

        # Compute average across cycles and plot
        for (Ht_val, direction), mz_arrays in grouped_mz.items():
            mz_matrix = np.array(mz_arrays)
            mz_mean = np.mean(mz_matrix, axis=0)
            mz_err = np.std(mz_matrix, axis=0, ddof=1) / np.sqrt(n_cycles) if n_cycles > 1 else np.zeros_like(mz_mean)

            plt.figure(figsize=(8, 6))
            color = 'purple' if direction == 'Down' else 'orange'
            
            plt.errorbar(Bfields, mz_mean, yerr=mz_err, label=f"{direction} sweep", color=color, marker='o', capsize=4)
            plt.title(f"Magnetization vs Longitudinal Field (H_t = {Ht_val} T)", fontsize=16)
            plt.xlabel("H_l (T)", fontsize=14)
            plt.ylabel("Mz (Normalized)", fontsize=14)
            plt.grid(True, linestyle=':', alpha=0.7)
            plt.legend(fontsize=10, loc='best')
            plt.tight_layout()

            ht_label = f"{Ht_val:.1f}"
            direction_label = direction.lower()
            safe_mz_name = get_unique_filename(
                f"results/chi3/{timestamp}_Mz_vs_Hl_Ht{ht_label}_{direction_label}.png"
            )
            plt.savefig(safe_mz_name, dpi=300)
            plt.close()
            print(f"Saved Mz vs H_l plot for H_t={Ht_val}T ({direction}) to: {safe_mz_name}")

if __name__ == '__main__':
    import random
    mp.set_start_method("spawn", force=True)
    
    n_cycles = 16
    dim = 8
    concentration = 20
    gamma = 1e-3
    anisotropy = 1.0
    Temperature = 0.1
    Hmax = 7
    H_step = 0.2
    
    Bprobe = 0.05
    Bsteps = 13
    Bfields = np.linspace(-Bprobe, Bprobe, Bsteps)

    iterations_per_step = 100
    iterations_per_step_chi = 100
    relax_steps_0 = 10
    mcsteps_after_ddi_calculation = dim**3
    DDI_SCALE = 1e-4

    # Sample points for tracking Mz vs H_l
    H_t_sample = [0.0, 2.0, 3.6, 5.0]
    max_Bprobe = Bfields[-1] if len(Bfields) > 0 else 0

    sim_params = {
        "n_cycles": n_cycles,
        "dim": dim,
        "concentration": concentration,
        "gamma": gamma,
        "anisotropy": anisotropy,
        "Temperature": Temperature,
        "Hmax": Hmax,
        "H_step": H_step,
        "Bprobe": max_Bprobe,
        "Bsteps": Bsteps,
        "Bfields": Bfields.astype(float).tolist(),
        "iterations_per_step": iterations_per_step,
        "iterations_per_step_chi": iterations_per_step_chi,
        "relax_steps_0": relax_steps_0,
        "mcsteps_after_ddi_calculation": mcsteps_after_ddi_calculation,
        "DDI_SCALE": DDI_SCALE,
        "H_t_sample": H_t_sample,
    }

    task_args = []
    run_id = 0
    
    for _ in range(n_cycles):
         task_args.append((gamma, Hmax, H_step, dim, concentration, 
                           anisotropy, Temperature, iterations_per_step, iterations_per_step_chi, 
                           relax_steps_0, Bfields, run_id, DDI_SCALE, mcsteps_after_ddi_calculation, H_t_sample))
         run_id += 1
                    
    random.shuffle(task_args)

    print(f"Starting {len(task_args)} production simulations...")
    
    with mp.Pool(processes=8) as pool:
        results_pack = list(tqdm(pool.imap_unordered(compute_chi_vs_Ht, task_args), total=len(task_args)))

    # Notice Bfields is now passed directly instead of max_Bprobe, for x-axis scale on the new plot.
    save_and_plot_results(
        results_pack,
        dim,
        n_cycles,
        concentration,
        gamma,
        anisotropy,
        iterations_per_step,
        Bfields,
        Temperature,
        iterations_per_step_chi,
        DDI_SCALE,
        sim_params,
    )