from typing import Any
import numpy as np
import mlx.core as mx
import os
import multiprocessing as mp
import plotly.express as px
import pandas as pd
from scipy.stats import linregress
from scipy.optimize import curve_fit
from tqdm import tqdm
import time
import gc
import matplotlib.pyplot as plt

# Import shared physics engine, matrix logic, and helpers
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
# 1. Safety & Optimization Flags
# -----------------------------------------------------------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# -----------------------------------------------------------------------------
# 2. Sweep Logic Helpers
# -----------------------------------------------------------------------------

def get_Hts(Hmax, H_relax, H_relax_steps, H_step):
    if H_relax is None:
        Hts = np.arange(Hmax, -1e-5, -H_step)
    else:
        Hts_above = np.arange(Hmax, H_relax - 1e-8, -H_step)
        H_relax_insert = np.full(H_relax_steps, H_relax)
        Hts_below = np.arange(H_relax - H_step, -H_step, -H_step)
        Hts = np.concatenate((Hts_above, H_relax_insert, Hts_below))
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
    
    return chi1, chi3

def chi1_aging_model(x, A, a, b):
    return A * np.exp(-a * x) + b

def compute_chi_vs_Ht(args):
    gamma, Hmax, H_step, H_relax, dim, H_relax_steps, concentration, anisotropy_magnitude, T, iterations_per_step, iterations_per_step_aging, iterations_per_step_chi, relax_steps_0, Bfields, run_id, ddi_scale, mcsteps_after_ddi_calculation, H_track_start = args
    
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
        
        H_ext_vec_init = np.array([Hmax, 0.0, 0.0])
        get_paramagnetic_pstate(spins, relax_steps_0, occupied_indices, T, anisotropy_magnitude, anisotropy_normal, mu_s, dense_matrices, ddi_scale, H_ext_vec_init, gamma, mcsteps_after_ddi_calculation)
        
        results = []
        Hts_down = get_Hts(Hmax, H_relax, H_relax_steps, H_step)
        last_indices_down = get_last_indices(Hts_down)
        
        step_index = 0 

        tracking_active = False
        S_ref = None
        autocorr_trace = []
        chi1_aging_trace = []

        # --- DOWN SWEEP ---
        for i, Ht in enumerate(Hts_down):
            H_ext_vec = np.array([Ht, 0.0, 0.0])
            
            total_accepted = 0
            total_trials = 0
            
            if not tracking_active and Ht <= H_track_start + 1e-5:
                tracking_active = True
                S_ref = spins[occupied_indices].copy()

            current_iterations_per_step = (
                iterations_per_step_aging
                if H_relax is not None and np.isclose(Ht, H_relax)
                else iterations_per_step
            )
            for j in range(current_iterations_per_step):
                compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)
                acc_count = run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                
                total_accepted += acc_count
                total_trials += mcsteps_after_ddi_calculation 

                if tracking_active:
                    current_spins = spins[occupied_indices]
                    C_t = np.mean(np.sum(S_ref * current_spins, axis=1))
                    autocorr_trace.append(C_t)
            
            acceptance_rate = total_accepted / total_trials if total_trials > 0 else 0.0
            
            # Track chi1 evolution during the aging/relaxation hold (Ht == H_relax).
            if H_relax is not None and np.isclose(Ht, H_relax):
                chi1_relax, _ = compute_chi(
                    Bfields, Ht, spins, occupied_indices, mu_s, T,
                    anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi,
                    dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation
                )
                chi1_aging_trace.append(chi1_relax)

            if i in last_indices_down:
                current_spins = spins[occupied_indices].copy()
                current_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale) 

                chi1, chi3 = compute_chi(Bfields, Ht, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
                mx_val, mz, e_zeeman, e_ddi, gamma_e = compute_observables(spins, current_ddi, H_ext_vec, occupied_indices, mu_s, gamma)
                
                results.append((H_relax, H_relax_steps, Ht, chi1, chi3, 'Down', mx_val, mz, e_zeeman, e_ddi, gamma_e, step_index, current_spins, current_ddi, acceptance_rate))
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

            chi1, chi3 = compute_chi(Bfields, Ht, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
            
            mx_val, mz, e_zeeman, e_ddi, gamma_e = compute_observables(spins, current_ddi, H_ext_vec, occupied_indices, mu_s, gamma)
            
            results.append((H_relax, H_relax_steps, Ht, chi1, chi3, 'Up', mx_val, mz, e_zeeman, e_ddi, gamma_e, step_index, current_spins, current_ddi, acceptance_rate))
            step_index += 1
            
        return results, autocorr_trace, chi1_aging_trace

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

def save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, max_Bprobe, Temperature, iterations_per_step_chi, ddi_scale, H_track_start, sim_params):
    all_results = []
    autocorr_data = {}
    chi1_aging_data = {}
    fit_params_by_hrelax = {}
    aging_h_vals = []
    aging_steps_list = []
    aging_chi1_mean_list = []
    aging_chi1_sem_list = []
    
    ht_map = {}
    spins_map = {}
    fields_map = {}

    for batch_tuple in results_pack:
        batch, trace, chi1_aging_trace = batch_tuple
        
        if len(batch) > 0:
            row = batch[0]
            h_val = str(row[0]) if row[0] is not None else 'None'
            steps_val = row[1]
            b_state = "Reference" if h_val == 'None' else f"Relaxed ({h_val} T, {steps_val} steps)"
            
            if b_state not in autocorr_data:
                autocorr_data[b_state] = []
            autocorr_data[b_state].append(trace)
            
            if row[0] is not None and len(chi1_aging_trace) > 0:
                if row[0] not in chi1_aging_data:
                    chi1_aging_data[row[0]] = []
                chi1_aging_data[row[0]].append(chi1_aging_trace)

        for row in batch:
            H_relax_val = row[0] if row[0] is not None else 'None'
            Relax_Steps_Val = row[1]
            Ht_val = row[2]
            chi1_val = row[3]
            chi3_val = row[4]
            dir_val = row[5]
            mx_val = row[6]
            mz_val = row[7]
            ez_val = row[8]
            eddi_val = row[9]
            gamma_e = row[10]
            step_idx = row[11]
            spin_config = row[12]
            field_config = row[13]
            acc_rate = row[14]

            all_results.append((
                H_relax_val, Relax_Steps_Val, round(Ht_val, 2), 
                chi1_val, chi3_val, dir_val, mx_val, mz_val, ez_val, eddi_val, gamma_e, gamma, acc_rate
            ))
            
            if step_idx not in ht_map:
                ht_map[step_idx] = Ht_val
                spins_map[step_idx] = []
                fields_map[step_idx] = []
                
            spins_map[step_idx].append(spin_config)
            fields_map[step_idx].append(field_config)

    cols = ["H_relax", "Relax_Steps", "Ht", 
            "chi_1_val", "chi_3_val", "direction", "Mx", "Mz", "Abs_E_Zeeman", "Abs_E_DDI", "Gamma_E", "gamma", "Acceptance_Rate"]
    
    df_all = pd.DataFrame(all_results, columns=cols)
    
    def assign_base_state(row):
        h_val = str(row['H_relax'])
        steps_val = row['Relax_Steps']
        if h_val == 'None':
            return "Reference"
        else:
            return f"Relaxed ({h_val} T, {steps_val} steps)"

    df_all['base_state'] = df_all.apply(assign_base_state, axis=1)
    
    chi_cols = ["chi_1_val", "chi_3_val"]
    obs_cols = ["Mx", "Mz", "Abs_E_Zeeman", "Abs_E_DDI", "Gamma_E", "Acceptance_Rate"]
    all_numeric = chi_cols + obs_cols

    df_avg = (
        df_all.groupby(["base_state", "H_relax", "Relax_Steps", "Ht", "direction"], as_index=False)
        .agg(**{f"{c}_mean": (c, "mean") for c in all_numeric},
             **{f"{c}_std": (c, lambda x: x.std(ddof=1) / np.sqrt(n_cycles)) for c in all_numeric})
    )
    
    df_avg.sort_values(by=["base_state", "Ht"], inplace=True)    
    os.makedirs("results/hysteresis_field", exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    fname_base = f'dim{dim}_{n_cycles}cycles_{concentration}conc_gamma{gamma}_aniso{anisotropy}_ddi{ddi_scale}_MCsteps{iterations_per_step}_Bprobe{max_Bprobe}_T{Temperature}_chiStep{iterations_per_step_chi}'
    
    params_file = get_unique_filename(f"results/hysteresis_field/{timestamp}_sim_params_{fname_base}.txt")
    with open(params_file, 'w') as f:
        f.write("Simulation Parameters:\n" + "-"*30 + "\n")
        for k, v in sim_params.items():
            f.write(f"{k}: {v}\n")
    print(f"Saved Simulation Parameters to: {params_file}")
    
    agg_npz_name = get_unique_filename(f"results/hysteresis_field/{timestamp}_Aggregated_Curves_{fname_base}.npz")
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

    base_states = df_avg['base_state'].unique()
    
    cmap = plt.get_cmap('tab10')
    state_colors = {}
    color_idx = 0
    for state in base_states:
        if "Reference" in state:
            state_colors[state] = "black"
        else:
            state_colors[state] = cmap(color_idx % 10)
            color_idx += 1

    for col_base, y_label, title_text in plot_configs:
        safe_filename_png = get_unique_filename(f"results/hysteresis_field/{timestamp}_{col_base}.png")
        
        plt.figure(figsize=(10, 6))
        
        for state in base_states:
            state_df = df_avg[df_avg['base_state'] == state]
            color = state_colors[state]
            
            for direction in state_df['direction'].unique():
                sub_df = state_df[state_df['direction'] == direction]
                
                ls = '-' if direction == 'Down' else '--'
                label = f"{state} {direction}"
                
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

    ac_png_name = get_unique_filename(f"results/hysteresis_field/{timestamp}_Autocorrelation.png")
    plt.figure(figsize=(10, 6))
    
    for b_state, traces in autocorr_data.items():
        if len(traces) == 0 or len(traces[0]) == 0: 
            continue
        
        traces_arr = np.array(traces)
        mean_trace = np.mean(traces_arr, axis=0)
        steps = np.arange(len(mean_trace))
        
        color = state_colors.get(b_state, 'black')
        plt.plot(steps, mean_trace, label=b_state, color=color, linewidth=2)

    plt.title(f"Spin Auto-Correlation vs MC Steps (Ref at Ht={H_track_start}T)", fontsize=16)
    plt.xlabel(f"MC Steps since Ht={H_track_start}T", fontsize=14)
    plt.ylabel("Autocorrelation $C(t)$", fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=12, loc='best')
    plt.tight_layout()
    plt.savefig(ac_png_name, dpi=300)
    plt.close()
    
    print(f"Saved Autocorrelation Curves to: {ac_png_name}")
    
    # Save chi1 evolution during aging/relaxation for each H_relax field.
    for h_relax_val, traces in chi1_aging_data.items():
        if len(traces) == 0:
            continue
        valid_traces = [np.array(t) for t in traces if len(t) > 0]
        if len(valid_traces) == 0:
            continue
        
        min_len = min(len(t) for t in valid_traces)
        if min_len == 0:
            continue
        
        aligned = np.array([t[:min_len] for t in valid_traces])
        mean_trace = np.mean(aligned, axis=0)
        std_trace = np.std(aligned, axis=0, ddof=1) / np.sqrt(len(aligned)) if len(aligned) > 1 else np.zeros_like(mean_trace)
        relax_steps = np.arange(1, min_len + 1)
        aging_h_vals.append(float(h_relax_val))
        aging_steps_list.append(relax_steps.astype(float))
        aging_chi1_mean_list.append(mean_trace.astype(float))
        aging_chi1_sem_list.append(std_trace.astype(float))
        
        chi1_aging_png = get_unique_filename(
            f"results/hysteresis_field/{timestamp}_chi1_aging_Ht{h_relax_val}_{fname_base}.png"
        )
        plt.figure(figsize=(10, 6))
        plt.errorbar(
            relax_steps, mean_trace, yerr=std_trace,
            marker='o', linestyle='-', capsize=4, markersize=5, linewidth=2,
            color='tab:blue', label="chi1 (mean ± SEM)"
        )

        if len(mean_trace) >= 3:
            try:
                A0 = float(mean_trace[0] - mean_trace[-1])
                a0 = 0.1
                b0 = float(mean_trace[-1])
                popt, _ = curve_fit(
                    chi1_aging_model,
                    relax_steps.astype(float),
                    mean_trace,
                    p0=[A0, a0, b0],
                    maxfev=20000
                )
                A_fit, a_fit, b_fit = popt
                fit_params_by_hrelax[float(h_relax_val)] = (float(A_fit), float(a_fit), float(b_fit))
                fit_y = chi1_aging_model(relax_steps.astype(float), A_fit, a_fit, b_fit)
                plt.plot(
                    relax_steps, fit_y, 'r--', linewidth=2.5,
                    label=f"Fit: A*exp(-a*x)+b (A={A_fit:.4g}, a={a_fit:.4g}, b={b_fit:.4g})"
                )
            except Exception:
                pass

        plt.title(f"chi1 Evolution During Aging (Ht={h_relax_val} T)", fontsize=16)
        plt.xlabel("Aging Step Index", fontsize=14)
        plt.ylabel("Susceptibility chi1", fontsize=14)
        plt.grid(True, linestyle=':', alpha=0.7)
        plt.legend(fontsize=11, loc='best')
        plt.tight_layout()
        plt.savefig(chi1_aging_png, dpi=300)
        plt.close()
        
        print(f"Saved chi1 aging curve to: {chi1_aging_png}")

    # Save averaged chi1 aging traces for downstream fitting.
    if len(aging_h_vals) > 0:
        sort_idx = np.argsort(np.array(aging_h_vals, dtype=float))
        h_vals_sorted_for_npz = np.array(aging_h_vals, dtype=float)[sort_idx]
        steps_sorted = [aging_steps_list[i] for i in sort_idx]
        mean_sorted = [aging_chi1_mean_list[i] for i in sort_idx]
        sem_sorted = [aging_chi1_sem_list[i] for i in sort_idx]
        same_len = (
            len({len(x) for x in steps_sorted}) == 1
            and len({len(x) for x in mean_sorted}) == 1
            and len({len(x) for x in sem_sorted}) == 1
        )
        chi1_aging_npz = get_unique_filename(
            f"results/hysteresis_field/{timestamp}_chi1_aging_mean_traces_{fname_base}.npz"
        )
        if same_len:
            np.savez(
                chi1_aging_npz,
                H_relax_values=h_vals_sorted_for_npz,
                aging_steps=np.vstack(steps_sorted),
                chi1_mean=np.vstack(mean_sorted),
                chi1_sem=np.vstack(sem_sorted),
            )
        else:
            np.savez(
                chi1_aging_npz,
                H_relax_values=h_vals_sorted_for_npz,
                aging_steps=np.array(steps_sorted, dtype=object),
                chi1_mean=np.array(mean_sorted, dtype=object),
                chi1_sem=np.array(sem_sorted, dtype=object),
            )
        print(f"Saved averaged chi1 aging traces to: {chi1_aging_npz}")

    # Save fitted parameters (A, a, b) as separate curves vs H_relax.
    if len(fit_params_by_hrelax) > 0:
        h_vals_sorted = np.array(sorted(fit_params_by_hrelax.keys()), dtype=float)
        A_vals = np.array([fit_params_by_hrelax[h][0] for h in h_vals_sorted], dtype=float)
        a_vals = np.array([fit_params_by_hrelax[h][1] for h in h_vals_sorted], dtype=float)
        b_vals = np.array([fit_params_by_hrelax[h][2] for h in h_vals_sorted], dtype=float)

        fit_param_configs = [
            ("A", A_vals, "Fitted A in chi1 = A*exp(-a*x)+b"),
            ("a", a_vals, "Fitted a in chi1 = A*exp(-a*x)+b"),
            ("b", b_vals, "Fitted b in chi1 = A*exp(-a*x)+b"),
        ]

        for param_name, param_values, title_text in fit_param_configs:
            param_png = get_unique_filename(
                f"results/hysteresis_field/{timestamp}_chi1_fitparam_{param_name}_{fname_base}.png"
            )
            plt.figure(figsize=(10, 6))
            plt.plot(h_vals_sorted, param_values, marker='o', linestyle='-', linewidth=2, color='tab:purple')
            plt.title(f"{title_text} vs H_relax", fontsize=16)
            plt.xlabel("H_relax (T)", fontsize=14)
            plt.ylabel(param_name, fontsize=14)
            plt.grid(True, linestyle=':', alpha=0.7)
            plt.tight_layout()
            plt.savefig(param_png, dpi=300)
            plt.close()
            print(f"Saved chi1 fit parameter curve to: {param_png}")

if __name__ == '__main__':
    import random
    mp.set_start_method("spawn", force=True)
    
    n_cycles = 400
    dim = 10
    concentration = 20
    gamma = 1e-3
    # anisotropy = 1.0
    anisotropy = 1.0
    Temperature = 0e-3
    Hmax = 8
    H_step = 0.2
    
    Bprobe = 0.05
    Bsteps = 7
    Bfields = np.linspace(-Bprobe, Bprobe, Bsteps)

    iterations_per_step = 100
    iterations_per_step_aging = 5
    iterations_per_step_chi = 10
    relax_steps_0 = 100
    mcsteps_after_ddi_calculation = dim**3
    
    H_relax_list = [None, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4, 2.8] 
    H_relax_steps = 300
    DDI_SCALE = 1e-4

    aging_fields = [h for h in H_relax_list if h is not None]
    H_track_start = aging_fields[0] if len(aging_fields) > 0 else 2.6

    sim_params = {
        "n_cycles": n_cycles, "dim": dim, "concentration": concentration, 
        "gamma": gamma, "anisotropy": anisotropy, "Temperature": Temperature, 
        "Hmax": Hmax, "H_step": H_step, "Bprobe": Bprobe, "Bsteps": Bsteps, 
        "iterations_per_step": iterations_per_step, "iterations_per_step_aging": iterations_per_step_aging, "iterations_per_step_chi": iterations_per_step_chi, 
        "relax_steps_0": relax_steps_0, "mcsteps_after_ddi_calculation": mcsteps_after_ddi_calculation, 
        "H_relax_list": H_relax_list, "H_relax_steps": H_relax_steps,
        "DDI_SCALE": DDI_SCALE, "H_track_start": H_track_start
    }

    task_args = []
    run_id = 0
    
    for H_relax in H_relax_list:
        if H_relax is None:
            for _ in range(n_cycles):
                 task_args.append((gamma, Hmax, H_step, H_relax, dim, 0, concentration, 
                                  anisotropy, Temperature, iterations_per_step, iterations_per_step_aging, iterations_per_step_chi, 
                                   relax_steps_0, Bfields, run_id, DDI_SCALE, mcsteps_after_ddi_calculation, H_track_start))
                 run_id += 1
        else:
            for _ in range(n_cycles):
                task_args.append((gamma, Hmax, H_step, H_relax, dim, H_relax_steps, concentration, 
                                  anisotropy, Temperature, iterations_per_step, iterations_per_step_aging, iterations_per_step_chi, 
                                  relax_steps_0, Bfields, run_id, DDI_SCALE, mcsteps_after_ddi_calculation, H_track_start))
                run_id += 1
                    
    random.shuffle(task_args)

    print(f"Starting {len(task_args)} production simulations...")
    
    with mp.Pool(processes=8) as pool:
        results_pack = list(tqdm(pool.imap_unordered(compute_chi_vs_Ht, task_args), total=len(task_args)))
    save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, Temperature, iterations_per_step_chi, DDI_SCALE, H_track_start, sim_params)