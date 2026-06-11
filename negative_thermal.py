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

from spin_sim_core import (
    compute_dipolar_matrices_all_axes,
    run_mc_step,
    update_ddi_fields_dense,
    compute_observables,
    compute_spatial_correlation_mlx,
    compute_spatial_G4_mlx,
    precompute_distances,
    get_unique_filename,
    generate_disordered_system,
    exp_decay,
    get_paramagnetic_pstate
)

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

def compute_chi(Bprobe, Ht, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale_val, gamma, mcsteps_after_ddi_calculation):
        
    M_avg = np.mean(spins[occupied_indices], axis=0) * mu_s if len(occupied_indices) > 0 else np.zeros(3)
    noprobe = M_avg[2]

    spins_probe = spins.copy()
    H_ext_vec = np.array([Ht, 0.0, Bprobe])

    for i in range(iterations_per_step_chi):
        compressed_ddi = update_ddi_fields_dense(spins_probe, dense_matrices, occupied_indices, ddi_scale_val)
        run_mc_step(spins_probe, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
        
    M_avg = np.mean(spins_probe[occupied_indices], axis=0) * mu_s if len(occupied_indices) > 0 else np.zeros(3)
    yesprobe = M_avg[2]

    chi1 = (yesprobe - noprobe)/Bprobe

    return chi1

def compute_chi_vs_T(args):
    gamma, dim, concentration, anisotropy_magnitude, Ht_fixed, iterations_per_step, iterations_per_step_chi, relax_steps_0, Bprobe, run_id, ddi_scale, mcsteps_after_ddi_calculation, T_sequence, ref_step_index = args
    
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
        
        T_init = T_sequence[0]
        H_ext_vec_init = np.array([4.0, 0.0, 0.0])
        get_paramagnetic_pstate(spins, relax_steps_0, occupied_indices, T_init, anisotropy_magnitude, anisotropy_normal, mu_s, dense_matrices, ddi_scale, H_ext_vec_init, gamma, mcsteps_after_ddi_calculation)
        
        precomputed_r_exact, pair_i, pair_j = precompute_distances(occupied_positions_nm, lattice_dims_nm)
        
        rs_rounded = np.round(precomputed_r_exact, decimals=4)
        unique_rs, inverse_indices = np.unique(rs_rounded, return_inverse=True)
        bincounts = np.bincount(inverse_indices)
        
        mx_pair_i = mx.array(pair_i)
        mx_pair_j = mx.array(pair_j)
        n_spins_occ = len(occupied_indices)
        
        results = []
        spins_ref = None
        sz_ref_mx = None
        
        for step_index, T in enumerate(T_sequence):
            H_ext_vec = np.array([Ht_fixed, 0.0, 0.0])
            
            total_accepted = 0
            total_trials = 0
            
            for j in range(iterations_per_step):
                compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)
                acc_count = run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                
                total_accepted += acc_count
                total_trials += mcsteps_after_ddi_calculation 
            
            acceptance_rate = total_accepted / total_trials if total_trials > 0 else 0.0

            current_spins = spins[occupied_indices].copy()
            sz_current_mx = mx.array(current_spins[:, 2])
            
            c_exact_raw_mx = compute_spatial_correlation_mlx(sz_current_mx, mx_pair_i, mx_pair_j)
            c_exact_raw = np.array(c_exact_raw_mx)
            mean_cs = np.bincount(inverse_indices, weights=c_exact_raw) / bincounts
            
            if step_index == ref_step_index:
                spins_ref = current_spins.copy()
                sz_ref_mx = mx.array(spins_ref[:, 2])
            
            if spins_ref is not None:
                spin_correlation = np.mean(current_spins[:, 2] * spins_ref[:, 2])
                
                chi_SG_mx, exact_g4s_raw_mx = compute_spatial_G4_mlx(
                    sz_current_mx, sz_ref_mx, mx_pair_i, mx_pair_j, n_spins_occ
                )
                
                exact_g4s_raw = np.array(exact_g4s_raw_mx)
                mean_g4s = np.bincount(inverse_indices, weights=exact_g4s_raw) / bincounts
            else:
                spin_correlation = np.nan
                mean_g4s = np.array([], dtype=np.float64)

            current_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale) 
            
            chi1 = compute_chi(Bprobe, Ht_fixed, spins, occupied_indices, mu_s, T, anisotropy_magnitude, anisotropy_normal, iterations_per_step_chi, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
            mx_val, mz, e_zeeman, e_ddi, gamma_e = compute_observables(spins, current_ddi, H_ext_vec, occupied_indices, mu_s, gamma)
            
            results.append((T, chi1, mx_val, mz, e_zeeman, e_ddi, gamma_e, step_index, acceptance_rate, spin_correlation, unique_rs, mean_g4s, mean_cs))

        return results, Bprobe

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

def save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, Ht_fixed, iterations_per_step_chi, ddi_scale, ref_step_index, sim_params):
    Bfields = results_pack[0][1]
    results = [item[0] for item in results_pack] 

    all_results = []
    g4_data = []
    c_data = []
    
    for batch in results:
        for row in batch:
            T_val = row[0]
            chi_val = row[1]
            mx_val = row[2]
            mz_val = row[3]
            e_zeeman = row[4]
            e_ddi = row[5]
            gamma_e = row[6]
            step_idx = row[7]
            acc_rate = row[8]
            correlation_val = row[9]
            unique_rs = row[10]
            mean_g4s = row[11]
            mean_cs = row[12]

            all_results.append([
                round(T_val, 2), chi_val, mx_val, mz_val, e_zeeman, e_ddi, 
                gamma_e, gamma, acc_rate, step_idx, correlation_val
            ])
            
            if len(mean_g4s) > 0:
                for r_val, g4_val in zip(unique_rs, mean_g4s):
                    g4_data.append((step_idx, r_val, g4_val))
                    
            if len(mean_cs) > 0:
                for r_val, c_val in zip(unique_rs, mean_cs):
                    c_data.append((step_idx, r_val, c_val))

    cols = ["T", "chi_1_val", "Mx", "Mz", "Abs_E_Zeeman", "Abs_E_DDI", "Gamma_E", "gamma", "Acceptance_Rate", "step_index", "Spin_Correlation"]
            
    all_numeric = ["chi_1_val", "Mx", "Mz", "Abs_E_Zeeman", "Abs_E_DDI", "Gamma_E", "Acceptance_Rate", "Spin_Correlation"]
    
    df_all = pd.DataFrame(all_results, columns=cols)

    df_avg = (
        df_all.groupby(["step_index", "T"], as_index=False)
        .agg(**{f"{c}_mean": (c, "mean") for c in all_numeric},
             **{f"{c}_std": (c, lambda x: x.std(ddof=1) / np.sqrt(n_cycles)) for c in all_numeric})
    )
    df_avg.sort_values(by=["step_index"], inplace=True)
        
    if len(g4_data) > 0:
        df_g4_all = pd.DataFrame(g4_data, columns=['step_index', 'r_nm', 'G4_r'])
        df_g4_avg = df_g4_all.groupby(['step_index', 'r_nm'], as_index=False)['G4_r'].mean()
    else:
        df_g4_avg = pd.DataFrame(columns=['step_index', 'r_nm', 'G4_r'])

    xi_data = []
    
    if not df_g4_avg.empty:
        for step, group in df_g4_avg.groupby("step_index"):
            if step < ref_step_index:
                continue
                
            r_vals = group['r_nm'].values
            g4_vals = group['G4_r'].values
            
            if len(r_vals) < 2:
                continue
            
            try:
                popt, pcov = curve_fit(exp_decay, r_vals, g4_vals, p0=(g4_vals[0], 1.0), bounds=(0, [np.inf, np.inf]))
                xi_val = popt[1]
            except Exception:
                xi_val = np.nan
                
            xi_data.append({'step_index': step, 'xi': xi_val})
        
    df_xi = pd.DataFrame(xi_data)
    if not df_xi.empty:
        df_avg = df_avg.merge(df_xi, on='step_index', how='left')
    else:
        df_avg['xi'] = np.nan
    
    os.makedirs("results/negative_thermal_cycle", exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    fname_base = f'dim{dim}_{n_cycles}cycles_{concentration}conc_gamma{gamma}_aniso{anisotropy}_ddi{ddi_scale}_MCsteps{iterations_per_step}_Bprobe{Bprobe}_Ht{Ht_fixed}_chiStep{iterations_per_step_chi}'
    
    params_file = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_sim_params_{fname_base}.txt")
    with open(params_file, 'w') as f:
        f.write("Simulation Parameters:\n" + "-"*30 + "\n")
        for k, v in sim_params.items():
            f.write(f"{k}: {v}\n")
    print(f"Saved Simulation Parameters to: {params_file}")

    agg_npz_name = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_Aggregated_Sequence_{fname_base}.npz")
    np.savez(agg_npz_name, data_matrix=df_avg.to_numpy())
    print(f"Saved Aggregated Data to: {agg_npz_name}")

    chi1_npz_name = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_Chi1_Sequence_{fname_base}.npz")
    np.savez(chi1_npz_name, 
             step_index=df_avg['step_index'].values, 
             T=df_avg['T'].values, 
             chi_1_mean=df_avg['chi_1_val_mean'].values,
             chi_1_std=df_avg['chi_1_val_std'].values)
    print(f"Saved Chi1 Sequence Data to: {chi1_npz_name}")

    if not df_g4_avg.empty:
        df_g4_pivot = df_g4_avg.pivot(index='step_index', columns='r_nm', values='G4_r')
        
        g4_npz_name = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_G4_Exact_Distances_{fname_base}.npz")
        np.savez(g4_npz_name, 
                 step_index=df_g4_pivot.index.values, 
                 r_nm=df_g4_pivot.columns.values, 
                 G4_r=df_g4_pivot.to_numpy())
        print(f"Saved 2D G4 Exact Distance Data to: {g4_npz_name}")

    t_vals = df_avg['T'].values
    chi1_vals = df_avg['chi_1_val_mean'].values
    step_vals = df_avg['step_index'].values

    changes = np.where(t_vals[:-1] != t_vals[1:])[0] + 1
    boundaries = [0] + list(changes) + [len(t_vals)]

    if len(boundaries) >= 4:
        b1_start, b1_end = boundaries[0], boundaries[1]
        b3_start, b3_end = boundaries[2], boundaries[3]

        chi1_before = chi1_vals[b1_start:b1_end]
        chi1_after = chi1_vals[b3_start:b3_end]

        loss = []
        n_before = len(chi1_before)
        for start in range(n_before):
            match_len = min(n_before - start, len(chi1_after))
            if match_len > 0:
                diff = chi1_before[start : start + match_len] - chi1_after[0 : match_len]
                loss.append(np.mean(np.square(diff)))
            else:
                loss.append(float('inf'))
        
        negative_time = int(np.argmin(loss))

        plt.figure(figsize=(10, 6))
        
        plt.plot(step_vals[b1_start:b1_end], chi1_before, label=f"Before Aging (T={t_vals[b1_start]}K)", color='blue')
        
        base_step = step_vals[b1_start]
        shifted_steps = base_step + negative_time + np.arange(len(chi1_after))
        plt.plot(shifted_steps, chi1_after, label=f"After Aging (Shifted by {len(chi1_before)-negative_time} steps)", color='red', linestyle='--')
        
        plt.xlabel("Step Index")
        plt.ylabel("Chi1 Mean")
        plt.title(f"Erasure of Memory: Negative Time Shift = {len(chi1_before)-negative_time} steps")
        plt.legend()
        plt.grid(True)
        
        png_filename = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_ErasureOfMemory.png")
        plt.savefig(png_filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved Erasure of Memory Plot to: {png_filename}")

    plot_configs = [
        ("chi_1_val", "Susceptibility χ1", "Linear Susceptibility (chi1) Time Evolution"),
        ("Mz", "Magnetization Z", "Magnetization Z Time Evolution"),
        ("Mx", "Magnetization X", "Magnetization X Time Evolution"),
        ("Abs_E_DDI", "Energy (meV)", "Absolute Dipolar Energy Time Evolution"),
        ("Gamma_E", "Energy (meV)", "Gamma Tunneling Energy Time Evolution"),
        ("Acceptance_Rate", "Acceptance Rate", "Spin Flip Acceptance Rate Time Evolution"),
        ("Spin_Correlation", "Autocorrelation C(t)", "Spin-Spin Autocorrelation vs Time")
    ]

    for col_base, y_label, title_text in plot_configs:
        png_filename = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_{col_base}.png")
        
        plt.figure(figsize=(10, 6))
        
        for t_val in df_avg['T'].unique():
            subset = df_avg[df_avg['T'] == t_val]
            plt.errorbar(subset['step_index'], subset[f"{col_base}_mean"], 
                         yerr=subset[f"{col_base}_std"], 
                         marker='o', linestyle='-', label=f"{t_val} K")
                         
        plt.xlabel("Time Step")
        plt.ylabel(y_label)
        plt.title(f"{title_text} (Gamma={gamma}, DDI={ddi_scale})")
        plt.legend(title="Temperature (K)")
        plt.grid(True)
        
        plt.savefig(png_filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved Plot to: {png_filename}")
        
    if not df_xi.empty:
        df_xi_clean = df_avg.dropna(subset=['xi'])
        png_filename_xi = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_xi.png")
        
        plt.figure(figsize=(10, 6))
        for t_val in df_xi_clean['T'].unique():
            subset = df_xi_clean[df_xi_clean['T'] == t_val]
            plt.plot(subset['step_index'], subset['xi'], 
                     marker='o', linestyle='-', label=f"{t_val} K")
                     
        plt.xlabel("Time Step")
        plt.ylabel("Correlation Length ξ (nm)")
        plt.title(f"Dynamic Correlation Length Time Evolution (Gamma={gamma}, DDI={ddi_scale})")
        plt.legend(title="Temperature (K)")
        plt.grid(True)
        
        plt.savefig(png_filename_xi, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved xi Plot to: {png_filename_xi}")

    if not df_g4_avg.empty:
        y_max = df_g4_avg["G4_r"].max() * 1.05
        y_min = df_g4_avg["G4_r"].min() - abs(df_g4_avg["G4_r"].max() * 0.05)
        x_max = df_g4_avg["r_nm"].max()
        
        fig_g4 = px.scatter(df_g4_avg, x="r_nm", y="G4_r", animation_frame="step_index",
                         labels={"r_nm": "Distance r (nm)", "G4_r": "Connected G4(r)"},
                         title=f"Connected Spatial Correlation G4(r) vs Exact Distance")
                         
        fig_g4.update_traces(marker=dict(size=6, opacity=0.8))
        fig_g4.update_layout(
            template="plotly_white", 
            font=dict(size=18, color="black"),
            yaxis=dict(range=[y_min, y_max]),
            xaxis=dict(range=[0, x_max])
        )
        
        safe_filename_g4 = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_G4_Connected_Spatial_Sequence_{fname_base}.html")
        fig_g4.write_html(safe_filename_g4)

    if len(c_data) > 0:
        df_c_all = pd.DataFrame(c_data, columns=['step_index', 'r_nm', 'C_r'])
        df_c_avg = df_c_all.groupby(['step_index', 'r_nm'], as_index=False)['C_r'].mean()
        
        y_max_c = df_c_avg["C_r"].max() * 1.05
        y_min_c = df_c_avg["C_r"].min() - abs(df_c_avg["C_r"].max() * 0.05)
        x_max_c = df_c_avg["r_nm"].max()
        
        fig_c = px.scatter(df_c_avg, x="r_nm", y="C_r", animation_frame="step_index",
                         labels={"r_nm": "Distance r (nm)", "C_r": "Spatial Correlation C(r)"},
                         title=f"Two-Point Spatial Correlation C(r) vs Exact Distance")
                         
        fig_c.update_traces(marker=dict(size=6, opacity=0.8))
        fig_c.update_layout(
            template="plotly_white", 
            font=dict(size=18, color="black"),
            yaxis=dict(range=[y_min_c, y_max_c]),
            xaxis=dict(range=[0, x_max_c])
        )
        
        safe_filename_c = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_Cr_Spatial_Sequence_{fname_base}.html")
        fig_c.write_html(safe_filename_c)
        
        df_c_pivot = df_c_avg.pivot(index='step_index', columns='r_nm', values='C_r')
        
        c_npz_name = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_Cr_Exact_Distances_{fname_base}.npz")
        np.savez(c_npz_name, 
                 step_index=df_c_pivot.index.values, 
                 r_nm=df_c_pivot.columns.values, 
                 C_r=df_c_pivot.to_numpy())
        print(f"Saved 2D C(r) Exact Distance Data to: {c_npz_name}")


if __name__ == '__main__':
    import random
    mp.set_start_method("spawn", force=True)
    
    n_cycles = 8
    dim = 10
    concentration = 20
    gamma = 1e-3
    anisotropy = 1.5
    Ht_fixed = 0.0
    Bprobe = 0.1
    iterations_per_step = 2
    iterations_per_step_chi = 1
    relax_steps_0 = 100
    mcsteps_after_ddi_calculation =  dim**3
    DDI_SCALE = 1e-4

    sequence_part1 = np.full(300, 0.100)
    sequence_part2 = np.full(500, 0.05)
    sequence_part3 = np.full(300, 0.100)
    T_sequence = np.concatenate([sequence_part1, sequence_part2, sequence_part3])
    
    ref_step_index = len(sequence_part1) - 1

    sim_params = {
        "n_cycles": n_cycles, "dim": dim, "concentration": concentration, 
        "gamma": gamma, "anisotropy": anisotropy, "Ht_fixed": Ht_fixed, 
        "Bprobe": Bprobe, "iterations_per_step": iterations_per_step, 
        "iterations_per_step_chi": iterations_per_step_chi, "relax_steps_0": relax_steps_0, 
        "mcsteps_after_ddi_calculation": mcsteps_after_ddi_calculation, "DDI_SCALE": DDI_SCALE, 
        "sequence_part1_length": len(sequence_part1), "sequence_part2_length": len(sequence_part2), 
        "sequence_part3_length": len(sequence_part3), "T_sequence": T_sequence.astype(float).tolist(), 
        "ref_step_index": ref_step_index
    }

    task_args = []
    run_id = 0
    
    for _ in range(n_cycles):
        task_args.append((gamma, dim, concentration, 
                          anisotropy, Ht_fixed, iterations_per_step, iterations_per_step_chi, 
                          relax_steps_0, Bprobe, run_id, DDI_SCALE, mcsteps_after_ddi_calculation, T_sequence, ref_step_index))
        run_id += 1
                    
    random.shuffle(task_args)

    print(f"Starting {len(task_args)} sequence simulations...")
    
    with mp.Pool(processes=8) as pool:
        results_pack = list(tqdm(pool.imap_unordered(compute_chi_vs_T, task_args), total=len(task_args)))

    save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, Ht_fixed, iterations_per_step_chi, DDI_SCALE, ref_step_index, sim_params)

    