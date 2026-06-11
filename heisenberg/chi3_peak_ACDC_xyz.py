import numpy as np
import mlx.core as mx
import os
import multiprocessing as mp
import pandas as pd
from tqdm import tqdm
from numba import njit, prange
import math
import re
import time
import gc
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 0. Safety & Optimization Flags
# -----------------------------------------------------------------------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# -----------------------------------------------------------------------------
# 1. Physics Constants
# -----------------------------------------------------------------------------
mu_B_mev = 0.057883817555  
k_B = 0.08617333262        

mu_B_K_G = 6.717e-5         
mu_0_4pi = 1.3806e5         
g_L = 1.25                  
C_zz = 5.51                 
DIPOLAR_PREFACTOR_LIHO = mu_0_4pi * g_L * mu_B_K_G * C_zz
TOL_DEFAULT = 1e-5

# -----------------------------------------------------------------------------
# 2. Numba Ewald Summation Kernels
# -----------------------------------------------------------------------------

@njit(fastmath=True)
def self_term_all(ewald_factor):
    val = (4.0 * (ewald_factor**3)) / (3.0 * np.sqrt(np.pi))
    return val

@njit(fastmath=True)
def b_fun(r, alpha):
    return (1.0/r**3) * (math.erfc(alpha*r) + ((2*alpha*r/np.sqrt(np.pi)) * np.exp(-1.0*(alpha**2)*(r**2))))

@njit(fastmath=True)
def c_fun(r, alpha):
    term1 = 3.0 * math.erfc(alpha*r)
    term2 = (2*alpha*r/np.sqrt(np.pi)) * (3.0 + 2.0*(alpha**2)*(r**2)) * np.exp(-1.0*(alpha**2)*(r**2))
    return (1.0/r**5) * (term1 + term2)

@njit(fastmath=True)
def real_space_sum_all(r_ij, lattice_dims, ewald_factor, n_truncate, self_int_flag):
    ret_xx, ret_yy, ret_zz, ret_xy, ret_xz, ret_yz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for i in range(-n_truncate, n_truncate + 1):
        for j in range(-n_truncate, n_truncate + 1):
            for k in range(-n_truncate, n_truncate + 1):
                if self_int_flag and (i == 0) and (j == 0) and (k == 0): continue

                rx = r_ij[0] + i * lattice_dims[0]
                ry = r_ij[1] + j * lattice_dims[1]
                rz = r_ij[2] + k * lattice_dims[2]
                r_sq = rx*rx + ry*ry + rz*rz
                r_mag = np.sqrt(r_sq)
                
                common_c = c_fun(r_mag, ewald_factor)
                b_val = b_fun(r_mag, ewald_factor)

                ret_xx += (rx * rx * common_c) - b_val
                ret_yy += (ry * ry * common_c) - b_val
                ret_zz += (rz * rz * common_c) - b_val
                ret_xy += rx * ry * common_c
                ret_xz += rx * rz * common_c
                ret_yz += ry * rz * common_c
    return ret_xx, ret_yy, ret_zz, ret_xy, ret_xz, ret_yz

@njit(fastmath=True)
def k_space_sum_all(r_ij, recip_lattice_dims, sample_vol, ewald_factor, n_truncate):
    ret_xx, ret_yy, ret_zz, ret_xy, ret_xz, ret_yz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    factor = -1.0 / (4.0 * ewald_factor**2)
    pre_vol = 4.0 * np.pi / sample_vol
    
    for i in range(-n_truncate, n_truncate + 1):
        for j in range(-n_truncate, n_truncate + 1):
            for k in range(-n_truncate, n_truncate + 1):
                if i == 0 and j == 0 and k == 0: continue
                
                kx = i * recip_lattice_dims[0]
                ky = j * recip_lattice_dims[1]
                kz = k * recip_lattice_dims[2]
                k_mag_sq = kx*kx + ky*ky + kz*kz
                dot_kr = kx*r_ij[0] + ky*r_ij[1] + kz*r_ij[2]
                
                common = -1.0 * np.exp(k_mag_sq * factor) * np.cos(dot_kr) / k_mag_sq
                ret_xx += common * kx * kx
                ret_yy += common * ky * ky
                ret_zz += common * kz * kz
                ret_xy += common * kx * ky
                ret_xz += common * kx * kz
                ret_yz += common * ky * kz
    return pre_vol * ret_xx, pre_vol * ret_yy, pre_vol * ret_zz, pre_vol * ret_xy, pre_vol * ret_xz, pre_vol * ret_yz

@njit(fastmath=True)
def compute_dipolar_matrices_all_axes(pos_arr, lattice_dims, dipolar_prefactor=DIPOLAR_PREFACTOR_LIHO, tol=TOL_DEFAULT):
    n_spins = pos_arr.shape[0]
    sample_vol = np.prod(lattice_dims)
    recip_lattice_dims = 2.0 * np.pi / lattice_dims
    ewald_factor = 2.0 * np.sqrt(np.pi) / np.amax(lattice_dims)
    
    n_truncate_r = int(np.ceil(np.sqrt(-1.0 * np.log(tol)) / (ewald_factor * lattice_dims[0])))
    n_truncate_k = int(np.ceil((ewald_factor * lattice_dims[0]) * np.sqrt(-1.0 * np.log(tol)) / np.pi))
    
    mat_xx = np.zeros((n_spins, n_spins), dtype=np.float64)
    mat_yy = np.zeros((n_spins, n_spins), dtype=np.float64)
    mat_zz = np.zeros((n_spins, n_spins), dtype=np.float64)
    mat_xy = np.zeros((n_spins, n_spins), dtype=np.float64)
    mat_xz = np.zeros((n_spins, n_spins), dtype=np.float64)
    mat_yz = np.zeros((n_spins, n_spins), dtype=np.float64)
    
    for i in prange(n_spins):
        for j in range(i, n_spins):
            dx = pos_arr[j, 0] - pos_arr[i, 0]
            dy = pos_arr[j, 1] - pos_arr[i, 1]
            dz = pos_arr[j, 2] - pos_arr[i, 2]
            r_ij = np.array([dx, dy, dz])
            self_int_flag = (i == j)
            
            r_xx, r_yy, r_zz, r_xy, r_xz, r_yz = real_space_sum_all(r_ij, lattice_dims, ewald_factor, n_truncate_r, self_int_flag)
            k_xx, k_yy, k_zz, k_xy, k_xz, k_yz = k_space_sum_all(r_ij, recip_lattice_dims, sample_vol, ewald_factor, n_truncate_k)
            
            val_xx = dipolar_prefactor * (r_xx + k_xx)
            val_yy = dipolar_prefactor * (r_yy + k_yy)
            val_zz = dipolar_prefactor * (r_zz + k_zz)
            val_xy = dipolar_prefactor * (r_xy + k_xy)
            val_xz = dipolar_prefactor * (r_xz + k_xz)
            val_yz = dipolar_prefactor * (r_yz + k_yz)
            
            if self_int_flag:
                s_val = self_term_all(ewald_factor)
                val_xx += dipolar_prefactor * s_val
                val_yy += dipolar_prefactor * s_val
                val_zz += dipolar_prefactor * s_val
            
            mat_xx[i, j] = val_xx
            mat_yy[i, j] = val_yy
            mat_zz[i, j] = val_zz
            mat_xy[i, j] = val_xy
            mat_xz[i, j] = val_xz
            mat_yz[i, j] = val_yz
            
            if i != j:
                mat_xx[j, i] = val_xx
                mat_yy[j, i] = val_yy
                mat_zz[j, i] = val_zz
                mat_xy[j, i] = val_xy
                mat_xz[j, i] = val_xz
                mat_yz[j, i] = val_yz
                
    return mat_xx, mat_yy, mat_zz, mat_xy, mat_xz, mat_yz

# -----------------------------------------------------------------------------
# 3. Numba Monte Carlo Engine
# -----------------------------------------------------------------------------

@njit(fastmath=True)
def random_unit_vector_sphere():
    while True:
        x1 = 2.0 * np.random.random() - 1.0
        x2 = 2.0 * np.random.random() - 1.0
        s = x1*x1 + x2*x2
        if s < 1.0: break
    root = 2.0 * np.sqrt(1.0 - s)
    return np.array([x1 * root, x2 * root, 1.0 - 2.0 * s])

@njit(fastmath=True)
def compute_energy_single_spin(spin, H_ext, K_aniso, n_aniso, B_ddi, mu_s):
    mu_val = mu_s * mu_B_mev
    E_zeeman = -mu_val * (np.dot(spin, H_ext) + np.dot(spin, B_ddi))
    E_aniso = -K_aniso * (np.dot(spin, n_aniso))**2
    return E_zeeman + E_aniso

@njit(fastmath=True)
def run_mc_step(spins, iterations, T, H_ext, K_aniso, n_aniso, compressed_ddi_fields, 
                mu_s, occupied_indices, use_tunneling, tunneling_gamma):
    num_magnetic = occupied_indices.shape[0]
    if num_magnetic == 0: return 0

    kBT = k_B * T
    B_mag = np.linalg.norm(H_ext)
    H_normal = H_ext / B_mag if B_mag > 1e-10 else np.array([0.0, 0.0, 1.0])
    
    accepted_count = 0

    for _ in range(iterations):
        rand_ptr = np.random.randint(0, num_magnetic)
        idx = occupied_indices[rand_ptr]
        B_local = compressed_ddi_fields[rand_ptr]

        s_old = spins[idx].copy()
        s_new = random_unit_vector_sphere() 
        
        E_old = compute_energy_single_spin(s_old, H_ext, K_aniso, n_aniso, B_local, mu_s)
        E_new = compute_energy_single_spin(s_new, H_ext, K_aniso, n_aniso, B_local, mu_s)
        Ediff = E_new - E_old
        
        accepted = False
        gamma_E = 0.0
        
        if use_tunneling:
            Bx, By = B_local[0], B_local[1]
            term = (H_normal[0] * B_mag + Bx)**2 + (H_normal[1] * B_mag + By)**2
            gamma_E = (term * tunneling_gamma)

        if Ediff > 1e-14:
            tunnel_flag = False
            if use_tunneling and gamma_E > 1e-14:
                if np.random.random() < np.exp(-Ediff / gamma_E):
                    accepted = True
                    tunnel_flag = True
            if not tunnel_flag and T >= 1e-12:
                if np.random.random() < np.exp(-Ediff / kBT):
                    accepted = True
        else:
            accepted = True
            
        if accepted:
            spins[idx] = s_new
            accepted_count += 1
            
    return accepted_count

# -----------------------------------------------------------------------------
# 4. MLX (GPU) Matrix Logic
# -----------------------------------------------------------------------------

def update_ddi_fields_dense(spins, matrices_tuple, occupied_indices_numpy, ddi_scale_val):
    (mx_xx, mx_yy, mx_zz, mx_xy, mx_xz, mx_yz) = matrices_tuple
    spins_occ = spins[occupied_indices_numpy]
    mx_spins_occ = mx.array(spins_occ)
    
    sx = mx_spins_occ[:, 0]
    sy = mx_spins_occ[:, 1]
    sz = mx_spins_occ[:, 2]

    fx = (mx_xx @ sx) + (mx_xy @ sy) + (mx_xz @ sz)
    fy = (mx_xy @ sx) + (mx_yy @ sy) + (mx_yz @ sz)
    fz = (mx_xz @ sx) + (mx_yz @ sy) + (mx_zz @ sz)

    fx = fx * ddi_scale_val
    fy = fy * ddi_scale_val
    fz = fz * ddi_scale_val

    fields_mx = mx.stack([fx, fy, fz], axis=1)
    return np.array(fields_mx, dtype=np.float64)

# -----------------------------------------------------------------------------
# 5. Initialization & Helpers
# -----------------------------------------------------------------------------

def get_unique_filename(filepath):
    if not os.path.exists(filepath): return filepath
    dirpath, fname = os.path.split(filepath)
    name, ext = os.path.splitext(fname)
    m = re.search(r'(\d+)$', name)
    if not m: return os.path.join(dirpath, f"{name}_1{ext}")
    prefix, num = name[:m.start(1)], int(m.group(1))
    while True:
        num += 1
        new_path = os.path.join(dirpath, f"{prefix}{num}{ext}")
        if not os.path.exists(new_path): return new_path

def generate_disordered_system(dim, concentration_percent, seed=None):
    if seed is not None: np.random.seed(seed)
    basis_vecs = np.array([[5.175, 0, 0], [0, 5.175, 0], [0, 0, 10.75]])
    basis_atoms = np.array([[0.5, 0.5, 0], [0.5, 0, 0.25], [0, 0, 0.5], [0, 0.5, 0.75]])
    n_cells = np.array([dim, dim, dim])
    total_atoms = len(basis_atoms) * np.prod(n_cells)
    
    positions = np.zeros((total_atoms, 3))
    types = np.zeros(total_atoms, dtype=np.int8)
    
    idx = 0
    for k in range(n_cells[2]):
        for j in range(n_cells[1]):
            for i in range(n_cells[0]):
                offset = i*basis_vecs[0] + j*basis_vecs[1] + k*basis_vecs[2]
                for b_pos in basis_atoms:
                    positions[idx] = offset + b_pos @ basis_vecs
                    types[idx] = -1 if np.random.rand() > (concentration_percent/100.0) else 0
                    idx += 1
    return positions, types, (types == -1)

def get_paramagnetic_pstate(spins, Hmax, relax_steps, occupied_indices, T, K_aniso, n_aniso, mu_s, dense_matrices, ddi_scale_val, gamma, mcsteps_after_ddi_calculation):
    nos = spins.shape[0]
    phi = np.random.uniform(0, 2*np.pi, nos)
    costheta = np.random.uniform(-1, 1, nos)
    sintheta = np.sqrt(1 - costheta**2)
    spins[:, 0] = sintheta * np.cos(phi)
    spins[:, 1] = sintheta * np.sin(phi)
    spins[:, 2] = costheta
    spins[~np.isin(np.arange(nos), occupied_indices)] = 0.0

    H_ext_vec = np.array([Hmax, 0.0, 0.0])
    for _ in range(relax_steps):
        compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale_val)
        run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, K_aniso, n_aniso, compressed_ddi, mu_s, occupied_indices, True, gamma)

# -----------------------------------------------------------------------------
# 6. Pulse Measurement Logic
# -----------------------------------------------------------------------------

def run_chi_pulse_protocol(args):
    (gamma, dim, concentration, anisotropy_magnitude, T, iterations_per_step, relax_steps_0, 
     run_id, ddi_scale, mcsteps_after_ddi_calculation, H_L_DC_LIST, PULSE_STEPS, 
     H_START_COOLING, H_COOLING_STEP, H_T_MEASURE_LIST, PULSE_FIELD_STRENGTH) = args
    
    try:
        mu_s = 7.0
        anisotropy_normal = np.array([0.0, 0.0, 1.0])
        unique_seed = 2006 + run_id
        positions_angstrom, types, vacancies_bool = generate_disordered_system(dim, concentration, seed=unique_seed)
        occupied_indices = np.where(~vacancies_bool)[0]
        occupied_positions_angstrom = positions_angstrom[occupied_indices]
        
        lattice_dims_nm = np.array([dim*5.175, dim*5.175, dim*10.75]) * 0.1
        occupied_positions_nm = occupied_positions_angstrom * 0.1
        
        raw_xx, raw_yy, raw_zz, raw_xy, raw_xz, raw_yz = compute_dipolar_matrices_all_axes(occupied_positions_nm, lattice_dims_nm)
        
        MX_DDI_xx = mx.array(raw_xx)
        MX_DDI_yy = mx.array(raw_yy)
        MX_DDI_zz = mx.array(raw_zz)
        MX_DDI_xy = mx.array(raw_xy)
        MX_DDI_xz = mx.array(raw_xz)
        MX_DDI_yz = mx.array(raw_yz)
        
        mx.eval(MX_DDI_xx, MX_DDI_yy, MX_DDI_zz, MX_DDI_xy, MX_DDI_xz, MX_DDI_yz)
        dense_matrices = (MX_DDI_xx, MX_DDI_yy, MX_DDI_zz, MX_DDI_xy, MX_DDI_xz, MX_DDI_yz)
        
        nos = len(positions_angstrom)
        spins = np.zeros((nos, 3))
        
        results_dict = {}
        
        # Initialize paramagnetic state at the starting field
        get_paramagnetic_pstate(spins, H_START_COOLING, relax_steps_0, occupied_indices, T, anisotropy_magnitude, anisotropy_normal, mu_s, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
        
        # Calculate the sequence of fields for the cooling sweep all the way down to 0.0
        Hts_down = np.round(np.arange(H_START_COOLING, -1e-5, -H_COOLING_STEP), decimals=3)
        
        # Single continuous cooling sweep measuring at every point
        for Ht in Hts_down:
            H_ext_vec = np.array([Ht, 0.0, 0.0])
            for j in range(iterations_per_step): 
                compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale)
                run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                
            chi1_list = []
            
            for H_l_dc in H_L_DC_LIST:
                # Branch off from the current state for each DC field
                spins_dc = spins.copy()
                H_ext_vec_dc = np.array([Ht, 0.0, H_l_dc])
                
                # Relax for 100 steps
                for j in range(100):
                    compressed_ddi = update_ddi_fields_dense(spins_dc, dense_matrices, occupied_indices, ddi_scale)
                    run_mc_step(spins_dc, mcsteps_after_ddi_calculation, T, H_ext_vec_dc, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                
                M_avg = np.mean(spins_dc[occupied_indices], axis=0) * mu_s if len(occupied_indices) > 0 else np.zeros(3)
                Mz_base = M_avg[2]
                
                # Apply tunable pulsed longitudinal field
                pulse_sign = 1.0 if np.random.rand() > 0.5 else -1.0
                H_pulse = PULSE_FIELD_STRENGTH * pulse_sign
                H_ext_vec_pulse = np.array([Ht, 0.0, H_l_dc + H_pulse])
                
                # Run for the specified number of pulse steps
                for j in range(PULSE_STEPS):
                    compressed_ddi = update_ddi_fields_dense(spins_dc, dense_matrices, occupied_indices, ddi_scale)
                    run_mc_step(spins_dc, mcsteps_after_ddi_calculation, T, H_ext_vec_pulse, anisotropy_magnitude, anisotropy_normal, compressed_ddi, mu_s, occupied_indices, True, gamma)
                    
                M_avg_pulse = np.mean(spins_dc[occupied_indices], axis=0) * mu_s if len(occupied_indices) > 0 else np.zeros(3)
                Mz_pulse = M_avg_pulse[2]
                
                # Calculate chi1 = dMz / dH
                chi1 = (Mz_pulse - Mz_base) / H_pulse
                chi1_list.append(chi1)
            
            # Store the results for every Ht step
            results_dict[Ht] = chi1_list
            
        return T, H_L_DC_LIST, results_dict

    finally:
        if 'MX_DDI_xx' in locals(): del MX_DDI_xx
        if 'MX_DDI_yy' in locals(): del MX_DDI_yy
        if 'MX_DDI_zz' in locals(): del MX_DDI_zz
        if 'MX_DDI_xy' in locals(): del MX_DDI_xy
        if 'MX_DDI_xz' in locals(): del MX_DDI_xz
        if 'MX_DDI_yz' in locals(): del MX_DDI_yz
        if 'dense_matrices' in locals(): del dense_matrices
        try: mx.clear_cache()
        except: pass
        gc.collect()

def save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, ddi_scale, measure_list, params_dict):
    # Group results by temperature
    grouped_results = {}
    for T_val, H_l_dc_list, res_dict in results_pack:
        if T_val not in grouped_results:
            grouped_results[T_val] = []
        grouped_results[T_val].append(res_dict)
        
    # The H_L_DC_LIST is identical across all runs, pick it from the first entry
    H_l_dc_list = results_pack[0][1]
    idx_zero = np.argmin(np.abs(np.array(H_l_dc_list)))
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs("results/chi3", exist_ok=True)
    fname_base = f'dim{dim}_{n_cycles}cycles_conc{concentration}_gamma{gamma}'
    
    print("-" * 50)
    print("Extraction Results from Averaged Curves:")
    
    # Save the parameters to a text file
    txt_filename = get_unique_filename(f"results/chi3/{timestamp}_parameters_{fname_base}.txt")
    with open(txt_filename, 'w') as f:
        f.write("Simulation Parameters:\n")
        f.write("-" * 25 + "\n")
        for key, value in params_dict.items():
            f.write(f"{key}: {value}\n")
    print(f"Saved parameters to: {txt_filename}")

    # Setup overarching stacked plot
    fig_stacked, (ax1_stacked, ax2_stacked) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    colors_t = plt.cm.tab10(np.linspace(0, 1, len(grouped_results)))
    
    # Lists to store final tensors
    out_T = []
    out_Ht = []
    out_chi1_mean = []
    out_chi1_std = []
    
    for (T_val, res_list), color_t in zip(sorted(grouped_results.items()), colors_t):
        all_Hts = list(res_list[0].keys())
        all_Hts.sort(reverse=True)
        
        # Setup merged figures for raw and normalized data per temperature
        fig_merged, ax_merged = plt.subplots(figsize=(10, 8))
        fig_merged_norm, ax_merged_norm = plt.subplots(figsize=(10, 8))
        lines_drawn = 0 
        
        extracted_chi3_list = []
        extracted_chi1_zero_list = []
        extracted_Ht_list = []
        
        # Color scheme for the merged plot at this temperature
        colors_ht = plt.cm.turbo(np.linspace(0, 1, len(all_Hts)))

        for idx_ht, Ht_val in enumerate(all_Hts):
            all_chi1_for_Ht = []
            for res_dict in res_list:
                all_chi1_for_Ht.append(res_dict[Ht_val])
                
            all_chi1_matrix = np.array(all_chi1_for_Ht)
            chi1_mean = np.mean(all_chi1_matrix, axis=0)
            chi1_std = np.std(all_chi1_matrix, axis=0, ddof=1) / np.sqrt(n_cycles) if n_cycles > 1 else np.zeros_like(chi1_mean)
            
            # Store data for npz output
            out_T.append(T_val)
            out_Ht.append(Ht_val)
            out_chi1_mean.append(chi1_mean)
            out_chi1_std.append(chi1_std)
            
            # Extract chi3 from parabolic fit without linear term: chi1 = 3 * chi3 * H^2 + c
            x = np.array(H_l_dc_list)
            y = chi1_mean
            A_mat = np.vstack([x**2, np.ones_like(x)]).T
            c, _, _, _ = np.linalg.lstsq(A_mat, y, rcond=None)
            
            # Flip sign convention for chi3
            chi3_extracted = -(c[0] / 3.0)
            
            # Use the measured chi1 at Hl=0 instead of the parabolic fit intercept
            chi1_zero_field_measured = chi1_mean[idx_zero]
            
            extracted_chi3_list.append(chi3_extracted)
            extracted_chi1_zero_list.append(chi1_zero_field_measured)
            extracted_Ht_list.append(Ht_val)
            
            # Individual data check
            plot_individual = any(np.isclose(Ht_val, target_ht, atol=1e-3) for target_ht in measure_list)
            
            if plot_individual:
                label_data = f'Measured (Ht={Ht_val}T, T={T_val}K)'
                label_fit = f'Fit (Ht={Ht_val}T, -chi3={chi3_extracted:.3f})'

                ht_color = colors_ht[idx_ht]

                # Original plot logic
                ax_merged.errorbar(x, y, yerr=chi1_std, fmt='o-', color=ht_color, label=label_data, capsize=4, markersize=5, alpha=0.8)
                
                x_fit = np.linspace(min(x), max(x), 100)
                y_fit = c[0]*x_fit**2 + c[1]
                ax_merged.plot(x_fit, y_fit, color=ht_color, linestyle='--', label=label_fit, alpha=0.6)
                
                # Normalized plot logic
                chi1_zero_val = chi1_mean[idx_zero]
                denom = chi1_zero_val if abs(chi1_zero_val) > 1e-12 else 1e-12
                
                y_norm = y / denom
                yerr_norm = chi1_std / abs(denom)
                y_fit_norm = y_fit / denom
                
                ax_merged_norm.errorbar(x, y_norm, yerr=yerr_norm, fmt='o-', color=ht_color, label=label_data, capsize=4, markersize=5, alpha=0.8)
                ax_merged_norm.plot(x_fit, y_fit_norm, color=ht_color, linestyle='--', label=label_fit, alpha=0.6)
                
                lines_drawn += 1 

        if lines_drawn > 0:
            # Finalize and Save Original Merged Figure
            ax_merged.set_title(f"Merged chi1 vs H_l Plots (T={T_val}K)", fontsize=16)
            ax_merged.set_xlabel("DC Longitudinal Field H_l (T)", fontsize=14)
            ax_merged.set_ylabel("chi1 (dMz/dH)", fontsize=14)
            ax_merged.grid(True, linestyle=':', alpha=0.7)
            ax_merged.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1.01, 1), title="Ht Condition")
            
            safe_name_merged = get_unique_filename(f"results/chi3/{timestamp}_chi1_vs_Hldc_merged_T{T_val}_{fname_base}.png")
            fig_merged.savefig(safe_name_merged, dpi=300, bbox_inches='tight')
            plt.close(fig_merged)
            print(f"Saved merged chi1 vs Hl plot to: {safe_name_merged}")
            
            # Finalize and Save Normalized Merged Figure
            ax_merged_norm.set_title(f"Normalized chi1 vs H_l Plots (T={T_val}K)", fontsize=16)
            ax_merged_norm.set_xlabel("DC Longitudinal Field H_l (T)", fontsize=14)
            ax_merged_norm.set_ylabel("Normalized chi1 (chi1 / chi1(H_l=0))", fontsize=14)
            ax_merged_norm.grid(True, linestyle=':', alpha=0.7)
            ax_merged_norm.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1.01, 1), title="Ht Condition")
            
            safe_name_merged_norm = get_unique_filename(f"results/chi3/{timestamp}_chi1_vs_Hldc_merged_norm_T{T_val}_{fname_base}.png")
            fig_merged_norm.savefig(safe_name_merged_norm, dpi=300, bbox_inches='tight')
            plt.close(fig_merged_norm)
            print(f"Saved merged normalized chi1 vs Hl plot to: {safe_name_merged_norm}")
        else:
            plt.close(fig_merged)
            plt.close(fig_merged_norm)

        # Add data to the stacked subplots
        ax1_stacked.plot(extracted_Ht_list, extracted_chi1_zero_list, 'o-', color=color_t, label=f'T = {T_val} K')
        ax2_stacked.plot(extracted_Ht_list, extracted_chi3_list, 'o-', color=color_t, label=f'T = {T_val} K')

    # Save the consolidated raw data to NPZ
    npz_filename = get_unique_filename(f"results/chi3/{timestamp}_chi1_tensors_{fname_base}.npz")
    np.savez_compressed(
        npz_filename,
        T=np.array(out_T),
        Ht=np.array(out_Ht),
        Hl=np.array(H_l_dc_list),
        chi1_mean=np.array(out_chi1_mean),
        chi1_std=np.array(out_chi1_std)
    )
    print(f"Saved raw chi1 tensor data to: {npz_filename}")

    # Finalize overarching plots
    ax1_stacked.set_title("Linear and Nonlinear Susceptibility vs Transverse Field (Ht)", fontsize=14)
    ax1_stacked.set_ylabel("chi1 (H_l=0)", fontsize=12)
    ax1_stacked.grid(True, linestyle=':', alpha=0.7)
    ax1_stacked.legend(fontsize=10)
    
    ax2_stacked.set_xlabel("Transverse Field Ht (T)", fontsize=12)
    ax2_stacked.set_ylabel("chi3", fontsize=12)
    ax2_stacked.grid(True, linestyle=':', alpha=0.7)
    ax2_stacked.legend(fontsize=10)
    
    plt.tight_layout()
    
    safe_name_stacked = get_unique_filename(f"results/chi3/{timestamp}_chi_stacked_vs_Ht_{fname_base}.png")
    plt.savefig(safe_name_stacked, dpi=300)
    plt.close()
    
    print("-" * 50)
    print("All plots saved in results/chi3/")

if __name__ == '__main__':
    mp.set_start_method("spawn", force=True)
    
    n_cycles = 100
    dim = 10
    concentration = 16.7
    gamma = 1e-3
    anisotropy = 1.0
    
    # New sweeping and field strength parameters
    TEMPERATURES = [0.0, 0.1, 0.2, 0.5, 1, 2, 5, 10]
    
    iterations_per_step = 100
    relax_steps_0 = 10
    mcsteps_after_ddi_calculation = dim**3
    DDI_SCALE = 1e-4

    H_START_COOLING = 8.0
    H_COOLING_STEP = 0.1
    H_T_MEASURE_LIST = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]

    PULSE_STEPS = 3
    PULSE_FIELD_STRENGTH = 0.03
    HL_range = 0.15
    H_L_DC_LIST = np.linspace(-HL_range, HL_range, 21)

    # Bundle parameters for saving
    params_dict = {
        "n_cycles": n_cycles,
        "dim": dim,
        "concentration": concentration,
        "gamma": gamma,
        "anisotropy": anisotropy,
        "TEMPERATURES": TEMPERATURES,
        "iterations_per_step": iterations_per_step,
        "relax_steps_0": relax_steps_0,
        "mcsteps_after_ddi_calculation": mcsteps_after_ddi_calculation,
        "DDI_SCALE": DDI_SCALE,
        "H_START_COOLING": H_START_COOLING,
        "H_COOLING_STEP": H_COOLING_STEP,
        "H_T_MEASURE_LIST": H_T_MEASURE_LIST,
        "PULSE_STEPS": PULSE_STEPS,
        "PULSE_FIELD_STRENGTH": PULSE_FIELD_STRENGTH,
        "HL_range": HL_range,
        "H_L_DC_LIST": H_L_DC_LIST.tolist()
    }

    task_args = []
    run_id = 0
    
    # Build task list iterating over temperatures and cycles
    for T_val in TEMPERATURES:
        for _ in range(n_cycles):
             task_args.append((gamma, dim, concentration, 
                               anisotropy, T_val, iterations_per_step, 
                               relax_steps_0, run_id, DDI_SCALE, mcsteps_after_ddi_calculation,
                               H_L_DC_LIST, PULSE_STEPS, H_START_COOLING, H_COOLING_STEP, 
                               H_T_MEASURE_LIST, PULSE_FIELD_STRENGTH))
             run_id += 1
                    
    print(f"Starting {len(task_args)} production simulations...")
    
    with mp.Pool() as pool:
        results_pack = list(tqdm(pool.imap_unordered(run_chi_pulse_protocol, task_args), total=len(task_args)))

    save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, DDI_SCALE, H_T_MEASURE_LIST, params_dict)