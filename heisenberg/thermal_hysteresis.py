import numpy as np
import mlx.core as mx
import os
import multiprocessing as mp
import plotly.express as px
import pandas as pd
from scipy.stats import linregress
from tqdm import tqdm
from numba import njit, prange
import math
import re
import time
import gc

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
            
            val_xx = dipolar_prefactor * (r_xx + kx)
            val_yy = dipolar_prefactor * (r_yy + ky)
            val_zz = dipolar_prefactor * (r_zz + kz)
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
# 3. Numba Monte Carlo Engine (Quantum Restored)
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
def compute_observables(spins, compressed_ddi_fields, H_ext, occupied_indices, mu_s, tunneling_gamma):
    num_magnetic = occupied_indices.shape[0]
    sum_mx, sum_mz = 0.0, 0.0
    sum_abs_E_zeeman, sum_abs_E_ddi, sum_gamma_E = 0.0, 0.0, 0.0
    
    B_mag = np.linalg.norm(H_ext)
    hx, hy = (H_ext[0]/B_mag, H_ext[1]/B_mag) if B_mag > 1e-10 else (0.0, 0.0)
    mu_val = mu_s * mu_B_mev

    for k in range(num_magnetic):
        i = occupied_indices[k]
        Bx, By, Bz = compressed_ddi_fields[k]
        sx, sy, sz = spins[i]
        sum_mx += sx
        sum_mz += sz
        
        E_z = -mu_val * (sx * H_ext[0] + sy * H_ext[1] + sz * H_ext[2])
        sum_abs_E_zeeman += np.abs(E_z)
        
        E_d = -mu_val * (sx * Bx + sy * By + sz * Bz)
        sum_abs_E_ddi += np.abs(E_d)
        
        term = (hx * B_mag + Bx)**2 + (hy * B_mag + By)**2
        sum_gamma_E += (term * tunneling_gamma)

    if num_magnetic > 0:
        return (sum_mx / num_magnetic, np.abs(sum_mz) / num_magnetic, 
                sum_abs_E_zeeman / num_magnetic, sum_abs_E_ddi / num_magnetic, 
                sum_gamma_E / num_magnetic)
    else:
        return (0.0, 0.0, 0.0, 0.0, 0.0)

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

# -----------------------------------------------------------------------------
# 6. Sweep Logic (Thermal Hysteresis & Aging & Susceptibility)
# -----------------------------------------------------------------------------
def get_paramagnetic_pstate(spins, T_init, relax_steps, occupied_indices, K_aniso, n_aniso, mu_s, dense_matrices, ddi_scale_val, H_ext_vec, gamma, mcsteps_after_ddi_calculation):
    nos = spins.shape[0]
    phi = np.random.uniform(0, 2*np.pi, nos)
    costheta = np.random.uniform(-1, 1, nos)
    sintheta = np.sqrt(1 - costheta**2)
    spins[:, 0] = sintheta * np.cos(phi)
    spins[:, 1] = sintheta * np.sin(phi)
    spins[:, 2] = costheta
    spins[~np.isin(np.arange(nos), occupied_indices)] = 0.0

    for _ in range(relax_steps):
        compressed_ddi = update_ddi_fields_dense(spins, dense_matrices, occupied_indices, ddi_scale_val)
        run_mc_step(spins, mcsteps_after_ddi_calculation, T_init, H_ext_vec, K_aniso, n_aniso, compressed_ddi, mu_s, occupied_indices, True, gamma)

def compute_chi(Bprobe, spins, occupied_indices, mu_s, T, K_aniso, n_aniso, iterations_per_step_chi, dense_matrices, ddi_scale_val, gamma, mcsteps_after_ddi_calculation):
    
    # no probe
    H_ext_vec = np.array([0.0, 0.0, 0.0])

    spins_probe = spins.copy()

    for i in range(iterations_per_step_chi):
        compressed_ddi = update_ddi_fields_dense(spins_probe, dense_matrices, occupied_indices, ddi_scale_val)
        run_mc_step(spins_probe, mcsteps_after_ddi_calculation, T, H_ext_vec, K_aniso, n_aniso, compressed_ddi, mu_s, occupied_indices, True, gamma)
        
    M_avg = np.mean(spins_probe[occupied_indices], axis=0) * mu_s if len(occupied_indices) > 0 else np.zeros(3)
    noprobe = M_avg[2]

    Blong = np.random.choice(np.array([1.0, -1.0])) * Bprobe
    # yes probe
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
        
        H_ext_vec = np.array([0.0, 0.0, 0.0])
        
        get_paramagnetic_pstate(spins, Tmax, relax_steps_0, occupied_indices, anisotropy_magnitude, anisotropy_normal, mu_s, dense_matrices, ddi_scale, H_ext_vec, gamma, mcsteps_after_ddi_calculation)
        
        results = []
        step_index = 0 

        # --- COOLING SWEEP (10K to 0K) ---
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

        # --- HEATING SWEEP (0K to 10K) ---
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


def save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, ddi_scale, iterations_per_step_chi):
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
    
    os.makedirs("results/thermal_hysteresis/data", exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M")
    fname_base = f'QuantumThermal_dim{dim}_{n_cycles}cyc_{concentration}conc_gamma{gamma}_aniso{anisotropy}_ddi{ddi_scale}_MC{iterations_per_step}_Bprobe{Bprobe}_chiStep{iterations_per_step_chi}'
    
    agg_npz_name = get_unique_filename(f"results/thermal_hysteresis/data/{timestamp}_Aggregated_Curves_{fname_base}.npz")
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
    
    import matplotlib.pyplot as plt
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
        safe_filename_png = get_unique_filename(f"results/thermal_hysteresis/{timestamp}_{col_base}_{fname_base}.png")
        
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

    # Temperature Control
    Tmax = 1.5
    Tmin = 0.0
    Tstep = 0.05
    
    # Standard vs Aged Sweep Setup
    T_relax_list = [None, 0.3]
    T_relax_steps_list = [100] 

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

    save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, DDI_SCALE, iterations_per_step_chi)