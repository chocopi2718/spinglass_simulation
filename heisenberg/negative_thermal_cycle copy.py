import numpy as np
import mlx.core as mx
import os
import multiprocessing as mp
import plotly.express as px
import pandas as pd
from scipy.stats import linregress
from scipy.optimize import curve_fit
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
# Simulation Constants
mu_B_mev = 0.057883817555  # meV / T
k_B = 0.08617333262        # meV / K

# Ewald / Matrix Generation Constants
mu_B_K_G = 6.717e-5         # Bohr Magneton (K / G)
mu_0_4pi = 1.3806e5         # Vacuum permeability (G^2 nm^3 / K)
g_L = 1.25                  # Lande g-factor
C_zz = 5.51                 # Renormalized Ising spin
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
def precompute_distances(positions, lattice_dims):
    n_spins = positions.shape[0]
    max_dist = 0.5 * min(lattice_dims[0], min(lattice_dims[1], lattice_dims[2]))
    max_pairs = (n_spins * (n_spins - 1)) // 2
    
    r_exact = np.zeros(max_pairs, dtype=np.float64)
    pair_i = np.zeros(max_pairs, dtype=np.int32)
    pair_j = np.zeros(max_pairs, dtype=np.int32)
    pair_count = 0
    
    for i in range(n_spins):
        for j in range(i + 1, n_spins):
            dx = positions[j, 0] - positions[i, 0]
            dy = positions[j, 1] - positions[i, 1]
            dz = positions[j, 2] - positions[i, 2]
            
            dx -= lattice_dims[0] * round(dx / lattice_dims[0])
            dy -= lattice_dims[1] * round(dy / lattice_dims[1])
            dz -= lattice_dims[2] * round(dz / lattice_dims[2])
            
            r = np.sqrt(dx*dx + dy*dy + dz*dz)
            
            if r < max_dist:
                r_exact[pair_count] = r
                pair_i[pair_count] = i
                pair_j[pair_count] = j
                pair_count += 1
                
    return r_exact[:pair_count], pair_i[:pair_count], pair_j[:pair_count]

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
# 4. MLX (GPU) Matrix & Correlation Logic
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

def compute_spatial_correlation_mlx(sz_current, mx_pair_i, mx_pair_j):
    return sz_current[mx_pair_i] * sz_current[mx_pair_j]

def compute_spatial_G4_mlx(sz_current, sz_ref, mx_pair_i, mx_pair_j, n_spins):
    q = sz_current * sz_ref
    q_sum = mx.sum(q)
    chi_SG = (q_sum * q_sum) / n_spins
    g4_exact = q[mx_pair_i] * q[mx_pair_j]
    return chi_SG, g4_exact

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
# 6. Sweep Logic
# -----------------------------------------------------------------------------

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
        
        T_init = T_sequence[0]
        get_paramagnetic_pstate(spins, 4.0, relax_steps_0, occupied_indices, T_init, anisotropy_magnitude, anisotropy_normal, mu_s, dense_matrices, ddi_scale, gamma, mcsteps_after_ddi_calculation)
        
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

def exp_decay(r, A, xi):
    return A * np.exp(-r / xi)

def save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, Ht_fixed, iterations_per_step_chi, ddi_scale, ref_step_index):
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
        
    # ---------------------------------------------------------
    # Process Exact Length G4 Data
    # ---------------------------------------------------------
    if len(g4_data) > 0:
        df_g4_all = pd.DataFrame(g4_data, columns=['step_index', 'r_nm', 'G4_r'])
        df_g4_avg = df_g4_all.groupby(['step_index', 'r_nm'], as_index=False)['G4_r'].mean()
    else:
        df_g4_avg = pd.DataFrame(columns=['step_index', 'r_nm', 'G4_r'])

    # ---------------------------------------------------------
    # Correlation Length xi Extraction
    # ---------------------------------------------------------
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
    
    # ---------------------------------------------------------
    # Save Data
    # ---------------------------------------------------------
    os.makedirs("results/negative_thermal_cycle/data", exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M")
    fname_base = f'dim{dim}_{n_cycles}cycles_{concentration}conc_gamma{gamma}_aniso{anisotropy}_ddi{ddi_scale}_MCsteps{iterations_per_step}_Bprobe{Bprobe}_Ht{Ht_fixed}_chiStep{iterations_per_step_chi}'
    
    agg_npz_name = get_unique_filename(f"results/negative_thermal_cycle/data/{timestamp}_Aggregated_Sequence_{fname_base}.npz")
    np.savez(agg_npz_name, data_matrix=df_avg.to_numpy())
    print(f"Saved Aggregated Data to: {agg_npz_name}")

    chi1_npz_name = get_unique_filename(f"results/negative_thermal_cycle/data/{timestamp}_Chi1_Sequence_{fname_base}.npz")
    np.savez(chi1_npz_name, 
             step_index=df_avg['step_index'].values, 
             T=df_avg['T'].values, 
             chi_1_mean=df_avg['chi_1_val_mean'].values,
             chi_1_std=df_avg['chi_1_val_std'].values)
    print(f"Saved Chi1 Sequence Data to: {chi1_npz_name}")

    if not df_g4_avg.empty:
        # Pivot the long dataframe into a 2D matrix (step_index x r_nm)
        df_g4_pivot = df_g4_avg.pivot(index='step_index', columns='r_nm', values='G4_r')
        
        g4_npz_name = get_unique_filename(f"results/negative_thermal_cycle/data/{timestamp}_G4_Exact_Distances_{fname_base}.npz")
        np.savez(g4_npz_name, 
                 step_index=df_g4_pivot.index.values, 
                 r_nm=df_g4_pivot.columns.values, 
                 G4_r=df_g4_pivot.to_numpy())
        print(f"Saved 2D G4 Exact Distance Data to: {g4_npz_name}")

    # ---------------------------------------------------------
    # Erasure of Memory Calculation & Plotting
    # ---------------------------------------------------------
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
        
        png_filename = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_ErasureOfMemory_{fname_base}.png")
        plt.savefig(png_filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved Erasure of Memory Plot to: {png_filename}")

    # ---------------------------------------------------------
    # Generate Plots using Matplotlib
    # ---------------------------------------------------------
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
        png_filename = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_{col_base}_Sequence_{fname_base}.png")
        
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
        png_filename_xi = get_unique_filename(f"results/negative_thermal_cycle/{timestamp}_xi_LengthScale_Sequence_{fname_base}.png")
        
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

    # ---------------------------------------------------------
    # Connected G4 Exact Distances Plot with Animation Frame
    # ---------------------------------------------------------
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

    # ---------------------------------------------------------
    # Spatial Correlation C(r) Exact Distances Plot with Animation Frame
    # ---------------------------------------------------------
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
        
        # Pivot the long dataframe into a 2D matrix (step_index x r_nm)
        df_c_pivot = df_c_avg.pivot(index='step_index', columns='r_nm', values='C_r')
        
        c_npz_name = get_unique_filename(f"results/negative_thermal_cycle/data/{timestamp}_Cr_Exact_Distances_{fname_base}.npz")
        np.savez(c_npz_name, 
                 step_index=df_c_pivot.index.values, 
                 r_nm=df_c_pivot.columns.values, 
                 C_r=df_c_pivot.to_numpy())
        print(f"Saved 2D C(r) Exact Distance Data to: {c_npz_name}")


if __name__ == '__main__':
    import random
    mp.set_start_method("spawn", force=True)
    
    n_cycles = 100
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

    sequence_part1 = np.full(300, 0.100) # 0.4
    sequence_part2 = np.full(500, 0.05)
    sequence_part3 = np.full(300, 0.100)
    T_sequence = np.concatenate([sequence_part1, sequence_part2, sequence_part3])
    
    ref_step_index = len(sequence_part1) - 1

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

    save_and_plot_results(results_pack, dim, n_cycles, concentration, gamma, anisotropy, iterations_per_step, Bprobe, Ht_fixed, iterations_per_step_chi, DDI_SCALE, ref_step_index)