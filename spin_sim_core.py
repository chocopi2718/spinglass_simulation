import numpy as np
import mlx.core as mx
import os
import math
import re
from numba import njit, prange

# -----------------------------------------------------------------------------
# 1. Physics Constants
# -----------------------------------------------------------------------------
mu_B_mev = 0.057883817555  # meV / T
k_B = 0.08617333262        # meV / K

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
    return 0.0, 0.0, val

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
    ret_x, ret_y, ret_z = 0.0, 0.0, 0.0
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

                ret_x += rz * rx * common_c
                ret_y += rz * ry * common_c
                ret_z += (rz * rz * common_c) - b_val
    return ret_x, ret_y, ret_z

@njit(fastmath=True)
def k_space_sum_all(r_ij, recip_lattice_dims, sample_vol, ewald_factor, n_truncate):
    ret_x, ret_y, ret_z = 0.0, 0.0, 0.0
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
                
                common = -1.0 * np.exp(k_mag_sq * factor) * kz * np.cos(dot_kr) / k_mag_sq
                ret_x += common * kx
                ret_y += common * ky
                ret_z += common * kz
    return pre_vol * ret_x, pre_vol * ret_y, pre_vol * ret_z

@njit(fastmath=True)
def compute_dipolar_matrices_all_axes(pos_arr, lattice_dims, dipolar_prefactor=DIPOLAR_PREFACTOR_LIHO, tol=TOL_DEFAULT):
    n_spins = pos_arr.shape[0]
    sample_vol = np.prod(lattice_dims)
    recip_lattice_dims = 2.0 * np.pi / lattice_dims
    ewald_factor = 2.0 * np.sqrt(np.pi) / np.amax(lattice_dims)
    
    n_truncate_r = int(np.ceil(np.sqrt(-1.0 * np.log(tol)) / (ewald_factor * lattice_dims[0])))
    n_truncate_k = int(np.ceil((ewald_factor * lattice_dims[0]) * np.sqrt(-1.0 * np.log(tol)) / np.pi))
    
    mat_x = np.zeros((n_spins, n_spins), dtype=np.float64)
    mat_y = np.zeros((n_spins, n_spins), dtype=np.float64)
    mat_z = np.zeros((n_spins, n_spins), dtype=np.float64)
    
    for i in prange(n_spins):
        for j in range(i, n_spins):
            dx = pos_arr[j, 0] - pos_arr[i, 0]
            dy = pos_arr[j, 1] - pos_arr[i, 1]
            dz = pos_arr[j, 2] - pos_arr[i, 2]
            r_ij = np.array([dx, dy, dz])
            self_int_flag = (i == j)
            
            rx, ry, rz = real_space_sum_all(r_ij, lattice_dims, ewald_factor, n_truncate_r, self_int_flag)
            kx, ky, kz = k_space_sum_all(r_ij, recip_lattice_dims, sample_vol, ewald_factor, n_truncate_k)
            
            val_x = dipolar_prefactor * (rx + kx)
            val_y = dipolar_prefactor * (ry + ky)
            val_z = dipolar_prefactor * (rz + kz)
            
            if self_int_flag:
                sx, sy, sz = self_term_all(ewald_factor)
                val_z += dipolar_prefactor * sz 
            
            mat_x[i, j] = val_x
            mat_y[i, j] = val_y
            mat_z[i, j] = val_z
            
            if i != j:
                mat_x[j, i] = val_x
                mat_y[j, i] = val_y
                mat_z[j, i] = val_z
                
    return mat_x, mat_y, mat_z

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
    (mx_DDI_x, mx_DDI_y, mx_DDI_z, mx_DDI_x_T, mx_DDI_y_T) = matrices_tuple
    spins_occ = spins[occupied_indices_numpy]
    mx_spins_occ = mx.array(spins_occ)
    
    sx = mx_spins_occ[:, 0]
    sy = mx_spins_occ[:, 1]
    sz = mx_spins_occ[:, 2]

    fx = mx_DDI_x @ sz
    fy = mx_DDI_y @ sz
    fz = (mx_DDI_z @ sz) + (mx_DDI_y_T @ sy) + (mx_DDI_x_T @ sx)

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
# 5. Initialization & General Helpers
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

def exp_decay(r, A, xi):
    return A * np.exp(-r / xi)


def get_paramagnetic_pstate(spins, relax_steps, occupied_indices, T, K_aniso, n_aniso, mu_s, dense_matrices, ddi_scale_val, H_ext_vec, gamma, mcsteps_after_ddi_calculation):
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
        run_mc_step(spins, mcsteps_after_ddi_calculation, T, H_ext_vec, K_aniso, n_aniso, compressed_ddi, mu_s, occupied_indices, True, gamma)

