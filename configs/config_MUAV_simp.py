import numpy as np
import math
from utils import temp_seed

# Control bounds (force limits for each quadrotor) - increased for better control authority
f_bound = 3.0

# Cable projection constraint - sqrt(r_j_proj^2 + r_j_proj^2) must be less than 0.83
r_j_proj_x = 0.4
r_j_proj_y = 0.4

# Reference state (hovering configuration)
X_REF = np.array([
    0., 0., 0.,  # payload position
    0., 0.98 * math.sin(math.radians(15)), # Drone 1 cable position (r_1_x, r_1_y)
    0., -0.98 * math.sin(math.radians(15)),  # Drone 2 cable position (r_2_x, r_2_y)
    0., 0., 0.,  # payload velocity
    0., 0., 0., 0.   # cable velocities
]).reshape(-1,1)

X_MIN = np.array([
    -10., -10., -10.,  # payload position bounds
    -r_j_proj_x, -r_j_proj_y, 
    -r_j_proj_x, -r_j_proj_y,  # cable projection bounds
    -2.5, -2.5, -2.5,  # payload velocity bounds
    -0.5, -0.5, -0.5, -0.5   # cable velocity bounds
]).reshape(-1,1)

X_MAX = np.array([
    10., 10., 10.,   # payload position bounds
    r_j_proj_x, r_j_proj_y, 
    r_j_proj_x, r_j_proj_y,   # cable projection bounds
    2.5, 2.5, 2.5,   # payload velocity bounds
    0.5, 0.5, 0.5, 0.5   # cable velocity bounds
]).reshape(-1,1)

UREF_MIN = np.array([
    -f_bound, -f_bound, -f_bound,
    -f_bound, -f_bound, -f_bound
]).reshape(-1,1)

UREF_MAX = np.array([
    f_bound, f_bound, f_bound,
    f_bound, f_bound, f_bound
]).reshape(-1,1)

# Error bounds for training
lim = 1.0

XE_MIN = np.array([
    -lim, -lim, -lim,
    -lim/5, -lim/5, -lim/5, -lim/5,
    -lim, -lim, -lim,
    -lim/10, -lim/10, -lim/10, -lim/10
]).reshape(-1,1)

XE_MAX = np.array([
    lim, lim, lim,
    lim/5, lim/5, lim/5, lim/5,
    lim, lim, lim,
    lim/10, lim/10, lim/10, lim/10
]).reshape(-1,1)

X_INIT_MIN = np.array([
    0., 0., 0.,  # payload position
    0., 0.98 * math.sin(math.radians(15)), # Drone 1 cable position (r_1_x, r_1_y)
    0., -0.98 * math.sin(math.radians(15)),  # Drone 2 cable position (r_2_x, r_2_y)
    0., 0., 0.,  # payload velocity
    0., 0., 0., 0.   # cable velocities
])

X_INIT_MAX = np.array([
    0., 0., 0.,  # payload position
    0., 0.98 * math.sin(math.radians(15)), # Drone 1 cable position (r_1_x, r_1_y)
    0., -0.98 * math.sin(math.radians(15)),  # Drone 2 cable position (r_2_x, r_2_y)
    0., 0., 0.,  # payload velocity
    0., 0., 0., 0.   # cable velocities
])

XE_INIT_MIN = np.array([
    -0.2, -0.2, -0.2,
    -0.02, -0.02, -0.02, -0.02,
    -0.2, -0.2, -0.2,
    -0.01, -0.01, -0.01, -0.01
])

XE_INIT_MAX = np.array([
    0.2, 0.2, 0.2,
    0.02, 0.02, 0.02, 0.02,
    0.2, 0.2, 0.2,
    0.01, 0.01, 0.01, 0.01
])

# Simulation parameters
time_bound = 66
time_step = 0.03
t = np.arange(0, time_bound, time_step)

def system_reset(seed):
    SEED_MAX = 10000000
    with temp_seed(int(seed * SEED_MAX)):
        xref_0 = X_INIT_MIN + np.random.rand(len(X_INIT_MIN)) * (X_INIT_MAX - X_INIT_MIN)
        xe_0 = XE_INIT_MIN + np.random.rand(len(XE_INIT_MIN)) * (XE_INIT_MAX - XE_INIT_MIN)
        x_0 = xref_0 + xe_0

        freqs = list(range(1, 11))
        # freqs = []
        weights = np.random.randn(len(freqs), len(UREF_MIN))
        weights = (2. * weights / np.sqrt((weights**2).sum(axis=0, keepdims=True))).tolist()
        uref = []
        for _t in t:
            # Control inputs are delta forces (deviations from hover)
            # Baseline gravity compensation is already handled in system dynamics F_g term
            u = np.array([
                0., 0., 0.,  # Quadrotor 1: [delta_fx, delta_fy, delta_fz]
                0., 0., 0.,  # Quadrotor 2: [delta_fx, delta_fy, delta_fz]
            ])
            
            # Add small disturbances for training robustness
            #for freq, weight in zip(freqs, weights):
            #    u += np.array([weight[i] * 0.1 * np.sin(freq * _t/time_bound * 2*np.pi) for i in range(9)])
            #u += 0.01*np.random.randn(9)  # Small random disturbances
            uref.append(u)

    return x_0, xref_0, uref
