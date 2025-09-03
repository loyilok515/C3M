from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from np2pth import get_system_wrapper, get_controller_wrapper

import importlib
from utils import EulerIntegrate
import time

import os
import sys
sys.path.append('systems')
sys.path.append('configs')
sys.path.append('models')

SMALL_SIZE = 8
MEDIUM_SIZE = 10
BIGGER_SIZE = 13
HUGE_SIZE = 25

plt.rc('font', size=BIGGER_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=HUGE_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=HUGE_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=15)    # fontsize of the tick labels
plt.rc('ytick', labelsize=15)    # fontsize of the tick labels
plt.rc('legend', fontsize=20)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title
plt.rc('axes', axisbelow=True)

left = 0.14  # the left side of the subplots of the figure
right = 0.98   # the right side of the subplots of the figure
bottom = 0.17  # the bottom of the subplots of the figure
top = 0.925     # the top of the subplots of the figure

# Parameters - modify these as needed
task = 'MUAV_point_mass'  # Set your task here
pretrained = 'log_MUAV_point_mass'  # Set your pretrained model path here
plot_type = 'time'
plot_dims = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
nTraj = 5
seed = 0
sigma = 0.0
save_path = None
plot_groups = False
show_units = False

np.random.seed(seed)

system = importlib.import_module('system_'+task)
f, B, _, num_dim_x, num_dim_control = get_system_wrapper(system)
controller = get_controller_wrapper(pretrained + '/controller_best.pth.tar')

if __name__ == '__main__':
    config = importlib.import_module('config_'+task)
    t = config.t
    time_bound = config.time_bound
    time_step = config.time_step
    XE_INIT_MIN = config.XE_INIT_MIN
    XE_INIT_MAX = config.XE_INIT_MAX

    x_0, xstar_0, ustar = config.system_reset(np.random.rand())
    ustar = [u.reshape(-1,1) for u in ustar]
    xstar_0 = xstar_0.reshape(-1,1)
    xstar, _ = EulerIntegrate(None, f, B, None, ustar, xstar_0, time_bound, time_step, with_tracking=False)
    # Define state groups for SLUNG_simplified system
    if task == 'SLUNG_simplified' and plot_groups:
        state_groups = [
            {
                'dims': [0, 1, 2],  # r_q_x, r_q_y, r_q_z
                'labels': ['r_q_x', 'r_q_y', 'r_q_z'],
                'title': 'Quadrotor Position',
                'ylabel': 'Position (m)',
                'colors': ['red', 'green', 'blue']
            },
            {
                'dims': [5, 11],  # l, l_dot
                'labels': ['l', 'l_dot'],
                'title': 'Cable Length and Rate',
                'ylabel': 'Length (m) / Rate (m/s)',
                'colors': ['purple', 'orange']
            }
        ]
        
        for group_idx, group in enumerate(state_groups):
            fig = plt.figure(figsize=(8.0, 5.0))
            ax = fig.gca()
            
            # Generate trajectories
            x_closed = []
            for _ in range(nTraj):
                xe_0 = XE_INIT_MIN + np.random.rand(len(XE_INIT_MIN)) * (XE_INIT_MAX - XE_INIT_MIN)
                xinit = xstar_0 + xe_0.reshape(-1,1)
                x, u = EulerIntegrate(controller, f, B, xstar,ustar,xinit,time_bound,time_step,with_tracking=True,sigma=sigma)
                x_closed.append(x)
            
            # Plot trajectories
            for n_traj in range(nTraj):
                for i, plot_dim in enumerate(group['dims']):
                    plt.plot(t, [x[plot_dim,0] for x in x_closed[n_traj]][:-1], 
                           color=group['colors'][i], alpha=0.7,
                           label=group['labels'][i] if n_traj==0 else None)
            
            # Plot reference trajectories
            for i, plot_dim in enumerate(group['dims']):
                plt.plot(t, [x[plot_dim,0] for x in xstar][:-1], 'k--', linewidth=2,
                        label=f'{group["labels"][i]} ref' if i==0 else None)
            
            plt.xlabel("Time (s)" if show_units else "t")
            plt.ylabel(group['ylabel'] if show_units else "x")
            plt.title(group['title'])
            plt.legend(frameon=True)
            plt.grid(True, alpha=0.3)
            plt.subplots_adjust(left=left, bottom=bottom, right=right, top=top)
            
            if save_path is not None:
                save_path_group = save_path.replace('.png', f'_group_{group_idx+1}.png')
                plt.savefig(save_path_group, dpi=300, bbox_inches='tight')
            else:
                plt.show()
        
        # Save data
        x_closed = np.array(x_closed)
        xstar = np.array(xstar)
        ustar = np.array(ustar)
        filepath = pretrained + '/best_path.npz'
        np.savez(filepath, x_closed=x_closed, xstar=xstar, ustar=ustar)
        
    else:
        # Original plotting code
        fig = plt.figure(figsize=(8.0, 5.0))
        if plot_type=='3D':
            # ax = fig.gca(projection='3d')
            ax = fig.add_subplot(111, projection='3d')
        else:
            ax = fig.gca()

        if plot_type == 'time':
            cmap = plt.get_cmap('plasma')
            colors = [cmap(i) for i in np.linspace(0, 1, len(plot_dims))]

        x_closed = []
        controls = []
        errors = []
        xinits = []
        for _ in range(nTraj):
            xe_0 = XE_INIT_MIN + np.random.rand(len(XE_INIT_MIN)) * (XE_INIT_MAX - XE_INIT_MIN) # Randomly sample XE_init
            # xe_0 = XE_INIT_MIN + np.round(np.random.rand(len(XE_INIT_MIN))) * (XE_INIT_MAX) * 2 # Only plot XE_init_min and XE_init_max
            xinit = xstar_0 + xe_0.reshape(-1,1)
            xinits.append(xinit)
            x, u = EulerIntegrate(controller, f, B, xstar,ustar,xinit,time_bound,time_step,with_tracking=True,sigma=sigma)
            x_closed.append(x)
            controls.append(u)

        for n_traj in range(nTraj):
            initial_dist = np.sqrt(((x_closed[n_traj][0] - xstar[0])**2).sum())
            errors.append([np.sqrt(((x-xs)**2).sum()) / initial_dist for x, xs in zip(x_closed[n_traj][:-1], xstar)])

            if plot_type=='2D':
                plt.plot([x[plot_dims[0],0] for x in x_closed[n_traj]], [x[plot_dims[1],0] for x in x_closed[n_traj]], 'g', label='closed-loop traj' if n_traj==0 else None)
            elif plot_type=='3D':
                plt.plot([x[plot_dims[0],0] for x in x_closed[n_traj]], [x[plot_dims[1],0] for x in x_closed[n_traj]], [x[plot_dims[2],0] for x in x_closed[n_traj]], 'g', label='closed-loop traj' if n_traj==0 else None)
            elif plot_type=='time':
                for i, plot_dim in enumerate(plot_dims):
                    plt.plot(t, [x[plot_dim,0] for x in x_closed[n_traj]][:-1], color=colors[i])
            elif plot_type=='error':
                plt.plot(t, [np.sqrt(((x-xs)**2).sum()) for x, xs in zip(x_closed[n_traj][:-1], xstar)], 'g')
            elif plot_type=='control':
                for i in range(len(controls[n_traj][0])):  # for each control dimension
                    plt.plot(t, [u[i,0] for u in controls[n_traj]], label=f'u[{i}]' if n_traj==0 else None)

        if plot_type=='2D':
            # plt.plot([x[plot_dims[0],0] for x in xstar], [x[plot_dims[1],0] for x in xstar], 'k', label='Reference')
            plt.plot(xstar_0[plot_dims[0]], xstar_0[plot_dims[1]], 'ko', markersize=8, label='Reference')
            plt.xlabel("x (m)" if show_units else "x")
            plt.ylabel("y (m)" if show_units else "y")
        elif plot_type=='3D':
            plt.plot([x[plot_dims[0],0] for x in xstar], [x[plot_dims[1],0] for x in xstar], [x[plot_dims[2],0] for x in xstar], 'k', label='Reference')
            plt.plot(xstar_0[plot_dims[0]], xstar_0[plot_dims[1]], xstar_0[plot_dims[2]], 'ro', markersize=3.)
            ax.set_xlabel('x (m)' if show_units else 'x')
            ax.set_ylabel('y (m)' if show_units else 'y')
            ax.set_zlabel('z (m)' if show_units else 'z')
        elif plot_type=='time':
            for plot_dim in plot_dims:
                plt.plot(t, [x[plot_dim,0] for x in xstar][:-1], 'k')
            plt.xlabel("Time (s)" if show_units else "t")
            plt.ylabel("State" if show_units else "x")
        elif plot_type=='error':
            plt.xlabel("Time (s)" if show_units else "t")
            plt.ylabel("Error" if show_units else "error")
        elif plot_type=='control':
            for i in range(num_dim_control):
                plt.plot(t, [u[i,0] for u in ustar], 'k--')
            plt.xlabel("Time (s)" if show_units else "t")
            plt.ylabel("Control (N)" if show_units else "u")
        
        plt.subplots_adjust(left=left, bottom=bottom, right=right, top=top)
        handles, labels = plt.gca().get_legend_handles_labels()
        if any(labels):
            plt.legend(frameon=True)
        if save_path is not None:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        #  Save the best path into log_OCTA
        x_closed = np.array(x_closed)
        xstar = np.array(xstar)
        ustar = np.array(ustar)
        filepath = pretrained + '/best_path.npz'
        np.savez(filepath, x_closed=x_closed, xstar=xstar, ustar=ustar)
