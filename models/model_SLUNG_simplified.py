import torch
from torch import nn
from torch.autograd import grad
import numpy as np

# States that are used in the model
effective_dim_start = 3
effective_dim_end = 12

# Control constraints
f_L_x_bound = 3.
f_L_y_bound = 3.
f_L_z_bound = 3.
tau_b_bound = 3.

# Control mode: 0 for x, 1 for y, 2 for z, 3 for tau, 4 for all
control_mode = 4

# Control saturation factor
saturation_factor = 0.05

# Saturation function
def saturation(x, bound):
    return bound * x / torch.sqrt(1.0 + x ** 2)

class U_FUNC(nn.Module):
    """docstring for U_FUNC."""

    def __init__(self, model_u_w1, model_u_w2, num_dim_x, num_dim_control):
        super(U_FUNC, self).__init__()
        self.model_u_w1 = model_u_w1
        self.model_u_w2 = model_u_w2
        self.num_dim_x = num_dim_x
        self.num_dim_control = num_dim_control

    def forward(self, x, xe, uref):
        # x: B x n x 1
        # u: B x m x 1
        bs = x.shape[0]

        w1 = self.model_u_w1(torch.cat([x[:,effective_dim_start:effective_dim_end,:],(x-xe)[:,effective_dim_start:effective_dim_end,:]],dim=1).squeeze(-1)).reshape(bs, -1, self.num_dim_x)
        w2 = self.model_u_w2(torch.cat([x[:,effective_dim_start:effective_dim_end,:],(x-xe)[:,effective_dim_start:effective_dim_end,:]],dim=1).squeeze(-1)).reshape(bs, self.num_dim_control, -1)
        
        # Apply tanh activation and then scale by the bounds
        u_raw = w2.matmul(torch.tanh(w1.matmul(xe))) + uref
        
        # Initialize output as unsaturated control
        u = u_raw.clone()
        
        # Apply saturation and bounds based on control mode
        if control_mode == 0:
            # Only apply saturation to f_x (index 0)
            u[:, 0:1, :] = torch.tanh(u_raw[:, 0:1, :] * saturation_factor) * f_L_x_bound
        elif control_mode == 1:
            # Only apply saturation to f_y (index 1)
            u[:, 1:2, :] = torch.tanh(u_raw[:, 1:2, :] * saturation_factor) * f_L_y_bound
        elif control_mode == 2:
            # Only apply saturation to f_z (index 2)
            u[:, 2:3, :] = torch.tanh(u_raw[:, 2:3, :] * saturation_factor) * f_L_z_bound
        elif control_mode == 3:
            # Only apply saturation to tau (index 3)
            u[:, 3:4, :] = torch.tanh(u_raw[:, 3:4, :] * saturation_factor) * tau_b_bound
        elif control_mode == 4:
            # Apply saturation to all control inputs
            bounds = torch.tensor([f_L_x_bound, f_L_y_bound, f_L_z_bound, tau_b_bound], 
                             dtype=x.dtype, device=x.device).view(1, -1, 1).expand(bs, -1, -1)
            u = torch.tanh(u_raw * saturation_factor) * bounds
        else:
            # Default: no saturation, just use raw values
            u = u_raw

        #u[:, 0:1, :] = (saturation(u_raw[:, 0:1, :], f_L_x_bound)).view(bs, 1, 1)
        #u[:, 1:2, :] = (saturation(u_raw[:, 1:2, :], f_L_y_bound)).view(bs, 1, 1)
        #u[:, 2:3, :] = (saturation(u_raw[:, 2:3, :], f_L_z_bound)).view(bs, 1, 1)
        #u[:, 3:4, :] = (saturation(u_raw[:, 3:4, :], tau_b_bound)).view(bs, 1, 1)

        return u


def get_model(num_dim_x, num_dim_control, w_lb, use_cuda=False):
    dim = effective_dim_end - effective_dim_start
    # model_Wbot = torch.nn.Sequential(
    #     torch.nn.Linear(dim-num_dim_control, 128, bias=True),
    #     torch.nn.Tanh(),
    #     torch.nn.Linear(128, (num_dim_x-num_dim_control) ** 2, bias=False))

    # model_W = torch.nn.Sequential(
    #     torch.nn.Linear(dim, 128, bias=True),
    #     torch.nn.Tanh(),
    #     torch.nn.Linear(128, num_dim_x * num_dim_x, bias=False))

    # c = 3 * num_dim_x
    # model_u_w1 = torch.nn.Sequential(
    #     torch.nn.Linear(2*dim, 128, bias=True),
    #     torch.nn.Tanh(),
    #     torch.nn.Linear(128, c*num_dim_x, bias=True))

    # model_u_w2 = torch.nn.Sequential(
    #     torch.nn.Linear(2*dim, 128, bias=True),
    #     torch.nn.Tanh(),
    #     torch.nn.Linear(128, num_dim_control*c, bias=True))
    
    model_Wbot = torch.nn.Sequential(
        torch.nn.Linear(dim-num_dim_control, 256, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(256, 128, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(128, (num_dim_x-num_dim_control) ** 2, bias=False))

    model_W = torch.nn.Sequential(
        torch.nn.Linear(dim, 256, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(256, 128, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(128, num_dim_x * num_dim_x, bias=False))

    c = 3 * num_dim_x
    model_u_w1 = torch.nn.Sequential(
        torch.nn.Linear(2*dim, 256, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(256, 128, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(128, c*num_dim_x, bias=True))

    model_u_w2 = torch.nn.Sequential(
        torch.nn.Linear(2*dim, 256, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(256, 128, bias=True),
        torch.nn.Tanh(),
        torch.nn.Linear(128, num_dim_control*c, bias=True))

    if use_cuda:
        model_W = model_W.cuda()
        model_Wbot = model_Wbot.cuda()
        model_u_w1 = model_u_w1.cuda()
        model_u_w2 = model_u_w2.cuda()

    def W_func(x):
        bs = x.shape[0]
        x = x.squeeze(-1)

        W = model_W(x[:, effective_dim_start:effective_dim_end]).view(bs, num_dim_x, num_dim_x)
        
        # Assuming the B(x) is structured as follows:
        # B(x) = [0, b(x)], where b(x) is invertible
        # Wbot = model_Wbot(x[:, effective_dim_start:effective_dim_end-num_dim_control]).view(bs, num_dim_x-num_dim_control, num_dim_x-num_dim_control)
        # W[:, 0:num_dim_x-num_dim_control, 0:num_dim_x-num_dim_control] = Wbot
        # W[:, num_dim_x-num_dim_control::, 0:num_dim_x-num_dim_control] = 0

        W = W.transpose(1,2).matmul(W)
        W = W + w_lb * torch.eye(num_dim_x).view(1, num_dim_x, num_dim_x).type(x.type())
        
        return W

    u_func = U_FUNC(model_u_w1, model_u_w2, num_dim_x, num_dim_control)

    return model_W, model_Wbot, model_u_w1, model_u_w2, W_func, u_func
