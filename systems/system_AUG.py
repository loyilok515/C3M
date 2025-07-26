import torch

num_dim_x = 16
num_dim_control = 4

g = 9.81
m_p = 0.5  # mass of the payload
m_q = 1.63  # mass of the quadrotor

# Control constraints
f_L_x_bound = 3.
f_L_y_bound = 3.
f_L_z_bound = 3.
tau_b_bound = 3.

# Control saturation factor
saturation_factor = 0.5

# Control mode
control_mode = 4

# Saturation function
def saturation(x, bound):

    return bound * x / torch.sqrt(1.0 + x ** 2)

# Add another function to get dynamics simplify f_func, B_func

def f_func(x):
    # x: bs x n x 1
    # f: bs x n x 1
    bs = x.shape[0]
    # r_p_x, r_p_y, r_q_x, r_q_y, r_q_z, l, v_p_x, v_p_y, v_q_x, v_q_y, v_q_z, l_dot = [x[:,i,0] for i in range(num_dim_x)]
    r_q_x, r_q_y, r_q_z, r_p_x, r_p_y, l, v_p_x, v_p_y, v_q_x, v_q_y, v_q_z, l_dot, u1, u2, u3, u4 = [x[:,i,0] for i in range(num_dim_x)]  # For state reversal
    
    # Define r_p, v_p vector
    r_p = torch.stack([r_p_x, r_p_y], dim=1).unsqueeze(-1)  # (bs, 2, 1)
    v_p = torch.stack([v_p_x, v_p_y], dim=1).unsqueeze(-1)  # (bs, 2, 1)
    r_p_T = r_p.transpose(1, 2)  # (bs, 1, 2)
    v_p_T = v_p.transpose(1, 2)  # (bs, 1, 2)
    
    # Define v_q vector
    v_q = torch.stack([v_q_x, v_q_y, v_q_z], dim=1).unsqueeze(-1) # (bs, 3, 1)
    
    # Define l, l_dot
    l = l.view(-1, 1, 1)  # (bs, 1, 1)
    l_dot = l_dot.view(-1, 1, 1)  # (bs, 1, 1)
    
    f = torch.zeros(bs, num_dim_x, 1).type(x.type())
    vel = torch.cat([v_p, v_q, l_dot], dim=1)  # (bs, 3, 1)
    vel_r = torch.cat([v_q, v_p, l_dot], dim=1)  # for state reversal
    f[:, 0:6, 0] = vel_r.squeeze(-1)
    
    # Define normal vector of cable
    Z = -torch.sqrt(1-torch.bmm(r_p_T, r_p))  # ENU frame
    n = torch.cat([r_p, Z], dim=1)  # (bs, 3, 1)
    n_T = n.transpose(1, 2)
    
    # Define B matrix for slung payload
    I2 = torch.eye(2).repeat(bs, 1, 1).type(x.type())
    B = torch.cat([I2, -r_p_T/Z], dim=1)  # (bs, 3, 2)
    B_T = B.transpose(1, 2)
    
    # Define B_dot matrix for slung payload
    O2 = torch.zeros(bs, 2, 2).type(x.type())
    B_dot = torch.cat([O2, -(Z ** 2 * v_p_T + torch.bmm(r_p_T, v_p) * r_p_T)/(Z ** 3)], dim=1)  # shape (bs, 3, 2)
    
    # Kane's method
    # Define M matrix for slung payload
    M = torch.zeros(bs, 6, 6).type(x.type())
    M11 = m_p * (l ** 2) * torch.bmm(B_T, B)
    M12 = m_p * l * B_T
    M13 = torch.zeros(bs, 2, 1).type(x.type())
    M22 = (m_p + m_q) * torch.eye(3).repeat(bs, 1, 1).type(x.type())
    M23 = m_p * n
    M33 = m_p * torch.tensor([1]).repeat(bs, 1, 1).type(x.type())  # (bs, 1, 1)
     
    # Concactenate M matrix: (bs, 6, 6)
    M = torch.cat([
        torch.cat([M11, M12, M13], dim=2),
        torch.cat([M12.transpose(1, 2), M22, M23], dim=2),
        torch.cat([M13.transpose(1, 2), M23.transpose(1, 2), M33], dim=2)
    ], dim=1)
   
    # Compute C matrix
    C = torch.zeros(bs, 6, 6).type(x.type())
    C11 = (l ** 2) * torch.bmm(B_T, B_dot) + l_dot * l * torch.bmm(B_T, B)
    C12 = torch.zeros(bs, 2, 3).type(x.type())
    C13 = l * torch.bmm(torch.bmm(B_T, B), v_p)
    C21 = l * B_dot + B * l_dot
    C22 = torch.zeros(bs, 3, 3).type(x.type())
    C23 = torch.bmm(B, v_p)
    C31 = l * torch.bmm(n_T, B_dot)
    C32 = torch.zeros(bs, 1, 3).type(x.type())
    C33 = torch.zeros(bs, 1, 1).type(x.type())
    
    C = m_p * torch.cat([
        torch.cat([C11, C12, C13], dim=2),
        torch.cat([C21, C22, C23], dim=2),
        torch.cat([C31, C32, C33], dim=2)
    ], dim=1)
    
    # Compute G matrix
    G = torch.zeros(bs, 6, 3).type(x.type())
    G1 = m_p * l.view(-1, 1, 1) * B_T
    # G2 = (m_p + m_q) * torch.eye(3).repeat(bs, 1, 1).type(x.type())
    # G3 = m_p * n.transpose(1, 2)
    # Training for delta f and delta tau
    G2 = torch.zeros(bs, 3, 3).type(x.type())
    G3 = torch.zeros(bs, 1, 3).type(x.type())
    G = torch.cat([G1, G2, G3], dim=1)
    g_I = torch.tensor([0, 0, -g]).view(1, 3, 1).expand(bs, 3, 1).type(x.type())  # (bs, 3, 1)
    F_g = torch.bmm(G, g_I)
    
    f[:, 6:12, 0] = torch.linalg.solve(M, F_g - torch.bmm(C, vel)).squeeze(-1)

    H = torch.zeros(bs, 6, num_dim_control).type(x.type())
    H[:, 2, 0] = 1  # Thrust force in x direction of earth frame
    H[:, 3, 1] = 1  # Thrust force in y direction of earth frame
    H[:, 4, 2] = 1  # Thrust force in z direction of earth frame
    H[:, 5, 3] = 1  # Extending torque
    gx = torch.cat([torch.zeros(bs, 6, num_dim_control).type(x.type()), torch.linalg.solve(M, H)], dim=1)

    # Active control
    if control_mode == 0:  # Only f_L_x is bounded
       f_L_x = (f_L_x_bound * torch.tanh(u1 * saturation_factor)).view(bs, 1, 1)
       f_L_y = u2.view(bs, 1, 1)
       f_L_z = u3.view(bs, 1, 1)
       tau_b = u4.view(bs, 1, 1)
    elif control_mode == 1:  # Only f_L_y is bounded
       f_L_x = u1.view(bs, 1, 1)
       f_L_y = (f_L_y_bound * torch.tanh(u2 * saturation_factor)).view(bs, 1, 1)
       f_L_z = u3.view(bs, 1, 1)
       tau_b = u4.view(bs, 1, 1)
    elif control_mode == 2:  # Only f_L_z is bounded
       f_L_x = u1.view(bs, 1, 1)
       f_L_y = u2.view(bs, 1, 1)
       f_L_z = (f_L_z_bound * torch.tanh(u3 * saturation_factor)).view(bs, 1, 1)
       tau_b = u4.view(bs, 1, 1)
    elif control_mode == 3:  # Only tau_b is bounded
       f_L_x = u1.view(bs, 1, 1)
       f_L_y = u2.view(bs, 1, 1)
       f_L_z = u3.view(bs, 1, 1)
       tau_b = (tau_b_bound * torch.tanh(u4 * saturation_factor)).view(bs, 1, 1)
    elif control_mode == 4:  # All are bounded
       f_L_x = (f_L_x_bound * torch.tanh(u1 * saturation_factor)).view(bs, 1, 1)
       f_L_y = (f_L_y_bound * torch.tanh(u2 * saturation_factor)).view(bs, 1, 1)
       f_L_z = (f_L_z_bound * torch.tanh(u3 * saturation_factor)).view(bs, 1, 1)
       tau_b = (tau_b_bound * torch.tanh(u4 * saturation_factor)).view(bs, 1, 1)
    else:                    # None is bounded
       f_L_x = u1.view(bs, 1, 1)
       f_L_y = u2.view(bs, 1, 1)
       f_L_z = u3.view(bs, 1, 1)
       tau_b = u4.view(bs, 1, 1)

    #f_L_x = (saturation(u1, f_L_x_bound)).view(bs, 1, 1)
    #f_L_y = (saturation(u2, f_L_y_bound)).view(bs, 1, 1)
    #f_L_z = (saturation(u3, f_L_z_bound)).view(bs, 1, 1)
    #tau_b = (saturation(u4, tau_b_bound)).view(bs, 1, 1)

    u_bounded = torch.cat([f_L_x, f_L_y, f_L_z, tau_b], dim=1).view(bs, num_dim_control, 1)
    f[:, 0:12, 0] = f[:, 0:12, 0] + torch.bmm(gx, u_bounded).squeeze(-1)
    f[:, 12:, 0] = torch.zeros(bs, num_dim_control).type(x.type())
    
    return f


def DfDx_func(x):
    raise NotImplemented('NotImplemented')


def B_func(x):
    bs = x.shape[0]
    
    B = torch.cat([
        torch.zeros(bs, num_dim_x-num_dim_control, num_dim_control).type(x.type()),
        torch.eye(num_dim_control).repeat(bs, 1, 1).type(x.type())
    ], dim=1)
    return B

def DBDx_func(x):
    raise NotImplemented('NotImplemented')

# How to calculate Bbot: ????
def Bbot_func(B):
    # Compute Bbot
    bs = B.shape[0]
    Bbot = torch.cat((torch.eye(num_dim_x-num_dim_control, num_dim_x-num_dim_control),
        torch.zeros(num_dim_control, num_dim_x-num_dim_control)), dim=0).unsqueeze(0)
    Bbot = Bbot.repeat(bs, 1, 1).type(B.type())
    return Bbot
