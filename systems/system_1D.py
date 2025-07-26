import torch

num_dim_x = 3
num_dim_control = 1

# Control bound and saturation factor
bound = 2.0
saturation_factor = 0.1

def f_func(x):
    # x: bs x n x 1
    # f: bs x n x 1
    bs = x.shape[0]

    x, v, u = [x[:,i,0] for i in range(num_dim_x)]
    f = torch.zeros(bs, num_dim_x, 1).type(x.type())
    f[:, 0, 0] = v
    f[:, 1, 0] = torch.tanh(u/bound) * bound
    f[:, 2, 0] = 0
    return f

def DfDx_func(x):
    raise NotImplemented('NotImplemented')

def B_func(x):
    bs = x.shape[0]
    B = torch.zeros(bs, num_dim_x, num_dim_control).type(x.type())

    B[:, 2, 0] = 1
    return B

def Bbot_func(B):
    # Compute Bbot
    bs = B.shape[0]
    Bbot = torch.cat((torch.eye(num_dim_x-num_dim_control, num_dim_x-num_dim_control),
        torch.zeros(num_dim_control, num_dim_x-num_dim_control)), dim=0).unsqueeze(0)
    Bbot = Bbot.repeat(bs, 1, 1).type(B.type())
    return Bbot

def DBDx_func(x):
    raise NotImplemented('NotImplemented')