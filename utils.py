import contextlib
import numpy as np

@contextlib.contextmanager
def temp_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)

def EulerIntegrate(controller, f, B, B_w, xstar, ustar, xinit, t_max = 10, dt = 0.05, with_tracking = False, w_MIN=None, w_MAX=None):
    t = np.arange(0, t_max, dt)

    trace = []
    u = []

    xcurr = xinit
    trace.append(xcurr)

    for i in range(len(t)):
        if with_tracking:
            xe = xcurr - xstar[i]
        ui = controller(xcurr, xe, ustar[i]) if with_tracking else ustar[i]
        if with_tracking:
            #  print(xcurr.reshape(-1), xstar[i].reshape(-1), ui.reshape(-1))
            pass

        if w_MIN is None:
            dx = f(xcurr) + B(xcurr).dot(ui)
        else:
            noise = (w_MAX-w_MIN) * np.random.rand(w_MIN.shape[0], 1) + w_MIN
            dx = f(xcurr) + B(xcurr).dot(ui) + B_w(xcurr).dot(noise)
        
        xnext = xcurr + dx*dt
        # xnext[xnext>100] = 100
        # xnext[xnext<-100] = -100

        trace.append(xnext)
        u.append(ui)
        xcurr = xnext
    return trace, u
