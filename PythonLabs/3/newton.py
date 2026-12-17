import numpy as np


def f(x): return x**2 - 10*np.cos(0.3*np.pi*x) - 20
def df(x): return 2*x + 3*np.pi*np.sin(0.3*np.pi*x)
def ddf(x): return 2 + 0.9*(np.pi**2)*np.cos(0.3*np.pi*x)


def nsearch(tol, x0):
    neval = 1
    eps = tol
    x = x0

    coords = []
    coords.append(x0)
    Nfig = 10
    ctr = 1

    while True:
        x_new = x - df(x) / ddf(x)
        neval += 2
        coords.append(x_new)

        if np.abs(x_new - x) <= eps:
            x = x_new
            break

        x = x_new
        ctr += 1

    xmin = x
    fmin = f(x)
    answer_ = [xmin, fmin, neval, coords]
    return answer_