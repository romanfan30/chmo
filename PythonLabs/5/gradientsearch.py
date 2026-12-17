import numpy as np
import sys
from numpy.linalg import norm


def f(X):
    x = X[0]
    y = X[1]
    v = (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    return v


def df(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)
    return v


def grsearch(x0, tol):
    df0 = df(x0)
    coords = []
    coords.append(x0)
    deltaX = 1000
    al = 0.01
    k = 1
    kmax = 1000

    x1 = x0

    while (norm(deltaX) >= tol) and (k < kmax):
        g = -df0
        x1 = x0 + al * g
        deltaX = x1 - x0
        x0 = x1
        coords.append(x0)
        df0 = df(x0)
        k += 1

    xmin = x1
    fmin = f(xmin)
    neval = k
    answer_ = [xmin, fmin, neval, coords]
    return xmin, fmin, neval, coords