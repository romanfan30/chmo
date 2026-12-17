import numpy as np
import sys
from numpy.linalg import norm
np.seterr(all='warn')


def fH(X):
    x = X[0]
    y = X[1]
    v = (x**2 + y - 11)**2 + (x + y**2 - 7)**2
    return v


def dfH(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x**2 + y - 11) * (2 * x) + 2 * (x + y**2 - 7)
    v[1] = 2 * (x**2 + y - 11) + 2 * (x + y**2 - 7) * (2 * y)
    return v


def fR(X):
    x = X[0]
    y = X[1]
    v = (1 - x)**2 + 100*(y - x**2)**2
    return v


def dfR(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = -2 * (1 - x) + 200 * (y - x**2)*(- 2 * x)
    v[1] = 200 * (y - x**2)
    return v


def H(X, tol, df):
    n = len(X)
    ddf = np.zeros((n, n))
    deltaX = 0.1 * tol
    for i in range(n):
        dX = np.zeros((n, 1))
        dX[i] = deltaX
        temp = 0.5 * (df(X + dX) - df(X - dX)) / deltaX
        ddf[:, i] = temp[:, 0]
    return ddf


def nsearch(f, df, x0, tol):
    k = 1
    Kmax = 1000
    dx = 1000
    al = 1
    coords = []

    x0 = np.array(x0, dtype=float).reshape(-1, 1)
    coords.append(x0)
    x1 = x0

    while (norm(dx) >= tol) and (k < Kmax):
        g = df(x0)
        Hess = H(x0, tol, df)
        dx = -al * np.linalg.solve(Hess, g)
        x1 = x0 + dx
        x0 = x1
        coords.append(x0)
        k += 1

    xmin = x1
    fmin = f(xmin)
    neval = k
    answer_ = [xmin, fmin, neval,  coords]
    return answer_