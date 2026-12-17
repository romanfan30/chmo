import numpy as np
import sys
from numpy.linalg import norm


def fR(X):
    x = X[0]
    y = X[1]
    v = (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
    return v


def dfR(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = -2 * (1 - x) + 200 * (y - x ** 2) * (- 2 * x)
    v[1] = 200 * (y - x ** 2)
    return v


def bbsearch(f, df, x0, tol):

    x0 = np.array(x0, dtype=float)
    df0 = df(x0)
    interval = [0, 1]
    k = 1
    kmax = 1000
    coords = [x0]
    D = 0.1

    deltaX = 1000
    x1 = x0
    alpha = D / norm(df0)

    while (norm(deltaX) >= tol) and (k < kmax):
        x1 = x0 - alpha * df0
        deltaX = x1 - x0
        df1 = df(x1)
        deltaG = df1 - df0

        gnorm = norm(df1)
        if gnorm > 0:
            alpha_stab = D / gnorm
        else:
            alpha_stab = np.inf

        denom = np.sum(deltaX * deltaG)
        if denom > 0:
            alpha_bb = np.sum(deltaX * deltaX) / denom
        else:
            alpha_bb = alpha_stab

        alpha = min(alpha_bb, alpha_stab)

        x0 = x1
        df0 = df1
        coords.append(x0)
        k += 1

    xmin = x1
    fmin = f(xmin)
    neval = k
    answer_ = [xmin, fmin, neval, coords]
    return answer_