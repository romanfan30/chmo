import numpy as np
import sys
from numpy.linalg import norm


def fH(X):
    x = X[0]
    y = X[1]
    v = (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    return v


def dfH(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)
    return v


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


def sdsearch(f, df, x0, tol):

    k = 1
    kmax = 1000
    coords = [x0]

    Phi = (1 + np.sqrt(5)) / 2
    alpha_tol = 1e-8
    deltaX = 1000
    x1 = x0

    while (norm(deltaX) >= tol) and (k < kmax):
        g = df(x0)

        lo = 0.0
        prev = 0.0
        fprev = f(x0)
        cur = 1e-4
        fcur = f(x0 - cur * g)
        while fcur < fprev and cur < 1e6:
            lo = prev
            prev = cur
            fprev = fcur
            cur = cur * 2
            fcur = f(x0 - cur * g)

        a = lo
        b = cur
        L = b - a
        lam = b - L / Phi
        mu = a + L / Phi
        flam = f(x0 - lam * g)
        fmu = f(x0 - mu * g)
        while np.abs(L) > alpha_tol:
            if flam > fmu:
                a = lam
                lam = mu
                flam = fmu
                L = b - a
                mu = a + L / Phi
                fmu = f(x0 - mu * g)
            else:
                b = mu
                mu = lam
                fmu = flam
                L = b - a
                lam = b - L / Phi
                flam = f(x0 - lam * g)

        alpha = (a + b) / 2

        x1 = x0 - alpha * g
        deltaX = x1 - x0
        x0 = x1
        coords.append(x0)
        k += 1

    xmin = x1
    fmin = f(xmin)
    neval = k
    answer_ = [xmin, fmin, neval, coords]
    return answer_