import numpy as np

coord = []

def f(x): return (x - 3)**2- 3*x + x**2 - 40


def gsearch(interval,tol):
    global coord
    coord = []

    a, b = interval[0], interval[1]
    Phi = (1 + np.sqrt(5)) / 2
    k = 1
    L = b - a

    lam = b - L / Phi
    mu = a + L / Phi

    flam = f(lam)
    fmu = f(mu)
    neval = 2
    xmin = (a + b) / 2

    while np.abs(L) > tol:
        coord.append([lam, mu, a, b])

        if flam > fmu:
            a = lam
            xmin = mu
            lam = mu
            flam = fmu
            L = b - a
            mu = a + L / Phi
            fmu = f(mu)
            neval += 1
        else:
            b = mu
            xmin = lam
            mu = lam
            fmu = flam
            L = b - a
            lam = b - L / Phi
            flam = f(lam)
            neval += 1

        k += 1

    fmin = f(xmin)
    answer_ = [xmin, fmin, neval,coord]
    return answer_