import numpy as np


def f(x): return x ** 2 - 10 * np.cos(0.3 * np.pi * x) - 20


def df(x): return 2 * x + 3 * np.pi * np.sin(0.3 * np.pi * x)


def ssearch(interval, tol):
    a = interval[0]
    b = interval[1]
    neval = 1

    ctr = 1
    coords = []
    ctrarray = []

    dfa = df(a)
    dfb = df(b)
    neval = 2

    x = b - dfb * (b - a) / (dfb - dfa)
    dfx = df(x)
    neval += 1
    coords.append([x, a, b])
    ctrarray.append(ctr)

    while (np.abs(dfx) > tol) and (np.abs(b - a) > tol):
        if dfx > 0:
            b = x
            dfb = dfx
        else:
            a = x
            dfa = dfx

        ctr += 1
        x = b - dfb * (b - a) / (dfb - dfa)
        dfx = df(x)
        neval += 1
        coords.append([x, a, b])
        ctrarray.append(ctr)

    xmin = x
    fmin = f(x)
    answer_ = [xmin, fmin, neval, coords, ctrarray]
    return answer_