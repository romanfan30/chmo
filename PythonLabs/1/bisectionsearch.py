import numpy as np

def f(x): return 2 * (x ** 2) - 9 * x - 31
def df(x): return 4 * x - 9


def bsearch(interval, tol):
    a, b = interval[0], interval[1]
    coords = []
    neval = 0

    L = b - a
    g = df(a)
    neval += 1
    x = a

    while (np.abs(L) > tol) and (np.abs(g) > tol):
        x = (a + b) / 2
        coords.append(x)
        dx = df(x)
        neval += 1

        if dx > 0:
            b = x
        else:
            a = x
            g = dx

        L = b - a

    xmin = x

    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_