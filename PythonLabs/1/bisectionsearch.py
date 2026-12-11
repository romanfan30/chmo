import numpy as np


def f(x): return 2 * (x ** 2) - 9 * x - 31


def df(x): return 4 * x - 9


def bsearch(interval, tol):
    # searches for minimum using bisection method
    # arguments: bisectionsearch(f,df,interval,tol)
    # f - an objective function
    # df -  an objective function derivative
    # interval = [a, b] - search interval
    # tol - tolerance for both range and function value
    # output: [xmin, fmin, neval, coords]
    # xmin - value of x in fmin
    # fmin - minimul value of f
    # neval - number of function evaluations
    # coords - array of x values found during optimization

    a, b = map(float, interval)
    coords = []
    neval = 0
    L = b - a
    g = df(a)
    neval += 1
    # Делим пополам, сохраняя ту половину, где производная меняет знак.
    while np.abs(L) > tol and np.abs(g) > tol:
        x = (a + b) / 2.0
        coords.append(x)
        gx = df(x)
        neval += 1
        if gx < 0:
            a = x
            g = gx
        else:
            b = x
        L = b - a
        if len(coords) >= 10000:
            break
    xmin = (a + b) / 2.0
    fmin = f(xmin)

    answer_ = [xmin, fmin, neval, coords]
    return answer_