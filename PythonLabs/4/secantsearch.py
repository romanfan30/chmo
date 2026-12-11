import numpy as np

def f(x): return x**2 -  10*np.cos(0.3*np.pi*x) - 20
def df(x): return 2*x + 3*np.pi*np.sin(0.3*np.pi*x)

def ssearch(interval,tol):
# SSEARCH searches for minimum using secant method
# 	answer_ = ssearch(interval,tol)
#   INPUT ARGUMENTS
# 	interval = [a, b] - search interval
# 	tol - set for bot range and function value
#   OUTPUT ARGUMENTS
#   answer_ = [xmin, fmin, neval, coords]
# 	xmin is a function minimizer
# 	fmin = f(xmin)
# 	neval - number of function evaluations
#   coords - array of x values found during optimization

    a, b = map(float, interval)
    ga, gb = df(a), df(b)
    neval = 2
    coords = []
    x = (a + b) / 2.0
    g = df(x)
    neval += 1
    k = 0
    while abs(g) > tol and abs(b - a) > tol and k < 1000:
        denom = gb - ga
        if abs(denom) <= np.finfo(float).eps * max(1.0, abs(ga), abs(gb)):
            x = (a + b) / 2.0
        else:
            x = b - gb * (b - a) / denom
            if not (min(a, b) < x < max(a, b)):
                x = (a + b) / 2.0
        coords.append([x, a, b])
        g = df(x)
        neval += 1
        if g < 0:
            a, ga = x, g
        else:
            b, gb = x, g
        k += 1
    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_