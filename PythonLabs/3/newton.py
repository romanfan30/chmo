import numpy as np

def f(x): return x**2 - 10*np.cos(0.3*np.pi*x) - 20
def df(x): return 2*x + 3*np.pi*np.sin(0.3*np.pi*x)
def ddf(x): return 2 + 0.9*(np.pi**2)*np.cos(0.3*np.pi*x)

def nsearch(tol, x0):
# NSEARCH searches for minimum using Newton method
# 	answer_ = nsearch(tol,x0)
#   INPUT ARGUMENTS
# 	tol - set for bot range and function value
#	x0 - starting point
#   OUTPUT ARGUMENTS
#   answer_ = [xmin, fmin, neval, coords]
# 	xmin is a function minimizer
# 	fmin = f(xmin)
# 	neval - number of function evaluations
#   coords - array of x values found during optimization

    x = float(x0)
    coords = [x]
    neval = 0
    k = 0
    kmax = 1000
    while abs(df(x)) >= tol and k < kmax:
        g = df(x)
        h = ddf(x)
        neval += 3
        if not np.isfinite(h) or abs(h) < np.finfo(float).eps:
            break
        x_new = x - g / h
        if not np.isfinite(x_new):
            break
        x = float(x_new)
        coords.append(x)
        k += 1
    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_