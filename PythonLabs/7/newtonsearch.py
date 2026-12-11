import numpy as np
import sys
from numpy.linalg import norm

np.seterr(all='warn')


# F_HIMMELBLAU is a Himmelblau function
# 	v = F_HIMMELBLAU(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a function value
def fH(X):
    x = X[0]
    y = X[1]
    v = (x ** 2 + y - 11) ** 2 + (x + y ** 2 - 7) ** 2
    return v


# DF_HIMMELBLAU is a Himmelblau function derivative
# 	v = DF_HIMMELBLAU(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a derivative function value

def dfH(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)

    return v


# F_ROSENBROCK is a Rosenbrock function
# 	v = F_ROSENBROCK(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a function value

def fR(X):
    x = X[0]
    y = X[1]
    v = (1 - x) ** 2 + 100 * (y - x ** 2) ** 2
    return v


# DF_ROSENBROCK is a Rosenbrock function derivative
# 	v = DF_ROSENBROCK(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a derivative function value

def dfR(X):
    x = X[0]
    y = X[1]
    v = np.copy(X)
    v[0] = -2 * (1 - x) + 200 * (y - x ** 2) * (- 2 * x)
    v[1] = 200 * (y - x ** 2)
    return v


def H(X, tol, df):
    X = np.asarray(X, dtype=float).reshape(-1)
    delta = 0.1 * tol
    if delta == 0:
        delta = np.sqrt(np.finfo(float).eps)
    g0 = np.asarray(df(X), dtype=float).reshape(-1)
    ddf = np.zeros((g0.size, g0.size), dtype=float)
    for j in range(g0.size):
        e = np.zeros_like(X)
        e[j] = delta
        gp = np.asarray(df(X + e), dtype=float).reshape(-1)
        gm = np.asarray(df(X - e), dtype=float).reshape(-1)
        ddf[:, j] = (gp - gm) / (2.0 * delta)
    ddf = 0.5 * (ddf + ddf.transpose())
    return ddf


def nsearch(f, df, x0, tol):
    # NSEARCH searches for minimum using Newton method
    # 	answer_ = nsearch(f, df, x0, tol)
    #   INPUT ARGUMENTS
    #   f  - objective function
    #   df - gradient
    # 	x0 - start point
    # 	tol - set for bot range and function value
    #   OUTPUT ARGUMENTS
    #   answer_ = [xmin, fmin, neval, coords]
    # 	xmin is a function minimizer
    # 	fmin = f(xmin)
    # 	neval - number of function evaluations
    #   coords - array of statistics

    x = np.asarray(x0, dtype=float).copy()
    coords = [x.copy()]
    neval = 0
    k = 0
    kmax = 1000
    deltaX = np.full_like(x, np.inf, dtype=float)
    while norm(deltaX) >= tol and k < kmax:
        g0 = np.asarray(df(x), dtype=float)
        H0 = H(x, tol, df)
        neval += 1 + 2 * x.size
        try:
            dx = np.linalg.solve(-H0, g0)
        except np.linalg.LinAlgError:
            dx = -g0
        if not np.all(np.isfinite(dx)) or float(np.dot(g0.reshape(-1), dx.reshape(-1))) >= 0:
            dx = -g0
        old_value = f(x)
        step = 1.0
        candidate = x + dx
        while step > 1e-8 and (not np.all(np.isfinite(candidate)) or f(candidate) >= old_value):
            step *= 0.5
            candidate = x + step * dx
        deltaX = candidate - x
        x = candidate
        coords.append(x.copy())
        neval += 1
        k += 1
    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_
