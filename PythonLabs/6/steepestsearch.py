import numpy as np
import sys
from numpy.linalg import norm


def goldensectionsearch(f, interval, tol):
    a, b = map(float, interval)
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    x1 = b - (b - a) / phi
    x2 = a + (b - a) / phi
    y1, y2 = f(x1), f(x2)
    neval = 2
    while abs(b - a) > tol:
        if y1 <= y2:
            b, x2, y2 = x2, x1, y1
            x1 = b - (b - a) / phi
            y1 = f(x1)
        else:
            a, x1, y1 = x1, x2, y2
            x2 = a + (b - a) / phi
            y2 = f(x2)
        neval += 1
    xmin = (a + b) / 2.0
    fmin = f(xmin)
    neval += 1
    answer_ = [xmin, fmin, neval]
    return answer_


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


def sdsearch(f, df, x0, tol):
    # SDSEARCH searches for minimum using steepest descent method
    # 	answer_ = sdsearch(f, df, x0, tol)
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
    deltaX = np.full_like(x, np.inf, dtype=float)
    neval = 0
    k = 0
    kmax = 1000
    while norm(deltaX) >= tol and k < kmax:
        g = np.asarray(df(x), dtype=float)
        neval += 1
        direction = -g
        if norm(direction) == 0:
            deltaX = np.zeros_like(x)
            break
        f1dim = lambda alpha: f(x + alpha * direction)
        alpha, _, nline = goldensectionsearch(f1dim, [0.0, 1.0], max(tol, 1e-12))
        neval += nline
        deltaX = alpha * direction
        x = x + deltaX
        coords.append(x.copy())
        k += 1
    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_
