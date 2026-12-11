import numpy as np
import sys
from numpy.linalg import norm


def goldensectionsearch(f, interval, tol):
    answer_ = [xmin, fmin, neval]
    return answer_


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


def bbsearch(f, df, x0, tol):
    # BBSEARCH searches for minimum using stabilized BB1 method
    # 	answer_ = bbsearch(f, df, x0, tol)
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
    D = 0.1
    kmax = 1000
    k = 0
    neval = 0
    g = np.asarray(df(x), dtype=float)
    neval += 1
    direction = -g
    def line_minimum(fun, left, right, accuracy):
        ratio = (np.sqrt(5.0) - 1.0) / 2.0
        c = right - ratio * (right - left)
        d = left + ratio * (right - left)
        fc, fd = fun(c), fun(d)
        count = 2
        while right - left > accuracy:
            if fc <= fd:
                right, d, fd = d, c, fc
                c = right - ratio * (right - left)
                fc = fun(c)
            else:
                left, c, fc = c, d, fd
                d = left + ratio * (right - left)
                fd = fun(d)
            count += 1
        return (left + right) / 2.0, count
    alpha, count = line_minimum(lambda t: f(x + t * direction), 0.0, 1.0, max(tol, 1e-10))
    neval += count
    x_new = x + alpha * direction
    deltaX = x_new - x
    x = x_new
    g = np.asarray(df(x), dtype=float)
    neval += 1
    coords.append(x.copy())
    while norm(deltaX) >= tol and k < kmax:
        s = deltaX
        g_old = np.asarray(df(x - s), dtype=float)
        y = g - g_old
        denom = float(np.dot(s.reshape(-1), y.reshape(-1)))
        alpha_bb = float(np.dot(s.reshape(-1), s.reshape(-1))) / denom if denom > np.finfo(float).eps else 1.0
        alpha = min(alpha_bb, D / max(norm(g), np.finfo(float).eps))
        alpha = max(alpha, 1e-12)
        deltaX = -alpha * g
        x = x + deltaX
        coords.append(x.copy())
        g = np.asarray(df(x), dtype=float)
        neval += 1
        k += 1
    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coords]
    return answer_








