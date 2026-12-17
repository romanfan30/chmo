import numpy as np
import sys
from numpy.linalg import norm


# np.seterr(divide='ignore', invalid='ignore')


# F_HIMMELBLAU is a Himmelblau function
# 	v = F_HIMMELBLAU(X)
#	INPUT ARGUMENTS:
#	X - is 2x1 vector of input variables
#	OUTPUT ARGUMENTS:
#	v is a function value
def fH(X):
    x = X[0]
    y = X[1]
    v = (x ** 2.0 + y - 11.0) ** 2.0 + (x + y ** 2.0 - 7.0) ** 2.0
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
    v[0] = 2.0 * (x ** 2.0 + y - 11.0) * (2.0 * x) + 2.0 * (x + y ** 2.0 - 7.0)
    v[1] = 2.0 * (x ** 2.0 + y - 11.0) + 2.0 * (x + y ** 2.0 - 7.0) * (2.0 * y)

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


def zoom(phi, dphi, alo, ahi, c1, c2):
    j = 1
    jmax = 1000
    while j < jmax:
        a = cinterp(phi, dphi, alo, ahi)
        if phi(a) > phi(0) + c1 * a * dphi(0) or phi(a) >= phi(alo):
            ahi = a
        else:
            if abs(dphi(a)) <= -c2 * dphi(0):
                return a  # a is found
            if dphi(a) * (ahi - alo) >= 0:
                ahi = alo
            alo = a
        j += 1
    return a


def cinterp(phi, dphi, a0, a1):
    # if np.isnan(dphi(a0) + dphi(a1) - 3 * (phi(a0) - phi(a1))) or (a0 - a1) == 0:
    #    a = a0
    #    return a

    denom = a0 - a1
    # assert denom != 0
    if denom == 0:
        return a0
    d1 = dphi(a0) + dphi(a1) - 3 * (phi(a0) - phi(a1)) / denom

    underroot = d1 ** 2 - dphi(a0) * dphi(a1)
    assert underroot >= 0
    # if np.isnan(np.sign(a1 - a0) * np.sqrt(underroot)):
    # a = a0
    # return a
    d2 = np.sign(a1 - a0) * np.sqrt(underroot)
    a = a1 - (a1 - a0) * (dphi(a1) + d2 - d1) / (dphi(a1) - dphi(a0) + 2 * d2)

    return a


def lol(df, x, x0, p0):
    t = df([x0[0] + x * p0[0], x0[1] + x * p0[1]])
    return p0[0] * t[0] + p0[1] * t[1]


# Возвращает длину шага для точки x0 и направления поиска p0
def wolfesearch(f, df, x0, p0, amax, c1, c2):
    # x0 = np.array([[x0[0]], [x0[1]]])
    # p0 = np.array([[p0[0]], [p0[1]]])

    a = amax
    aprev = 0
    phi = lambda x: f([x0[0] + x * p0[0], x0[1] + x * p0[1]])
    dphi = lambda x: lol(df, x, x0, p0)

    phi0 = phi(0)
    dphi0 = dphi(0)
    i = 1
    imax = 1000
    while i < imax:
        if (phi(a) > phi0 + c1 * a * phi0) or ((phi(a) >= phi(aprev)) and (i > 1)):
            a = zoom(phi, dphi, aprev, a, c1, c2)
            return a

        if abs(dphi(a)) <= -c2 * dphi0:
            return a  # a is found already

        if dphi(a) >= 0.0:
            a = zoom(phi, dphi, a, aprev, c1, c2)
            return a

        a = cinterp(phi, dphi, a, amax)
        i += 1

    return a


def dfpsearch(f, df, x0, tol):
    # DFPSEARCH searches for minimum using DFP method
    # 	answer_ = dfpsearch(f, df, x0, tol)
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

    # поиск методом Дэвидона-Флетчера-Пауэлла с локальным поиском на основе условий Вульфа.

    x0 = x0.astype(np.float64)
    x1 = x0[0, 0]
    x2 = x0[1, 0]

    # значения констант Вульфа:
    c1 = tol
    c2 = 0.1
    amax = 3.0

    # В качестве начального значения квазиньютоновской матрицы возьмите единичную матрицу.
    h = np.array([[1, 0], [0, 1]])

    g = df([x1, x2])
    neval = 1

    coords = []
    k = 0
    kmax = 1000

    # PLACE YOUR CODE HERE
    x = np.array([x1, x2])
    coords.append([x1, x2])
    d0 = -np.dot(h, g)

    while (norm(d0) >= tol) and (k < kmax):
        a = wolfesearch(f, df, x, d0, amax, c1, c2)
        d = a * d0
        x_new = x + d
        g_new = df([x_new[0], x_new[1]])
        neval += 1
        y = g_new - g

        dy = np.dot(d, y)
        hy = np.dot(h, y)
        yhy = np.dot(y, hy)
        if dy > 0 and yhy > 0:
            h = h + np.outer(d, d) / dy - np.outer(hy, hy) / yhy

        x = x_new
        g = g_new
        x1, x2 = x[0], x[1]
        coords.append([x1, x2])
        d0 = -np.dot(h, g)
        k += 1

    answer_ = [[x1, x2], f([x1, x2]), neval, coords]
    return answer_


