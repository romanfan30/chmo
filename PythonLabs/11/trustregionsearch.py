import numpy as np
import sys
from numpy.linalg import norm
from numpy.linalg import inv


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


def goldensectionsearch(f, interval, tol):
    a = interval[0]
    b = interval[1]
    Phi = (1 + np.sqrt(5)) / 2
    L = b - a
    x1 = b - L / Phi
    x2 = a + L / Phi
    y1 = f(x1)
    y2 = f(x2)
    neval = 2
    xmin = x1
    fmin = y1

    # main loop
    while np.abs(L) > tol:
        if y1 > y2:
            a = x1
            xmin = x2
            fmin = y2
            x1 = x2
            y1 = y2
            L = b - a
            x2 = a + L / Phi
            y2 = f(x2)
            neval += 1
        else:
            b = x2
            xmin = x1
            fmin = y1
            x2 = x1
            y2 = y1
            L = b - a
            x1 = b - L / Phi
            y1 = f(x1)
            neval += 1

    answer_ = [xmin, fmin, neval]
    return answer_


def pparam(pU, pB, tau):
    if (tau <= 1):
        p = np.dot(tau, pU)
    else:
        p = pU + (tau - 1) * (pB - pU)
    return p


def doglegsearch(mod, g0, B0, Delta, tol):
    # dogleg local search
    xcv = np.dot(-g0.transpose(), g0) / np.dot(np.dot(g0.transpose(), B0), g0)
    pU = xcv * g0
    xcvb = inv(- B0)
    pB = np.dot(inv(- B0), g0)

    func = lambda x: mod(np.dot(x, pB))
    al = goldensectionsearch(func, [-Delta / norm(pB), Delta / norm(pB)], tol)[0]
    pB = al * pB
    func_pau = lambda x: mod(pparam(pU, pB, x))
    tau = goldensectionsearch(func_pau, [0, 2], tol)[0]
    pmin = pparam(pU, pB, tau)
    if norm(pmin) > Delta:
        pmin_dop = (Delta / norm(pmin))
        pmin = np.dot(pmin_dop, pmin)
    return pmin


def trustreg(f, df, x0, tol):
    # TRUSTREG searches for minimum using trust region method
    # 	answer_ = trustreg(f, df, x0, tol)
    #   INPUT ARGUMENTS
    #   f  - objective function
    #   df - gradient
    # 	x0 - start point
    # 	tol - set for bot range and function value
    #   OUTPUT ARGUMENTS
    #   answer_ = [xmin, fmin, neval, coords, radii]
    # 	xmin is a function minimizer
    # 	fmin = f(xmin)
    # 	neval - number of function evaluations
    #   coords - array of statistics
    #   radii - array of trust regions radii

    x = np.asarray(x0, dtype=float).copy()
    n = x.size
    B = np.eye(n)
    coordinates = [x.copy()]
    radii = [1.0]
    r = 1.0
    eta = 0.1
    rmax = 100.0
    g = np.asarray(df(x), dtype=float)
    neval = 1
    fval = lambda z: float(np.asarray(f(z)).reshape(-1)[0])
    dx = np.full_like(x, np.inf, dtype=float)
    k = 0
    kmax = 1000
    while norm(dx) >= tol and k < kmax:
        try:
            p = doglegsearch(lambda v: float(np.dot(g.reshape(-1), v.reshape(-1)) + 0.5 * np.dot(v.reshape(-1), np.dot(B, v).reshape(-1))), g, B, r, max(tol, 1e-10))
        except (np.linalg.LinAlgError, FloatingPointError, ZeroDivisionError):
            p = -g
            if norm(p) > r: p = p * (r / norm(p))
        p = np.asarray(p, dtype=float).reshape(x.shape)
        model_change = float(np.dot(g.reshape(-1), p.reshape(-1)) + 0.5 * np.dot(p.reshape(-1), np.dot(B, p).reshape(-1)))
        actual_change = fval(x + p) - fval(x)
        rho = (fval(x) - fval(x + p)) / (-model_change) if model_change < 0 else -np.inf
        if rho > eta:
            x_new = x + p
            dx = x_new - x
            g_new = np.asarray(df(x_new), dtype=float)
            s = dx.reshape(-1, 1)
            y = (g_new - g).reshape(-1, 1)
            Bs = np.dot(B, s)
            sBs = float(np.dot(s.T, Bs)[0, 0])
            sy = float(np.dot(s.T, y)[0, 0])
            if sBs > 1e-14 and sy > 1e-14:
                B = B - np.dot(Bs, Bs.transpose()) / sBs + np.dot(y, y.transpose()) / sy
                B = 0.5 * (B + B.transpose())
            x, g = x_new, g_new
            neval += 1
        else:
            # Шаг отклонен: x остается на месте, но p сохраняем как dx,
            # чтобы продолжить итерации после уменьшения доверительной области.
            dx = p.copy()
        if rho < 0.25:
            r = max(0.25 * r, tol)
        elif rho > 0.75 and abs(norm(p) - r) <= 1e-6 * max(1.0, r):
            r = min(2.0 * r, rmax)
        coordinates.append(x.copy())
        radii.append(r)
        k += 1
        if r <= tol and norm(g) >= tol:
            break
    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coordinates, radii]
    return answer_
