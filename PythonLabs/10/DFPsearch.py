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
    if np.isnan(dphi(a0) + dphi(a1) - 3 * (phi(a0) - phi(a1))) or (a0 - a1) == 0:
        a = a0
        return a

    d1 = dphi(a0) + dphi(a1) - 3 * (phi(a0) - phi(a1)) / (a0 - a1)
    if np.isnan(np.sign(a1 - a0) * np.sqrt(d1 ** 2 - dphi(a0) * dphi(a1))):
        a = a0
        return a
    d2 = np.sign(a1 - a0) * np.sqrt(d1 ** 2 - dphi(a0) * dphi(a1))
    a = a1 - (a1 - a0) * (dphi(a1) + d2 - d1) / (dphi(a1) - dphi(a0) + 2 * d2)

    return a


def wolfesearch(f, df, x0, p0, amax, c1, c2):
    a = amax
    aprev = 0
    phi = lambda x: f(x0 + x * p0)
    dphi = lambda x: np.dot(p0.transpose(), df(x0 + x * p0))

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

        if dphi(a) >= 0:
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

    x = np.asarray(x0, dtype=float).copy()
    n = x.size
    Hinv = np.eye(n)
    coordinates = [x.copy()]
    g = np.asarray(df(x), dtype=float)
    neval = 1
    k = 0
    kmax = 1000
    c1, c2, amax = tol, 0.1, 3.0

    def cubic(a, b, fa, fb, ga, gb):
        width = b - a
        if abs(width) < 1e-15: return 0.5 * (a + b)
        d1 = ga + gb - 3.0 * (fa - fb) / width
        rad = d1 * d1 - ga * gb
        if not np.isfinite(rad) or rad < 0: return 0.5 * (a + b)
        d2 = np.sign(width) * np.sqrt(rad)
        den = gb - ga + 2.0 * d2
        if abs(den) < 1e-15: return 0.5 * (a + b)
        trial = b - width * (gb + d2 - d1) / den
        lo, hi = sorted((a, b))
        return float(np.clip(trial, lo + 0.1 * abs(width), hi - 0.1 * abs(width)))

    def line_search(xk, gk, pk):
        phi0 = float(np.asarray(f(xk)).reshape(-1)[0])
        der0 = float(np.dot(gk.reshape(-1), pk.reshape(-1)))
        if der0 >= 0:
            pk = -gk
            der0 = -float(np.dot(gk.reshape(-1), gk.reshape(-1)))
        def phi(a): return float(np.asarray(f(xk + a * pk)).reshape(-1)[0])
        def der(a): return float(np.dot(np.asarray(df(xk + a * pk)).reshape(-1), pk.reshape(-1)))
        lo, hi, a, old_a, old_phi = 0.0, amax, 1.0, 0.0, phi0
        for _ in range(60):
            fa, ga = phi(a), der(a)
            if fa > phi0 + c1 * a * der0 or (a > 0 and fa >= old_phi): hi = a
            elif abs(ga) <= -c2 * der0: return a, pk
            elif ga >= 0: hi = a
            else: lo, old_a, old_phi = a, a, fa
            if hi - lo < 1e-12: return max(lo, 1e-12), pk
            a = cubic(lo, hi, phi(lo), phi(hi), der(lo), der(hi))
        return max(lo, 1e-12), pk

    while norm(g) >= tol and k < kmax:
        p = -np.dot(Hinv, g)
        if not np.all(np.isfinite(p)) or float(np.dot(g.reshape(-1), p.reshape(-1))) >= 0:
            Hinv = np.eye(n)
            p = -g
        alpha, p = line_search(x, g, p)
        x_new = x + alpha * p
        g_new = np.asarray(df(x_new), dtype=float)
        s = (x_new - x).reshape(-1, 1)
        y = (g_new - g).reshape(-1, 1)
        sy = float(np.dot(s.T, y)[0, 0])
        Hy = np.dot(Hinv, y)
        yHy = float(np.dot(y.T, Hy)[0, 0])
        if sy > 1e-14 and yHy > 1e-14:
            Hinv = Hinv + np.dot(s, s.transpose()) / sy - np.dot(Hy, Hy.transpose()) / yHy
            Hinv = 0.5 * (Hinv + Hinv.transpose())
        x, g = x_new, g_new
        coordinates.append(x.copy())
        neval += 1
        k += 1
    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coordinates]
    return answer_
