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
    # нельзя делать прямое присвание нашему X, необходимо сделать копию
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
    # нельзя делать прямое присвание нашему X, необходимо сделать копию
    v = np.copy(X)
    v[0] = -2 * (1 - x) + 200 * (y - x ** 2) * (- 2 * x)
    v[1] = 200 * (y - x ** 2)
    return v

def doglegsearch(mod, g0, B0, Delta, tol):
    # dogleg local search
    xcv = np.dot(-g0.transpose(), g0) / np.dot(np.dot(g0.transpose(), B0), g0)
    pU = xcv *g0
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
    Delta = 1  # initial radius
    Deltamax = 1  # max radius
    k = 1  # set iteration counter
    Kmax = 1000  # max number of iterations
    dx = 1000  # error in x
    eta = 0.1
    B0 = np.eye(2)

    x_shape = np.shape(x0)
    x1 = np.array(x0, dtype=float).reshape(-1, 1)
    coordinates = [np.copy(x1).ravel()]
    radii = [Delta]

    neval = 0
    fx = float(np.squeeze(f(x1)))
    neval += 1
    g0 = np.array(df(x1), dtype=float).reshape(-1, 1)
    neval += 1

    while (norm(dx) >= tol) and (k < Kmax):
        if norm(g0) < 1e-14:
            break

        fk = fx
        gk = np.copy(g0)
        Bk = np.copy(B0)
        mod = lambda p, fk=fk, gk=gk, Bk=Bk: float(
            fk + (np.reshape(p, (-1, 1)).T @ gk
                  + 0.5 * np.reshape(p, (-1, 1)).T @ Bk @ np.reshape(p, (-1, 1)))[0, 0])

        p = doglegsearch(mod, g0, B0, Delta, tol)
        p = np.array(p, dtype=float).reshape(-1, 1)
        if not np.all(np.isfinite(p)):
            break

        xnew = x1 + p
        fnew = float(np.squeeze(f(xnew)))
        neval += 1

        pred = mod(np.zeros((2, 1))) - mod(p)
        ared = fx - fnew
        if pred != 0:
            rho = ared / pred
        else:
            rho = 0

        if rho < 0.25:
            Delta = 0.25 * Delta
        elif rho > 0.75 and abs(norm(p) - Delta) < 1e-8:
            Delta = min(2 * Delta, Deltamax)

        if rho > eta:
            gnew = np.array(df(xnew), dtype=float).reshape(-1, 1)
            neval += 1

            s = p
            y = gnew - g0
            sy = (s.T @ y)[0, 0]
            if sy > 1e-10:
                Bs = B0 @ s
                B0 = B0 - (Bs @ Bs.T) / (s.T @ Bs)[0, 0] + (y @ y.T) / sy

            x1 = xnew
            fx = fnew
            g0 = gnew

        dx = p
        k += 1
        coordinates.append(np.copy(x1).ravel())
        radii.append(Delta)

    xmin = x1.reshape(x_shape)
    fmin = f(xmin)
    neval += 1
    coordinates = np.array(coordinates)
    answer_ = [xmin, fmin, neval, coordinates, radii]
    return answer_