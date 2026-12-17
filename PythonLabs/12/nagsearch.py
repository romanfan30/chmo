import numpy as np
import sys
from numpy.linalg import norm
from numpy.linalg import inv

np.seterr(divide='ignore', invalid='ignore')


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

def nagsearch(f, df, x0, tol):
    al = 0.05
    nu = al / 10
    k = 1
    gamma = 0.75

    x = np.array(x0, dtype=float)
    y = np.copy(x)
    coords = []
    coords.append(np.copy(x).ravel())
    neval = 0

    def F(p):
        nonlocal neval
        neval += 1
        coords.append(np.copy(p).ravel())
        return f(p)

    def G(p):
        nonlocal neval
        neval += 1
        coords.append(np.copy(p).ravel())
        return np.array(df(p), dtype=float)

    deltaF = G(y)
    fy = F(y)

    max_iter = 100000

    while norm(deltaF) >= tol and k < max_iter:
        step = al
        x_new = y - step * deltaF
        f_new = F(x_new)
        while f_new > fy - nu * step * norm(deltaF) ** 2 and step > 1e-12:
            step = step / 2
            x_new = y - step * deltaF
            f_new = F(x_new)

        y = x + gamma * (x_new - x)
        x = x_new

        deltaF = G(y)
        fy = F(y)
        k += 1

    xmin = x
    fmin = F(xmin)
    coordinates = np.array(coords)

    answer_ = [xmin, fmin, neval, coordinates]
    return answer_