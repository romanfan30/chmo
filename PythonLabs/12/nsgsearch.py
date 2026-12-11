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
    v = np.copy(X)
    v[0] = 2 * (x ** 2 + y - 11) * (2 * x) + 2 * (x + y ** 2 - 7)
    v[1] = 2 * (x ** 2 + y - 11) + 2 * (x + y ** 2 - 7) * (2 * y)

    return v


def nagsearch(f, df, x0, tol):
    # NAGSEARCH searches for minimum using the Nesterov accelerated gradient method
    # 	answer_ = nagsearch(f, df, x0, tol)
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
    y = x.copy()
    coordinates = [x.copy()]
    al = 0.05
    eta = al / 10.0
    gamma = 0.75
    kmax = 1000
    k = 0
    neval = 0
    g = np.asarray(df(y), dtype=float)
    neval += 1
    while norm(g) >= tol and k < kmax:
        x_new = y - al * g
        # Если инерционный шаг резко повышает значение функции, сбрасываем инерцию
        # и уменьшаем шаг небольшими порциями eta до приемлемого значения.
        if f(x_new) > f(x) and norm(y - x) > 0:
            y = x.copy()
            g = np.asarray(df(y), dtype=float)
            neval += 1
            step = al
            x_new = y - step * g
            while step > eta and f(x_new) > f(x):
                step -= eta
                x_new = y - step * g
            if step <= eta and f(x_new) > f(x):
                x_new = x - eta * np.asarray(df(x), dtype=float)
                neval += 1
        y_new = x + gamma * (x_new - x)
        x = x_new
        y = y_new
        coordinates.append(x.copy())
        g = np.asarray(df(x), dtype=float)
        neval += 1
        k += 1
    xmin = x
    fmin = f(xmin)
    answer_ = [xmin, fmin, neval, coordinates]
    return answer_
