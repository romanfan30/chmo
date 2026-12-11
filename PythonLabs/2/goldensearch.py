import numpy as np


def f(x): return (x - 3) ** 2 - 3 * x + x ** 2 - 40


def gsearch(interval, tol):
    # GOLDENSECTIONSEARCH searches for minimum using golden section
    # 	[xmin, fmin, neval] = GOLDENSECTIONSEARCH(f,interval,tol)
    #   INPUT ARGUMENTS
    # 	f is a function
    # 	interval = [a, b] - search interval
    # 	tol - set for bot range and function value
    #   OUTPUT ARGUMENTS
    # 	xmin is a function minimizer
    # 	fmin = f(xmin)
    # 	neval - number of function evaluations
    #   coords - array of statistics,  coord[i][:] =  [x1,x2, a, b]

    a, b = map(float, interval)
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    L = b - a
    x1 = b - L / phi
    x2 = a + L / phi
    y1, y2 = f(x1), f(x2)
    neval = 2
    coord = [[x1, x2, a, b]]
    while np.abs(b - a) > tol:
        if y1 <= y2:
            b, x2, y2 = x2, x1, y1
            x1 = b - (b - a) / phi
            y1 = f(x1)
            neval += 1
        else:
            a, x1, y1 = x1, x2, y2
            x2 = a + (b - a) / phi
            y2 = f(x2)
            neval += 1
        coord.append([x1, x2, a, b])
    xmin = (a + b) / 2.0
    fmin = f(xmin)
    neval += 1

    answer_ = [xmin, fmin, neval, coord]
    return answer_