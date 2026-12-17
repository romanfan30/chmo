import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def contourPlot(ax, f):
    x1 = np.arange(-4, 4.1, 0.1)
    m = len(x1)
    y1 = np.arange(-4, 4.1, 0.1)
    n = len(y1)

    [xx, yy] = np.meshgrid(x1, y1)

    F = np.zeros((n, m))

    for i in range(n):
        for j in range(m):
            X = [xx[i, j], yy[i, j]]
            F[i, j] = f(X)

    nlevels = 20
    ax.contour(xx, yy, F, nlevels, linewidths=1)
    ax.set_xlabel('x')
    ax.set_ylabel('y')


def prDraw(ax, coords, nsteps):
    fSize = 11
    pts = [np.asarray(c, dtype=float).ravel() for c in coords]
    x0 = pts[0]
    ax.text(float(x0[0]) + 0.03, float(x0[1]) + 0.1, str(0), fontsize=fSize)
    for i in range(len(pts) - 1):
        a = pts[i]
        b = pts[i + 1]
        ax.plot([a[0], b[0]], [a[1], b[1]], lw=1.2, marker='s', ms=3)

    x1 = pts[-1]
    ax.text(float(x1[0]) - 0.35, float(x1[1]) - 0.2, str(nsteps), fontsize=fSize)
    ax.scatter(float(x1[0]), float(x1[1]), marker='o', c='red', zorder=12)


def draw(coords, nsteps, f, flag):
    fig, ax = plt.subplots()
    fig.suptitle('Polar Ribiere method each step visualisation & Countour plot')
    plt.xlim(-4, 4)
    plt.ylim(-4, 4)
    plt.gca().set_aspect('equal', adjustable='box')
    prDraw(ax, coords, nsteps)
    contourPlot(ax, f)
    name = "plot" + flag + ".png"
    fig.savefig(name)
    ad = "<img width=\"900px\" src=\"/resources/" + name + "\">"
    print(ad)