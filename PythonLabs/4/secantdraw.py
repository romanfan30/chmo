import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from secantsearch import *
import random


def drawdf(a, b, h, ax1):
    color = (random.random(), random.random(), random.random())
    x_ = np.arange(a, b, h)
    y = [df(i) for i in x_]

    ax1.plot(x_, y, lw=1, c=color)
    ax1.scatter([a, b], [df(a), df(b)], marker='o', color=color)

    ax1.set_xlabel('x')
    ax1.set_ylabel("f'(x)")  # у вас стояло f''(x), но считаем же мы df

    ax1.plot([a, b], [0, 0], color=(0, 0, 0), lw=1.2)
    color = (random.random(), random.random(), random.random())
    ax1.plot([a, b], [df(a), df(b)], marker='s', ms=3, color=color, lw=1)
    ax1.set_xlim([-2.1, 5.1])


def drawf(a, b, h, ax2):
    color = (random.random(), random.random(), random.random())
    x_ = np.arange(a, b, h)
    y = [f(i) for i in x_]

    ax2.plot(x_, y, lw=1, color=color)
    ax2.scatter([a, b], [f(a), f(b)], marker='o', color=color)

    ax2.set_xlabel('x')
    ax2.set_ylabel("f(x)")

    ax2.plot([a, b], [0, 0], c=(0, 0, 0), lw=1.2)
    ax2.set_xlim([-2.1, 5.1])


def drawpointsDF(coord, ctrarray, ax1):
    for i in range(len(coord)):
        ax1.plot(coord[i][0], df(coord[i][0]), marker='*')
        ax1.text(coord[i][0], df(coord[i][0]) + 3, str(ctrarray[i]))

        new_color = (random.random(), random.random(), random.random())
        ax1.scatter([coord[i][1], coord[i][2]], [df(coord[i][1]), df(coord[i][2])], marker='o', color=new_color)
        # secant
        ax1.plot([coord[i][1], coord[i][2]], [df(coord[i][1]), df(coord[i][2])], marker='s', ms=2, c=new_color, lw=1)
        ax1.plot([coord[i][0], coord[i][0]], [df(coord[i][0]), 0], marker='s', ms=2, c=new_color, lw=1)


def drawpointsF(coord, ctrarray, ax2):
    for i in range(len(coord)):
        new_color = (random.random(), random.random(), random.random())
        ax2.plot(coord[i][0], f(coord[i][0]), marker='*')
        ax2.text(coord[i][0], f(coord[i][0]) + 1.4, str(ctrarray[i]))
        ax2.scatter([coord[i][1], coord[i][2]], [f(coord[i][1]), f(coord[i][2])], marker='o', color=new_color)


def secantsearchsecants(interval, tol):
    answer_ = ssearch(interval, tol)

    coords = answer_[3]
    ctr = answer_[4]

    # draw graphics
    fig = plt.figure(figsize=[20, 10])  # наложение все равно есть, возможно на более широких мониторах исчезнет
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2)
    fig.suptitle('Secant search visualisation')

    a = interval[0]
    b = interval[1]
    h = (b - a) / 100

    drawdf(a, b, h, ax1)
    drawf(a, b, h, ax2)

    drawpointsDF(coords, ctr, ax1)  # пофиксить
    drawpointsF(coords, ctr, ax2)

    name = "plot.png"
    fig.savefig(name)
    ad = "<img width=\"1500px\" src=\"/resources/" + name + "\">"
    print(ad)

    return [answer_[0], answer_[1], answer_[2]]