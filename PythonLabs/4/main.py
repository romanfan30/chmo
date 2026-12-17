from secantdraw import secantsearchsecants

def main():
    interval = [-2, 5]
    tol = 1e-6
    out = secantsearchsecants(interval,tol)
    print("Find:")
    print(out)


#что надо возвращать? только xmin и neval, или стандартно xmin, f, neval
if __name__ == '__main__':
    main()
