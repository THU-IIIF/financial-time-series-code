# 第8章正文代码清单
from scipy.special import xlogy          # xlogy(0, 0) = 0

def lr_uc(hit, p):
    T, n1 = len(hit), hit.sum()
    pi = n1 / T
    ll0 = xlogy(n1, p) + xlogy(T - n1, 1 - p)
    ll1 = xlogy(n1, pi) + xlogy(T - n1, 1 - pi)
    return -2 * (ll0 - ll1)

def lr_ind(hit):
    a, b = hit[:-1], hit[1:]     # 昨日、今日（布尔）
    n00, n01 = (~a & ~b).sum(), (~a & b).sum()
    n10, n11 = (a & ~b).sum(), (a & b).sum()
    if n01 + n11 == 0 or n10 + n11 == 0:
        return 0.0
    pi01, pi11 = n01 / (n00 + n01), n11 / (n10 + n11)
    pi = (n01 + n11) / (len(hit) - 1)
    ll0 = xlogy(n01 + n11, pi) + xlogy(n00 + n10, 1 - pi)
    ll1 = (xlogy(n01, pi01) + xlogy(n00, 1 - pi01)
           + xlogy(n11, pi11) + xlogy(n10, 1 - pi11))
    return -2 * (ll0 - ll1)
