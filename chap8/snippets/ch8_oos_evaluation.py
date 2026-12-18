# 第8章正文代码清单
def pesaran_timmermann(y, f):
    up_y, up_f = y > 0, f > 0
    n, hit = len(y), np.mean((y > 0) == (f > 0))
    py, pf = up_y.mean(), up_f.mean()
    p_star = py * pf + (1 - py) * (1 - pf)
    v_hit = p_star * (1 - p_star) / n
    v_star = ((2*py - 1)**2 * pf * (1 - pf)
              + (2*pf - 1)**2 * py * (1 - py)) / n \
             + 4 * py * pf * (1 - py) * (1 - pf) / n**2
    return hit, (hit - p_star) / np.sqrt(v_hit - v_star)
