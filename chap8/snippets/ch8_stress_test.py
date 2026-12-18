# 第8章正文代码清单
def reverse_stress(target, cov):
    inv, sd = np.linalg.inv(cov), np.sqrt(np.diag(cov))
    best = None
    for start in STARTS:       # 多个初值，防止落入局部解
        res = optimize.minimize(
            lambda u: (u * sd) @ inv @ (u * sd), start,
            method="SLSQP", constraints={"type": "ineq",
            "fun": lambda u: loss(u * sd)[0] - target})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    return best.x * sd, np.sqrt(best.fun)
