# 第3章正文代码清单
import itertools
from statsmodels.tsa.arima.model import ARIMA

# 在候选(p,q)网格上遍历，比较各模型的AIC与BIC
results = []
for p, q in itertools.product(range(3), range(3)):
    try:
        m = ARIMA(r, order=(p, 0, q)).fit()
        results.append((p, q, m.aic, m.bic))
    except Exception:
        continue  # 部分阶数组合可能不收敛，跳过

for p, q, aic, bic in sorted(results, key=lambda x: x[3]):
    print(f"ARMA({p},{q}): AIC={aic:.2f}  BIC={bic:.2f}")
