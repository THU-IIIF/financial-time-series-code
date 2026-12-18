# 第3章正文代码清单
from statsmodels.tsa.stattools import grangercausalitytests
import pandas as pd

# data的第一列为被解释变量，第二列为待检验的解释变量
data_xy = pd.DataFrame({'Y': Y, 'X': X})  # 检验 X -> Y
res_xy = grangercausalitytests(data_xy, maxlag=3)
for lag in [1, 2, 3]:
    p = res_xy[lag][0]['ssr_ftest'][1]
    print(f"滞后{lag}阶 X->Y: p值={p:.4f}")
