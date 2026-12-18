# 第3章正文代码清单
from statsmodels.tsa.vector_ar.vecm import coint_johansen

# data为n x 3的数组，其中X,Y共享共同趋势（协整），Z为独立的I(1)过程
result = coint_johansen(data, det_order=0, k_ar_diff=1)
print("迹检验统计量:", result.lr1)
print("5%临界值:      ", result.cvt[:, 1])
# 若 lr1[0] > cvt[0,1] 但 lr1[1] < cvt[1,1]，则拒绝r=0、不拒绝r<=1，即协整秩r=1
