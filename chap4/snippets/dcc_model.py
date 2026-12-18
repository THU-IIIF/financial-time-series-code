# 第4章正文代码清单
from arch import arch_model
from scipy.optimize import minimize

# 第一阶段：分别拟合单变量GARCH(1,1)，得到标准化残差
z1 = arch_model(X, mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off').std_resid
z2 = arch_model(Y, mean='Zero', vol='GARCH', p=1, q=1).fit(disp='off').std_resid
z = np.column_stack([z1, z2])
Qbar = np.corrcoef(z.T)

# 第二阶段：最大化DCC对数似然，求解a, b（对应正文中的Q_t递推方程）
def dcc_negloglik(params):
    a, b = params
    Q = Qbar.copy(); ll = 0.0
    for t in range(1, len(z)):
        Q = (1-a-b)*Qbar + a*np.outer(z[t-1], z[t-1]) + b*Q
        R = Q / np.outer(np.sqrt(np.diag(Q)), np.sqrt(np.diag(Q)))
        ll += -0.5*(np.log(np.linalg.det(R)) + z[t] @ np.linalg.inv(R) @ z[t] - z[t] @ z[t])
    return -ll

a_hat, b_hat = minimize(dcc_negloglik, x0=[0.03, 0.90], method='Nelder-Mead').x
