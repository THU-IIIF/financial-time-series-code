# 第4章正文代码清单
res = VAR(df).fit(1)
Sigma_hat = res.sigma_u.values
Psi = res.ma_rep(maxn=20)   # Psi_h，h=0,...,20

# 广义FEVD（Pesaran-Shin公式），行归一化使每行和为1
theta_g = np.zeros((K, K))
for i in range(K):
    denom = sum(Psi[h][i,:] @ Sigma_hat @ Psi[h][i,:].T for h in range(H))
    for j in range(K):
        numer = sum((Psi[h][i,:] @ Sigma_hat[:,j])**2 for h in range(H))
        theta_g[i,j] = (1/Sigma_hat[j,j]) * numer / denom
theta_norm = theta_g / theta_g.sum(axis=1, keepdims=True)   # 行归一化后即为theta_ij(H)
