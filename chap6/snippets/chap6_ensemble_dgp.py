"""
用途：第 6 章模型集成。
   依赖：case_preds_{ridge,tree,rf,xgb}.npy 与 case_y_true_oos.npy——
   由 chap6_ridge_baseline_dgp.py / chap6_tree_models_dgp.py 保存的
   preds_*.npy / y_true_oos.npy 改名得到。
   R^2 以测试期均值为基准。Stacking：样本外前 70%（时间顺序）训练元模型，
   后 30% 评价。
   共三段：第一段 LinearRegression 元模型（-0.0545，未收入本书）；
   第二段等权集成与高低相关组合；第三段 RidgeCV 元模型（本书中数值）。
预期复现结果（实测）：
   个体 R2_OOS：Ridge -0.0038；决策树 -0.0090；随机森林 -0.0010；XGBoost -0.0084。
   等权集成 +0.0035；相关系数 ridge-tree 0.209、ridge-rf 0.357、ridge-xgb 0.490、
   tree-rf 0.797、tree-xgb 0.574、rf-xgb 0.809。
   低相关组合 ridge+tree +0.0056（个体均值 -0.0064）；
   高相关组合 rf+xgb -0.0028（个体均值 -0.0047）。
   Stacking（LinearRegression 元模型）-0.0545，元权重 ridge 1.344、tree 0.371、
   rf -0.326、xgb -0.74，截距 -0.00067；
   Stacking（RidgeCV 元模型，alpha=0.001）-0.0086（本书中数值），
   同期等权集成 -0.0020，元权重 ridge 0.626、tree 0.217、rf -0.019、xgb -0.218。
"""


import numpy as np
from sklearn.linear_model import LinearRegression

y = np.load("case_y_true_oos.npy")
preds = {
    "ridge": np.load("case_preds_ridge.npy"),
    "tree": np.load("case_preds_tree.npy"),
    "rf": np.load("case_preds_rf.npy"),
    "xgb": np.load("case_preds_xgb.npy"),
}

def r2(yhat, y):
    sse = np.sum((y-yhat)**2)
    sst = np.sum((y-y.mean())**2)
    return 1 - sse/sst

for k,v in preds.items():
    print(f"{k:8s} R2_OOS = {r2(v,y):.4f}")

# 等权集成
ens_equal = np.mean(list(preds.values()), axis=0)
print(f"{'等权集成':8s} R2_OOS = {r2(ens_equal,y):.4f}")

# 预测相关性矩阵
P = np.column_stack(list(preds.values()))
corr = np.corrcoef(P.T)
names = list(preds.keys())
print("\n预测相关性矩阵:")
print("        " + "  ".join(f"{n:>6s}" for n in names))
for i,n in enumerate(names):
    print(f"{n:8s}" + "  ".join(f"{corr[i,j]:6.3f}" for j in range(len(names))))

# Stacking: 按时间顺序切分，前70%训练元模型权重，后30%评价（避免用训练集拟合信息）
n = len(y)
split = int(n*0.7)
Ptr, Pte = P[:split], P[split:]
ytr, yte = y[:split], y[split:]
meta = LinearRegression().fit(Ptr, ytr)
stack_pred = meta.predict(Pte)
print(f"\nStacking(线性元模型, 后30%样本外) R2_OOS = {r2(stack_pred, yte):.4f}")
print(f"等权集成(同一后30%区间对比)       R2_OOS = {r2(ens_equal[split:], yte):.4f}")
print("meta权重:", dict(zip(names, np.round(meta.coef_,3))), "截距:", round(meta.intercept_,5))


import numpy as np
from sklearn.linear_model import LinearRegression

y = np.load("case_y_true_oos.npy")
preds = {
    "ridge": np.load("case_preds_ridge.npy"),
    "tree": np.load("case_preds_tree.npy"),
    "rf": np.load("case_preds_rf.npy"),
    "xgb": np.load("case_preds_xgb.npy"),
}
def r2(yhat, y):
    sse = np.sum((y-yhat)**2); sst = np.sum((y-y.mean())**2)
    return 1 - sse/sst

P = np.column_stack(list(preds.values()))
names = list(preds.keys())
corr = np.corrcoef(P.T)
ens_equal = np.mean(P, axis=1)

print("个体模型 R2_OOS:")
for k,v in preds.items():
    print(f"  {k:6s} {r2(v,y):+.4f}")
print(f"等权集成 R2_OOS: {r2(ens_equal,y):+.4f}")
print("\n预测相关系数（上三角）:")
for i in range(4):
    for j in range(i+1,4):
        print(f"  corr({names[i]},{names[j]}) = {corr[i,j]:.3f}")

# 低相关子集: ridge + tree (相关性最低 0.209) 等权 vs 高相关子集 rf+xgb(0.809)
low_pair = (preds["ridge"]+preds["tree"])/2
high_pair = (preds["rf"]+preds["xgb"])/2
print(f"\n低相关组合 ridge+tree (corr=0.209) 等权 R2_OOS: {r2(low_pair,y):+.4f}  (个体均值 {np.mean([r2(preds['ridge'],y), r2(preds['tree'],y)]):+.4f})")
print(f"高相关组合 rf+xgb   (corr=0.809) 等权 R2_OOS: {r2(high_pair,y):+.4f}  (个体均值 {np.mean([r2(preds['rf'],y), r2(preds['xgb'],y)]):+.4f})")


import numpy as np
from sklearn.linear_model import RidgeCV

y = np.load("case_y_true_oos.npy")
preds = {
    "ridge": np.load("case_preds_ridge.npy"),
    "tree": np.load("case_preds_tree.npy"),
    "rf": np.load("case_preds_rf.npy"),
    "xgb": np.load("case_preds_xgb.npy"),
}
def r2(yhat, y):
    sse = np.sum((y-yhat)**2); sst = np.sum((y-y.mean())**2)
    return 1 - sse/sst
P = np.column_stack(list(preds.values()))
n = len(y); split = int(n*0.7)
Ptr, Pte = P[:split], P[split:]
ytr, yte = y[:split], y[split:]
meta = RidgeCV(alphas=np.logspace(-3,3,30)).fit(Ptr, ytr)
pred_meta = meta.predict(Pte)
print("RidgeCV meta alpha:", meta.alpha_)
print("Stacking(RidgeCV元模型) 后30%样本外 R2_OOS:", round(r2(pred_meta, yte),4))
ens_equal_te = np.mean(Pte, axis=1)
print("同期等权集成 R2_OOS:", round(r2(ens_equal_te, yte),4))
print("meta权重:", dict(zip(preds.keys(), np.round(meta.coef_,3))))
