"""
用途：第 7 章期限结构快照与展期收益例子。
   注意：这不是随机模拟——两个 5 合约快照是手工构造的假设性价格
   （现货 S=71.00），表中数字是这些价格的直接算术；无随机种子、无分布。
   本文件前半部分为快照价格与基差计算；
   后半部分为展期收益计算
   （结果 +0.91% / -0.94%），已在代码内标明。
预期复现结果（实测）：
   升水：绝对基差 0.20，相对基差 0.00282（0.28%），期限价差 0.65，
     相对期限价差 0.00913，斜率 +0.625，曲率 0.05，标准化曲率 0.0007。
   贴水：绝对基差 3.80，相对基差 0.05352（5.35%），期限价差 -0.70，
     相对期限价差 -0.00936，斜率 -0.675，曲率 -0.10，标准化曲率 -0.00135。
   展期收益（近月滚动至次近月）：升水 +0.913%（本书作 +0.91%），
     贴水 -0.936%（本书作 -0.94%）。与本书  一致。
"""


import numpy as np

tau = np.array([1,2,3,4,5])  # 月

# Contango snapshot (upward-sloping term structure)
F_contango = np.array([71.20, 71.85, 72.55, 73.10, 73.70])
S = 71.00

# Backwardation snapshot (downward-sloping)
F_backward = np.array([74.80, 74.10, 73.30, 72.70, 72.10])

def analyze(F, S, label):
    B = F[0] - S
    b = B / S
    slope_12 = F[1] - F[0]
    rel_slope_12 = slope_12 / F[0]
    TS = (F[-1] - F[0]) / (tau[-1] - tau[0])
    curvature = F[0] - 2*F[1] + F[2]
    curvature_star = curvature / F[1]
    print(f"--- {label} ---")
    print("F:", F)
    print("absolute basis B_t,T1 =", round(B,3))
    print("relative basis b_t,T1 =", round(b,5))
    print("term spread S_t^(1,2) =", round(slope_12,3))
    print("relative term spread s_t^(1,2) =", round(rel_slope_12,5))
    print("TS_t (slope, per-month) =", round(TS,3))
    print("Curvature_t =", round(curvature,3))
    print("Curvature_t* =", round(curvature_star,5))
    print()

analyze(F_contango, S, "Contango")
analyze(F_backward, S, "Backwardation")

# --- 展期收益（复用同一快照）---
def roll_return(F):
    return (F[1] - F[0]) / F[0]
print("roll contango  =", round(roll_return(F_contango), 5))
print("roll backward  =", round(roll_return(F_backward), 5))
