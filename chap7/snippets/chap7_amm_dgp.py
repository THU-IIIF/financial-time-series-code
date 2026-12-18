"""
用途：第 7 章 AMM 恒定乘积池 LP 收益分解。
   本文件为最终版：换手率参数化、
   手续费分拆为噪声交易与套利交易两部分，循环换手率 (0.05, 0.15)。
设定：PHI=0.003；P0=2000，X0=1000，Y0=P0*X0，K=X0*Y0；
   1440 步/天 x 30 天；外部价格几何布朗运动；噪声交易随机买卖并付费；
   套利者把池价推回无套利区间边界并付费；手续费单独累计、不再投入池中；
   每组 400 条路径，种子 seed=int(vol*1000)。
预期复现结果（实测 15% 换手率组，与本本书表一致）：
   日波动 2%：IL -0.16，噪声手续费 1.35，套利手续费 0.22，净超额 1.41，>0 比例 1.00；
   4%：-0.60 / 1.35 / 0.57 / 1.32 / 0.91；
   6%：-1.52 / 1.36 / 1.10 / 0.95 / 0.81；
   8%：-2.06 / 1.37 / 1.78 / 1.09 / 0.78。
   |ln r| 与 LP 净超额相关系数 -0.938（本书 -0.94）；模拟 IL 与理论公式最大偏差
   0.0001 个百分点（与本书一致）。5% 换手率组亦已复现：2%：-0.16/0.45/0.15/0.44/0.95；
   4%：-0.60/0.45/0.51/0.36/0.79；6%：-1.52/0.45/1.05/-0.01/0.67；
   8%：-2.06/0.46/1.73/0.13/0.68（IL/噪声手续费/套利手续费/净超额/>0 比例）。
"""
from __future__ import annotations


"""
第7章 AMM与DeFi定价：价格冲击、无常损失与手续费收入的权衡

模拟一个恒定乘积池（X/Y，如ETH/USDC），外部价格服从几何布朗运动，逐分钟：
  1) 噪声交易者随机买卖X（支付手续费，经过定价曲线）；
  2) 套利者在池内价格超出无套利区间 [(1-phi)p_e, p_e/(1-phi)] 时，把池价推回区间边界。
手续费单独累计（不再投入池中），因此定价曲线的 k 保持不变，便于分离无常损失与手续费收入。
运行：python ch7_amm_experiment.py
"""

import numpy as np

PHI = 0.003                    # 手续费率0.3%
P0, X0 = 2000.0, 1000.0        # 初始价格（每单位X值多少Y）与X储备
Y0 = P0 * X0
K = X0 * Y0
STEPS_PER_DAY, DAYS = 1440, 30


def price_impact(lam: np.ndarray) -> np.ndarray:
    """卖出 Δx=λx 的相对成交价折让：1 - p_exec/p = λ/(1+λ)（不含手续费）"""
    return lam / (1 + lam)


def impermanent_loss(r: np.ndarray) -> np.ndarray:
    return 2 * np.sqrt(r) / (1 + r) - 1


def simulate(daily_vol: float, turnover: float, n_paths: int, seed: int) -> dict[str, np.ndarray]:
    """turnover：噪声交易日成交额 / 池总价值"""
    rng = np.random.default_rng(seed)
    s = daily_vol / np.sqrt(STEPS_PER_DAY)
    pe = np.full(n_paths, P0)
    x = np.full(n_paths, X0)
    y = np.full(n_paths, Y0)
    fee_noise = np.zeros(n_paths)                         # 以Y计价的累计手续费：噪声交易
    fee_arb = np.zeros(n_paths)                           # 以Y计价的累计手续费：套利交易
    for _ in range(STEPS_PER_DAY * DAYS):
        pe *= np.exp(s * rng.normal(size=n_paths) - 0.5 * s ** 2)
        # 1) 噪声交易：成交额（以Y计）= 日换手率 * 池价值 / 每日步数，方向随机
        trade_y = turnover * 2 * y / STEPS_PER_DAY
        sell_x = rng.random(n_paths) < 0.5
        dx_in = np.where(sell_x, trade_y / (y / x), 0.0)          # 卖出X：投入X
        dy_in = np.where(sell_x, 0.0, trade_y)                    # 买入X：投入Y
        fee_noise += PHI * (dx_in * pe + dy_in)
        dx_eff, dy_eff = (1 - PHI) * dx_in, (1 - PHI) * dy_in
        y_out = y * dx_eff / (x + dx_eff)                         # 恒定乘积：卖X得Y
        x_out = x * dy_eff / (y + dy_eff)                         # 恒定乘积：卖Y得X
        x, y = x + dx_eff - x_out, y + dy_eff - y_out
        # 2) 套利：把池价推回无套利区间边界
        pa = y / x
        lo, hi = (1 - PHI) * pe, pe / (1 - PHI)
        target = np.clip(pa, lo, hi)
        moved = target != pa
        x_new, y_new = np.sqrt(K / target), np.sqrt(K * target)
        dy_arb = np.where(moved & (target > pa), y_new - y, 0.0)   # 套利者投入Y买X
        dx_arb = np.where(moved & (target < pa), x_new - x, 0.0)   # 套利者投入X卖出
        fee_arb += PHI / (1 - PHI) * (dy_arb + dx_arb * pe)
        x, y = np.where(moved, x_new, x), np.where(moved, y_new, y)
    v_hold = X0 * pe + Y0
    v_lp = x * pe + y
    fees = fee_noise + fee_arb
    return {"r": pe / P0, "il": v_lp / v_hold - 1, "fee_noise": fee_noise / v_hold,
            "fee_arb": fee_arb / v_hold, "net": (v_lp + fees) / v_hold - 1}


def main() -> None:
    lam = np.array([0.001, 0.01, 0.05, 0.10])
    print("价格冲击 λ/(1+λ):", dict(zip(lam, np.round(100 * price_impact(lam), 3))))
    print("无常损失 IL(r):", {r: round(100 * float(impermanent_loss(np.array(r))), 2)
                               for r in (0.5, 0.8, 1.25, 1.5, 2.0, 4.0)})
    for turnover in (0.05, 0.15):
        print(f"\n噪声交易日换手率 {turnover:.0%}")
        print(f"{'日波动':<8}{'平均IL':>9}{'理论IL':>9}{'噪声手续费':>11}{'套利手续费':>11}{'LP净超额':>10}{'净收益>0':>10}")
        for vol in (0.02, 0.04, 0.06, 0.08):
            res = simulate(vol, turnover, n_paths=400, seed=int(vol * 1000))
            theory = impermanent_loss(res["r"])
            print(f"{vol:<8.0%}{100*res['il'].mean():9.2f}{100*theory.mean():9.2f}"
                  f"{100*res['fee_noise'].mean():11.2f}{100*res['fee_arb'].mean():11.2f}"
                  f"{100*res['net'].mean():10.2f}{np.mean(res['net'] > 0):10.2f}")
            if vol == 0.04 and turnover == 0.15:
                realized = np.abs(np.log(res["r"]))
                print(f"    |ln r|与LP净超额的相关系数: {np.corrcoef(realized, res['net'])[0, 1]:.3f}")
                print(f"    模拟IL与理论公式最大偏差: {100*np.max(np.abs(res['il'] - theory)):.4f} 个百分点")


if __name__ == "__main__":
    main()
