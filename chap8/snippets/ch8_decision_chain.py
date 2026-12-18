# 第8章正文代码清单
# 目标权重 -> 订单股数（正为买入，负为卖出）
def to_orders(w_target, capital, price, held,
              lot=100, tradable=None):
    target = np.fix(capital * w_target / price / lot) * lot
    order = target - held
    if tradable is not None:        # 停牌、涨跌停的股票不下单
        order = np.where(tradable, order, 0)
    return order.astype(int)
