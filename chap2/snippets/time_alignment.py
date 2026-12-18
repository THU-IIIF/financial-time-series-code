# 第2章正文代码清单
import pandas as pd

# daily: 包含列 ['date', 'price']，按交易日排列
# quarterly: 包含列 ['report_date', 'eps']，report_date 为财报实际公告日
daily = daily.sort_values('date')
quarterly = quarterly.sort_values('report_date')

merged = pd.merge_asof(
    daily, quarterly,
    left_on='date', right_on='report_date',
    direction='backward'   # 只使用截至当前日期已公告的最新财报
)
# direction='backward' 保证 merged 中每一行的 eps
# 都来自 date 当天或更早已经公开的财报，避免未来信息泄露
