# 第2章正文代码清单
import pandas as pd

# 同一指标（EPS）在不同"生效日期"下的历史版本
pit_table = pd.DataFrame({
    'entity_id':  ['A', 'A', 'A'],
    'metric':     ['EPS', 'EPS', 'EPS'],
    'value':      [1.02, 1.05, 1.05],          # 第一次公告值、第一次修订值、第二次修订值
    'value_date': ['2024-03-31', '2024-03-31', '2024-03-31'],  # 数据所属报告期（不变）
    'as_of_date': ['2024-04-30', '2024-05-15', '2024-08-20'],  # 数据实际生效/发布日期
})

def point_in_time_lookup(table, query_date):
    """返回截至 query_date 已经公开的最新数值，而非数据库当前的最终修订值"""
    valid = table[table['as_of_date'] <= query_date]
    return valid.sort_values('as_of_date').iloc[-1] if len(valid) else None
