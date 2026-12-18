# 第2章正文代码清单
import pandas as pd

def walk_forward_feature_selection(df: pd.DataFrame, feature_cols: list,
                                    target_col: str, min_train: int = 250,
                                    top_k: int = 10) -> dict:
    """
    逐日滚动进行特征选择：每个预测日 t 只使用 t 之前的历史数据
    计算特征与目标的相关性并挑选 top_k 个特征，避免未来信息泄露
    """
    selected = {}
    for t in range(min_train, len(df)):
        history = df.iloc[:t]  # 仅使用截至 t-1 的历史数据
        corr = history[feature_cols].corrwith(history[target_col]).abs()
        selected[df.index[t]] = corr.sort_values(ascending=False).index[:top_k].tolist()
    return selected
