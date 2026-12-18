# 第9章正文代码清单
@dataclass
class Evidence:
    source: str             # 原始出处（公告、统计、转载等）
    t_pub: datetime         # 首次公开时间
    t_avl: datetime         # 系统可得时间，决定能否使用
    entity: str             # 关联的实体（证券代码等）
    level: str              # "事实" / "提取" / "假设"
    method: str             # 提取或判断所用的方法
    verified: bool = False  # 是否已对照原始记录核验
    conflicts: list = field(default_factory=list)  # 冲突项
