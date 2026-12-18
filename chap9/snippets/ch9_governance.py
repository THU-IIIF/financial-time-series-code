# 第9章正文代码清单
def call_tool(agent, tool, **kwargs):
    level = TOOL_LEVEL[tool.name]      # low / mid / high
    if level not in agent.granted_levels:
        raise PermissionError(tool.name)
    if level == "mid" and not approved(agent, tool, kwargs):
        return pending_review(agent, tool, kwargs)  # 待确认
    audit_log.write(agent.name, tool.name, kwargs)  # 先记录
    return tool.run(**kwargs)
