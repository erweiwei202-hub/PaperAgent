"""论文问答流程：范围检查 → 意图识别 → 检索 → 重排序 → 证据判断 → 生成 → 记忆。

`AgentState` 保存研究会话状态，`TurnTrace` 记录流程执行信息。
`NativeProviderClient` 将需要模型的阶段连接到当前提供方。
"""
