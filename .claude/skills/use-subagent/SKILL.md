---
name: use-subagent
description: 父 agent 需要做“验证 / 分析 / 测试 / 查询 / 对比 / 代码调研 / 提交代码”等可外包副任务时触发。本 skill 是 subagent 注册表 + 快选指引，避免父 agent 自己肉眼手工干、污染主上下文。
---

# subagent 注册表（novel-Cot）

做副任务别自己肉眼 / 手工干，按下表挑现成的：

| 副任务 | 用谁 |
|---|---|
| 代码调研 / 影响面梳理（要带 `文件:行号` 的结构化清单） | `code-surveyor`（只读） |
| 提交代码（读 diff、写中文 commit、git commit） | `git-committer`（仅用户明确要求时） |
| 联网搜索 / 多源资料调研并核证 | 全局 `deep-research` skill，或 `general-purpose` |
| 没匹配的一次性副任务（验证 / 跑测试 / 对比输出） | `general-purpose` |

原则：
- **副任务外包**，主 agent 只留结论，不被大量文件内容污染上下文。
- 只读调研优先用 `code-surveyor`（它读懂逻辑，区别于只定位代码在哪的 Explore）。
- 高频复用、有稳定输入输出契约的副任务 → 设计专属 agent 加进 `.claude/agents/`。
- 并行的独立副任务 → 一条消息里发多个 agent 调用，并发跑。
