# 推理架构

从 [start.py](start.py) 启动。用户选择的模型决定生成权重和解题策略，检索与计算工具共用。

| 目录 | 内容 |
| --- | --- |
| [web/](web/) | 工作台页面、后端选择、请求处理与本机 OCR |
| [flow/](flow/) | 题面解析、流程控制、任务暂停和答案校验 |
| [inference/](inference/) | llama.cpp CPU 引擎、两个模型的路由策略和生成预算 |
| [retrieval/](retrieval/) | 本地向量服务、关键词检索、排名融合和段落筛选 |
| [calculators/](calculators/) | 线程、分支、存储、资源上限、矩阵和卷积等计算 |
| [course/](course/) | 课程规则、术语与方法卡 |

### 一道题的处理过程

1. [流程控制](flow/flow.py) 解析公共材料、题干和选项。
2. [Qwen 路由](inference/router_qwen.py) 或 [V4 路由](inference/router_v4.py) 检查本机工具。条件充足时返回计算结果。
3. 需要资料时，从 [知识库](../knowledge/) 检索，在原始题面和补充证据基础上解题。
4. [本地引擎](inference/cpu_engine.py) 只加载当前选择的生成模型。工作台校验最终答案，展示选项、计算记录和参考资料。

工作台使用回环地址，在线推理后端已移除。切换模型时不能有进行中的任务。
