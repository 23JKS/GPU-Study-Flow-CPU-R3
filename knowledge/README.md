# 本地知识库

这里是两款模型共用的 R3 资料快照。克隆主仓库会直接取得这些资料和建好的向量索引。答题时不抓取网页，也不往知识库写入题目。

| 文件 | 用途 |
| --- | --- |
| [knowledge.sqlite3](knowledge.sqlite3) | 1,465 条课件记录，包含章节、标题和正文 |
| [rag_books.json](rag_books.json) | 4,922 条参考书资料片段 |
| [scope.json](scope.json) | 允许参与检索的 6,387 条记录编号 |
| [cann.json](cann.json) | 15 张独立的昇腾接口知识卡 |
| [rag_index.npz](rag_index.npz) | 课程材料预计算的向量 |
| [rag_index.meta.json](rag_index.meta.json) | 向量模型名称、维度及向量对应的资料编号 |
| [procedure_index.npz](procedure_index.npz) | 31 张解题方法卡的向量索引 |

**查看资料**　可以在文本编辑器中打开 JSON 文件。查看课件时，用 SQLite 阅读器打开 knowledge.sqlite3 的 items 表。在工作台中回答题目后，可以打开“知识依据”查看检索到的片段。

**检索模型单独安装**　Qwen3-Embedding-0.6B 将问题转换为向量，再和知识库里的向量比较。首次安装时 Setup.cmd 自动下载，两个生成模型共用这一份。

**更新说明**　早期 offline-kit-r3 包里也有一份相同快照。现版从本目录读取这七个文件，安装运行库时不会覆盖知识库。校验清单位于 [deploy/manifests/runtime-files.json](../deploy/manifests/runtime-files.json)，其中 data/ 和 workbench/enhanced/ 是旧压缩包里的文件位置。资料供个人课程复习使用。
