# GPU Study Flow · CPU R3

Windows 10/11 x64 离线课程练习工作台。支持 Qwen3.5-9B 与 Nanbeige4.2-3B V4，页面右上角可切换模型。

**只需要两个入口**　首次安装双击 [Setup.cmd](Setup.cmd)，日常使用双击 [Start-CPU.cmd](Start-CPU.cmd)。Release 中的分卷由安装程序自动下载、合并并校验。

[查看知识库](knowledge/) · [查看推理架构](src/) · [查看模型资源](https://github.com/23JKS/GPU-Study-Flow-CPU-R3/releases)

## 在笔记本上安装

1. 安装 [Git for Windows](https://git-scm.com/download/win)，保留 Git Credential Manager 组件。首次联网安装时，用有权访问该私有仓库的 GitHub 账号登录。
2. 在准备存放工作台的文件夹打开 PowerShell，运行下列命令。
3. 选 **1** 安装两个后端，或选 **2** 只装较轻的 Nanbeige V4，选 **3** 只装 Qwen。网络中断可以重新运行 Setup.cmd 续传。
4. 安装结束，双击 **Start-CPU.cmd**，进入 [本机工作台](http://127.0.0.1:17689/)。安装后可以断网使用，关闭窗口前可点“退出服务”。

```powershell
git clone https://github.com/23JKS/GPU-Study-Flow-CPU-R3.git
cd GPU-Study-Flow-CPU-R3
.\Setup.cmd
```

| 选项 | 本地内容 | 首次下载约 |
| --- | --- | ---: |
| 1 | 两个生成模型，共用检索和运行库 | 8.96 GB |
| 2 | Nanbeige V4、检索和运行库 | 3.28 GB |
| 3 | Qwen3.5-9B、检索和运行库 | 6.38 GB |
| 4 | 运行库、课程索引、检索模型，不能独立生成答案 | 0.70 GB |

建议将项目放在本机可写目录，双模型安装预留 12 GB 以上磁盘空间。Qwen 建议使用 16 GB 以上内存。首次同时安装两款模型时默认选择 V4。切换时释放旧生成进程，保留题面与公共材料，下次答题时加载新权重。答题期间不可切换。仅在本机 .state/model.txt 中记录选择。后续换模型无需再次下载已校验的文件。

## 维护和离线导入

- 重新运行 Setup.cmd 检查运行库、检索索引和所选模型。下载分卷会检查各自的 SHA-256，合并后还会校验完整文件。
- 更新时先退出工作台，在仓库目录执行 git pull --ff-only，再按需执行 Setup.cmd。
- 如果已持有完整 GGUF，可放进仓库的 .import 文件夹，也可以用 -ImportFrom 指定来源目录。导入支持查找该目录本身、models 及 models/embeddings。完全断网安装还需要已解压的运行库，或完整的 runtime-win-x64.zip。也可以把另一台电脑已安装好的整个工作台目录复制过来，直接运行 Start-CPU.cmd。
- 仅需某个后端时可运行 .\Setup.cmd -Models Qwen 或 .\Setup.cmd -Models V4。启动时可临时指定 .\Start-CPU.cmd --model qwen 或 .\Start-CPU.cmd --model v4。
- 首次安装遇到私有 Release 的权限错误，请确认 Git Credential Manager 的账号有仓库访问权限。安装脚本只把凭据交给 GitHub API，下载重定向不携带登录凭据。不要将令牌写入脚本或提交到 Git。

## 在哪里找资料和代码

| 目录 | 内容 |
| --- | --- |
| [knowledge/](knowledge/) | 本地知识库与索引，包含 6,387 条课程材料和 15 张昇腾知识卡 |
| [src/](src/) | 工作台页面、两个模型后端、推理路由、计算工具和 RAG |
| [deploy/](deploy/) | 下载与安装逻辑、权重和运行库的校验清单 |

生成模型使用 4,096 token 上下文、Q4_K_M 量化。两种模型共用 Qwen3-Embedding-0.6B 和本地知识库。推理只在 CPU 上运行。权重与运行库单独保存在私有 Release，不跟随 Git 克隆。仓库不包含历年试卷、评分答案、训练集或个人登录信息。

## 来源与许可

本项目基于 [Wzhongkai/UCAS-GPU-Study-Flow](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow/tree/b790246) 的离线改进版本，保留 [MIT 许可](LICENSE)。本机资料只用于个人课程复习。使用时请遵守课程的工具和资料规定。

- Qwen3.5-9B Q4_K_M 来源于 [Unsloth 的 GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5)。
- Nanbeige4.2-3B V4 是基于 [Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) 的本地课程 LoRA 合并量化版。
- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) 用于本机资料检索。模型许可见各自上游及 [Apache 2.0](deploy/LICENSE-Apache-2.0.txt)。
- Windows x64 运行包使用嵌入式 Python 3.12.10、NumPy、Pillow 与 llama.cpp b13640 CPU，相关许可可在安装后的 python 与 models/runtime 目录查看。
