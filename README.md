# GPU Study Flow · CPU R3

Windows 10/11 x64 离线课程练习工作台。支持 Qwen3.5-9B、Nanbeige4.2-3B V4 和 V7，页面右上角可切换模型。

**只需要两个入口**　首次安装双击 [Setup.cmd](Setup.cmd)，日常使用双击 [Start-CPU.cmd](Start-CPU.cmd)。Release 中的分卷由安装程序自动下载、合并并校验。

[查看知识库](knowledge/) · [查看推理架构](src/) · [查看模型资源](https://github.com/23JKS/GPU-Study-Flow-CPU-R3/releases) · [V7 权重](https://github.com/23JKS/GPU-Study-Flow-CPU-R3/releases/tag/nanbeige-v7-q4)

点击 **开始答题** 或按 **Ctrl + Enter**，同一次提交会显示答案与解析。选择“优先模型直答”回答选择题时，同一个模型会独立作答两次。其他模式下，已有解析可直接展示，仅规则验算模式不调用生成模型。

## 已安装旧版的笔记本

1. 点“退出服务”，在原仓库目录运行 `git pull --ff-only`。原先已安装的模型和检索库会保留。
2. 继续使用 V4 时可直接双击 **Start-CPU.cmd**。选择 V4，勾选“数值复核”，再点“开始答题”。
3. 需要 V7 时，双击 **Setup.cmd** 并输入 **5**，程序会自动下载合并权重。若只看到 1–4，先确认已在原仓库成功更新并重新打开安装程序。
4. 安装完成后可以断网。双击 **Start-CPU.cmd**，在右上角选择 **Nanbeige4.2-3B · V7**。

## 在笔记本上安装

1. 安装 [Git for Windows](https://git-scm.com/download/win)。也可直接[下载仓库 ZIP](https://github.com/23JKS/GPU-Study-Flow-CPU-R3/archive/refs/heads/main.zip)，解压后跳到第 3 步。公开下载无需登录 GitHub。
2. 在准备存放工作台的文件夹打开 PowerShell，运行下列命令。
3. 安装新版 Nanbeige 请选择 **5**。安装程序会自动下载合并模型，并校验已有的运行库和检索资料。网络中断可以重新运行 Setup.cmd 续传。
4. 安装结束，双击 **Start-CPU.cmd**，进入 [本机工作台](http://127.0.0.1:17689/)。安装后可以断网使用，关闭窗口前可点“退出服务”。

```powershell
git clone https://github.com/23JKS/GPU-Study-Flow-CPU-R3.git
cd GPU-Study-Flow-CPU-R3
.\Setup.cmd
```

| 选项 | 本地内容 | 首次下载约 |
| --- | --- | ---: |
| 1 | Nanbeige V4 和 Qwen，共用检索和运行库 | 8.96 GB |
| 2 | Nanbeige V4、检索和运行库 | 3.28 GB |
| 3 | Qwen3.5-9B、检索和运行库 | 6.38 GB |
| 4 | 运行库、课程索引、检索模型，不能独立生成答案 | 0.70 GB |
| 5 | Nanbeige V7、检索和运行库 | 3.28 GB |

建议将项目放在本机可写目录，双模型安装预留 12 GB 以上磁盘空间。Qwen 建议使用 16 GB 以上内存。已有安装保留当前模型。安装 V7 后可从右上角切换，V4 文件保留。切换时释放旧生成进程，保留题面与公共材料，下次答题时加载新权重。答题期间不可切换。仅在本机 .state/model.txt 中记录选择。后续换模型无需再次下载已校验的文件。

## 怎样答题

### 直接问答

点顶部的 **直接问答** 进入独立聊天页。在底部输入消息，按 Enter 发送、Shift + Enter 换行。可粘贴代码、追问、停止、继续生成或复制回答。当前模型每次只生成一次，不进行选择题解析、工具计算、知识检索或二次复核。

点 **新对话** 从空白上下文开始。左侧列表可以切换或删除会话，窄屏可从左上角展开。切回解题工作台会保留试题和聊天。每个模型的会话分开保存，切回原模型可以继续。

记录只在当前页面内存中保留，刷新或关闭页面即清空。单次提问最多带入最近 16 轮完整问答，并根据 4,096 token 上下文自动舍弃较早轮次。解题工作台不接收聊天历史。

### 解题工作台

“开始答题”使用左侧下拉框选择的处理模式。所有模式都在本机运行。

| 模式 | 怎样得到答案 | 建议用途 |
| --- | --- | --- |
| 优先模型直答 | 选择题先作答，再单独读题复核。若两次选择不同，使用计算工具或本地资料仲裁。 | 概念解释、代码阅读和开放问答 |
| 工具优先与按题推导 | 先用本地方法卡和工具验算，需要时检索资料、交给模型推导。可勾选“数值复核”。 | 日常答题、混合题型 |
| 仅规则验算 | 不调用生成式答题模型。能用规则求解就显示结果，条件不足时提示待核对，仍可能检索本地资料。 | 对照公式、快速核算 |

“优先模型直答”的第二次调用只读原题、选项和公共材料，不接收第一次的答案或解释。两次答案相同就直接展示复核解析。意见不同时，数值单选优先核算，无法确认或遇到其他题型时检索本机课程资料。证据不足会保留初答并提示人工核对。两次由同一模型完成，判断一致仍可能出错。

“计算题”按钮使用单独的流程，前两种模式下均可使用。对于明确要求存储单位、只有一个计算量且能唯一匹配选项的单选题，工具负责精确换算，模型核对计算方法和参数。如果模型对计算条件存疑，会显示对应选项并标记待核对。

- **开始答题** 适合单选、多选、概念、代码阅读和问答。粘贴题干及选项，然后点一次即可查看答案和依据。“优先模型直答”的选择题至少调用两次模型，存在分歧时需要额外时间。勾选“逐步确认”会在步骤之间暂停。
- **计算题** 适合需要独立计算的题。题干写在前面，选项按 A.、B.、C. 逐行放在最后。模型先读题干和公共材料，选工具、填参数或生成算式，核算后再读选项。工具的输入和结果可在“题面与参数”中检查。仅规则验算模式下不能使用这个按钮。
- **CUDA 检查** 可在问题开头标记“【CUDA检查】”。可以将下面的测试输入和 CUDA 代码一起贴入题干。SIM 的参数写在同一行。

~~~text
【CUDA检查】
SIM {"block":4,"arrays":{"out":[null,null,null,null]},"expected":{"out":[0,1,2,3]}}
__global__ void write_index(int *out) {
    int i = threadIdx.x;
    out[i] = i;
}
~~~

本地模拟器仅解释有限的 CUDA C 子集。它能检查给定小规模用例的数组越界、部分竞争、未初始化读取和块内同步问题。它不能验证完整 CUDA 语义、所有可能的调度或真实硬件的速度。检查结果只适用于列出的输入。

选择“工具优先与按题推导”后，Qwen3.5-9B、Nanbeige V4 和 V7 均支持“数值复核”。Qwen 和 V4 默认关闭，V7 默认开启。勾选后点“开始答题”即可。开启后本机模型会核对工具的结果，并对数值选项尝试独立核算。模型仍可能认错参数、混淆位宽和单位，或者把中间结果当成最终答案。请结合原题核对解析。

## 维护和离线导入

- 重新运行 Setup.cmd 检查运行库、检索索引和所选模型。下载分卷会检查各自的 SHA-256，合并后还会校验完整文件。
- 更新时先退出工作台，在仓库目录执行 git pull --ff-only，再按需执行 Setup.cmd。
- 如果已持有完整 GGUF，可放进仓库的 .import 文件夹，也可以用 -ImportFrom 指定来源目录。导入支持查找该目录本身、models 及 models/embeddings。完全断网安装还需要已解压的运行库，或完整的 runtime-win-x64.zip。也可以把另一台电脑已安装好的整个工作台目录复制过来，直接运行 Start-CPU.cmd。
- 仅需某个后端时可运行 .\Setup.cmd -Models Qwen、.\Setup.cmd -Models V4 或 .\Setup.cmd -Models V7。启动时可临时指定 .\Start-CPU.cmd --model qwen、.\Start-CPU.cmd --model v4 或 .\Start-CPU.cmd --model v7。
- 下载时请保持联网。安装器从 GitHub Release 逐卷下载并检查哈希。中断后重新选择相同选项即可接着下载，安装完成后可以断网。

## 在哪里找资料和代码

| 目录 | 内容 |
| --- | --- |
| [knowledge/](knowledge/) | 本地知识库与索引，包含 6,387 条课程材料和 15 张昇腾知识卡 |
| [src/](src/) | 工作台页面、模型后端、推理路由、计算工具和 RAG |
| [deploy/](deploy/) | 下载与安装逻辑、权重和运行库的校验清单 |

生成模型使用 4,096 token 上下文、Q4_K_M 量化。所有生成模型共用 Qwen3-Embedding-0.6B 和本地知识库。推理只在 CPU 上运行。权重与运行库单独保存在 GitHub Release，不跟随 Git 克隆。仓库不包含历年试卷、评分答案、训练集或个人登录信息。

## 来源与许可

本项目基于 [Wzhongkai/UCAS-GPU-Study-Flow](https://github.com/Wzhongkai/UCAS-GPU-Study-Flow/tree/b790246) 的离线改进版本，保留 [MIT 许可](LICENSE)。本机资料只用于个人课程复习。使用时请遵守课程的工具和资料规定。

- Qwen3.5-9B Q4_K_M 来源于 [Unsloth 的 GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5)。
- Nanbeige4.2-3B V4、V7 都是基于 [Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) 的本地课程 LoRA 合并量化版。
- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF) 用于本机资料检索。模型许可见各自上游及 [Apache 2.0](deploy/LICENSE-Apache-2.0.txt)。
- Windows x64 运行包使用嵌入式 Python 3.12.10、NumPy、Pillow 与 llama.cpp b13640 CPU，相关许可可在安装后的 python 与 models/runtime 目录查看。
