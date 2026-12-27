# SpecBench · 面向代码与表格编辑的 vLLM 投机解码

**一张 RTX 4070，一个可加载的 vLLM 插件，一份能逐条复核的服务实验。** 模型修改旧代码时，输出里往往有大段原文。这个项目在 GPU 上定位当前输出对应的输入位置，从已经确认的修改里推断短替换，尝试让目标模型每轮接受更多候选。vLLM 继续负责目标验证、采样和 KV 管理。

**[下载离线报告和完整源码](https://github.com/beliefone/SpecBench/releases/download/v0.2.1/SpecBench-v0.2.1.zip)**　·　[安装包](https://github.com/beliefone/SpecBench/releases/tag/v0.2.1)　·　[从一条请求开始学](docs/LEARN_V2.md)　·　[实验与失败分析](docs/V2.md)　·　[迁移到其他硬件](docs/PORTING.md)　·　[第一版对照](README_V1.md)

解压后用浏览器打开 `results/v2/report.html`。报告包含 634 批、49,244 次请求的汇总及多组对照，可在没有 GPU 和 Python 的电脑上离线查看。

[![SpecBench 混合负载实测报告。五轮吞吐对照、延迟和编辑正确率](docs/report.png)](https://github.com/beliefone/SpecBench/releases/tag/v0.2.1)

## 什么时候值得用

主实验采用 BF16、贪心采样、固定并发 4。每个混合批次有 64 个请求，最大候选长度 K=12。原生对照是 GPU N-gram，匹配宽度 1 到 10。每轮按轮换顺序为各方法启动独立服务。表中绝对值取各方法中位数，变化率先配对再取中位数。

| 测试负载 | 原生 token/s | 对齐改写 token/s | 配对变化 | 改写路径领先 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-1.7B，代码改名、表格和问答混合 | 1,678.4 | 1,892.3 | **+12.8%** | 5 / 5 轮 |
| Qwen3-4B-Instruct-2507，同样混合请求 | 807.1 | 946.1 | **+15.7%** | 3 / 3 轮 |

1.7B 分开压测时，代码标识符改名提升 24.6%，表格替换提升 13.9%，问答变化为 −0.3%。换成 4B 的 51 道公开功能修改题，输出吞吐仅变化约 +0.2%，三轮通过测试的次数为 83 / 153，对照为 84 / 153。**适用范围主要是能复用大段输入的编辑。**

**如果要求输出与普通贪心解码逐 token 一致，优先看[批次不变复测](results/v2/strict/sequence_checks.csv)。** 开启该选项后，两款模型的三种投机方法各测三轮。混合负载共 1,152 / 1,152 条与相同设置的普通解码一致，对齐改写相对原生 N-gram 仍分别快 12.5% 和 16.2%。该模式有额外计算开销，这些数字只覆盖实测输入。

默认配置下能观察到输出分歧。1.7B 混合负载有 285 / 320 对返回序列逐 token 相同，编辑全文正确次数为 183 / 240，对照为 186 / 240。[逐轮记录](results/v2/pairs.csv)保留了慢批次和分歧。

**原生方案也单独调过参数。** 在 1.7B 开启批次不变模式的[独立复测](results/v2/tuning_pairs.csv)里，四种方法从六个 K 中都选到 12。首次处理时，对齐改写比开发集最强的原生方案（共享输出历史的 Suffix）快 **9.51%**。同一批请求原样重发时，对齐改写反而慢 **33.17%**。2,048 次响应均与同设置普通解码逐 token 一致。不要把首次处理的结论套用到高度重复的流量。

## 换到在线服务，先看哪些收益

| 要解决的问题 | 本机观测 | 选型启示 |
| --- | --- | --- |
| [平均到达率相同时，集中到达会怎样](results/v2/capacity_pairs.csv) | 1.7B，每秒 7 条，按公开代码服务的到达间隔回放时，相对原生 N-gram，达标率配对中位数提高 **11.98 个百分点**，六段均提高。均匀到达仅提高 1.04 个百分点 | 保留真实流量间隔，按计划到达时刻计时。使用本项目输入，公开数据只提供时间间隔 |
| [并发 16 时，怎样减少验证开销](results/v2/saturation_pairs.csv) | 在同一对齐提议器上向 vLLM 自适应验证提供按动作估计的置信度。相对其他轮选出的固定 K，吞吐 **+12.10%**，GPU 每请求能耗 **−16.24%**，但首 token P95 从 136 升到 233 ms | 吞吐优先与首字延迟优先的服务可以选不同配置 |
| [一份代码收到多个不同修改意见](results/v2/review_pairs.csv) | 4B 对齐改写开缓存相对关缓存 **+17.72%**，缓存都开时相对原生 N-gram **+1.05%**。所有配置每轮都通过 19 / 32 题 | 先评估 KV 前缀复用，再考虑替换提议器 |

主达标门槛是首 token 等待 ≤ 150 ms 且后续平均每个 token ≤ 10 ms。上表三项是不同实验，数值不能相加，也不能按比例推算多卡集群节省量。见[详细条件与局限](docs/V2.md)。

## 不用 GPU，先看三件事

解压后用浏览器打开 `results/v2/report.html`。页面的筛选、回放和计算全部在本地完成。保留相邻目录即可打开 CSV 和说明文档。

1. 在「性能对照」切换代码、表格、问答和突发负载，调整首 token 延迟与每 token 耗时门槛。
2. 在「逐步回放」先看同一输出如何从 16 次验证降到 9 次，再把来源改成「真实服务 · GPU 候选」，查看 531 批真实提议里的槽位复用。
3. 打开「公开代码题」核对逐题判定，在「前缀缓存」比较真实补丁，再到「流量与能耗」定位排队和单位请求成本。

在项目目录的 PowerShell 可以运行下列命令。需要 Python 3.12 或以上。前两条只用标准库。第三条会独立复核归档、计数器和派生表格，也不需要下载模型。

```powershell
python -X utf8 -S -m specbench.replay_v2 --id test-code-21
python -X utf8 -S -m unittest discover -s tests
python -X utf8 -S -m specbench.verify_v2
```

想自己实现一次贪心验证和服务延迟统计，可以按[动手练习](docs/LEARN_V2.md#动手复现两条结论)生成个人练习文件。写完后可直接对照真实 GPU 候选和流式请求判分。

已装 Node.js 时可运行 `node tests/report_v2.cjs` 检查报告筛选、逐题汇总和回放状态。

## 换成自己的请求，先用 CPU 判断有没有机会

只要有历史贪心解码的输入和输出 ID，就能用[离线筛查](specbench/screen.py)比较同一份输出所需的验证轮数。先拿随附的 1.7B 测试记录试一次。将 `code` 换成 `table`、`qa` 或 `mix` 可查看其他负载。

```powershell
python -X utf8 -S -m specbench.screen --archive results/v2 --kind code
```

自己的数据用 UTF-8 JSONL，每行一个对象。输入包含实际聊天模板及特殊 token，输出包含实际返回的 token，使用同一个分词器。总长度最多 8192，候选长度 K 支持 1 至 32。只比较 token 是否相等，因此同一请求的输入和输出可以共用一套一一映射后的整数 ID。保留的相等关系仍然可能透露重复模式，请只在本地使用获准处理的记录。

```json
{"prompt_token_ids":[10,21,30,21,40,21,50],"output_token_ids":[10,99,30,99,40,99,50]}
```

```powershell
python -X utf8 -S -m specbench.screen --jsonl my_requests.jsonl --k 12 --json
```

工具只输出汇总。项目的 64 条混合输出中有 43 条减少验证轮次、16 条持平、5 条增加，合计从 2,139 轮降到 1,842 轮。筛查使用固定历史，未计入模型验证成本和并发调度。选择候选配置后仍需实测服务。

## 在已准备好的 CUDA 环境上运行

先完成下文的新机器安装。在 Windows 项目目录执行 `wsl -d Ubuntu`，或在 Linux 项目目录直接运行下面两行。请给显卡留出显存，所有 GPU 测量串行执行。首次编译与模型加载通常比单条推理耗时长。

```bash
source scripts/env.sh
python -m specbench.demo --compare
```

演示会按顺序启动原生和自定义推理服务，预热、接收流式输出，再关闭服务。默认示例是一个真实 Python 函数改名。还可指定短函数文件，旧标识符应至少出现两次，新名字应未被占用。演示不会执行生成代码或改写源文件。

```bash
python -m specbench.demo --file examples/prices.py --old subtotal --new total_price --compare --batch-invariant
```

需要本机接口时，运行 `python -m specbench.demo --serve --mode align-12`，等到服务就绪后，从另一个 Ubuntu 终端发送请求。接口只绑定回环地址。Ctrl+C 关闭服务。

```bash
curl -N http://127.0.0.1:18547/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"specbench","prompt":"def square(n):\n    return","temperature":0,"max_tokens":12,"stream":true}'
```

## 用中文评审意见预览修改

[本地编辑入口](specbench/edit.py)可对同一份 Python 源码提出几条独立需求。先看将要发给本机模型的输入。在项目根目录的 PowerShell 执行这条命令，只用标准库。

```powershell
python -X utf8 -S -m specbench.edit examples/prices.py --issue "跳过数量小于等于零的商品。" --preview
```

进入上面配置好的 Ubuntu 环境后，可以跑实际模型。默认使用 4B-Instruct-2507、批次不变模式、前缀缓存和分块预填充。只安装了 1.7B 时加 `--model 1.7B`。同一个文件有多个函数时，用 `--function` 指定一个顶层同步函数。

```bash
python -m specbench.edit examples/prices.py \
  --issue '跳过数量小于等于零的商品。' \
  --issue '添加默认值为 100 的 threshold 参数，用它判断是否满足优惠条件。' \
  --compare
```

每条需求都基于原文件，依次发送。`--compare` 会先启动原生对照再启动对齐改写服务，记录输入、输出、复用的 KV 数量、首 token 和完成时间。去掉它只运行对齐改写。加 `--no-cache` 可以关闭前缀缓存。程序展示函数差异，只检查返回结构，保留原文件，不执行模型建议。使用短文件，完整输入须在 1,600 token 内，输出最多 448 个 token。

## 只安装推理插件和本地命令

在已有 vLLM 0.36.0 的独立 Linux CUDA 环境中，可下载 [v0.2.1 的 wheel](https://github.com/beliefone/SpecBench/releases/download/v0.2.1/specbench-0.2.1-py3-none-any.whl)，在下载目录中安装。包里有插件、命令和小型输入样本。模型权重需要单独准备，完整压测和统计复核使用源码包。若已经按下文用 `setup.sh` 装了可编辑版本，可直接使用相同命令。

```bash
python -m pip install ./specbench-0.2.1-py3-none-any.whl
python -m specbench.fetch 1.7B
specbench-demo --compare --batch-invariant
specbench-demo --serve --mode align-12
```

`specbench-edit` 和 `specbench-screen` 分别对应上面的中文编辑预览与离线筛查。新环境默认查找 `~/.local/share/specbench/Qwen3-1.7B` 或 `Qwen3-4B-Instruct-2507`。可把 `LAB` 设为这些模型文件夹的父目录。若使用旧版缓存，运行 `source scripts/env.sh` 会在新目录尚未创建时自动沿用已有环境。安装插件后，普通 vLLM 进程默认不启用改动。对自己的服务使用以下参数即可直接注册，进程退出后不保留开关。

```bash
SPECBENCH_PATCH=align vllm serve "${LAB:-$HOME/.local/share/specbench}/Qwen3-1.7B" \
  --host 127.0.0.1 --port 18547 --served-model-name specbench \
  --dtype bfloat16 --max-model-len 2048 --max-num-seqs 4 \
  --attention-backend FLASH_ATTN --gpu-memory-utilization 0.75 --no-enable-prefix-caching \
  --speculative-config '{"method":"align_ngram","num_speculative_tokens":12,"prompt_lookup_min":1,"prompt_lookup_max":5}'
```

源码目录下可运行 `python scripts/package_wheel.py` 生成安装包。用安装了该 wheel 的环境运行 `python -I scripts/check_install.py`，检查独立命令、插件注册、本地流式接口、候选统计和示例改名。该检查会启动并关闭一个 1.7B 服务。

## 在新机器上复现

GPU 版本实测为 Linux/WSL2 x86_64、RTX 4070 12 GB、vLLM 0.36.0。需要兼容 CUDA 构建的 NVIDIA 驱动、python3、curl、网络和放置依赖、编译缓存、模型的磁盘空间。安装脚本在 `~/.local/share/specbench` 建立独立 Python 环境，用[依赖锁](requirements.lock)安装包，按固定版本下载模型，校验所有配置、分词器和权重分片的 SHA-256。权重及环境不随仓库分发。

```bash
bash scripts/setup.sh 1.7B
source scripts/env.sh
bash scripts/reproduce_v2.sh quick demo01
```

| 档位 | 作用 | 主要产物 |
| --- | --- | --- |
| `quick` | 1.7B 两种方法各跑一个开发批次，检查服务和评分 | `runs/demo01/quick/` |
| `core` | 两个模型的开发、消融、自适应和主实验，在正式集上轮换 | `runs/demo01/results/v2/effects.csv` |
| `full` | 继续执行公开题、内核跟踪、批次不变、长负载、硬件差分和报告生成 | `runs/demo01/results/v2/report.html` |

将命令里的 `quick` 换成所需档位。完整实验会反复启动服务，单卡需要数小时。中断后可用同一名称续跑兼容的已存批次。更改模型、配置或插件后另取名称。`full` 的公开题步骤另需 Linux 的 `bubblewrap`、`libseccomp.so.2` 及可用的用户命名空间，隔离自检未通过时会停止该步骤。仅查看公开题统计无需这些依赖。数据来源、限制和完整复现细节见[实验记录](docs/V2.md)。

已有模型时，在 Ubuntu 环境里运行 `python -S -m specbench.fetch 1.7B --check` 可离线复核每个文件的 SHA-256，包括大权重。换成 `4B-Instruct-2507` 可查另一款模型。演示启动时只复核配置和分词器的哈希、全部权重的文件名与大小。缺失文件可用去掉 `--check` 的同一命令补齐。若已有文件损坏，先将它移出模型目录再重试，工具会保留原件。

### 在中断后检查记录

实验逐批写临时文件，完成后才更名。复用时会核对配置、输入顺序、流式计数和结束状态。应用窗口重新连接时，先看已有记录。如果原进程仍在运行，等它结束，避免两台服务争用同一张卡。如果已经退出，重新运行**相同档位和名称**的命令。未完成的批次或共享一份事件日志的诊断组会重跑。

```powershell
python -X utf8 -S -m specbench.progress --runs runs/demo01 --tier quick --check
python -X utf8 -S -m specbench.progress --check
```

第一条读自己的新实验，把 `quick` 换成实际档位。第二条检查项目随附的服务批次。去掉 `--check` 时只按文件名计数，适合中途看进度。带 `--check` 会核对响应 ID、时间顺序、token 范围、长度上限和流式结束状态。退出码 `0` 表示计划中的服务批次全部通过，`3` 表示尚有缺失，`1` 表示存在异常文件。文件异常时保留原始记录，换一个实验名重试。进度检查独立于完整的 `verify_v2`，不需要模型或 GPU。

## 代码从哪里读

| 关心的问题 | 实现 |
| --- | --- |
| 为什么同一段代码能被更快改写 | [标量参考](specbench/align_reference.py) · [固定路径回放](specbench/replay_v2.py) |
| 插件怎么接入 vLLM | [注册](specbench/plugin.py) · [配置](specbench/align_config.py) · [真实服务](specbench/service.py) |
| GPU 上如何匹配、归约和替换 | [上下文检索](specbench/gpu.py) · [对齐内核](specbench/alignment.py) |
| 如何给自适应验证提供置信度 | [开发集校准](specbench/calibrate.py) · [设备上查表](specbench/budget.py) · [长批对照](specbench/saturation.py) |
| 如何测量服务、排队和能耗 | [流式客户端](specbench/client.py) · [到达计划](specbench/arrivals.py) · [能耗与引擎计数器](specbench/capacity_run.py) |
| 如何检查自适应验证的真实 GPU 边界 | [观测插件](specbench/observe_budget.py) · [偏移量与分配核对](specbench/admissions.py) |
| 如何复用相同的代码上下文 | [评审需求](specbench/review_tasks.py) · [交叉实验](specbench/review_run.py) · [隔离判分](specbench/review_report.py) |
| 如何公平选择验证长度 | [开发集选型与两种提交方式](specbench/tuning.py) · [完整对照设计](experiments/v2/tuning_design.json) |
| 如何核对候选实现 | [GPU 差分](specbench/check_align.py) · [真实路径核对](specbench/live_trace.py) · [纯 PyTorch 实现](specbench/portable.py) |
| 如何从记录重新算结果 | [启动证据](specbench/evidence_v2.py) · [分析](specbench/analyze_v2.py) · [离线复核](specbench/verify_v2.py) |

主协议见 [design.json](experiments/v2/design.json)。第一版的假设、上下文重排和结果分别保存在 [PLAN.md](PLAN.md)、[第一版报告](docs/REPORT.md)、[第一版网页](results/report.html)。两版使用不同工作负载，分别统计。

## 数据与测量范围

- 代码改名、表格、问答与评审任务随仓库提供。外部功能修改题来自 [CanItEdit](https://huggingface.co/datasets/nuprl/CanItEdit)，归档只包含任务编号、计数、时序、输出摘要与判定。[模型权重](specbench/fetch.py)和[公开题原文](scripts/public_cases.sh)需分别获取。
- 开环回放按 Microsoft [Azure LLM Inference Trace 2023 · Code](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) 的时间戳截取六段相对间隔并缩放，原始数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。[转换程序](specbench/arrivals.py)保留到达形状，请求内容来自本项目。
- 实验限于单张 NVIDIA GPU 上的贪心解码。昇腾和多卡性能仍需在对应硬件上验证。
