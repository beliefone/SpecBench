# SpecBench · vLLM 投机解码的候选重排与服务评测

这是保留的第一版实验。[最新项目入口](README.md)包含后续的算法与服务验证。

在同一个推理服务里，代码改写和问答对投机解码的收益有多大差别？如果多个历史片段都能续写当前文本，能否借助前文选得更准？这个项目在一张 RTX 4070 上跑了真实的 vLLM 服务，用自定义 Triton 提议器和原版路径做对照。

**[直接看交互报告](results/report.html)**　·　[从零读代码](docs/LEARN.md)　·　[实验报告与失败分析](docs/REPORT.md)　·　[各轮数据](results/per_run.csv)　·　[最初的计划](PLAN.md)

## 先看结论

Qwen3-1.7B，代码与中文问答各半，固定并发 4。每种方法 3 轮，每轮 32 条。吞吐与达标吞吐均为各轮中位数。

| 路径 | 输出 token/s | 候选接受率 | 达标请求/s |
| --- | ---: | ---: | ---: |
| 普通解码 | 365.5 | — | 3.81 |
| vLLM N-gram 最短匹配 2 | 611.6 | 25.5% | 7.15 |
| vLLM N-gram 最短匹配 1 | 660.8 | 31.7% | 8.76 |
| 自定义上下文重排 | **672.7** | **33.2%** | 8.29 |
| vLLM Suffix | 658.9 | 31.7% | **9.19** |

**工程建议是先试原版 min=1，同时对照 Suffix。** 如果以突发流量的达标吞吐为目标，原版 min=1 在主模型上取得 7.66 请求/s，插件为 7.15。插件相比 min=2 吞吐提高 10.0%，但相比同为 min=1 的原版只提高 1.8%，复测有退化。不能把放宽匹配条件带来的性能变化全部归给重排。

122 批主实验及复测共 3,408 条正式请求，HTTP 错误为零。另有诊断批次，不混入对照。测试用的是生成的短代码和问答模板，结果仅覆盖单机、单卡、指定模型及负载，不代表昇腾或生产环境。

## 如何离线复核

直接双击 `results/report.html` 即可离线查看。要运行代码，在项目目录的 PowerShell 输入 `wsl -d Ubuntu`，然后在 Ubuntu 里执行下面的命令。首次运行请先确保 Ubuntu 环境中有 Python 3.12 或以上。

```bash
source scripts/env.sh
python -m specbench.walkthrough --task edit --steps 6
python -m unittest discover -s tests -v
python -m specbench.verify
```

以上步骤无需 GPU。`walkthrough` 会回放一条真实请求，`verify` 会重新汇总已有记录，并检查样本顺序、时间戳、文件指纹、插件启用状态、投机计数器与内核轨迹。单独运行 `python -m specbench.dashboard` 可重新生成离线报告。Windows 下若没有 Python，使用上面的 WSL 环境即可。

### 最小 GPU 演示

先关闭其他显存占用高的任务。一条命令会依次启动两个仅本机可访问的服务，完成预热、流式请求与关闭。第一次需要等待编译。

```bash
python -m specbench.check_gpu
python -m specbench.run runs/demo --modes unigram4 patched4 --groups M6 \
  --split holdout --count 8 --warmup 4 --repeats 1
python -m specbench.results runs/demo
```

再次运行将跳过已保存且兼容的批次。想重新测时把 `runs/demo` 换成新目录。运行 `bash scripts/serve.sh 1.7B patched 4 18547` 可以单独观察服务日志。找到 `SPECBENCH_ACTIVE context_ngram` 后即可向 `http://127.0.0.1:18547/v1/completions` 发请求，模型名为 `specbench`。用 Ctrl+C 停止服务。把 `patched` 改成 `unigram` 或 `off` 即可关闭自定义方法。

### 在新机器上复现

需要支持当前 CUDA 构建的 NVIDIA 驱动、可用的 Linux x86_64 或 WSL2、python3、curl 和足够存储空间。实测环境见 [environment.json](results/environment.json)。项目不携带模型权重。

```bash
bash scripts/setup.sh 1.7B
source scripts/env.sh
python -m specbench.fetch 0.6B --workers 2
bash scripts/reproduce.sh replica01
```

`setup.sh` 在 `~/.local/share/specbench` 建立独立 Python 3.12 环境，使用 [依赖锁](requirements.lock) 和可编辑安装注册插件，权重按固定版本分块下载并校验 SHA-256。已有文件可以复用。完整实验写入 `runs/replica01/results`，包含复测及单独的 profiler 采样。中断后可用同名继续，改动模型、脚本或参数后请换新名称。完整脚本在同一环境重启服务，随附复测还额外换过独立 Python 环境。原始 GPU 运行应串行执行。

## 代码导航

| 想查的内容 | 文件 |
| --- | --- |
| 一次匹配如何选候选、如何模拟接受和拒绝 | [reference.py](specbench/reference.py) |
| 插件注册、参数限制、分块和归约 | [plugin.py](specbench/plugin.py) · [config.py](specbench/config.py) · [gpu.py](specbench/gpu.py) |
| 流式接口、负载、计时和指标 | [client.py](specbench/client.py) · [stats.py](specbench/stats.py) · [run.py](specbench/run.py) |
| 留出集对照、逐条质量与首处分歧 | [evaluate.py](specbench/evaluate.py) · [quality.py](specbench/quality.py) · [audit.py](specbench/audit.py) |
| 随机差分、内核基准、时序诊断 | [check_gpu.py](specbench/check_gpu.py) · [micro.py](specbench/micro.py) · [diagnose.py](specbench/diagnose.py) |
| 不装 vLLM 也能做的数据分析 | [analyze.py](specbench/analyze.py) · [verify.py](specbench/verify.py) · [dashboard.py](specbench/dashboard.py) |

插件依赖 vLLM 0.36.0 的实验性接口。原包源码保持不变，只有启动脚本选择 `patched` 时才注册自定义方法。换版本需要重新检查接口和运行差分测试。
