# 从一条请求开始学推理系统

你可以先用一个下午走完前三节，再用两三天读懂 Triton 和压测。最终目标是能亲自复现一组结果，改一处代码，解释它为什么可能退化。

## 第一次动手只需要 CPU

在 Windows 的项目文件夹打开 PowerShell，输入 `wsl -d Ubuntu`。进入 Ubuntu 后在项目根目录运行下面三行。

```bash
source scripts/env.sh
python -m specbench.walkthrough --task edit --index 0 --steps 6
python -m specbench.walkthrough --task qa --index 0 --steps 6
```

第一条样本是把两个函数内的局部变量 `sales` 改为 `daily_sales`。普通解码实测输入 388 tokens，输出 83 tokens，首个 token 用了 38.4 ms，总耗时 720.0 ms。脚本接下来把这 83 个 token 固定住，重新演算不同提议器会怎么猜。可以不加载模型。

| 第一条样本 | 原版最短匹配 2 | 原版最短匹配 1 | 重排 |
| --- | ---: | ---: | ---: |
| 代码的回放步数 | 27 | 24 | 23 |
| 问答的回放步数 | 63 | 56 | 55 |

先观察一遍“补位”和“接受”两列。有效候选有 4 个，也有可能第一个就猜错。即使回放步数少了 4 步，也不能直接说线上减少了对应比例的时间。

## 用熟悉的字符串算法理解提议

先看 [reference.py](../specbench/reference.py) 里的 `propose`、`context_draft`，再看 [小例子](../tests/test_opt.py)。暂时跳过所有框架代码。

假设历史是 `[1,2,9,1,2,8,1,2]`。末尾是 `[1,2]`，早先出现过两次。原版优先挑最长精确后缀，再选靠后的那一次。K=4 时，它会提出 `[8,1,2,2]`。前三个来自已提交历史，最后的 2 是补位。

再运行下例。末尾 `[1,2]` 仍匹配两次。第一次附近有相似的 `8,7,6,5,4`，第二次离当前位置更近。重排与原版会作出不同选择。

```bash
python - <<'PY'
from specbench.reference import propose
ids = [8,7,6,5,4,3,1,2,90,11,12,13,14,15,16,1,2,80,8,7,6,5,4,9,1,2]
for policy in ("unigram", "context"):
    print(policy, propose(ids, policy=policy))
PY
```

原版第一个候选是 80，重排选了 90。把倒数第三个数 9 改成 16 再试。第二次匹配长度会变成 3，精确匹配优先级更高，所以两者都选 80。

**练习**　先独立写一个朴素实现，枚举历史结束位置。用元组 `(精确后缀长度, 上下文得分, 历史位置)` 比大小。想清楚为什么不能把末尾本身当作历史候选，为什么允许重叠，以及空历史和正在预填充的行由谁处理。

## 目标模型怎样纠正错误

把下面这轮计算写在纸上。候选是 `[8,1,2,2]`，沿草稿路径算出的目标模型贪心结果为 `[8,1,7,4,6]`。前两个可以接受，第三个位置发生分歧。应提交 `[8,1,7]`。后面的 4 和 6 依赖已经错误的上下文，不能继续用。全接受时目标模型还能额外给出一个 token，若先遇到 EOS 或长度上限就提前结束。

```bash
python - <<'PY'
from specbench.reference import verify_greedy
print(verify_greedy([8,1,2,2], [8,1,7,4,6]))
print(verify_greedy([8,1,2,2], [8,1,2,2,6]))
PY
python -m unittest discover -s tests -v
```

再沿真实调用路径阅读源码。先在 [client.py](../specbench/client.py) 看请求体与流式返回，再顺着下面的顺序查 vLLM 0.36.0。

1. [调度器](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py) 决定本轮能处理哪些请求、哪些 token。预填充处理输入，解码利用先前建立的键值缓存。
2. [GPU 执行器](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/model_runner.py) 组织当前批次、目标模型前向和采样。查找 `num_rejected`、`last_sampled`、`propose`。
3. [验证与采样](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py) 决定接受多少。要区分计算过的候选和已提交历史。拒绝的后缀不能进入下一轮有效上下文。本项目把 KV 状态交给 vLLM 处理。
4. [插件](../specbench/plugin.py) 注册 `context_ngram`，[配置](../specbench/config.py) 指定提议器类，[内核入口](../specbench/gpu.py) 根据实际提交的历史准备下一轮候选。行号会随请求完成和新请求进入而变化，因此要先查 `idx_mapping`。

## 把标量参考映射到 GPU

读 `_context_kernel` 的时候，只跟踪一个请求、一块里的一个 j。j 是一次候选匹配的最后位置。j+1 必须已经在历史中，因此 j < size-1。每个位置向前比较 8 个 token。`exact` 只有连续匹配时才增长，`near`、`head`、`left`、`right` 用来打破平局。

这里可以用竞赛里的字典序比较理解打分。已知 j < W、上下文得分最多 8，`(16*n+c)*W+j` 能把三项压成一个整数。先在 256 个位置上取最大，再对各块结果取最大。对赢家取余得到 j，向后复制草稿。无效行、越界访存都需要单独处理。

```bash
python -m specbench.check_gpu
mkdir -p runs
python -m specbench.micro > runs/my-micro.json
```

微基准只测局部匹配。服务中更昂贵的环节是模型前向。尝试解释为什么把 5.73 µs 优化成 2.35 µs，不能解释整个请求快几十毫秒。查阅 [实测报告第二节](REPORT.md)。

## 亲自跑一轮服务对照

```bash
python -m specbench.run runs/my-first-run --modes off ngram4 unigram4 patched4 \
  --groups M4 M6 --count 8 --warmup 4 --repeats 1 --split holdout
python -m specbench.results runs/my-first-run
```

一次 8 条只能用来熟悉流程。完成后打开 [交互报告](../results/report.html)，把对照依次切为普通解码、N-gram K=4、N-gram min=1。比较吞吐增幅变化，再把流量切换成突发。最后看 0.6B 上是否还是同一结论。

**检验自己是否真的理解**

- 为什么 min=1 是关键对照？在相同最短匹配下，才能更好地隔离重排带来的变化。
- 为什么吞吐上去了，达标请求却更少？总 token 数忽略了每个请求的尾部时延。少数请求跨过 10 ms 门槛就可能改变排名。
- 为什么拒绝采样单测全过，真实贪心输出仍能不同？单测给的是固定 logits。真实前向的执行路径可能改变 logits，需要从首处分歧的共享前缀继续排查。
- 一个流式数据块为何能含 38 个 token？K=4 的单步最多提交 5 个。客户端看到的块可能聚合多个步骤，不能直接推算每个 token 的 GPU 耗时。
- 为什么更强的硬件也有研究价值？推理系统需要在时延目标下完成更多请求。候选质量、批次形状、带宽、计算利用率和服务排队共同决定收益。绝对速度与瓶颈占比都要换硬件实测。

## 迁移到其他推理后端

这个项目覆盖推理服务、算子和性能分析。它没有训练侧并行、集合通信或真实 NPU 运行记录。

如果换到昇腾，先读 [vLLM Ascend 投机解码文档](https://docs.vllm.ai/projects/ascend/zh-cn/latest/user_guide/feature_guide/speculative_decoding.html)，核对目标版本、支持的提议器与执行器。可以复用固定输入、标量参考、验收标准、压测客户端和差分思路。需要重新验证设备实现、张量布局、访存、图捕获、计时工具与不同并发的实际收益。切勿将 CUDA 实测数字当作 NPU 性能。

### 复核顺序

1. 打开报告，展示同一个插件对两个基线的差距为何不同。
2. 用 `walkthrough` 演示一条代码请求，手算一次拒绝和一次全接受。
3. 打开 `gpu.py` 解释行映射、掩码和两阶段归约。展示 GPU 差分测试与内核时间。
4. 展示换序复测的 513.1 token/s 和对应停顿。说明证据能够排除什么、还有哪些未知。
5. 现场把自己提出的新策略先放到回放里测，预先写下预期，再看数据。保留失败记录。
