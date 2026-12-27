# 从 RTX 4070 迁移到另一种加速器

[项目入口](../README.md)　·　[张量版](../specbench/portable.py)　·　[一致性测试](../specbench/portable_check.py)　·　[实测记录](../results/v2/portable.json)

这个项目已经把候选生成和 vLLM 的批次、采样、KV 管理拆开。迁移时，先验证候选模块，再处理引擎集成。**目前只有 CPU 与 NVIDIA CUDA 的验证记录。昇腾上的算子可用性、端到端正确性和速度均待实机验证。**

## 候选模块的输入输出

记物理槽位数为 R，逻辑批次大小为 B，历史容量为 W，最大候选长度为 K。两个后端都接收同一套输入。

| 张量 | 形状与类型 | 约定 |
| --- | --- | --- |
| `tokens` | [R,W] · int32 | 物理槽位上的 token 历史。已提交部分是非负 ID，尾部可以有旧值 |
| `rows` | [B] · int32 | 逻辑请求映射到物理槽。负值表示填充行 |
| `lengths` | [R] · int32 | 每个槽位的已提交总长度，包含输入 |
| `prompts` | [R] · int32 | 输入长度，不能超过已提交总长度 |
| `sampled` | [B] · int32 | 当前批次各请求的新采样个数。零表示这一行不生成新提议 |
| `last_ids` | [R] · int64 | 最后一个采样 ID。未采样的有效行重复它，填充行输出全零 |
| `drafts` | [B,K] · int64 | 按逻辑请求输出。每个请求的下一个有效轮次会重新计算 |
| `actions` | [B] · int32 | 0 为历史匹配或未激活，1 为复制，2 为复制并替换一次 |

活跃行需要满足 `0 ≤ prompt < length ≤ W`，`1 ≤ W ≤ 8192`，`1 ≤ K ≤ 32`。这些是候选模块的设计范围。实测服务把最大上下文限制为 2048。输入槽位不要求按逻辑批次顺序排列。vLLM 的目标验证器仍负责决定可提交前缀。

## 为什么保留三个版本

- [标量版](../specbench/align_reference.py) 只需 Python。它是可读的比较基准，适合构造反例。
- [张量版](../specbench/portable.py) 使用 `index_select`、`gather`、滑动窗口、布尔掩码、归约和整数索引。计算包含所有候选分支，最终用掩码选择结果。它的 `forward` 不读取设备标量做 Python 分支。静态形状有助于逐项检查图中所需算子。
- [Triton 版](../specbench/alignment.py) 使用分块匹配、归约和预分配缓冲，减少中间张量和内核启动，在这台机器上接入实际 vLLM 服务。对齐内核的退出条件允许在缺少证据的行上较早停止。

静态图的 ATen 节点数不等于硬件 kernel 数。CPU 导出的图里也可能固化设备常量。跨设备时，应使用目标设备上的输入重新调用张量版并检查图，不要把 CPU 图的成功导出当作后端验收。[PyTorch 导出机制](https://docs.pytorch.org/docs/stable/export) 描述了图捕获边界。

## 在 CPU 和 CUDA 上复核

在 Ubuntu 中执行。标准 CPU 测试只依赖 PyTorch 和项目内归档，无需 vLLM、模型或分词器。CUDA Graph 的对照还依赖锁定版本的 vLLM 和 Triton。

```bash
source scripts/env.sh
python -m specbench.portable_check --devices cpu --out runs/portable-cpu.json
python -m specbench.portable_check --devices cpu cuda --out runs/portable-local.json
python -m specbench.portable_bench --out runs/portable-timing.json
```

每个后端跑相同的九组形状、两种改写开关，共 3,474 条构造样例。另从开发集普通解码记录恢复每个实际验证前缀。对每条输入比较全部候选 ID 和动作，随后复用相同分配，停用第一行并重写所有未提交位置。其他行的输出必须保持不变。额外的 CPU 图验证固定 B=4、W=2048、K=12，用不同的输入跑 32 组，同时记录 ATen 调用签名。

[CUDA Graph 计时](../results/v2/portable_bench.json) 比较两种实现对同一批输入的一次候选生成。每个图记录一次调用，预热后以 128 次回放为一组，交错次序并取 11 组的中位数。回放前后还要核对修改映射是否生效。计时包括回放开销，不包括目标模型或客户端耗时。B=1 固定为替换路径，B=4 与 B=16 控制动作构成，因此不适合由此推算线上请求平均成本。

## 拿到昇腾机器后怎么验收

**第一步，独立验算。** 按 [Ascend PyTorch 的依赖矩阵](https://github.com/Ascend/pytorch) 准备与机器匹配的驱动、CANN、PyTorch、TorchNPU 和 Python。使用独立环境，避免把本项目的 CUDA 锁文件装进 NPU 环境。在仓库根目录运行下列入口。

```bash
python -m specbench.portable_check --devices cpu npu --skip-export --out runs/npu-conformance.json
```

这个入口会显式请求 NPU。若设备不可用或算子不支持，会返回失败。请在设备分析工具中核实是否有算子回退到 CPU。候选相等只能证明数值行为，不能证明全部计算都留在 NPU。

**第二步，找代价最高的操作。** 优先检查 64 位索引、取余、滑窗视图、掩码归约和非连续行访问。记录 B=1、4、16 下的设备执行时间、主机间隙、同步点和临时内存。若替换为自定义融合算子，继续使用相同标量基准测试。比较的重点是一次完整的候选生成和一次完整的目标模型验证。

**第三步，对接实际服务。** [vLLM Ascend 的投机解码指南](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/speculative_decoding.html) 列出了原生 N-gram 及配置示例。先复现对应发行版可用的原生配置，再确认该版本的候选接口、采样长度、已提交历史和图捕获规则。逐一映射上表的字段。当前注册代码绑定 CUDA 实验所用的 vLLM 0.36.0 内部接口，不能推断在另一个后端可直接加载。

**第四步，重新测端到端。** 先验证独立普通解码。记录模型版本、精度、注意力后端和图模式。用未参与校准的任务做固定 K 的原生对照，检查真实候选、请求槽复用、完整输出序列与任务结果。再比较交叉轮换后的 TTFT、TPOT、达标吞吐和硬件计数器。不同设备的能耗口径要分别标注。

## 迁移评审中应当说明的边界

1. 可复用的是输入输出约定、标量算法、测试向量、压测协议和判分逻辑。
2. 要重新验证的是具体算子、图捕获、vLLM 接口、设备内存管理、注意力内核和性能。`NVML` 与 CUDA Graph 的测量代码需要后端适配。
3. 目前没有验证多卡张量并行、跨节点通信、混合模型路由或真实业务内容。单机测得的吞吐百分比不能直接换算成集群节卡比例。
