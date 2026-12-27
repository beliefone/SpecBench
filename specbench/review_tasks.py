"""Small independent review tasks on unmodified excerpts of this project.

Each case defines a natural-language issue, a minimal edit for a positive
control, and black-box regression tests. None of the patches or tests go to
the model. Tests are source strings for the isolated judge only.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass

from .workloads import FIXTURES

SOURCES = {
    "infer": "align_reference",
    "allocate": "allocation",
    "matched_effects": "analyze_v2",
    "peak_flight": "capacity_report",
    "compare": "diagnostic_report",
    "parse_gauges": "lifecycle",
    "qa_label": "score_v2",
    "difference": "capacity_run",
}
SNAPSHOT = FIXTURES / "review_sources.json"


@dataclass(frozen=True)
class Issue:
    instruction: str
    tests: str
    changes: tuple[tuple[str, str], ...]


def issue(request, tests, old, new, *more):
    return Issue(request, tests, ((old, new), *more))


def context():
    return json.loads(SNAPSHOT.read_text(encoding="utf8"))


def target(module, name):
    (node,) = [
        x
        for x in ast.parse(module).body
        if isinstance(x, ast.FunctionDef) and x.name == name
    ]
    return ast.get_source_segment(module, node)


def patch(code, issue):
    for old, new in issue.changes:
        if code.count(old) != 1:
            raise ValueError("Ambiguous review edit: " + old)
        code = code.replace(old, new)
    ast.parse(code)
    return code


def review_prompt(filename, name, source, request):
    return (
        "请根据文末的一条评审意见修改 Python 代码。只输出修改后的目标函数，从 def 开始。"
        "保留没有涉及的功能和格式。不要输出其他函数、解释或 Markdown 围栏。"
        f"\n\n模块节选（{filename}）\n\n{source}\n\n"
        f"目标函数为 {name}。评审意见如下。\n{request}"
    )


def instructions(name, source, issue):
    return review_prompt(SOURCES[name] + ".py", name, source, issue.instruction)


# Small, deterministic substitutes for dependencies in the source modules.
# These and the tests are loaded only by the isolated judge.
LIBRARY = """
import re
import math
from collections import defaultdict
GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
STAGES = ("queue", "prefill", "decode")
def common(x, y, k):
    for i, (a, b) in enumerate(zip(x[:k], y[:k])):
        if a != b:
            return i
    return min(len(x), len(y), k)

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def median(values):
    x = sorted(i for i in values if i is not None)
    n = len(x)
    return (x[(n-1)//2]+x[n//2])/2 if n else None

def survival(curve):
    result = []
    total = 1.0
    for v in curve:
        require(0 <= v <= 1, "probability")
        total *= v
        result.append(total)
    return result
"""

INFER = """
assert infer([1,2,3,4,5], [1,7,3,4,5]) == (1,(2,),(7,))
assert infer([3,4], [3,4]) == (2,(),())
assert infer([], [1]) == (0,(),())
"""
ALLOCATE = """
assert allocate([[1.0], [0.5]], [1,1], 1) == [1,0]
assert allocate([[1.0], [0.5]], [0,1], 0) == [0,0]
try:
    allocate([[1.0]], [1], -1)
except ValueError:
    pass
else:
    assert False
"""
MATCH = """
def pair(v, name="x", n=10):
    return dict(model=name, regime="mix", base="wide", tokens_change=v,
                throughput_delta=0, goodput_change=0, goodput_delta=0,
                timely_edits_s_change=0, same_e2e_change=0, same_correct_edit_e2e_change=0,
                identical=2, same_correct_edits=1, requests=n, new_correct=1, new_wrong=0)
result = matched_effects([pair(1),pair(-1),pair(0)])[0]
assert result["wins"] == 1 and result["rounds"] == 3
assert result["requests"] == 30 and result["tokens_change"] == 0
assert matched_effects([]) == []
"""
PEAK = """
def q(a,b,**kw):
    return dict(sent_ms=a, end_ms=b, **kw)
assert peak_flight([q(0,2), q(2,6)]) == 1
assert peak_flight([q(3,5), q(1,5), q(4,6)]) == 3
assert peak_flight([]) == 0
"""
COMPARE = """
def one(tag, duration, ok=True):
    return dict(output_key=tag, e2e=duration, passed=ok)
a = dict(tokens_s=8, goodput=4, edits=3)
b = dict(tokens_s=4, goodput=2, edits=2)
x = dict(z=one("p", 3), a=one("q", 1), y=one("s", 2))
y = dict(z=one("q", 1, False), a=one("p", 3), y=one("s", 4))
r = compare(a,b,x,y)
assert r["identical"] == 1 and r["same_e2e_change"] == -0.5
assert r["tokens_change"] == 1 and r["gained"] == 1 and r["lost"] == 0
"""
GAUGE = r"""
base = "vllm:num_requests_running 1\nvllm:num_requests_waiting 2\nvllm:kv_cache_usage_perc 0.25\n"
line = 'vllm:request_success_total{model_name="m x",finished_reason="abort"} 3\n'
assert parse_gauges(base + line)["finish_abort"] == 3
assert parse_gauges(base + base)["num_requests_waiting"] == 4
"""
LABEL = r"""
assert qa_label("  选项 C，原因是") == "C"
assert qa_label("B\nA") == "B"
assert qa_label("B/C") is None
assert qa_label("E3") is None
assert qa_label("") is None
"""
DIFF = """
q = "vllm:request_queue_time_seconds_"
c = "vllm:spec_decode_num_drafts_total"
counters, stages = difference({c:4, q+"count":1, q+"sum":1.5}, {c:7,q+"count":3,q+"sum":4.5})
assert counters[c] == 3
assert stages["queue"]["sum"] == 3 and stages["queue"]["count"] == 2
assert set(stages) == {"queue","prefill","decode"}
"""


def tasks():
    return {
        "infer": (
            issue(
                "替换证据最少需要连续三个匹配 token。只有两个时一律退回空替换。同步修正文档。",
                INFER
                + """
assert infer([1,2,3,4], [1,8,3,4]) == (1,(),())
""",
                "after >= 2",
                "after >= 3",
                ("two tokens", "three tokens"),
            ),
            issue(
                "增加对纯删除的支持。旧片段仍为 1 到 4 个 token，新片段允许长度为零。保留原来的候选排序。",
                INFER
                + """
assert infer([1,2,3,4,5], [1,3,4,5]) == (1,(2,),())
assert infer([1,2,4,9], [4,9]) == (0,(1,2),())
""",
                "b in range(1, 5)",
                "b in range(0, 5)",
            ),
            issue(
                "支持纯插入。旧片段可以为空，新片段长度仍为 1 到 4。匹配证据要求不变。",
                INFER
                + """
assert infer([1,3,4,5], [1,2,3,4,5]) == (1,(),(2,))
assert infer([4,9], [1,2,4,9]) == (0,(),(1,2))
""",
                "a in range(1, 5)",
                "a in range(0, 5)",
            ),
            issue(
                "只允许新旧片段长度相差至多一个 token。排除不满足条件的候选后，再按原规则选最优替换。",
                INFER
                + """
assert infer([1,2,3,4,8,9], [1,7,8,9]) == (1,(),())
assert infer([1,2,3,8,9], [1,7,8,9]) == (1,(2,3),(7,))
""",
                "after >= 2",
                "after >= 2 and abs(a - b) <= 1",
            ),
        ),
        "allocate": (
            issue(
                "不同请求的分数相同时，优先选择行号更大的请求。同行仍须按位置从前到后选择。",
                ALLOCATE
                + """
assert allocate([[1,1],[1,1]], [2,2], 2) == [0,2]
assert allocate([[1,0.5],[1,1]], [2,2], 3) == [1,2]
""",
                "sorted(ranked)",
                "sorted(ranked, key=lambda x: (x[0], -x[1], x[2]))",
            ),
            issue(
                "预算超过所有容量之和时自动截到总容量。负预算、非法的行容量以及行数不一致仍应抛出 ValueError。",
                ALLOCATE
                + """
assert allocate([[1,1],[1]], [1,1], 20) == [1,1]
assert allocate([], [], 7) == []
try:
    allocate([[1]], [2], 3)
except ValueError:
    pass
else:
    assert False
""",
                "    require(\n",
                "    budget = min(budget, sum(caps))\n    require(\n",
            ),
            issue(
                "预算足够覆盖所有非空行时先为每个非空行保留第一个位置，然后把剩余名额按原分数分配。预算不足以覆盖时沿用原逻辑。",
                ALLOCATE
                + """
assert allocate([[1,1,1],[0.1,0.1]], [3,2], 2) == [1,1]
assert allocate([[1,1,1],[0.1,0.1],[1]], [3,2,0], 3) == [2,1,0]
""",
                "for _, i, j in sorted(ranked)",
                "ensure = budget >= sum(c > 0 for c in caps)\n    for _, i, j in sorted(ranked, key=lambda x: (ensure and x[2] > 0, x))",
            ),
            issue(
                "添加可选参数 return_remaining，默认为 False。开启后返回二元组，分别是原分配列表和每行未分配的容量列表。",
                ALLOCATE
                + """
assert allocate([[1,1],[0.5]], [2,1], 1, return_remaining=True) == ([1,0],[1,1])
assert allocate([], [], 0, True) == ([],[])
""",
                "caps, budget):",
                "caps, budget, return_remaining=False):",
                (
                    "    return take",
                    "    if return_remaining:\n        return take, [a-b for a,b in zip(caps,take)]\n    return take",
                ),
            ),
        ),
        "matched_effects": (
            issue(
                "在每个汇总结果里加入 losses 和 ties，分别统计吞吐变化严格小于零、恰好为零的轮次数。",
                MATCH
                + """
assert result["losses"] == 1 and result["ties"] == 1
r = matched_effects([pair(-1),pair(-0.5)])[0]
assert r["losses"] == 2 and r["ties"] == 0
""",
                "rounds=len(grp),",
                "rounds=len(grp),\n            losses=sum(x < 0 for x in changes),\n            ties=sum(x == 0 for x in changes),",
            ),
            issue(
                "按 regime 和 base 合并不同模型，返回的每个汇总行仍应包含 model 字段，统一填字符串 all。不要改动原始输入。",
                MATCH
                + """
pairs = [pair(1,"x"), pair(0,"y"), dict(pair(1),base="z")]
rows = matched_effects(pairs)
assert len(rows)==2 and rows[0]["model"]=="all"
assert rows[0]["requests"]==20 and rows[1]["model"]=="all"
assert pairs[0]["model"]=="x"
""",
                'keys = ("model", "regime", "base")',
                'keys = ("regime", "base")',
                (
                    "row = dict(zip(keys, key))",
                    'row = dict(zip(keys, key), model="all")',
                ),
            ),
            issue(
                "某些基线没有吞吐变化值。在分组前忽略 tokens_change 为 None 或没有此字段的记录。不要跳过零值。",
                MATCH
                + """
p = pair(0)
del p["tokens_change"]
assert matched_effects([p, pair(None)]) == []
assert matched_effects([p, pair(None),pair(0)])[0]["requests"] == 10
""",
                "    for r in pairs:",
                '    for r in pairs:\n        if r.get("tokens_change") is None:\n            continue',
            ),
            issue(
                "添加 win_requests 字段，值为本组吞吐严格提升的那些轮次的 requests 之和。已有字段保留。",
                MATCH
                + """
assert matched_effects([pair(1,n=3),pair(0,n=4),pair(2,n=9)])[0]["win_requests"] == 12
assert matched_effects([pair(-1)])[0]["win_requests"] == 0
""",
                "rounds=len(grp),",
                'rounds=len(grp),\n            win_requests=sum(r["requests"] for r in grp if r["tokens_change"] > 0),',
            ),
        ),
        "peak_flight": (
            issue(
                "若结束时刻早于发送时刻，明确抛出 ValueError。相等仍然合法。",
                PEAK
                + """
try:
    peak_flight([q(2,1)])
except ValueError:
    pass
else:
    assert False
assert peak_flight([q(1,1),q(2,3)]) == 1
""",
                "    events =",
                '    require(all(x["sent_ms"] <= x["end_ms"] for x in queries), "Bad interval")\n    events =',
            ),
            issue(
                "允许调用者传入只能迭代一次的生成器，也要按原规则得到正确的并发峰值。",
                PEAK
                + """
assert peak_flight(q(i,i+2) for i in range(5)) == 2
assert peak_flight(iter([q(1,2)])) == 1
""",
                "    events =",
                "    queries = list(queries)\n    events =",
            ),
            issue(
                "增加两个可选参数 start_key 和 end_key，用来指定起止时间的字段名。默认行为保持不变。",
                PEAK
                + """
assert peak_flight([dict(a=1,b=3),dict(a=2,b=4)], start_key="a", end_key="b") == 2
assert peak_flight([q(0,2,at=1)], start_key="at") == 1
""",
                "peak_flight(queries):",
                'peak_flight(queries, start_key="sent_ms", end_key="end_ms"):',
                ('q["sent_ms"]', "q[start_key]"),
                ('q["end_ms"]', "q[end_key]"),
            ),
            issue(
                "增加参数 ignore_errors，默认为 False。开启时排除 error 字段非空的请求。没有该字段的请求照常参与统计。",
                PEAK
                + """
rows=[q(0,4,error="timeout"),q(1,3),q(2,5,error="")]
assert peak_flight(rows)==3 and peak_flight(rows, ignore_errors=True)==2
assert peak_flight(rows[:1],True)==0
""",
                "peak_flight(queries):",
                "peak_flight(queries, ignore_errors=False):\n    if ignore_errors:\n        queries = [q for q in queries if not q.get('error')]",
            ),
        ),
        "compare": (
            issue(
                "基准 tokens_s 为零时，tokens_change 返回 None。其他字段仍需计算。",
                COMPARE
                + """
t=compare(a,dict(b,tokens_s=0),x,y)
assert t["tokens_change"] is None and t["goodput_change"]==1
""",
                'b["tokens_s"] - 1,',
                'b["tokens_s"] - 1 if b["tokens_s"] else None,',
            ),
            issue(
                "额外返回 changed_ids 字段，值为两侧 output_key 不同的请求键按升序排列后的列表。",
                COMPARE
                + """
assert r["changed_ids"] == ["a","z"]
assert compare(a,b,x,x)["changed_ids"] == []
""",
                "identical=len(same),",
                "identical=len(same),\n        changed_ids=sorted(set(x)-set(same)),",
            ),
            issue(
                "统计相同输出的端到端变化时，跳过基准侧 e2e 为零的样本。identical 总数仍要包含这些请求，完全没有可用时延时变化值为 None。",
                COMPARE
                + """
x["a"]=one("p", 1)
y["a"]=one("p", 0)
t=compare(a,b,x,y)
assert t["identical"]==2 and t["same_e2e_change"]==-0.5
y["y"]=one("s",0)
assert compare(a,b,x,y)["same_e2e_change"] is None
""",
                "for k in same)",
                'for k in same if y[k]["e2e"] != 0)',
            ),
            issue(
                "额外返回 common_pass，表示两侧都通过判分的请求数。无需比较输出文本。",
                COMPARE
                + """
assert r["common_pass"]==2
assert compare(a,b,x,x)["common_pass"]==3
""",
                "identical=len(same),",
                'identical=len(same),\n        common_pass=sum(x[k]["passed"] and y[k]["passed"] for k in x),',
            ),
        ),
        "parse_gauges": (
            issue(
                "忽略值为 NaN、正负无穷的样本。有效值照常聚合，必需指标的检查仍然保留。可以在函数内导入 math。",
                GAUGE
                + r"""
dirty = base + "vllm:num_requests_waiting NaN\nvllm:num_requests_running +Inf\nvllm:kv_cache_usage_perc -Inf\n"
assert parse_gauges(dirty)==parse_gauges(base)
""",
                "values[key] = values.get(key, 0.0) + float(line.split()[-1])",
                "import math\n            value = float(line.split()[-1])\n            if math.isfinite(value):\n                values[key] = values.get(key, 0.0) + value",
            ),
            issue(
                "支持每行指标前有空格或者制表符的文本，包括带标签的指标。允许混有空行。",
                GAUGE
                + r"""
assert parse_gauges("\n"+"\n".join(" \t"+s for s in (base+line).splitlines()))==parse_gauges(base+line)
""",
                "for line in text.splitlines():",
                "for line in text.splitlines():\n        line = line.lstrip()",
            ),
            issue(
                "采集器可能没有暴露全部 GAUGES。缺少的必需字段补 0.0，不要再为缺项抛出异常。",
                GAUGE
                + """
assert parse_gauges("") == {key:0.0 for key in GAUGES}
assert parse_gauges(line)["num_requests_running"]==0
""",
                'require(all(k in values for k in GAUGES), "Missing scheduler metrics")',
                "for key in GAUGES:\n        values.setdefault(key, 0.0)",
            ),
            issue(
                "兼容样本值之后可选的毫秒时间戳。带有标签的行可能在标签内容里包含空格。从指标名或闭合花括号后提取第一个数值。",
                GAUGE
                + r"""
r = parse_gauges(base+"vllm:num_requests_running 2 1700000000000\n"+line.strip()+" 1700000000001\n")
assert r["finish_abort"]==3 and r["num_requests_running"]==3
""",
                "float(line.split()[-1])",
                'float(line.rsplit("}",1)[1].split()[0] if "}" in line else line.split()[1])',
            ),
        ),
        "qa_label": (
            issue(
                "允许答案用小写字母 a 到 e，返回值统一为大写字母。同时更新多选拒绝规则，不能把 a、b 当成单选。",
                LABEL
                + """
assert qa_label("选项 a。")=="A" and qa_label("e")=="E"
assert qa_label("a、b") is None and qa_label("C和d") is None
""",
                'line = text.strip().split("\\n", 1)[0].strip()',
                'line = text.strip().split("\\n", 1)[0].strip().upper()',
            ),
            issue(
                "答案里单个字母允许用 Markdown 双星号加粗，例如 **B** 或选项 **C**。加粗后的多选仍要拒绝。",
                LABEL
                + """
assert qa_label("**A**")=="A" and qa_label("选项 **C**，理由")=="C"
assert qa_label("**B**/**D**") is None
""",
                'line = text.strip().split("\\n", 1)[0].strip()',
                'line = re.sub(r"\\*\\*([A-E])\\*\\*", r"\\1", text.strip().split("\\n", 1)[0].strip())',
            ),
            issue(
                "把允许的选项范围扩展到 A 到 F，多选识别也要包含 F，G 仍不合法。",
                LABEL
                + """
assert qa_label("F")=="F" and qa_label("选项 F。")=="F"
assert qa_label("A与F") is None and qa_label("G") is None
""",
                "([A-E])",
                "([A-F])",
                ("?[A-E]", "?[A-F]"),
            ),
            issue(
                "多选拒绝规则还要识别英文小写 or 分隔的两个选项，例如 A or B。不要误伤 A orange。",
                LABEL
                + """
assert qa_label("A or B") is None and qa_label("选项 B or C") is None
assert qa_label("A orange")=="A"
""",
                "[、,，/和或与]",
                r"(?:[、,，/和或与]|\bor\b)",
            ),
        ),
        "difference": (
            issue(
                "在各阶段的结果里增加 mean，表示增量 sum 除以增量 count。缺少任一字段或增量 count 为零时，mean 填 None。",
                DIFF
                + """
assert stages["queue"]["mean"]==1.5 and stages["decode"]["mean"] is None
assert difference({}, {q+"count":0,q+"sum":2})[1]["queue"]["mean"] is None
""",
                "    return counts, stages",
                '    for data in stages.values():\n        data["mean"] = data["sum"] / data["count"] if data["count"] and data["sum"] is not None else None\n    return counts, stages',
            ),
            issue(
                "某阶段缺少 count 或 sum 时用 0 作为缺失值。其他可用指标继续计算实际增量。",
                DIFF
                + """
assert stages["decode"]=={"count":0,"sum":0}
assert difference({}, {q+"count":1})[1]["queue"]=={"count":1,"sum":0}
""",
                'time_seconds_{k}")',
                'time_seconds_{k}", 0)',
            ),
            issue(
                "把以 vllm:prefix_cache_ 开头的指标也收进返回的 counts，并使用前后差值。其他无关指标仍应排除。",
                DIFF
                + """
p="vllm:prefix_cache_hits_total"
assert difference({p:3},{p:9,"other":7})[0]=={p:6}
""",
                'k.startswith("vllm:spec_decode_")',
                'k.startswith(("vllm:spec_decode_", "vllm:prefix_cache_"))',
            ),
            issue(
                "采集期间计数器可能重置。若一个指标的当前值小于上次值，该指标的本次增量直接取当前值。对阶段指标也使用相同规则。",
                DIFF
                + """
counters, stages = difference({c:20, q+"sum":10, q+"count":4}, {c:2,q+"sum":4,q+"count":5})
assert counters[c]==2 and stages["queue"]["sum"]==4 and stages["queue"]["count"]==1
""",
                "v - before.get(k, 0)",
                "v - before.get(k, 0) if v >= before.get(k, 0) else v",
            ),
        ),
    }


def examples():
    snippets = context()
    by_target = tasks()
    if set(snippets) != set(SOURCES) or set(by_target) != set(SOURCES):
        raise ValueError("Incomplete review sources")
    for name, file in SOURCES.items():
        doc = snippets[name]
        if doc["module"] != file or len(by_target[name]) != 4:
            raise ValueError("Changed review tasks: " + name)
        body = doc["source"]
        code = target(body, name)
        for i, req in enumerate(by_target[name], 1):
            row = dict(
                id=f"review-{name}-{i}",
                source=file,
                function=name,
                workload="code",
                text=instructions(name, body, req),
            )
            yield row, req, code
