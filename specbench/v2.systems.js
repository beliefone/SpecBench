function tuningBlock() {
  const labels = {
    wide: "N-gram 1–10",
    suffix: "Suffix · 单请求",
    corpus: "Suffix · 共享历史",
    align: "对齐改写",
  };
  const phase = state.tunePhase;
  const rows = data.tuning_summary.filter((x) => x.phase === phase);
  const grid = data.tuning_summary.filter((x) => x.phase === "grid" && x.family !== "off");
  const widths = [...new Set(grid.map((x) => x.k))].sort((a, b) => a - b);
  const fields = Object.keys(labels);
  const ordered = fields.map((f) => rows.find((x) => x.family === f));
  const native = rows.find((x) => x.best_native);
  const ours = rows.find((x) => x.family === "align");
  const pairs = data.tuning_pairs.filter((x) => x.phase === phase);
  const primary = pairs.filter((x) => x.best_native);
  const change = median(primary.map((x) => x.tokens_change));
  const wins = primary.filter((x) => x.tokens_change > 0).length;
  const mode = phase === "first";
  const refLabel = labels[native.family];
  $("tuned").innerHTML = `
  ${head("各方法单独调 K 后，结论会变吗？", tabs("tunePhase", { first: "首次处理", repeat: "相同请求再发一次" }, phase))}
  <p class="subtle">独立复测 · 1.7B 混合负载 · 并发 4 · 开启批次不变模式 · 关闭 KV 前缀缓存。各方法先用开发集选 K，保留原主实验。</p>
  ${note(`${mode ? "首次处理 64 条混合请求" : "同一服务再处理完全相同的 64 条请求"}时，对齐改写（K=${ours.k}）相对开发集最快的原生方案 ${refLabel}（K=${native.k}），配对吞吐变化 ${pct(change)}，领先 ${wins} / ${primary.length} 轮。`, change < 0)}
  ${table(
    [
      "验证方式",
      "所选 K",
      "输出 token/s",
      "对齐改写相对该行",
      "每步接受",
      "达标率",
      "P95 首 token",
      "J / 请求",
      "与普通解码一致",
    ],
    ordered.map((x) => [
      labels[x.family] + (x.best_native ? " " + tag("开发集原生最优") : ""),
      x.k,
      fmt(x.tokens_s),
      x === ours
        ? "—"
        : pct(median(pairs.filter((y) => y.base === x.mode).map((y) => y.tokens_change))),
      fmt(x.accepted_per_step, 2),
      pc(x.attained),
      fmt(x.ttft_p95) + " ms",
      fmt(x.joules_per_request, 2),
      `${x.same_plain} / ${x.requests}`,
    ]),
    ordered.map((x) => (x === ours ? "hi" : x.best_native ? "ref" : "")),
  )}
  <p class="hint">${mode ? "每轮为所选配置启动新服务，先用 8 条无关输入预热。共享历史的 Suffix 可以使用同一服务内已完成的输出。" : "首次请求全部完成后，再做相同预热，随后原样重发。这里专门测历史复用效果，不能据此推算线上重复率。"} 每步接受数由接受总数除以提议次数。延迟、吞吐和板卡能耗取四轮中位数，达标门槛为 150 / 10 ms。</p>
  <details><summary>查看全部 24 个开发集配置与选型依据</summary>
    ${table(
      ["开发集 token/s", ...widths.map((k) => "K=" + k)],
      fields.map((f) => [
        labels[f],
        ...widths.map((k) => {
          const v = grid.find((x) => x.family === f && x.k === k);
          return v.selected ? `<b class="pos">${fmt(v.tokens_s)} ✓</b>` : fmt(v.tokens_s);
        }),
      ]),
    )}
    <p class="hint">每个设置重启 3 轮，每轮 32 条开发请求。按各自吞吐中位数选 K，相同取较小值。Suffix 的共享历史容量为 1,048,576 个 token。这些请求都属于同一实验。<a href="tuning_runs.csv">逐轮数据 ↗</a>　<a href="tuning_pairs.csv">配对变化 ↗</a></p>
  </details>`;
  buttons("tunePhase", (v) => {
    state.tunePhase = v;
    tuningBlock();
  });
}

function invariantBlock() {
  const checks = data["strict/sequence_checks"];
  const groups = [
    ["1.7B", "mix", "1.7B · 混合"],
    ["4B-Instruct-2507", "mix", "4B · 混合"],
    ["4B-Instruct-2507", "public", "4B · 功能修改"],
  ];
  const rows = groups.map(([model, task, label]) => {
    const subset = checks.filter((t) => t.model === model && t.workload === task);
    const eq = (m) => {
      const rs = subset.filter((t) => t.mode === m);
      return `${sum(rs, "same_plain")} / ${sum(rs, "requests")}`;
    };
    const prop = task === "public" ? "strict/public_" : "strict/";
    const effects = data[prop + "effects"].filter((t) => t.model === model || task === "public");
    const change = (m) => pct(effects.find((t) => t.base === m).tokens_change);
    const results = data[prop + "summary"].find(
      (t) => t.mode === "align-12" && (task === "public" || t.model === model),
    );
    return [
      label,
      eq("wide-12"),
      eq("suffix-12"),
      eq("align-12"),
      fmt(results.tokens_s),
      change("wide-12"),
      change("suffix-12"),
    ];
  });
  const repeats = checks.filter((t) => t.repeat > 0);
  return `<section class="panel">
    ${head("保持相同输出时，加速还在吗？", '<a href="strict/sequence_checks.csv" class="mini">序列核对 ↗</a>')}
    <p class="subtle">启用批次不变模式，各方法独立重启三轮。前三列统计与同设置下普通贪心解码逐 token 完全相同的次数，右侧比较同轮吞吐。</p>
    ${table(["任务", "N-gram 相同", "Suffix 相同", "对齐改写相同", "对齐 token/s", "相对 N-gram", "相对 Suffix"], rows)}
    <p class="hint">共 ${fmt(sum(checks, "same_plain"), 0)} / ${fmt(sum(checks, "requests"), 0)} 次与普通解码一致。第二、三轮与同方法第一轮比较，一致 ${fmt(sum(repeats, "same_first"), 0)} / ${fmt(sum(repeats, "requests"), 0)} 次。相同问题跨轮重复，不计作独立题目。</p>
  </section>`;
}

function portableBlock() {
  const graph = data.portable.export_cpu;
  const micro = data.portable_bench;
  const total = (d) => Object.values(d).reduce((a, b) => a + b, 0);
  const counts = (device) => total(device.random) + total(device.development);
  return `<section class="panel">
    ${head("同一算法，用纯张量实现会怎样？", '<a class="mini" href="portable.json">导出算子清单 ↗</a>')}
    <p class="subtle">CPU 和 CUDA 分别对照标量答案核验 ${fmt(counts(data.portable.devices.cpu), 0)} 和 ${fmt(counts(data.portable.devices.cuda), 0)} 个样例。另对 CPU 导出图运行 ${total(graph.prefixes)} 个前缀，涉及 ${Object.keys(graph.operations).length} 种 ATen 调用签名。</p>
    ${table(
      ["请求数", "上下文容量", "候选数 K", "PyTorch 张量图", "Triton 实现", "耗时比 · 张量 / Triton"],
      micro.data.map((row) => [
        row.batch,
        micro.width,
        micro.k,
        fmt(row.median_us.tensor, 2) + " μs",
        fmt(row.median_us.triton, 2) + " μs",
        fmt(row.median_us.tensor / row.median_us.triton, 1) + "×",
      ]),
    )}
    <p class="hint">RTX 4070，计时单位是单次候选生成的 CUDA Graph 回放。每组 ${micro.replays} 次，取 ${micro.repeats} 组中位数。未计入目标模型前向、网络或验证。尚未在昇腾上实测。</p>
  </section>`;
}

const budgetNames = {
  "fixed-heldout": "其他六轮选出的固定 K",
  "tri-8": "固定 K = 8",
  "tri-12": "固定 K = 12",
  "tri-16": "固定 K = 16",
  "tri-24": "固定 K = 24",
  "pooled-24": "共用概率表",
  "sav-24": "原生自适应 Suffix",
  "av-24": "按动作估计",
};
const points = (v) => (v == null ? "—" : (v > 0 ? "+" : "") + fmt(v * 100, 1) + " 个百分点");
function taskImpact(profile, base, slo) {
  if (!data.service_breakdown) return "";
  const treatment = profile === "c16" ? "自适应" : "对齐改写";
  const rows = data.service_breakdown.filter(
    (t) => t.profile === profile && t.base === base && t.slo === slo,
  );
  const total = sum(rows, "n");
  return `<section class="panel">
    ${head("哪些请求变快后达标，哪些反而失约？", tag("事后分解 · " + fmt(total, 0) + " 对请求"))}
    <p class="subtle">按同一轮、同一次到达配对。恢复指从不达标变为达标，失约指相反方向。三列超时原因只统计${treatment}，彼此互斥。</p>
    ${table(
      [
        "任务",
        "对照达标",
        treatment + "达标",
        "恢复",
        "失约",
        "仅首 token 超时",
        "仅 TPOT 超时",
        "双超时",
        "达标且正确 · 对照 → 新方法",
      ],
      rows.map((r) => [
        regimes[r.kind],
        pc(r.base_timely / r.n),
        pc(r.timely / r.n),
        r.recovered,
        r.regressed,
        r.first_only,
        r.rate_only,
        r.both_over,
        r.base_timely_correct + " → " + r.timely_correct,
      ]),
    )}
    <p class="hint">这里合并所有重复请求，和逐批取中位数的口径不同。代码与表格按全文相同计分，问答按解析出的选项计分。<a href="service_breakdown_blocks.csv">按轮分解 ↗</a></p>
  </section>`;
}
function admissionBlock() {
  const rows = data.admission_summary;
  const labels = { "av-24": "按动作估计", "pooled-24": "统一曲线" };
  const tags = { lookup: "查找", copy: "复制", rewrite: "局部替换" };
  return `<section class="panel">
     ${head("变长验证时，GPU 实际读了哪几行？", '<a class="mini" href="admission_steps.csv">逐步明细 ↗</a>')}
     <p class="subtle">并发 16，K=24。两个独立诊断服务各处理 64 条请求。根据 GPU 上相邻 logits 偏移量之差扣除一个常规位置，还原真实验证长度。用上一轮的动作概率重算本轮分配，同时检查每行的查询起点、输出前缀与物理槽。</p>
     ${table(
       [
         "置信度",
         "组批次数",
         "发生裁剪",
         "分配异于平分",
         "核对提议",
         "逻辑换位",
         "请求复用槽位",
         "已分配 / 上限",
       ],
       rows.map((t) => [
         labels[t.mode],
         t.batches,
         t.trimmed,
         t.redistributed,
         fmt(t.proposals, 0),
         fmt(t.logical_moves, 0),
         t.reused_rows,
         fmt(t.budget, 0) + " / " + fmt(t.capacity, 0),
       ]),
     )}
     <h3 class="spaced">相同的当步总预算可以保留多少已知匹配？</h3>
     ${table(
       ["置信度", "均分", "设备实际分配", "已知答案上限", "保留更多的批次", "保留更少的批次"],
       rows.map((t) => [
         labels[t.mode],
         fmt(t.uniform, 0),
         fmt(t.kept, 0),
         fmt(t.ceiling, 0),
         t.wins,
         t.losses,
       ]),
     )}
     <details class="sourceReview"><summary>为什么 GPU 验证数比服务计数更多？</summary>
     ${table(
       [
         "置信度",
         "GPU 验证总数",
         "已过返回边界",
         "服务验证数",
         "服务接受数",
         "末步被截断",
         "客户端可见匹配",
       ],
       rows.map((t) => [
         labels[t.mode],
         ...[
           t.budget,
           t.past_positions,
           t.reported_verified,
           t.reported_accepted,
           t.clipped_accepted,
           t.kept,
         ].map((v) => fmt(v, 0)),
       ]),
     )}
     <p class="hint">用本轮开始前已提交的长度，对照请求最终返回长度。整行已越过边界的验证工作单列。最后一次验证仍可能发生部分截断，已接受的候选未必都能返回。两组服务的提议、候选、验证和接受总数都能按这条规则复算。</p>
     </details>
     <details class="sourceReview"><summary>分动作检查验证位置与可见匹配</summary>
     ${table(
       ["置信度", "动作", "请求步数", "位置上限", "实际验证", "验证份额", "保留匹配", "可见匹配上限"],
       data.admission_actions.map((t) => [
         labels[t.mode],
         tags[t.action],
         fmt(t.requests_steps, 0),
         fmt(t.capacity, 0),
         fmt(t.admitted, 0),
         pc(t.admitted / t.capacity),
         fmt(t.retained, 0),
         fmt(t.possible, 0),
       ]),
     )}
     </details>
     <p class="hint">每个服务有自己的调度历史，表内应按行比较。总预算直接读取自引擎。均分和已知答案上限只用于该步试算。诊断有 GPU 同步，不参与速度比较。客户端停止后看不到的匹配不计收益。</p>
   </section>`;
}
function saturationBlock() {
  const base = state.budgetBase;
  const controls = Object.fromEntries(Object.entries(budgetNames).filter(([m]) => m !== "av-24"));
  const pairs = data.saturation_pairs.filter((t) => t.base === base);
  const med = (k) => median(pairs.map((t) => t[k]));
  const a = data.saturation_summary.find((t) => t.mode === "av-24");
  const picks = pairs.map((t) => t.selected.split("-").pop()).join("、");
  return `<section class="panel">
      ${head("把并发 16 的实验延长到 192 个请求", select("budgetBase", "对比基线", controls, base))}
      <p class="subtle">七轮交叉轮换，每轮重新启动。全部使用 Triton 注意力后端。下面单独评估按动作校准、最多验证 24 个候选的策略。</p>
      <div class="two even spaced"><div>${list([
        ["配对吞吐变化", pct(med("tokens_change"))],
        ["吞吐更高的轮次", pairs.filter((t) => t.tokens_change > 0).length + " / " + pairs.length],
        ["验证 token 数变化", delta(med("verified_change"))],
        ["与基线相同的序列", fmt(sum(pairs, "identical"), 0) + " / " + fmt(sum(pairs, "requests"), 0)],
      ])}</div>
      <div>${list([
        ["达标率变化", points(med("attained_delta"))],
        ["每请求能耗变化", delta(med("energy_change"))],
        ["精确编辑数变化", sum(pairs, "edits_delta") + " 次"],
        ["每步验证 / 接受", fmt(a.verified_per_step, 2) + " / " + fmt(a.accepted_per_step, 2)],
      ])}</div></div>
      ${table(
        [
          "方法",
          "输出 token/s",
          "达标请求/s",
          "每步验证",
          "每步接受",
          "TTFT P95",
          "TPOT P95",
          "GPU J / 请求",
          "精确编辑",
        ],
        data.saturation_summary.map((r) => [
          budgetNames[r.mode],
          fmt(r.tokens_s),
          fmt(r.goodput, 2),
          fmt(r.verified_per_step, 2),
          fmt(r.accepted_per_step, 2),
          fmt(r.ttft_p95) + " ms",
          fmt(r.tpot_p95, 2) + " ms",
          fmt(r.joules_per_request, 2),
          r.edits + " / " + (r.requests * 3) / 4,
        ]),
        data.saturation_summary.map((r) => (r.mode === "av-24" ? "hi" : r.mode === base ? "ref" : "")),
      )}
      ${base === "fixed-heldout" ? note("每轮从其余六轮选出吞吐中位数最高的固定配置。本轮结果不参与选择。七轮依次选出的 K 为 " + picks + "。") : ""}
      <p class="hint spaced">本组沿用默认 BF16 数值设置。共用概率表和按动作估计都使用开发集普通解码数据，前者把三种动作合并统计。原生 Suffix 使用自己的估计。<a href="saturation_pairs.csv">各轮对照 ↗</a></p>
    </section>${taskImpact("c16", base, "attained")}`;
}

const profiles = {
  "trace-3": "3 请求/s",
  "trace-5": "5 请求/s",
  "trace-7": "7 请求/s",
  "trace-9": "9 请求/s",
  "trace-11": "11 请求/s",
  "even-7": "均匀 7 请求/s",
};

function trafficPlot(base, key) {
  const xs = Object.keys(profiles).slice(0, 5);
  const series = [base, "align-12"].map((m) =>
    xs.map((p) => data.capacity_summary.find((r) => r.profile === p && r.mode === m)[key]),
  );
  const queue = key === "queue_mean";
  const maxY = queue ? Math.max(100, Math.ceil(Math.max(...series.flat()) / 100) * 100) : 1;
  const h = 161,
    x = (i) => 66 + i * 112,
    y = (v) => 182 - (v / maxY) * h;
  const label = queue ? "平均引擎排队毫秒数" : "请求达标率";
  const ink = ["#778b98", "#007660"];
  const grid = Array.from({ length: 5 }, (_, i) => {
    const z = (maxY * i) / 4;
    return `<path d="M60 ${y(z)} H526" stroke="#e4eae8"/><text x="49" y="${y(z) + 4}" text-anchor="end">${queue ? fmt(z, 0) : pc(z, 0)}</text>`;
  }).join("");
  return `<svg viewBox="0 0 555 230" class="sweep" role="img" aria-label="每秒到达 3 至 11 个请求时的${label}">
    ${grid}
    ${xs.map((t, i) => `<text x="${x(i)}" y="205" text-anchor="middle">${t.split("-")[1]}</text>`).join("")}
    <text x="290" y="229" text-anchor="middle">每秒到达的请求数</text>
    ${series
      .map(
        (
          vs,
          j,
        ) => `<polyline points="${vs.map((v, i) => x(i) + "," + y(v)).join(" ")}" fill="none" stroke="${ink[j]}" stroke-width="2.5" ${j ? "" : 'stroke-dasharray="6 3"'}/>
      ${vs
        .map(
          (
            v,
            i,
          ) => `<circle cx="${x(i)}" cy="${y(v)}" r="${state.profile === xs[i] ? 6 : 4}" stroke="${ink[j]}" stroke-width="2" fill="${j ? ink[j] : "white"}">
        <title>${names[j ? "align-12" : base]} · ${profiles[xs[i]]} · ${queue ? fmt(v) + " ms" : pc(v)}</title></circle>`,
        )
        .join("")}`,
      )
      .join("")}
    </svg>`;
}

// Client timings for one fixed arrival plan and the two selected serving methods.
function arrivalSummary(trial, method, limit) {
  const [maxTTFT, maxTPOT] = limit === "attained" ? [150, 10] : [300, 15];
  const ends = [];
  return trial.methods[method].map(([sent, first, end, tpot, tokens], i) => {
    const [id, at] = trial.schedule[i];
    const ttft = first - at,
      early = ends.filter((t) => t > at).length;
    ends.push(end);
    return {
      id,
      at,
      dispatch: sent - at,
      ttft,
      tpot,
      tokens,
      elapsed: end - at,
      pending: early,
      ok: ttft <= maxTTFT && (tpot == null || tpot <= maxTPOT),
    };
  });
}

function bindTrafficTime() {
  const t = data.timeline[state.profile + "/" + state.trafficWindow];
  const a = arrivalSummary(t, "align-12", state.limit),
    b = arrivalSummary(t, state.trafficBase, state.limit);
  const n = a.length;
  const bins = Array(Math.floor(a[n - 1].at / 1000) + 1).fill(0);
  for (const q of a) bins[Math.floor(q.at / 1000)]++;
  const peak = Math.max(...bins);
  const ceiling = state.limit === "attained" ? 150 : 300;
  const top = Math.ceil(Math.max(ceiling, ...[...a, ...b].map((x) => x.ttft)) / 100) * 100;
  const x = (ms) => 67 + (915 * ms) / (bins.length * 1000);
  const y = (value) => 150 - (125 * value) / top;
  const paths = [b, a]
    .map((qs, i) => {
      const points = qs.map((q) => [x(q.at).toFixed(2), y(q.ttft).toFixed(2)].join(",")).join(" ");
      const color = i ? "var(--teal)" : "var(--old)";
      return `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="2.2" stroke-linejoin="round"/>`;
    })
    .join("");
  const axis = [0, 1, 2, 3, 4]
    .map((i) => {
      const ms = bins.length * i * 250;
      return `<text x="${x(ms)}" y="246" text-anchor="middle">${fmt(ms / 1000, 1)}s</text>`;
    })
    .join("");
  const bars = bins
    .map((count, i) => {
      const h = (45 * count) / peak;
      return `<rect x="${x(i * 1000) + 0.8}" y="${222 - h}" width="${915 / bins.length - 1.6}" height="${h}" rx="1.5" fill="#a8c6c2"><title>第 ${i + 1} 秒到达 ${count} 条</title></rect>`;
    })
    .join("");
  const layout = `<text x="60" y="28" text-anchor="end">${fmt(top, 0)} ms</text>
     <text x="60" y="151" text-anchor="end">0</text>
     <text x="60" y="183" text-anchor="end">${peak} 条</text>
     <path d="M67 25H982 M67 150H982 M67 222H982" stroke="var(--rule)" fill="none"/>
     <path d="M67 ${y(ceiling)}H982" stroke="var(--bad)" stroke-width="1.5" stroke-dasharray="5 4"/>
     ${bars}${paths}${axis}`;
  const move = (index) => {
    state.trafficIndex = Math.max(0, Math.min(n - 1, index));
    const i = state.trafficIndex;
    const current = a[i],
      baseline = b[i],
      bin = Math.floor(current.at / 1000);
    const cx = x(current.at);
    $("timingSlider").value = i;
    $("arrivalOrdinal").textContent = i + 1 + " / " + n;
    $("prevTime").disabled = i === 0;
    $("nextTime").disabled = i === n - 1;
    $("timeChart").innerHTML =
      `<svg class="timeGraph" viewBox="0 0 1010 258" role="img" aria-label="本段逐请求首 token 等待毫秒数与分秒到达量">
      ${layout}
      <line x1="${cx}" x2="${cx}" y1="16" y2="222" stroke="var(--ink)" stroke-width="1.4"/>
      <circle cx="${cx}" cy="${y(baseline.ttft)}" r="5.4" fill="var(--old)" stroke="white" stroke-width="2"/>
      <circle cx="${cx}" cy="${y(current.ttft)}" r="4.8" fill="var(--teal)" stroke="white" stroke-width="2"/>
    </svg>`;
    const row = (name, v) => [
      name,
      v.pending,
      fmt(v.dispatch, 2),
      fmt(v.ttft),
      fmt(v.tpot, 2),
      fmt(v.elapsed),
      v.tokens,
      tag(v.ok ? "达标" : "超时", v.ok ? "good" : "bad"),
    ];
    $("timeDetail").innerHTML =
      `<div class="row spaced"><h3>${esc(current.id)} · 第 ${i + 1} 条</h3><span class="mini">计划到达 ${fmt(current.at / 1000, 3)} s · 所在一秒到达 ${bins[bin]} 条</span></div>
    ${table(["方法", "前序未完成", "发出延误 ms", "首 token ms", "TPOT ms", "总耗时 ms", "输出 token", "时延目标"], [row(names[state.trafficBase], baseline), row(names["align-12"], current)])}`;
  };
  bind("trafficWindow", (v) => {
    state.trafficWindow = Number(v);
    bindTrafficTime();
  });
  $("timingSlider").oninput = (e) => move(Number(e.target.value));
  $("prevTime").onclick = () => move(state.trafficIndex - 1);
  $("nextTime").onclick = () => move(state.trafficIndex + 1);
  buttons("seekTiming", (v) => {
    if (v === "load") {
      const bin = bins.indexOf(peak);
      let i = a.findIndex((q) => Math.floor(q.at / 1000) === bin);
      move(i + bins[bin] - 1);
    } else {
      const lane = v === "base" ? b : a;
      move(lane.reduce((best, q, i) => (q.ttft > lane[best].ttft ? i : best), 0));
    }
  });
  move(state.trafficIndex);
}
function traffic() {
  const base = state.trafficBase,
    profile = state.profile,
    key = state.limit;
  const get = (m, p = profile) => data.capacity_summary.find((r) => r.profile === p && r.mode === m);
  const a = get("align-12"),
    b = get(base);
  const pairs = (p) => data.capacity_pairs.filter((r) => r.profile === p && r.base === base);
  const med = (k, p = profile) => median(pairs(p).map((r) => r[k]));
  const runs = (p, m) => data.capacity_runs.filter((t) => t.mode === m && t.profile === p);
  const run = (i, m) => runs(profile, m).find((t) => t.window === i);
  const plus = (v) => (v > 0 ? "+" : "") + fmt(v);
  const h = key === "attained" ? "150 / 10 ms" : "300 / 15 ms";
  $("controls").innerHTML =
    select("pace", "到达速率 · 调节下表", profiles, profile) +
    select("trafficBase", "原生对照", { "wide-12": names["wide-12"], "suffix-12": "Suffix" }, base) +
    select(
      "trafficLimit",
      "TTFT / TPOT 上限",
      { attained: "150 / 10 ms", relaxed: "300 / 15 ms" },
      key,
    ) +
    '<span class="mini" style="margin-bottom:9px">1.7B · 同时最多处理 4 个序列 · 开启批次不变模式</span>';
  bind("pace", (v) => {
    state.profile = v;
    traffic();
  });
  bind("trafficBase", (v) => {
    state.trafficBase = v;
    traffic();
  });
  bind("trafficLimit", (v) => {
    state.limit = v;
    traffic();
  });
  $("view").innerHTML = `<div class="stats">
    ${stat("对齐改写 · 达标率", pc(a[key]), profiles[profile] + " · 对照 " + pc(b[key]), true)}
    ${stat("达标率配对变化", points(med(key + "_delta")).replace(" 个百分点", " pp"), "单位为百分点 · 六段取中位数")}
    ${stat("平均排队时间差", plus(med("queue_delta_ms")) + " ms", "引擎计时 · 逐段配对")}
    ${stat("每请求 GPU 能耗变化", delta(med("energy_change")), "含空闲和排空 · 不含启动")}
  </div>
  <div class="two even">
    <section class="panel">${head("不同到达率下的达标比例", legend(names[base]))}
      ${trafficPlot(base, key)}
    </section>
    <section class="panel">${head("引擎内平均排队时间 · ms", legend(names[base]))}
      ${trafficPlot(base, "queue_mean")}
    </section>
  </div>
  <section class="panel">
    ${head("同一到达计划下的两种方法", tag("TTFT / TPOT · " + h))}
    ${table(
      [
        "每秒到达",
        "对照达标",
        "对齐达标",
        "配对差值",
        "对照排队",
        "对齐排队",
        "对照 J/请求",
        "对齐 J/请求",
      ],
      Object.keys(profiles).map((p) => {
        const x = get("align-12", p),
          y = get(base, p);
        return [
          profiles[p],
          pc(y[key]),
          pc(x[key]),
          points(med(key + "_delta", p)),
          fmt(y.queue_mean) + " ms",
          fmt(x.queue_mean) + " ms",
          fmt(y.joules_per_request, 2),
          fmt(x.joules_per_request, 2),
        ];
      }),
      Object.keys(profiles).map((p) => (p === profile ? "hi" : "")),
    )}
    ${note("前五行保留 Azure 代码服务六段活跃时段内相邻请求间隔的比例。最后一行用相同的 192 个输入均匀到达。两种 7 请求/s 的首末到达时间完全相同。")}
  </section>
  <section class="panel">
    ${head("请求集中到达后，首 token 要等多久？", legend(names[base]))}
    <div class="reviewControls timingControls">
        ${select("trafficWindow", "原始时段", Object.fromEntries(pairs(profile).map((p) => [p.window, "时段 " + (p.window + 1)])), state.trafficWindow)}
        <div class="tabs" id="seekTiming">
          <button type="button" data-value="load">最密集的一秒</button>
          <button type="button" data-value="base">对照等待最久</button>
          <button type="button" data-value="align">改写等待最久</button>
        </div>
    </div>
    <div id="timeChart"></div>
    <div class="timeSeek">
       <button type="button" id="prevTime" aria-label="上一条到达">←</button>
       <input id="timingSlider" type="range" aria-label="按计划顺序选择到达请求" min="0" max="191" step="1" value="${state.trafficIndex}"/>
       <button type="button" id="nextTime" aria-label="下一条到达">→</button>
       <span id="arrivalOrdinal"></span>
    </div>
    <div id="timeDetail"></div>
    <p class="hint">横轴为计划到达时间。柱高表示该秒到达的请求数，最后一秒可能不足一整秒。折线按到达顺序连接实测首 token 等待时间。虚线为当前首 token 上限。前序未完成数包含同一时刻在列表中排在前面的请求，不能据此判断引擎队列长度。</p>
  </section>
  <section class="panel">
    ${head("逐段核对 · " + profiles[profile], '<a class="mini" href="capacity_runs.csv">全部 108 批 ↗</a>')}
    ${table(
      [
        "时段",
        "对照达标率",
        "对齐达标率",
        "对照 TTFT P95",
        "对齐 TTFT P95",
        "对齐 TPOT P95",
        "峰值在途",
        "排空秒数",
      ],
      pairs(profile).map((t) => {
        const x = run(t.window, "align-12"),
          y = run(t.window, base);
        return [
          t.window + 1,
          pc(y[key]),
          pc(x[key]),
          fmt(y.ttft_p95) + " ms",
          fmt(x.ttft_p95) + " ms",
          fmt(x.tpot_p95, 2) + " ms",
          x.peak,
          fmt(x.drain_ms / 1000, 2),
        ];
      }),
    )}
    <p class="hint">从计划到达时刻计首 token 延迟，包含客户端实际发出前的延误。对齐改写的发出延迟 P95 中位数为 ${fmt(a.late_p95, 2)} ms。最后两列为对齐改写的客户端在途峰值、最后一次计划到达至全部结束的时间。</p>
  </section>
  ${taskImpact(profile, base, key)}
  <section class="panel">
    ${head("流量来源与测量范围")}
    <p class="subtle">只使用微软公开的到达时间，输入为本项目 64 条混合请求的三次重排，未沿用原始长度或内容。这里对齐改写与同设置的普通解码完全相同的序列有 ${fmt(a.same_plain, 0)} / ${fmt(a.requests, 0)} 条。达标与答案正确分别统计。</p>
    <p class="hint spaced">GPU 累计能耗计数覆盖 ${a.metered} / ${a.windows} 段对齐改写流量，包含同卡其他进程。读数无效时留空。数据源为 Microsoft Azure LLM Inference Trace 2023 · Code，CC BY 4.0。Patel 等，Splitwise，ISCA 2024。</p>
  </section>`;
  bindTrafficTime();
}
function playbackSelector() {
  return data.live
    ? select(
        "playback",
        "回放来源",
        { fixed: "固定输出 · 算法对照", service: "真实服务 · GPU 候选" },
        state.playback,
      )
    : "";
}
function bindPlayback() {
  if (data.live)
    bind("playback", (v) => {
      state.playback = v;
      play();
    });
}
const liveSkips = {
  reuse: ["槽位复用", (e) => e.previous !== null],
  move: ["请求换位", (e) => e.moved],
  edit: ["推断替换", (e) => e.action === 2 && e.step > 0],
  partial: ["部分接受", (e) => e.accepted > 0 && e.accepted < 12 && e.accepted < e.step],
  tail: ["结束边界", (e) => !e.step],
};
function playLive() {
  const ticks = data.live.batches,
    events = ticks.flatMap((b) => b.events);
  $("controls").innerHTML =
    playbackSelector() +
    `<span class="mini" style="margin-bottom:9px">1.7B · 64 个请求 · 仅记录本次独立诊断中被调用的提议器</span>`;
  bindPlayback();
  $("view").innerHTML = `<section class="panel">
    ${head("连续组批时，逻辑位置如何对应物理槽位？", tag("来自真实 vLLM 服务"))}
    <p class="subtle">上下文按物理槽保存。随着请求结束和新请求加入，批次顺序会改变。选一个槽位，观察它的历史与下一组候选。</p>
    <div class="flex spaced">
       <button class="btn" id="prevBatch">← 上一批</button><span class="mono" id="batchLabel"></span>
       <input type="range" id="batchIndex" min="0" step="1" aria-label="提议批次">
       <button class="btn" id="nextBatch">下一批 →</button>
    </div>
    <div class="live-jumps flex" id="interesting"><span class="mini">跳到下一处</span>
       ${Object.entries(liveSkips)
         .map(([key, [label]]) => `<button class="textBtn" data-value="${key}">${label} ↗</button>`)
         .join("")}
    </div>
    <div class="live-slots" id="liveSlots"></div>
    <div id="liveFrame"></div>
  </section>
  ${data.allocation ? allocationControls() : ""}
  <section class="panel">
   ${head("哪些数据来自引擎？", '<a href="witness.csv" class="mini">逐个请求 ↗</a>')}
   <p class="subtle">候选 ID、请求名称、已提交前缀、上一轮采样个数、逻辑位置和物理槽号直接来自提议器。可见接受长度由候选和实际客户端输出逐项比对得到。为便于观察，设备和主机主动同步，这组记录只验证行为。</p>
   ${list([
     ["记录到的提议批次", fmt(ticks.length, 0)],
     [
       "逻辑位置与物理槽号不同",
       fmt(events.filter((e) => e.row !== e.slot).length, 0) + " / " + fmt(events.length, 0),
     ],
     ["同一请求在批次中换位", events.filter((e) => e.moved).length + " 次"],
     ["旧槽分配给新请求", events.filter((e) => e.previous).length + " 次"],
     ["在客户端输出范围内可复核", fmt(events.filter((e) => e.step > 0).length, 0) + " 次"],
   ])}
   <p class="hint spaced">没有记录的逻辑位置只表示该轮没有对应提议。引擎可能已经为到达停止边界的请求预先生成下一组候选，这部分不计入客户端有效进度。</p>
  </section>`;
  $("batchIndex").max = ticks.length - 1;
  const show = (i, row = null) => {
    state.tick = Math.max(0, Math.min(i, ticks.length - 1));
    if (row !== null) state.physical = row;
    const t = ticks[state.tick];
    const chosen = t.events.find((e) => e.row === state.physical) || t.events[0];
    state.physical = chosen.row;
    $("batchIndex").value = state.tick;
    $("batchLabel").textContent = `${state.tick + 1} / ${ticks.length}`;
    $("prevBatch").disabled = state.tick === 0;
    $("nextBatch").disabled = state.tick === ticks.length - 1;
    const labels = ["历史查找", "定位复制", "定位替换"];
    $("liveSlots").innerHTML = Array.from({ length: 4 }, (_, slot) => {
      const e = t.events.find((x) => x.slot === slot);
      if (!e) return `<div class="no-live">逻辑位 ${slot}<br>本批无记录</div>`;
      const meta = e.previous
        ? "槽位复用"
        : e.moved
          ? "请求换位"
          : !e.step
            ? "已到边界"
            : labels[e.action];
      return `<button data-value="${e.row}" aria-pressed="${chosen === e}">
        <span>逻辑位 ${e.slot}　→　物理槽 ${e.row}</span><strong>${esc(e.id)}</strong>
        <span>${meta} · ${e.pos} 个已提交</span></button>`;
    }).join("");
    const tokens = data.live.outputs[chosen.id];
    const history = tokens.slice(Math.max(0, Math.min(chosen.pos, tokens.length) - 15), chosen.pos);
    const next = tokens.slice(chosen.pos, chosen.pos + chosen.step);
    const chip = (id, style = "") =>
      `<span class="chip ${style}" title="token ID ${id}">${esc(data.live.labels[id].replaceAll(" ", "·").replaceAll("\n", "↵").replaceAll("\t", "⇥"))}</span>`;
    const previous = chosen.previous
      ? `这个槽位的上一位使用者为 <code>${esc(chosen.previous)}</code>，新请求从自己的前缀开始。`
      : chosen.moved
        ? "这个请求换了逻辑位置，仍从原物理槽读取历史。"
        : "当前请求的输入和已提交输出通过槽位映射读取。";
    const status = chosen.step
      ? `匹配 ${chosen.accepted} / 12 · 继续输出 ${chosen.step}`
      : "到达客户端边界";
    const boundary = chosen.step === chosen.accepted && chosen.step > 0;
    if (data.allocation) showAllocation(t, chosen.row);
    $("liveFrame").innerHTML = `
       ${head("第 " + t.tick + " 次提议调用 · " + labels[chosen.action], tag(status, "good"))}
       <p class="subtle">${previous} 进入本次提议时，新采样 ${chosen.sampled} 个 token。</p>
       <h3 class="spaced">客户端可见的历史末尾</h3><div class="chips">${history.map((id) => chip(id)).join("")}</div>
       <h3>GPU 实际写出的候选</h3><div class="chips">${chosen.draft.map((id, i) => chip(id, !chosen.step ? "" : i < chosen.accepted ? "accept" : boundary ? "" : "reject")).join("")}</div>
       ${chosen.step ? `<h3>接下来提交到客户端的内容</h3><div class="chips">${next.map((id, i) => chip(id, i < chosen.accepted ? "accept" : "bonus")).join("")}</div>` : note("提议时已达到或超过客户端输出长度，无法用返回数据判断这些候选是否被内部验证。", true)}
       <p class="hint">绿色为与输出前缀相同的候选，蓝色为额外输出的目标 token，划线为首次不匹配后的丢弃部分。移到 token 上可查看 ID。${boundary ? "本次已达到客户端输出边界。" : ""}</p>`;
  };
  buttons("liveSlots", (row) => show(state.tick, Number(row)));
  buttons("interesting", (key) => {
    for (let j = 1; j <= ticks.length; j++) {
      const i = (state.tick + j) % ticks.length;
      const hit = ticks[i].events.find(liveSkips[key][1]);
      if (hit) {
        show(i, hit.row);
        return;
      }
    }
  });
  $("prevBatch").onclick = () => show(state.tick - 1);
  $("nextBatch").onclick = () => show(state.tick + 1);
  $("batchIndex").oninput = (e) => show(Number(e.target.value));
  if (data.allocation) {
    $("slots").value = state.slots;
    $("slots").oninput = (e) => {
      state.slots = Number(e.target.value);
      showAllocation(ticks[state.tick], state.physical);
    };
    buttons("distributionJump", (key) => {
      if (key === "best" || key === "worst") {
        const gains = ticks.map((t) => allocationScore(t).delta);
        show(gains.indexOf(key === "best" ? Math.max(...gains) : Math.min(...gains)));
        return;
      }
      for (let j = 1; j <= ticks.length; j++) {
        const i = (state.tick + j) % ticks.length;
        const delta = allocationScore(ticks[i]).delta;
        if (key === "gain" ? delta > 0 : delta < 0) {
          show(i);
          return;
        }
      }
    });
  }
  show(state.tick);
}
function lifecycleBlock() {
  const rows = data.lifecycle_summary;
  return `<section class="panel">
    ${head("客户端提前结束，下一批还能正常生成吗？", '<a href="lifecycle_requests.csv" class="mini">按请求核对 ↗</a>')}
    <p class="subtle">1.7B · 批次不变模式。每个服务同时接收最多 8 个客户端的请求，运行上限为 4 个序列。在第一或第二个分片后断开，或把输出上限设在 1 到 26 之间。随后不重启服务，倒序完整重发受影响的输入。</p>
    ${table(
      [
        "方法",
        "断开前缀相同",
        "长度截断相同",
        "同批完整相同",
        "重新发送相同",
        "运行中",
        "等待中",
        "KV 占用",
      ],
      rows.map((r) => [
        names[r.mode],
        ...["close", "limit", "full", "retry"].map((k) => r[k + "_equal"] + " / " + r[k]),
        r.running,
        r.waiting,
        pc(r.kv_share, 3),
      ]),
      rows.map((r) => (r.mode === "align-12" ? "hi" : "")),
    )}
    <p class="hint">前三类和重发结果分别与独立普通解码的可见前缀或完整输出比较。最右三项是最后一条返回后的引擎指标。客户端断开与引擎确认中止是不同事件。KV 占用回落只反映本轮观测值，无法证明长期无内存泄漏。</p>
  </section>`;
}
function allocationControls() {
  return `<section class="panel">
    ${head("只有一半验证预算，分给哪几个请求？", tag("单步试算 · 不改变上方轨迹"))}
    <p class="subtle">固定当前批次，为每个请求平均预留 1 到 12 个位置。比较平分与按条件概率分配能保留多少个匹配 token。改变滑杆也会重算所有已记录批次的合计。</p>
    <div class="flex spaced">
      <span id="slotCount" class="mono"></span>
      <input id="slots" type="range" min="1" max="12" step="1" aria-label="每请求平均验证位置数">
      <div class="flex" id="distributionJump"><button class="textBtn" id="gain" data-value="gain">看下一个收益样本 ↗</button>
       <button class="textBtn" id="loss" data-value="loss">看下一个反例 ↗</button>
       <button class="textBtn" id="best" data-value="best">收益最大 ↗</button>
       <button class="textBtn" id="worst" data-value="worst">损失最大 ↗</button></div>
    </div>
    <div id="allocationResult"></div>
    <p class="hint spaced">以开发集估计每种动作、每个位置的条件概率，取连乘得到整段前缀匹配的概率。使用 vLLM 原生 GPU 内核重新分配指定预算。分配过程看不到未来答案。已经到达客户端边界的候选也消耗预算，但可见收益计零。</p>
    <p class="hint">保持每个历史状态不变，只检查这一步能保留的匹配数。真实执行会改变后续批次和耗时。<a href="allocation.csv">全部预算档位 ↗</a></p>
  </section>`;
}
function allocationScore(batch) {
  const take = batch.choices[state.slots - 1],
    rows = batch.events;
  const eq = rows.reduce((s, e) => s + Math.min(e.accepted || 0, state.slots), 0);
  const kept = rows.reduce((s, e, i) => s + Math.min(e.accepted || 0, take[i]), 0);
  return { take, rows, eq, kept, delta: kept - eq };
}
function showAllocation(batch, selected) {
  const { take, rows, eq, kept } = allocationScore(batch);
  const summary = data.allocation.find((r) => r.per_request === state.slots);
  const budget = rows.length * state.slots;
  $("slotCount").textContent = `平均 ${state.slots} 个 · 本批共 ${budget} 个`;
  $("gain").disabled = $("best").disabled = !summary.wins;
  $("loss").disabled = $("worst").disabled = !summary.losses;
  function bar(hits, admit) {
    const marks = Array.from({ length: 12 }, (_, j) => {
      const cl = j < admit ? (j < hits ? "used" : "wasted") : j < hits ? "miss" : "";
      return `<i class="${cl}"></i>`;
    }).join("");
    return `<div class="allocation-bar" role="img" aria-label="验证 ${admit} 个，保留 ${Math.min(hits, admit)} 个匹配">${marks}<b>${Math.min(hits, admit)} / ${admit}</b></div>`;
  }
  $("allocationResult").innerHTML = `
    ${table(
      ["本批 · " + batch.tick, "动作", "平均分配 · 匹配 / 验证", "按置信度 · 匹配 / 验证"],
      rows.map((e, i) => [
        esc(e.id),
        ["查找", "复制", "替换"][e.action],
        bar(e.accepted || 0, state.slots),
        bar(e.accepted || 0, take[i]),
      ]),
      rows.map((e) => (e.row === selected ? "hi" : "")),
    )}
    <p class="hint">绿色为保留的匹配，橙色为分配后没有可见匹配的位置，绿色空框为未分配到的匹配。两侧总验证数均为 ${budget}。</p>
    ${list([
      ["本批可见匹配 · 平分 → 按置信度", eq + " → " + kept],
      [
        "全部批次的可见匹配 · 平分 → 按置信度",
        fmt(summary.uniform, 0) + " → " + fmt(summary.conditional, 0),
      ],
      ["知道后续答案时的合计上限", fmt(summary.ceiling, 0)],
      ["更多 / 相同 / 更少的批次", `${summary.wins} / ${summary.ties} / ${summary.losses}`],
    ])}`;
}
