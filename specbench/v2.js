const $ = (id) => document.getElementById(id);
const esc = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (ch) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      })[ch],
  );
const fmt = (v, n = 1) =>
  typeof v === "number" && Number.isFinite(v)
    ? v.toLocaleString("en-US", { minimumFractionDigits: n, maximumFractionDigits: n })
    : "—";
const pc = (v, n = 1) => (v == null ? "—" : fmt(v * 100, n) + "%");
const delta = (v) => (v == null ? "—" : (v > 0 ? "+" : "") + pc(v, Math.abs(v) < 0.001 ? 2 : 1));
const pct = (v, n = 1) => `<b class="${v < 0 ? "neg" : "pos"}">${delta(v)}</b>`;
const ratio = (a, b) => (b ? a / b - 1 : null);
const sum = (rs, k) => rs.reduce((a, r) => a + r[k], 0);
const median = (xs) => {
  const a = xs.filter(Number.isFinite).sort((x, y) => x - y);
  return !a.length ? null : (a[Math.floor((a.length - 1) / 2)] + a[Math.floor(a.length / 2)]) / 2;
};
const tag = (s, style = "") => `<span class="tag ${style}">${s}</span>`;
const stat = (
  cap,
  value,
  foot,
  main = false,
) => `<div class="stat ${main ? "main" : ""} ${String(value).startsWith("-") ? "negative" : ""}">
  <div class="cap">${cap}</div><strong>${value}</strong><small>${foot}</small></div>`;
const head = (s, aside = "") => `<div class="row"><h2>${s}</h2>${aside}</div>`;
const list = (rows) =>
  `<div class="pairs">${rows.map(([a, b]) => `<div><span>${a}</span><b>${b}</b></div>`).join("")}</div>`;
const note = (s, bad = false) => `<div class="tip ${bad ? "caution" : ""}">${s}</div>`;
const legend = (other) => `<div class="legend"><span>${other}</span><span>对齐改写</span></div>`;
const table = (
  cols,
  rs,
  classes = [],
) => `<div class="scroll"><table><thead><tr>${cols.map((x) => `<th scope="col">${x}</th>`).join("")}</tr></thead>
  <tbody>${rs.map((r, i) => `<tr class="${classes[i] || ""}">${r.map((x) => `<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const select = (id, caption, values, selected) =>
  `<label>${caption}<select id="${id}">${Object.entries(values)
    .map(([k, v]) => `<option value="${k}"${k === String(selected) ? " selected" : ""}>${v}</option>`)
    .join("")}</select></label>`;
const tabs = (id, options, current) =>
  `<div class="tabs" id="${id}">${Object.entries(options)
    .map(
      ([k, v]) =>
        `<button type="button" data-value="${k}" aria-pressed="${String(current) === k}">${v}</button>`,
    )
    .join("")}</div>`;
const bind = (id, change) => {
  $(id).onchange = (event) => change(event.target.value);
};
const buttons = (id, change) => {
  $(id).onclick = (event) => {
    const b = event.target.closest("button[data-value]");
    if (b) change(b.dataset.value);
  };
};
const modelNames = { "1.7B": "Qwen3-1.7B", "4B-Instruct-2507": "Qwen3-4B-Instruct-2507" };
const regimes = { mix: "混合", burst: "突发", code: "代码", table: "表格", qa: "问答" };
const names = {
  "align-12": "对齐改写",
  "wide-12": "N-gram 1–10",
  "suffix-12": "Suffix",
  "ctx-12": "上下文重排",
  "cursor-12": "只做对齐",
  off: "普通解码",
};
const modeOrder = Object.keys(names);
const pages = [
  ["bench", "性能对照", "投机解码，能快多少？", "PAIRED RUNS"],
  ["play", "逐步回放", "一次改写，如何少做几轮验证？", "TOKEN REPLAY"],
  ["public", "公开代码题", "换成真实的功能修改，收益还在吗？", "CAN IT EDIT"],
  ["review", "前缀缓存", "共享代码上下文时，加速还能叠加吗？", "KV CACHE & EDITS"],
  ["scale", "并发与预算", "并发量怎样改变验证成本？", "LOAD & BUDGET"],
  ["traffic", "流量与能耗", "请求集中到达时，能接住多少？", "TRAFFIC & ENERGY"],
  ["audit", "正确性与诊断", "更快的输出，能否逐项复核？", "SYSTEM AUDIT"],
].filter(
  ([k]) =>
    k === "bench" ||
    k === "play" ||
    (k === "public" && data.public_summary) ||
    (k === "review" && data.review_summary) ||
    (k === "scale" && data.load_summary) ||
    (k === "traffic" && data.capacity_summary) ||
    (k === "audit" && data.tail_summary),
);
const state = {
  page: "bench",
  model: "1.7B",
  regime: "mix",
  base: "wide-12",
  ttft: 150,
  tpot: 10,
  demo: 0,
  policy: "align",
  step: 4,
  publicFilter: "changed",
  concurrency: 4,
  strictPublic: false,
  tunePhase: "first",
  reviewBase: "wide-12",
  reviewCache: true,
  reviewIndex: 0,
  reviewMethod: "align-12",
  playback: "fixed",
  tick: 1,
  slots: 6,
  physical: 3,
  trafficBase: "wide-12",
  trafficWindow: 0,
  trafficIndex: 63,
  profile: "trace-7",
  limit: "attained",
  budgetBase: "fixed-heldout",
};
const mainRows = data.summary.filter((r) => r.split === "test");
function render() {
  const [, name, title, topic] = pages.find((x) => x[0] === state.page);
  document.title = `SpecBench 02 · ${name}`;
  $("nav").innerHTML = pages
    .map(
      ([key, label]) =>
        `<button data-value="${key}" ${key === state.page ? 'aria-current="page"' : ""}>${label}</button>`,
    )
    .join("");
  buttons("nav", (key) => {
    state.page = key;
    render();
    window.scrollTo(0, 0);
  });
  $("title").textContent = title;
  $("eyebrow").textContent =
    `${String(pages.findIndex((x) => x[0] === state.page) + 1).padStart(2, "0")} / ${topic}`;
  $("controls").innerHTML = "";
  ({ bench, play, public: publicPage, review: reviewPage, scale, traffic, audit })[state.page]();
}
function pairedBars(pairs, baseRows, newRows, field = "tokens_s") {
  const values = pairs.map((p) => [
    baseRows.find((x) => x.repeat === p.repeat)[field],
    newRows.find((x) => x.repeat === p.repeat)[field],
  ]);
  const max = Math.max(1, ...values.flat());
  const line = (value, isNew) =>
    `<div class="line ${isNew ? "new" : ""}"><div><i class="bar" style="width:${(100 * value) / max}%"></i></div><span>${fmt(value, 1)}</span></div>`;
  return `<div class="bars">${values
    .map(
      ([a, b], i) => `<div class="pair"><div class="trial">R${pairs[i].repeat + 1}</div>
    <div class="bargroup">${line(a, false)}${line(b, true)}</div><div class="gain">${pct(ratio(b, a))}</div></div>`,
    )
    .join("")}</div>`;
}
function bench() {
  const { model, regime } = state;
  const filtered = (r) => r.model === model && r.regime === regime;
  const rows = mainRows
    .filter(filtered)
    .sort((a, b) => modeOrder.indexOf(a.mode) - modeOrder.indexOf(b.mode));
  const candidates = rows.filter((x) => !["align-12", "off"].includes(x.mode)).map((x) => x.mode);
  if (!candidates.includes(state.base)) state.base = "wide-12";
  const { base } = state;
  const x = rows.find((r) => r.mode === "align-12"),
    b = rows.find((r) => r.mode === base);
  const e = data.effects.find((r) => filtered(r) && r.base === base);
  const pairs = data.pairs
    .filter((r) => filtered(r) && r.base === base)
    .sort((a, b) => a.repeat - b.repeat);
  const raw = (t) => data.per_run.filter((r) => r.split === "test" && filtered(r) && r.mode === t);
  const baseName = names[base],
    qa = regime === "qa";
  $("controls").innerHTML =
    select("model", "目标模型", modelNames, model) +
    `<div><div class="mini" style="margin-bottom:5px">请求负载</div>${tabs("regime", regimes, regime)}</div>` +
    select("base", "对照方法", Object.fromEntries(candidates.map((k) => [k, names[k]])), base) +
    `<span class="mini" style="margin:auto 0 8px auto">并发 4 · K = 12 · ${e.rounds} 轮轮换</span>`;
  const reset = () => {
    state.ttft = 150;
    state.tpot = 10;
  };
  bind("model", (v) => {
    state.model = v;
    reset();
    bench();
  });
  bind("base", (v) => {
    state.base = v;
    bench();
  });
  const choose = (v) => {
    state.regime = v;
    bench();
  };
  buttons("regime", choose);
  const hasTune = data.tuning_summary && model === "1.7B" && regime === "mix";
  const passes = (t) => (qa ? `${t.qa_pass} / ${t.qa_count}` : `${t.edits} / ${t.edit_count}`);
  const desc = {
    mix: "每轮 32 道变量改名、16 道表格修改和 16 道问答。完成一个请求就发下一个。",
    burst: `每 ${model === "1.7B" ? "450" : "850"} ms 同时发出 4 个请求。到达节奏限制了总体吞吐，达标吞吐更有参考价值。`,
    code: "32 段真实 Python 函数做标识符改名。按去除首尾空白后的全文一致性判分。",
    table: "16 段 CSV 或 Markdown 表格做服务名替换。额外解释、漏改或错改均扣分。",
    qa: "16 道指标比较题。看首行能否解析出正确选项，不评解释质量。大段原文复用较少。",
  };
  const mismatch = e.new_wrong + e.new_correct;
  const sameTxt = `两边输出 ID 序列完全相同的请求占 ${pc(e.identical / e.requests)}。${
    mismatch
      ? `全体请求中有 ${e.new_wrong} 次仅对照答对，${e.new_correct} 次仅对齐改写答对。`
      : "两边逐题通过情况一致。"
  }`;
  const overview = Object.entries(regimes)
    .map(([g, label]) => {
      const row = data.effects.find((r) => r.model === model && r.regime === g && r.base === base);
      return `<button data-value="${g}" aria-pressed="${g === regime}">${label}${pct(row.tokens_change)}</button>`;
    })
    .join("");
  $("view").innerHTML = `<div class="stats">
    ${stat("输出吞吐 · 配对变化", delta(e.tokens_change), `${e.wins} / ${e.rounds} 轮领先 · ${delta(e.min_change)} 至 ${delta(e.max_change)}`, true)}
    ${stat("对齐改写 · token/s", fmt(x.tokens_s), `${baseName}　${fmt(b.tokens_s)}`)}
    ${stat("延迟达标 · 请求/s", fmt(x.goodput, 2), `对照 ${fmt(b.goodput, 2)}　配对 ${delta(e.goodput_change)}`)}
    ${stat(qa ? "问答选项正确" : "编辑全文正确", passes(x), `对照 ${passes(b)}　·　累计次数`)}
    </div>
    <div class="two">
      <section class="panel fill">
        ${head("每轮吞吐", legend(baseName))}
        <p class="subtle">${desc[regime]}</p>
        ${pairedBars(pairs, raw(base), raw("align-12"))}
        <p class="bottom hint">单位为输出 token/s。先对同轮两次测量求变化率，再取中位数。实测范围为最小到最大值。</p>
      </section>
      <section class="panel fill">
        ${head("同一批请求的体验", tag("对齐改写 / 对照"))}
        ${list([
          ["首 token 延迟 P95", `${fmt(x.ttft_p95)} / ${fmt(b.ttft_p95)} ms`],
          ["每 token 耗时 P95", `${fmt(x.tpot_p95, 2)} / ${fmt(b.tpot_p95, 2)} ms`],
          ["端到端延迟 P50", `${fmt(x.e2e_p50)} / ${fmt(b.e2e_p50)} ms`],
          ["同输出子集的延迟变化", delta(e.same_e2e_change)],
          [
            qa ? "严格首行命中" : "按时且正确的编辑/s",
            qa
              ? `${x.qa_strict} / ${b.qa_strict} 次`
              : `${fmt(x.timely_edits_s, 2)} / ${fmt(b.timely_edits_s, 2)}`,
          ],
        ])}
        ${note(sameTxt, e.new_wrong > e.new_correct)}
      </section>
    </div>
    <section class="panel">
      ${head("不同负载的配对变化", tag("选择负载可查看上方明细"))}
      <div class="boundary" id="sceneButtons">${overview}</div>
      <p class="hint">相对 ${baseName} 的吞吐变化。代码和表格可以复用大量输入，问答只需输出选项与解释。${
        data.public_summary
          ? `<button class="textBtn" id="toPublic">看复杂功能修改的结果 →</button>`
          : ""
      }</p>
    </section>
    <section class="panel">
      ${head("所有对照方法", `<a class="mini" href="summary.csv">下载汇总 CSV ↗</a>`)}
      ${table(
        [
          "方法",
          "轮次",
          "输出 token/s",
          "每次提议接受数",
          "达标请求/s",
          "达标比例",
          "E2E P95 · ms",
          qa ? "选项正确" : "编辑正确",
          "截断",
        ],
        rows.map((t) => [
          names[t.mode],
          t.rounds,
          fmt(t.tokens_s),
          fmt(t.accepted_per_draft, 2),
          fmt(t.goodput, 2),
          pc(t.attained),
          fmt(t.e2e_p95),
          passes(t),
          t.truncated,
        ]),
        rows.map((t) => (t === x ? "hi" : t === b ? "ref" : "")),
      )}
      <div class="hint">延迟、吞吐和达标比例取各轮中位数。计数为各轮合计。普通解码仅在混合负载下测一轮。端到端延迟从实际发出请求算起。同输出子集存在选择偏差。</div>
    </section>
    ${["mix", "burst"].includes(regime) ? '<section class="panel" id="slo"></section>' : ""}
    ${hasTune ? '<section class="panel" id="tuned"></section>' : ""}
    <p class="footnote">对齐改写根据已经确认的输出定位原文，推断重复替换，再交给目标模型验证。主实验的所有投机方法每步最多提议 12 个 token。主对照使用原生 N-gram，匹配宽度为 1 到 10。<button class="textBtn" id="toPlay">按步骤看一次推理 →</button></p>`;
  buttons("sceneButtons", (v) => {
    choose(v);
    window.scrollTo(0, 0);
  });
  if (data.public_summary)
    $("toPublic").onclick = () => {
      state.page = "public";
      render();
      window.scrollTo(0, 0);
    };
  $("toPlay").onclick = () => {
    state.page = "play";
    render();
    window.scrollTo(0, 0);
  };
  if (["mix", "burst"].includes(regime)) slo();
  if (hasTune) tuningBlock();
}
function slo() {
  const { model, regime, base, ttft, tpot } = state;
  const options = (values) => Object.fromEntries(values.map((n) => [n, n + " ms"]));
  const find = (mode) =>
    data.slo_sweep.find(
      (r) =>
        r.model === model &&
        r.regime === regime &&
        r.mode === mode &&
        r.ttft === ttft &&
        r.tpot === tpot,
    );
  const a = find("align-12"),
    b = find(base);
  $("slo").innerHTML =
    `${head("延迟要求改变时", tag(ttft === 150 && tpot === 10 ? "主实验门槛" : "探索性复算"))}
  <p class="subtle">下表使用相同的请求记录重新计算，只影响本区域。两项延迟同时达标才计入。</p>
  <div class="limits spaced">${select("ttft", "首 token 不超过", options([50, 100, 150, 250, 500]), ttft)}
  ${select("tpot", "平均每 token 不超过", options([5, 10, 15, 20, 25, 30]), tpot)}
  <button id="reset" class="textBtn" style="align-self:end;padding:7px 4px">还原门槛</button></div>
  ${table(
    ["方法", "达标请求", "整体达标比例", "达标请求/s", "按时且正确的编辑/s"],
    [a, b].map((t) => [
      names[t.mode],
      `${t.timely} / ${t.requests}`,
      pc(t.attained),
      fmt(t.goodput, 2),
      fmt(t.timely_edits_s, 2),
    ]),
    ["hi", "ref"],
  )}
  <p class="hint">这里的比例按所有请求合并统计，每秒速率取各轮中位数。原始到达时间和每轮耗时保持不变。</p>`;
  bind("ttft", (v) => {
    state.ttft = Number(v);
    slo();
  });
  bind("tpot", (v) => {
    state.tpot = Number(v);
    slo();
  });
  $("reset").onclick = () => {
    state.ttft = 150;
    state.tpot = 10;
    slo();
  };
}

function play() {
  $("title").textContent =
    state.playback === "service" ? "请求换位时，候选会串到别处吗？" : "一次改写，如何少做几轮验证？";
  if (state.playback === "service") return playLive();
  const x = data.examples[state.demo];
  const labels = { wide: "N-gram 1–10", cursor: "只做对齐", align: "对齐改写" };
  const names = [
    "变量改名 · r → case",
    "变量改名 · out → kept",
    "表格改名 · online → offline",
    "指标问答 · 低复用",
  ];
  $("controls").innerHTML =
    playbackSelector() +
    select("demo", "回放样本", Object.fromEntries(names.map((n, i) => [i, n])), state.demo) +
    `<span class="mini" style="margin-bottom:9px">Qwen3-1.7B · 取自普通解码的 ${x.count} 个输出 token · ${x.id}</span>`;
  bindPlayback();
  bind("demo", (v) => {
    state.demo = Number(v);
    state.step = 0;
    play();
  });
  $("view").innerHTML = `<section class="panel">
    ${head("固定一条输出，对照验证步数", tag("固定序列回放"))}
    <div class="path" id="policies">${Object.entries(labels)
      .map(
        ([k, v]) =>
          `<button data-value="${k}" aria-pressed="${state.policy === k}">${v} <b>${x.paths[k].length} 步</b></button>`,
      )
      .join("")}</div>
    <div class="subtle">第一个 token 已经生成。每一步只用提示和已确认的前缀提出候选，再用这条固定输出检查。这里的步数用于解释算法，实际耗时见性能对照。</div></section>
    <section class="panel">
      <div class="flex"><button class="btn" id="back">← 上一步</button><span id="stepIndex" class="mono"></span><input type="range" min="0" step="1" id="step" aria-label="回放步数"><button class="btn" id="next">下一步 →</button><button class="textBtn" id="jump">定位首次替换</button></div>
      <div class="rule"></div><div id="frame"></div>
    </section>
    <section class="panel"><h2>请求原文</h2><pre>${esc(x.input)}</pre></section>`;
  buttons("policies", (v) => {
    state.policy = v;
    state.step = 0;
    play();
  });
  const frames = x.paths[state.policy],
    last = frames.length - 1;
  const jump = frames.findIndex((s) => s.action === "rewrite");
  $("jump").hidden = jump < 0;
  $("step").max = last;
  const change = (i) => {
    state.step = Math.max(0, Math.min(last, i));
    frame(x, frames[state.step]);
  };
  $("back").onclick = () => change(state.step - 1);
  $("next").onclick = () => change(state.step + 1);
  $("jump").onclick = () => change(jump);
  $("step").oninput = (e) => change(Number(e.target.value));
  change(state.step);
}
function frame(x, t) {
  const count = x.paths[state.policy].length;
  $("stepIndex").textContent = `${state.step + 1} / ${count}`;
  $("step").value = state.step;
  $("back").disabled = state.step === 0;
  $("next").disabled = state.step === count - 1;
  const action = { wide: "原生匹配", lookup: "局部回退", copy: "定位后复制", rewrite: "定位并替换" }[
    t.action
  ];
  const phrase = (v) => esc(v.replaceAll("\n", "↵").replaceAll(" ", "·").replaceAll("\t", "⇥"));
  const chip = (s, c) => `<span class="chip ${c}">${phrase(s)}</span>`;
  let reason = {
    wide: "取已提交历史里最近的最长精确匹配，最大宽度为 10 个 token。",
    lookup: "前缀或局部一致性不足，回退到上下文重排。",
    copy: "已定位原文，当前位置从提示中复制一段候选。",
    rewrite: `从前面的差异推断 <code>${phrase(t.old)}</code> → <code>${phrase(t.new)}</code>，本步最多尝试一次替换。`,
  }[t.action];
  const stop = t.pos + t.step === x.count;
  const correction =
    t.step > t.accepted
      ? t.accepted === x.k
        ? "全部匹配，再提交目标模型给出的一个 token。"
        : "遇到首个不匹配，提交目标模型的纠正 token，丢弃后续候选。"
      : "到达输出边界。";
  const remainder = x.output.slice((t.prior + t.committed).length);
  $("frame").innerHTML =
    `${head(`第 ${state.step + 1} 步 · ${action}`, tag(`接受 ${t.accepted} / ${x.k}　提交 ${t.step}`, "good"))}
  <p class="subtle">已有 ${t.pos} 个输出 token。${reason}</p>
  <h3 class="spaced">候选序列</h3><div class="chips">${t.prediction.map((s, i) => chip(s, i < t.accepted ? "accept" : "reject")).join("")}</div>
  <h3>固定输出的后续片段</h3><div class="chips">${t.target.map((s, i) => chip(s, i < t.accepted ? "accept" : i === t.accepted && t.step > t.accepted ? "bonus" : "")).join("")}</div>
  <p class="hint">绿色为接受，蓝色为纠正或奖励，划线表示丢弃。空格显示为 ·，换行显示为 ↵。单个 token 无法独立解码时，用 ⟨十六进制字节⟩ 标示。</p>
  <div class="spaced">${note(correction + ` 已提交至第 ${t.pos + t.step} 个 token。${stop ? " 本次生成结束。" : ""}`)}</div>
  <div class="row spaced"><h3>输出进度</h3><span class="mini">深色背景的灰字为未来输出，提议器不可见</span></div>
  <pre>${esc(t.prior)}<mark>${esc(t.accepted_text)}</mark><mark class="bonus">${esc(t.bonus)}</mark><span class="fade">${esc(remainder)}</span></pre>`;
}
function publicPage() {
  const prefix = state.strictPublic ? "strict/" : "";
  const pub = (t) => data[prefix + "public_" + t];
  const grouped = pub("summary"),
    all = pub("requests"),
    base = state.base === "suffix-12" ? "suffix-12" : "wide-12";
  const a = grouped.find((t) => t.mode === "align-12"),
    b = grouped.find((t) => t.mode === base);
  const e = pub("effects").find((t) => t.base === base);
  const rows = grouped.slice().sort((a, b) => modeOrder.indexOf(a.mode) - modeOrder.indexOf(b.mode));
  const pairs = pub("pairs").filter((r) => r.base === base);
  const runs = (mode) => pub("runs").filter((r) => r.mode === mode);
  $("controls").innerHTML =
    select(
      "publicBase",
      "4B · 功能修改基线",
      { "wide-12": names["wide-12"], "suffix-12": "Suffix" },
      base,
    ) +
    (data["strict/public_summary"]
      ? select(
          "publicMath",
          "批次不变模式",
          { default: "默认关闭", strict: "开启" },
          state.strictPublic ? "strict" : "default",
        )
      : "") +
    '<p class="mini" style="margin-bottom:9px">CanItEdit · 51 道独立题目 · 每种投机方法 3 轮 · 输出上限 1,024 token</p>';
  bind("publicBase", (v) => {
    state.base = v;
    publicPage();
  });
  if (data["strict/public_summary"])
    bind("publicMath", (v) => {
      state.strictPublic = v === "strict";
      publicPage();
    });
  $("view").innerHTML = `<div class="stats">
    ${stat("每秒通过测试的修改数", delta(e.passed_s_change), `相对 ${names[base]} · 逐轮配对`, true)}
    ${stat("输出吞吐变化", delta(e.tokens_change), `${e.wins} / ${e.rounds} 轮领先`)}
    ${stat("对齐改写 · 通过次数", `${a.passed} / ${a.requests}`, `对照 ${b.passed} / ${b.requests} · 重复计数`)}
    ${stat("逐 token 相同", pc(e.identical / e.requests), `${e.identical} / ${e.requests} 对返回序列相同`)}
    </div>
    <div class="two">
      <section class="panel fill">
        ${head("功能修改的吞吐", legend(names[base]))}
        <p class="subtle">模型只得到修改指令和旧代码。题目包含功能扩展、修复和接口变动。</p>
        ${pairedBars(pairs, runs(base), runs("align-12"))}
        <p class="bottom hint">单位为输出 token/s。只在计时结束后隔离判题，判题耗时不计入推理吞吐。</p>
      </section>
      <section class="panel">
        ${head("逐题对照", tag("相同的测试断言"))}
        ${list([
          ["仅对齐改写通过", e.new_correct + " 次"],
          ["仅对照通过", e.new_wrong + " 次"],
          ["同输出子集的延迟变化", delta(e.same_e2e_change)],
          ["对齐改写每秒通过", fmt(a.passed_s, 2) + " 次"],
        ])}
        ${note("任务需要生成新逻辑。变量改名的加速幅度不适用于这批请求。", true)}
      </section>
    </div>
    <section class="panel">
      ${head("每轮通过测试的修改数", tag("按实际批次耗时折算"))}
      ${table(
        ["轮次", names[base] + " · 次/s", "对齐改写 · 次/s", "配对变化", "通过数变化"],
        pairs.map((p) => [
          "R" + (p.repeat + 1),
          fmt(runs(base).find((t) => t.repeat === p.repeat).passed_s, 3),
          fmt(runs("align-12").find((t) => t.repeat === p.repeat).passed_s, 3),
          pct(p.passed_s_change),
          p.passed_delta,
        ]),
      )}
      <p class="hint">顶部变化率是每轮变化率的中位数。下方绝对速率是各方法分别取中位数。两种顺序得出的变化方向有时会不同。</p>
    </section>
    <section class="panel">
      ${head("速度与测试结果", '<a class="mini" href="' + prefix + 'public_summary.csv">汇总 CSV ↗</a>')}
      ${table(
        [
          "方法",
          "输出 token/s",
          "通过数/s",
          "通过率",
          "断言失败",
          "语法错误",
          "运行异常",
          "截断",
          "限制或超时",
        ],
        rows.map((t) => [
          names[t.mode],
          fmt(t.tokens_s),
          fmt(t.passed_s, 2),
          pc(t.passed_share),
          t.n_assertion,
          t.n_syntax,
          t.n_load_error + t.n_test_error,
          t.n_truncated,
          t.n_restricted + t.n_timeout + t.n_resource,
        ]),
        rows.map((t) => (t === a ? "hi" : t === b ? "ref" : "")),
      )}
      <p class="hint">普通解码只跑一轮。仅允许去除单层完整 Markdown 代码围栏，所有未能执行或截断的输出均计为失败。</p>
    </section>
    <section class="panel">
      ${head("每道题的三次结果", tabs("resultFilter", { changed: "通过情况不同", all: "全部 51 题" }, state.publicFilter))}
      <div id="outcomes"></div>
    </section>
    <p class="footnote">从 105 题中预选依赖受限的 62 题，再根据长度和正负对照筛至 51 题。原版未通过，参考修改通过。该子集采用自定义提示和执行限制，不能用于官方排行榜比较。<a href="${prefix}public_requests.csv">逐题判定 ↗</a></p>`;
  buttons("resultFilter", (v) => {
    state.publicFilter = v;
    publicPage();
  });
  const ids = [...new Set(all.map((t) => t.id))].sort();
  const verdict = {
    pass: "通过",
    assertion: "断言失败",
    syntax: "语法错误",
    restricted: "环境限制",
    load_error: "程序加载异常",
    test_error: "测试异常",
    truncated: "截断",
    timeout: "超时",
    resource: "超出资源",
  };
  const cell = (rs) =>
    rs
      .map(
        (q) =>
          `<span class="cell ${q.passed ? "" : "fail"}" title="${verdict[q.verdict]}" aria-label="${verdict[q.verdict]}">${q.passed ? "✓" : "×"}</span>`,
      )
      .join("");
  const tasks = ids
    .map((id) => {
      const forMode = (m) =>
        all.filter((t) => t.id === id && t.mode === m).sort((a, b) => a.repeat - b.repeat);
      const x = forMode("align-12"),
        y = forMode(base),
        diff = x.some((q, i) => q.passed !== y[i].passed);
      if (state.publicFilter === "changed" && !diff) return null;
      return [
        id,
        cell(x),
        cell(y),
        x.filter((q, i) => q.output_key === y[i].output_key).length + " / 3",
      ];
    })
    .filter(Boolean);
  $("outcomes").innerHTML = tasks.length
    ? table(["题号", "对齐改写", names[base], "输出完全一致"], tasks)
    : '<p class="subtle spaced">未发现通过状态不同的题目。切换到全部题目可查看每轮结果。</p>';
}

function scale() {
  const c = state.concurrency;
  const filtered = data.load_summary.filter((r) => r.concurrency === c);
  const by = (t) => filtered.find((r) => r.mode === t);
  const av = by("av-24"),
    tri = by("tri-24");
  const change = (m, b) =>
    median(
      data.load_pairs
        .filter((x) => x.concurrency === c && x.mode === m && x.base === b)
        .map((x) => x.tokens_change),
    );
  $("controls").innerHTML =
    `<div><div class="mini" style="margin-bottom:5px">闭环并发数</div>${tabs("concurrency", { 1: "1 个请求", 4: "4 个请求", 16: "16 个请求" }, c)}</div>
      <span class="mini" style="margin-bottom:8px">1.7B · 开发集 · 每轮 32 个请求</span>`;
  buttons("concurrency", (v) => {
    state.concurrency = Number(v);
    scale();
  });
  const modes = [
    "off",
    "wide-12",
    "align-12",
    "suffix-12",
    "wide-24",
    "align-24",
    "suffix-24",
    "tri-24",
    "av-24",
  ];
  const labels = [
    "普通解码",
    "N-gram · 12",
    "对齐改写 · 12",
    "Suffix · 12",
    "N-gram · 24",
    "对齐改写 · 24",
    "Suffix · 24",
    "固定验证 · 24",
    "自适应验证 · 24",
  ];
  $("view").innerHTML = `<div class="stats">
    ${stat("对齐改写 · K = 12", delta(change("align-12", "wide-12")), "相对同长度 N-gram", true)}
    ${stat("对齐改写 · K = 24", delta(change("align-24", "wide-24")), "相对同长度 N-gram")}
    ${stat("自适应少验证的比例", pc(1 - av.verified_share), "占自适应方法提议的所有候选")}
    ${stat("自适应的吞吐变化", delta(change("av-24", "tri-24")), "相对同后端、同 K 固定验证")}
    </div>
    <section class="panel">${head("并发 " + c + " · 速度和尾延迟", tag("3 个批次 / 配置"))}
      ${table(
        [
          "方法 · K",
          "注意力后端",
          "输出 token/s",
          "达标请求/s",
          "每次提议接受数",
          "TTFT P95",
          "TPOT P95",
          "正确编辑/s",
        ],
        modes.map((m, i) => {
          const t = by(m);
          return [
            labels[i],
            i < 7 ? "FlashAttention" : "Triton",
            fmt(t.tokens_s),
            fmt(t.goodput, 2),
            fmt(t.accepted_per_draft, 2),
            fmt(t.ttft_p95) + " ms",
            fmt(t.tpot_p95, 2) + " ms",
            fmt(t.edits_s, 2),
          ];
        }),
        modes.map((m) =>
          m === "align-12" || m === "av-24" ? "hi" : m === "wide-12" || m === "tri-24" ? "ref" : "",
        ),
      )}
      <p class="hint">每个配置只启动一次服务，重复三次短批。并发 16 时只有两波请求的规模，包含排空开销。这组只用于观察趋势。</p>
    </section>
    <div class="two even">
      <section class="panel">
        ${head("验证预算去了哪里？")}
        <p class="subtle">开发集上用普通解码的输出估计每个位置的条件接受概率，分别对回退、复制、改写校准。vLLM 负责分配验证预算。</p>
        ${list([
          ["固定验证 · 已验证 / 提议", `${fmt(tri.verified_tokens, 0)} / ${fmt(tri.draft_tokens, 0)}`],
          ["自适应 · 已验证 / 提议", `${fmt(av.verified_tokens, 0)} / ${fmt(av.draft_tokens, 0)}`],
          ["自适应验证的有效接受比例", pc(av.accepted_tokens / av.verified_tokens)],
        ])}
        ${note("少验证几个位置未必节省整步时间，还要计算预算、组织不同长度的批次，并考虑被提前截掉的正确 token。")}
      </section>
      <section class="panel">${head("并发变化的影响", tag("K = 12"))}
        ${table(
          ["并发", "N-gram", "对齐改写", "配对变化"],
          [1, 4, 16].map((n) => {
            const at = (m) => data.load_summary.find((r) => r.mode === m && r.concurrency === n);
            const rel = median(
              data.load_pairs
                .filter((r) => r.mode === "align-12" && r.base === "wide-12" && r.concurrency === n)
                .map((r) => r.tokens_change),
            );
            return [n, fmt(at("wide-12").tokens_s), fmt(at("align-12").tokens_s), pct(rel)];
          }),
          [1, 4, 16].map((n) => (n === c ? "hi" : "")),
        )}
        <p class="subtle spaced">每秒输出 token 数受并发、接受长度和批次形状共同影响。选 K 时要和相同并发下的原生方法比较。</p>
        <p class="spaced"><a href="load_runs.csv">各轮测量 ↗</a></p>
      </section>
    </div>${data.saturation_summary ? saturationBlock() : ""}${data.admission_summary ? admissionBlock() : ""}`;
  if (data.saturation_summary)
    bind("budgetBase", (v) => {
      state.budgetBase = v;
      scale();
    });
}

function audit() {
  const batches = data.per_run.filter((r) => r.split === "test");
  const witness = data.witness,
    checks = data.checks,
    gaps = data.divergence;
  const close = gaps.filter(
    (x) => x.align_rank <= 2 && x.wide_rank <= 2 && x.align_rank && x.wide_rank,
  );
  const trials = data.identity_pairs.filter((t) => t.comparison === "matched");
  const paths = data.identity_summary;
  const sts = data.stages.filter((t) => !t.control);
  const affected = data.stages.filter((t) => t.control);
  const coverage =
    Object.values(checks.random).reduce((x, y) => x + y) +
    Object.values(checks.development).reduce((x, y) => x + y);
  const counts = data.tail_summary.filter((t) => !t.control);
  const scoring = ["1.7B", "4B-Instruct-2507"].map((m) => {
    const a = gaps.filter((x) => x.model === m),
      d = close.filter((x) => x.model === m);
    return [
      modelNames[m],
      a.length,
      d.length,
      fmt(median(a.map((x) => x.abs_gap)), 4),
      a.filter((x) => x.align_pass !== x.wide_pass).length,
    ];
  });
  $("view").innerHTML = `<div class="stats">
    ${stat("正式请求", fmt(sum(batches, "requests"), 0), `${batches.length} 批 · ${sum(batches, "errors")} 条 HTTP 错误`, true)}
    ${stat("GPU 差分测试", fmt(coverage, 0), "含构造用例和开发集前缀")}
    ${stat("线上路径候选核对", fmt(sum(witness, "checked"), 0), "独立运行 · 逐次对照 CPU 实现")}
    ${stat("首分歧落在前两名", `${close.length} / ${gaps.length}`, "同一前缀 · CPU FP32 重算")}
  </div>
  ${data["strict/sequence_checks"] ? invariantBlock() : ""}
  <section class="panel">
    ${head("打开批次不变模式后", tag("1.7B · 混合 · 两种顺序"))}
    <p class="subtle">每种配置连续跑两轮不同排列。下表比较普通解码、原生 N-gram 和对齐改写，全部使用贪心采样。</p>
    ${table(
      ["模式", "推理方法", "输出 token/s", "对普通解码完全相同", "换顺序后相同", "TPOT P95"],
      paths.map((t) => {
        const sel = (k) =>
          data.identity_pairs.filter(
            (r) => r.mode === t.mode && r.comparison === k && r.batch_invariant === t.batch_invariant,
          );
        const ids = (k) =>
          sel(k).length ? `${sum(sel(k), "identical")} / ${sum(sel(k), "requests")}` : "—";
        return [
          t.batch_invariant ? "开启" : "默认",
          names[t.mode],
          fmt(t.tokens_s),
          ids("greedy"),
          ids("permutation"),
          fmt(t.tpot_p95, 2) + " ms",
        ];
      }),
      paths.map((t) => (t.mode === "align-12" ? "hi" : "")),
    )}
    <div class="tip spaced">同一轮对齐改写与 N-gram 逐 token 相同的请求，${[false, true]
      .map((flag) => {
        const g = trials.filter((s) => s.batch_invariant === flag);
        return `${flag ? "开启后" : "默认"}为 ${sum(g, "identical")} / ${sum(g, "requests")}`;
      })
      .join("，")}。结果只覆盖本次运行。</div>
  </section>
  <section class="panel">
    ${head("第一次分歧发生在哪里？", '<a class="mini" href="divergence.csv">逐条记录 ↗</a>')}
    <p class="subtle">取正式混合负载的配对请求，在共享前缀上重新计算下一 token 的分数。每对输出只找第一次分歧。</p>
    ${table(["模型", "分歧次数", "两者均为前二", "分数差中位数", "判分改变次数"], scoring)}
    <p class="hint">独立的 Transformers 前向计算使用 FP32，无法还原每个 vLLM 批次的原始数值。候选与标量实现相同，也不能保证最终文本逐字一致。</p>
  </section>
  <div class="two even">
    <section class="panel">
      ${head("从真实服务截取提议", '<a class="mini" href="witness.csv">逐请求记录 ↗</a>')}
      ${list([
        ["复用过的物理槽位", new Set(witness.map((r) => r.row)).size + " 个"],
        ["客户端结束前的提议", fmt(sum(witness, "used"), 0)],
        [
          "局部回退 / 复制 / 改写",
          ["lookup", "copy", "rewrite"].map((k) => fmt(sum(witness, k), 0)).join(" / "),
        ],
        ["部分接受", fmt(sum(witness, "partial"), 0) + " 步"],
        ["整段被拒绝", fmt(sum(witness, "rejected"), 0) + " 步"],
      ])}
      <p class="footnote">逐步检查请求映射、前缀、候选、动作和提交长度。诊断主动同步 GPU，耗时不进入正式结果。</p>
    </section>
    <section class="panel">
      ${head("GPU 时间花在哪里？", '<a class="mini" href="profiles.csv">内核明细 ↗</a>')}
      ${table(
        ["方法", "提议占比", "提议 μs / 输出", "预算核调用"],
        data.profiles.map((r) => [
          r.mode,
          pc(r.propose_share, 2),
          fmt(r.propose_us_per_output, 2),
          r.budget_count,
        ]),
      )}
      <p class="hint">独立运行的 4 条请求。分母是被捕获的所有 GPU 内核时长之和。并行内核时间可重叠，不能直接等同用户等待时间。</p>
    </section>
  </div>
  <section class="panel">
    ${head("长停顿追踪", '<a class="mini" href="tail_detail.csv">分阶段样本 ↗</a>')}
    <p class="subtle">以请求 ID 和累计 token 序号关联引擎、API 接收、队列、发送和客户端。1.7B 的 ${fmt(sum(sts, "requests"), 0)} 次自然请求里有 ${sum(sts, "large")} 次最大间隔达到 120 ms。另在 API 注入停顿，捕获 ${sum(affected, "injected")} 次重叠。</p>
    ${table(
      [
        "4B 独立诊断",
        "请求数",
        "最大间隔",
        "≥ 250 ms",
        "≥ 500 ms",
        "引擎 ≥ 250 ms",
        "事件循环 ≥ 250 ms",
      ],
      counts.map((t) => [
        names[t.mode],
        t.requests,
        fmt(t.max_ms) + " ms",
        t.over250,
        t.over500,
        t.core250,
        t.loop250,
      ]),
    )}
    <p class="hint">统计每个请求内最大的相邻流式分片间隔。多个请求可共享同一停顿。探针会引入额外开销，历史停顿的根因需要单独证据。</p>
  </section>
  ${data.lifecycle_summary ? lifecycleBlock() : ""}
  ${data.portable_bench ? portableBlock() : ""}
  <p class="footnote">归档核对了 ${data.server_count} 次服务启动的真实配置。执行 <code>python -S -m specbench.verify_v2</code> 可离线复核报告依据。<a href="servers.json">启动信息 ↗</a></p>`;
}
/* SYSTEMS */
/* REVIEW */
render();
