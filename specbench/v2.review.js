// Compare practical configurations with identical prompts and cache settings.
function reviewPage() {
  const { reviewBase: base, reviewCache: cache, reviewIndex: index } = state;
  const methods = ["wide-12", "align-12", "suffix-12"];
  const row = (m, c = cache) => data.review_summary.find((r) => r.mode === m && r.cache === c);
  const a = row("align-12"),
    b = row(base);
  const pairs = data.review_pairs.filter(
    (r) => r.comparison === "proposal" && r.base === base && r.cache === cache,
  );
  const cachePairs = (m) => data.review_pairs.filter((r) => r.comparison === "cache" && r.mode === m);
  const runs = (m) => data.review_runs.filter((r) => r.cache === cache && r.mode === m);
  const med = (rows, key) => median(rows.map((r) => r[key]));
  const cacheChange = med(cachePairs("align-12"), "tokens_change");
  const label = cache ? "开启" : "关闭";
  const examples = data.review_examples;
  $("controls").innerHTML =
    select(
      "reviewBase",
      "相同缓存条件下的对照",
      { "wide-12": names["wide-12"], "suffix-12": names["suffix-12"] },
      base,
    ) +
    tabs("reviewCache", { on: "开启前缀缓存", off: "关闭前缀缓存" }, cache ? "on" : "off") +
    '<p class="mini" style="margin-bottom:9px">4B · 批次不变 · 每批 32 条 · 每步总预算 512 token</p>';
  bind("reviewBase", (v) => {
    state.reviewBase = v;
    reviewPage();
  });
  buttons("reviewCache", (v) => {
    state.reviewCache = v === "on";
    reviewPage();
  });
  const summary = [...methods, "off"].map((m) => {
    const t = row(m);
    return [
      names[m],
      t.rounds,
      fmt(t.tokens_s),
      fmt(t.ttft_p50),
      fmt(t.tpot_p95, 2),
      fmt(t.e2e_p50),
      fmt(t.passed_s, 2),
      t.passed + " / " + t.requests,
      t.same_plain + " / " + t.requests,
      fmt(t.joules_per_request, 2),
    ];
  });
  const byMode = methods.map((m) => {
    const off = row(m, false),
      on = row(m, true),
      p = cachePairs(m);
    return [
      names[m],
      fmt(off.prefill_mean),
      fmt(on.prefill_mean),
      fmt(off.ttft_p50),
      fmt(on.ttft_p50),
      pct(med(p, "tokens_change")),
      delta(med(p, "energy_change")),
      fmt(on.preemptions, 0),
    ];
  });
  $("view").innerHTML = `<div class="stats">
   ${stat("提议器带来的吞吐变化", delta(med(pairs, "tokens_change")), `缓存${label} · 相对 ${names[base]}`, true)}
   ${stat("缓存带来的吞吐变化", delta(cacheChange), "对齐改写 · 开启相对关闭")}
   ${stat("对齐改写 · 输入复用", pc(a.reuse), fmt(a.cached, 0) + " / " + fmt(a.prompt_tokens, 0) + " token")}
   ${stat("每秒通过测试的修改数", fmt(a.passed_s, 2), `对照 ${fmt(b.passed_s, 2)} 次/s · 缓存${label}`)}
 </div>
 <div class="two">
   <section class="panel fill">
     ${head("固定缓存设置，只换提议器", legend(names[base]))}
     <p class="subtle">同一轮各方法按相同顺序接收请求。横条表示输出 token/s，右侧为本轮的相对变化。</p>
     ${pairedBars(pairs, runs(base), runs("align-12"))}
     <p class="hint bottom">对齐改写相对对照的吞吐变化，开缓存时与关缓存时相差 ${points(med(pairs, "interaction"))}。每轮计算后取中位数。</p>
   </section>
   <section class="panel">
     ${head("输入的 KV 复用了多少", tag("对齐改写 · " + label))}
     <p class="subtle">同一模块节选有四条评审需求。每轮依次访问八个模块，再返回第一个模块，模拟多人复用代码上下文。</p>
     <div class="reuseMeter" aria-label="重新计算 ${pc(a.computed / a.prompt_tokens)}，命中前缀 ${pc(a.reuse)}"><i style="width:${100 * a.reuse}%"></i></div>
     ${list([
       ["实际重新计算", fmt(a.computed, 0) + " token"],
       ["复用本地 KV", fmt(a.cached, 0) + " token"],
       ["前缀查询命中率", a.cache_queries ? pc(a.lookup_hit) : "无查询"],
       ["平均预填充时间", fmt(a.prefill_mean) + " ms"],
       ["平均解码时间", fmt(a.decode_mean) + " ms"],
       ["与关闭缓存的普通解码一致", a.same_cold_plain + " / " + a.requests],
     ])}
     <p class="hint">输入复用比例以全部输入 token 为分母。查询命中率的分母是缓存查询中的 token 数。</p>
   </section>
 </div>
 <section class="panel">
   ${head("同一提议器，打开缓存的影响", tag("六轮配对"))}
   ${table(["提议器", "预填充 · 关", "预填充 · 开", "首 token · 关", "首 token · 开", "吞吐变化", "每请求能耗变化", "开启时抢占次数"], byMode, ["", "selected", ""])}
   <p class="hint">服务端平均预填充时间与客户端首 token 中位数均以 ms 计，每轮独立计算。首 token 还包含排队和流式传输。负的能耗变化表示节省。</p>
 </section>
 <section class="panel">
   ${head("服务与功能回归", tag("缓存" + label))}
   ${table(["方法", "轮次", "token/s", "首 token", "TPOT P95", "总耗时", "通过/s", "通过数", "与普通解码一致", "J/请求"], summary, ["", "selected", "", ""])}
   <p class="hint">时间单位为 ms，首 token 和总耗时取 P50。普通解码只做一次校验。每条返回与同样缓存条件的普通解码逐 token 比较。通过次数包括重复题目。能耗计入 GPU 整板，判题在服务计时后单独执行。</p>
 </section>
 <section class="panel">
   ${head("检查一次真实的代码修改", tag("第一轮 · 缓存" + label))}
   <div class="reviewControls">
     ${select("reviewIndex", "评审需求", Object.fromEntries(examples.map((item, i) => [i, `${String(i + 1).padStart(2, "0")} / ${esc(item.function)} · ${(i % 4) + 1}`])), index)}
     ${select("reviewMethod", "查看生成结果", Object.fromEntries([...methods, "off"].map((m) => [m, names[m]])), state.reviewMethod)}
   </div>
   <div id="reviewDetail"></div>
 </section>
 ${note("这是针对本项目源代码编写的 32 条受控评审需求。每条都检查原函数失败、参考补丁通过。只判定这组测试能覆盖的行为。公开代码题的结果另列。")}
 <div class="links"><a href="review_runs.csv">每轮计数 ↗</a> · <a href="review_pairs.csv">配对变化 ↗</a> · <a href="review_requests.csv">逐题结果 ↗</a></div>`;
  bind("reviewIndex", (v) => {
    state.reviewIndex = Number(v);
    reviewDetail();
  });
  bind("reviewMethod", (v) => {
    state.reviewMethod = v;
    reviewDetail();
  });
  reviewDetail();
}

function reviewDetail() {
  const r = data.review_examples[state.reviewIndex];
  const current = r.methods[state.reviewMethod + "-" + Number(state.reviewCache)];
  const controls = {
    pass: "测试通过",
    truncated: "输出截断",
    syntax: "语法错误",
    shape: "函数结构不符",
    restricted: "隔离策略拒绝",
    load_error: "加载错误",
    assertion: "断言失败",
    test_error: "测试报错",
    resource: "资源限制",
  };
  const diff = (lines) =>
    lines.length
      ? `<pre class="patchView">${lines
          .map((line) => {
            const tag = line.startsWith("+")
              ? "add"
              : line.startsWith("-")
                ? "remove"
                : line.startsWith("@@")
                  ? "hunk"
                  : "context";
            return `<span class="${tag}">${esc(line) || " "}</span>`;
          })
          .join("")}</pre>`
      : note("与原始函数完全相同。", true);
  $("reviewDetail").innerHTML = `<p class="reviewPrompt">${esc(r.instruction)}</p>
   <div class="row"><b>${tag(controls[current.verdict] || esc(current.verdict), current.verdict === "pass" ? "good" : "bad")}</b><span class="mini">首 token ${fmt(current.ttft)} ms · 本次完成 ${fmt(current.e2e)} ms</span></div>
   <div class="two even spaced"><div><h3>参考修改</h3>${diff(r.reference)}</div><div><h3>${names[state.reviewMethod]} · 模型修改</h3>${diff(r.changes[current.source_sha256])}</div></div>
   <details class="sourceReview"><summary>查看原函数 ${esc(r.function)}</summary><pre>${esc(r.original)}</pre></details>
   <p class="hint">红色行被删除，绿色行为新增。两边都对照同一份原函数。参考修改和测试没有发给模型。功能通过不要求补丁文本一致。</p>`;
}
