// Execute the packaged offline report without external dependencies.
// A minimal DOM surface drives the same bound controls as the page.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const root = process.argv[2] || "results/v2";
const html = fs.readFileSync(root + "/report.html", "utf8");
const src = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = {};
const get = (id) => (elements[id] ||= { innerHTML: "", textContent: "", value: null });
const ctx = vm.createContext({ document: { getElementById: get }, window: { scrollTo() {} } });
vm.runInContext(src, ctx, { timeout: 8000 });
const read = (exp) => vm.runInContext(exp, ctx);
const change = (id, value) => get(id).onchange({ target: { value } });
const click = (id, value) =>
  get(id).onclick({
    target: {
      closest() {
        return { dataset: { value } };
      },
    },
  });
const page = (key) => click("nav", key);
const check = (id = "view") => {
  const s = get(id).innerHTML;
  assert(s.length > 100, id);
  // Source snippets contain identifiers such as allow_nan.
  assert.doesNotMatch(s, /undefined|\bNaN\b|\bInfinity\b|\ufffd|<script/i, id);
};
const pages = Array.from(read("pages.map(x=>x[0])"));
const quick = process.argv.includes("--preview");
if (!quick) assert.deepEqual(pages, ["bench", "play", "public", "review", "scale", "traffic", "audit"]);
let benches = 0,
  slo = 0,
  frames = 0;
assert.match(get("title").textContent, /投机解码/);
const effects = JSON.parse(read("JSON.stringify(data.effects)"));
for (const model of ["1.7B", "4B-Instruct-2507"]) {
  change("model", model);
  for (const regime of ["mix", "burst", "code", "table", "qa"]) {
    click("regime", regime);
    for (const eff of effects.filter(
      (r) => r.model === model && r.regime === regime && r.base !== "off",
    )) {
      change("base", eff.base);
      check();
      const expected = read("delta(" + eff.tokens_change + ")");
      assert.ok(get("view").innerHTML.includes(expected));
      benches++;
      if (!["mix", "burst"].includes(regime)) continue;
      for (const t of [50, 100, 150, 250, 500]) {
        change("ttft", String(t));
        for (const z of [5, 10, 15, 20, 25, 30]) {
          change("tpot", String(z));
          check("slo");
          assert.equal(get("slo").innerHTML.includes("主实验门槛"), t === 150 && z === 10);
          slo++;
        }
      }
      get("reset").onclick();
      assert.match(get("slo").innerHTML, /主实验门槛/);
    }
  }
}
assert.equal(benches, 30);
assert.equal(slo, 360);
if (!quick || read("!!data.tuning_summary")) {
  assert.equal(read("data.tuning_summary.length"), 33);
  assert.equal(read("data.tuning_pairs.length"), 24);
  change("model", "1.7B");
  click("regime", "mix");
  assert.match(get("view").innerHTML, /id="tuned"/);
  for (const phase of ["repeat", "first"]) {
    click("tunePhase", phase);
    check("tuned");
    const panel = get("tuned").innerHTML;
    assert.equal((panel.match(/✓/g) || []).length, 4);
    const delta = read(
      `delta(median(data.tuning_pairs.filter(x=>x.phase==="${phase}"&&x.best_native).map(x=>x.tokens_change)))`,
    );
    assert.ok(panel.includes(delta));
    const values = read(`data.tuning_summary.filter(x=>x.phase==="${phase}").map(x=>fmt(x.tokens_s))`);
    assert.equal(values.length, 4);
    for (const rate of values) assert.ok(panel.includes(rate));
    assert.ok(panel.includes(phase === "first" ? "首次处理 64 条" : "同一服务再处理"));
  }
  click("regime", "qa");
  assert.doesNotMatch(get("view").innerHTML, /id="tuned"/);
  change("model", "4B-Instruct-2507");
  click("regime", "mix");
  assert.doesNotMatch(get("view").innerHTML, /id="tuned"/);
}
page("play");
for (let i = 0; i < 4; i++) {
  change("demo", String(i));
  for (const policy of ["align", "wide", "cursor"]) {
    click("policies", policy);
    const n = Number(get("step").max);
    assert(n > 0);
    if (!get("jump").hidden) {
      get("jump").onclick();
      assert.match(get("frame").innerHTML, /定位并替换/);
    }
    for (let j = 0; j <= n; j++) {
      get("step").oninput({ target: { value: j } });
      check("frame");
      assert.equal(get("stepIndex").textContent, j + 1 + " / " + (n + 1));
      assert.equal(get("back").disabled, j === 0);
      assert.equal(get("next").disabled, j === n);
      frames++;
    }
    assert.match(get("frame").innerHTML, /本次生成结束/);
  }
}
let proffered = 0;
if (!quick || read("!!data.live")) {
  change("playback", "service");
  const live = JSON.parse(read("JSON.stringify(data.live)"));
  const used = live.batches.flatMap((b) => b.events).filter((e) => e.step > 0);
  assert.equal(used.length, read("sum(data.witness,'used')"));
  assert.equal(
    used.reduce((n, e) => n + e.accepted, 0),
    read("sum(data.witness,'accepted')"),
  );
  for (let i = 0; i < live.batches.length; i++) {
    get("batchIndex").oninput({ target: { value: i } });
    check("liveSlots");
    for (const e of live.batches[i].events) {
      click("liveSlots", String(e.row));
      check("liveFrame");
      assert.equal(read("state.physical"), e.row);
      assert.ok(
        get("liveFrame").innerHTML.includes(e.step ? "匹配 " + e.accepted + " / 12" : "客户端边界"),
      );
      proffered++;
    }
  }
  assert.equal(proffered, read("sum(data.witness,'checked')"));
  if (!quick || read("!!data.allocation")) {
    for (let m = 1; m <= 12; m++) {
      get("slots").oninput({ target: { value: m } });
      check("allocationResult");
      let uniform = 0,
        kept = 0;
      for (const batch of live.batches) {
        const selected = batch.choices[m - 1];
        assert.equal(
          selected.reduce((a, b) => a + b, 0),
          m * batch.events.length,
        );
        batch.events.forEach((q, j) => {
          uniform += Math.min(m, q.accepted || 0);
          kept += Math.min(selected[j], q.accepted || 0);
        });
      }
      assert.equal(read(`data.allocation[${m - 1}].uniform`), uniform);
      assert.equal(read(`data.allocation[${m - 1}].conditional`), kept);
      for (const key of ["best", "worst"]) {
        if (get(key).disabled) continue;
        click("distributionJump", key);
        const changes = read("data.live.batches.map(t=>allocationScore(t).delta)");
        assert.equal(
          changes[read("state.tick")],
          key === "best" ? Math.max(...changes) : Math.min(...changes),
        );
      }
      for (const key of ["gain", "loss"]) {
        if (get(key).disabled) continue;
        click("distributionJump", key);
        const d = read("allocationScore(data.live.batches[state.tick]).delta");
        assert.ok(key === "gain" ? d > 0 : d < 0);
      }
    }
    assert.equal(get("loss").disabled, true);
    assert.equal(get("gain").disabled, true);
  }
  for (const key of ["move", "reuse", "edit", "partial", "tail"]) {
    click("interesting", key);
    assert.ok(
      read(
        `data.live.batches[state.tick].events.some(e=>e.row===state.physical && liveSkips["${key}"][1](e))`,
      ),
    );
  }
  change("playback", "fixed");
}
if (pages.includes("public")) {
  page("public");
  for (const prefix of read("!!data['strict/public_summary']") ? ["", "strict/"] : [""]) {
    if (get("publicMath").onchange) change("publicMath", prefix ? "strict" : "default");
    for (const k of ["suffix-12", "wide-12"]) {
      change("publicBase", k);
      check();
      click("resultFilter", "all");
      assert.equal((get("outcomes").innerHTML.match(/cie-/g) || []).length, 51);
      const rowMatches = Array.from(
        get("outcomes").innerHTML.matchAll(/<td>([0-3]) \/ 3<\/td>/g),
        (m) => Number(m[1]),
      );
      assert.equal(rowMatches.length, 51);
      const equal = read(`data["${prefix}public_effects"].find(t=>t.base==="${k}").identical`);
      assert.equal(
        rowMatches.reduce((a, b) => a + b, 0),
        equal,
      );
      assert.ok(get("view").innerHTML.includes(`href="${prefix}public_summary.csv"`));
      click("resultFilter", "changed");
      assert.doesNotMatch(get("outcomes").innerHTML, /undefined|NaN/);
    }
  }
}
if (pages.includes("review")) {
  page("review");
  assert.equal(read("data.review_runs.length"), 38);
  assert.equal(read("data.review_pairs.length"), 42);
  assert.equal(read("data.review_examples.length"), 32);
  for (const base of ["wide-12", "suffix-12"]) {
    change("reviewBase", base);
    for (const key of ["on", "off"]) {
      click("reviewCache", key);
      check();
      const code = key === "on" ? 1 : 0;
      const rel = read(
        `delta(median(data.review_pairs.filter(x=>x.comparison==="proposal" && x.cache===${Boolean(code)} && x.base==="${base}").map(x=>x.tokens_change)))`,
      );
      assert.ok(get("view").innerHTML.includes(rel));
      for (const method of ["align-12", "wide-12", "suffix-12", "off"]) {
        change("reviewMethod", method);
        for (let i = 0; i < 32; i++) {
          change("reviewIndex", String(i));
          const detail = get("reviewDetail").innerHTML;
          assert.ok(detail.includes(read(`esc(data.review_examples[${i}].instruction)`)));
          // One task intentionally asks for a fix to handling of NaN values.
          assert.doesNotMatch(detail, /undefined|<script|<iframe|\ufffd|NaN ms/);
          const outcome = read(`data.review_examples[${i}].methods["${method}-${code}"].verdict`);
          assert.equal(detail.includes("测试通过</span>"), outcome === "pass");
        }
      }
    }
  }
}
if (!quick || read("!!data.service_breakdown")) {
  assert.equal(read("data.service_breakdown.length"), 93);
  for (const row of read("data.service_breakdown")) {
    assert.equal(row.n, row.timely + row.first_only + row.rate_only + row.both_over);
    assert.equal(row.timely - row.base_timely, row.recovered - row.regressed);
    assert.ok(row.correct >= row.timely_correct && row.timely >= row.timely_correct);
  }
}
if (pages.includes("scale")) {
  page("scale");
  for (const c of [1, 4, 16]) {
    click("concurrency", String(c));
    check();
    assert.ok(get("view").innerHTML.includes("并发 " + c + " ·"));
  }
  if (!quick || read("!!data.admission_summary")) {
    assert.ok(get("view").innerHTML.includes("变长验证"));
    assert.equal(read("data.admission_summary.length"), 2);
    for (const r of read("data.admission_summary")) {
      assert.equal(r.budget - r.past_positions, r.reported_verified);
      assert.equal(r.reported_accepted - r.clipped_accepted, r.kept);
    }
    assert.equal(read("data.admission_summary.find(x=>x.mode==='pooled-24').redistributed"), 0);
  }
  if (!quick || read("!!data.saturation_summary")) {
    for (const v of ["fixed-heldout", "tri-8", "tri-12", "tri-16", "tri-24", "pooled-24", "sav-24"]) {
      change("budgetBase", v);
      check();
      assert.ok(get("view").innerHTML.includes("每步验证 / 接受"));
    }
  }
}
if (pages.includes("traffic")) {
  page("traffic");
  for (const base of ["wide-12", "suffix-12"]) {
    change("trafficBase", base);
    for (const limit of ["attained", "relaxed"]) {
      change("trafficLimit", limit);
      for (const p of ["trace-3", "trace-5", "trace-7", "trace-9", "trace-11", "even-7"]) {
        change("pace", p);
        for (let window = 0; window < 6; window++) {
          change("trafficWindow", String(window));
          for (const method of [base, "align-12"]) {
            const record = read(
              `data.capacity_runs.find(x=>x.profile==="${p}"&&x.window===${window}&&x.mode==="${method}")`,
            );
            const lane = read(
              `arrivalSummary(data.timeline[state.profile+"/"+state.trafficWindow],"${method}",state.limit)`,
            );
            assert.equal(lane.length, 192);
            assert.equal(lane.filter((x) => x.ok).length / lane.length, record[limit]);
            assert.equal(
              lane.reduce((s, x) => s + x.tokens, 0),
              record.out_tokens,
            );
          }
          for (const jump of ["base", "load", "align"]) {
            click("seekTiming", jump);
            check("timeChart");
            check("timeDetail");
          }
          get("timingSlider").oninput({ target: { value: "0" } });
          get("prevTime").onclick();
          assert.equal(read("state.trafficIndex"), 0);
          get("timingSlider").oninput({ target: { value: "191" } });
          get("nextTime").onclick();
          assert.equal(read("state.trafficIndex"), 191);
        }
        check();
        assert.equal((get("view").innerHTML.match(/<circle /g) || []).length, 20);
        assert.ok(get("view").innerHTML.includes("逐段核对 · " + read(`profiles["${p}"]`)));
      }
    }
  }
}
if (pages.includes("audit")) {
  page("audit");
  check();
  assert.match(get("view").innerHTML, /批次不变/);
  if (!quick) {
    assert.match(get("view").innerHTML, /保持相同输出/);
    assert.match(get("view").innerHTML, /ATen/);
  }
}
page("bench");
check();
console.log(
  pages.length,
  "sections,",
  benches,
  "comparisons,",
  slo,
  "SLO combinations,",
  frames,
  "token steps,",
  proffered,
  "GPU proposals OK",
);
