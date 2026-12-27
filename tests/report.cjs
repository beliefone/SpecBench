// Offline smoke test of every dashboard filter. Requires only Node.js.
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync("results/report.html","utf8");
const elements = Object.fromEntries(["model","regime","base","body","micro"].map(k=>[k,{value:""}]));
elements.model.value="1.7B";
elements.regime.value="closed";
const src = html.match(/<script>([\s\S]*)<\/script>/)[1];
vm.runInNewContext(src, {document:{getElementById:id=>elements[id]}},{timeout:3000});
assert.match(elements.micro.innerHTML,/2048/);
let n=0;
for (const size of ["1.7B","0.6B"]) {
    for (const regime of ["closed","burst"]) {
        elements.model.value=size;
        elements.regime.value=regime;
        elements.regime.onchange();
        const opts=Array.from(elements.base.innerHTML.matchAll(/value="(\w+)"/g), m=>m[1]);
        assert.equal(opts.length,size==="1.7B"?5:3);
        for(const base of opts){
            elements.base.value=base;
            elements.base.onchange();
            const result=elements.body.innerHTML;
            assert.doesNotMatch(result,/undefined|NaN|Infinity/);
            assert.match(result,/达标吞吐/);
            assert.match(result,/上下文重排/);
            n++;
        }
    }
}
console.log(n, "dashboard combinations checked");
