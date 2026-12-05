"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");
const directory = path.resolve(__dirname, "../../src/kb_agent/web");
const html = fs.readFileSync(path.join(directory, "maintenance.html"), "utf8");
const script = fs.readFileSync(path.join(directory, "maintenance.js"), "utf8");
const id = "a".repeat(32), backup = "b".repeat(32);
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return {promise,resolve}; };
test("four workbench pages share navigation icons, names and footer", () => {
  let expected;
  for (const name of ["index.html", "library.html", "maintenance.html", "network.html"]) {
    const dom = new JSDOM(fs.readFileSync(path.join(directory, name), "utf8"));
    const doc = dom.window.document;
    const items = [...doc.querySelectorAll('.workspace-nav a')].map(a => [a.getAttribute('href'), a.textContent.trim()]);
    expected ||= items; assert.deepEqual(items, expected);
    assert.equal(doc.querySelectorAll('.workspace-nav [aria-current="page"]').length, 1);
    assert.equal(doc.querySelector('.sidebar-bottom').textContent.trim(), 'KnowTrace · 可核对的知识问答');
    dom.window.close();
  }
});
async function until(check) { for (let i=0;i<150;i++) { if(check()) return; await new Promise((resolve)=>setImmediate(resolve)); } assert.fail("Maintenance view did not settle"); }
async function page(t, handler, query="") {
  const markup = html;
  const dom = new JSDOM(markup,{url:`http://127.0.0.1:8765/maintenance${query}`,runScripts:"outside-only",pretendToBeVisual:true});
  t.after(()=>dom.window.close()); const calls=[];
  dom.window.fetch = async (url,options) => { calls.push({url,options}); const value=await handler(url,options); return {ok:true,json:async()=>structuredClone(value)}; };
  dom.window.eval(script); const $=(name)=>dom.window.document.getElementById(name);
  await until(()=>$("maintenance-status").textContent!=="正在读取状态…");
  return {$,window:dom.window,document:dom.window.document,calls};
}
test("retired desktop actions remain read-only history without export or restore controls", async t => {
  const retired = ["backup", "restore_preview", "restore", "diagnostics", "relocate"];
  const ui = await page(t, () => ({active:null,jobs:retired.map((action, index) => ({job_id:String(index + 1).repeat(32),action,state:"failed",result:{backup_id:backup,saved:true,name:"synthetic-old-export"}}))}));
  assert.equal(ui.document.querySelector('[data-action="backup"], [data-action="restore_preview"], [data-action="diagnostics"]'), null);
  assert.equal(ui.$("restore-confirmation"), null);
  assert.equal(ui.$("maintenance-jobs").querySelector("button"), null);
  assert.equal(ui.$("maintenance-jobs").querySelectorAll("article").length, retired.length);
  assert.match(ui.$("maintenance-jobs").textContent, /已停用/);
  assert.doesNotMatch(ui.$("maintenance-jobs").textContent, /synthetic-old-export/);
  assert.equal(ui.calls.some(c => c.options?.method === "POST"), false);
});

test("answer feedback controls are removed and no feedback body is read", async t => {
  const ui = await page(t, () => ({active:null,jobs:[]}));
  assert.equal(ui.document.querySelector('[id*="feedback"]'), null);
  assert.equal(ui.calls.some(c => c.url.includes("feedback")), false);
});


test("late refresh cannot replace new state and vanished duplicate results are cleared", async t => {
  const old = deferred(); let reads = 0;
  const ui = await page(t, () => ++reads === 1 ? {active:null,jobs:[{job_id:id,action:'duplicates',state:'succeeded',result:{pairs:[{left_name:'old synthetic',right_name:'other',kind:'same_text_sample'}]}}]} : reads === 2 ? old.promise : {active:{job_id:id,stage:'running'},jobs:[{job_id:id,action:'delete',state:'running'}]});
  assert.match(ui.$('duplicates').textContent, /old synthetic/);
  ui.window.dispatchEvent(new ui.window.Event('focus')); ui.window.dispatchEvent(new ui.window.Event('focus'));
  await until(() => ui.$('maintenance-status').textContent.includes('正在执行'));
  old.resolve({active:null,jobs:[]}); await new Promise(done => setImmediate(done));
  assert.match(ui.$('maintenance-status').textContent, /正在执行/);
  assert.equal(ui.$('duplicates').textContent, '');
});
test("failed feedback exports require reselection, not a stale consent retry",async(t)=>{
  const ui=await page(t,()=>({active:null,jobs:[{job_id:id,action:"feedback_export",state:"failed",error_code:"MAINTENANCE_FAILED"}]}));
  assert.equal([...ui.$("maintenance-jobs").querySelectorAll("button")].some(b=>b.textContent.includes("重试")),false);
});


test("delete progress link identifies its durable job among other deletions", async (t) => {
  const ui = await page(t, () => ({active:null,jobs:[{job_id:backup,action:"delete_run",state:"succeeded",result:{deleted:true,run_id:id}},{job_id:id,action:"delete_run",state:"failed",error_code:"RUN_DELETE_FAILED"}]}), `?job=${id}`);
  const current = ui.document.querySelector("[data-current-job]");
  assert.match(current.textContent, /你刚提交的任务/);
  assert.match(current.textContent, /未完成/);
  assert.match(current.textContent, /重试此操作/);
  assert.equal(current.querySelector(".technical-details").open,false);
  assert.ok(current.querySelector(".technical-details").textContent.includes(id));
  assert.equal(ui.document.querySelectorAll("[data-current-job]").length, 1);
});

test("hardware view shows resources without managed model or GPU targets", async (t) => {
  const ui = await page(t, (url) => url === "/support/summary" ? {configuration:{},hardware:{cpu_threads:8,memory_bytes:32*1024**3,disk_free_bytes:100*1024**3}} : {active:null,jobs:[]});
  ui.$("inspect-hardware").click();
  await until(() => ui.$("hardware-summary").textContent.includes("数据盘剩余"));
  assert.match(ui.$("hardware-summary").textContent, /CPU 线程 8.*内存 32.0 GB.*数据盘剩余 100.0 GB/);
  assert.doesNotMatch(ui.$("hardware-summary").textContent, /CUDA|显存|目标配置/);
});


test("maintenance error explains next action and folds a sanitized technical code",async t=>{
  const ui=await page(t,(url,options)=>options?.method==="POST"?Promise.reject(new Error("private failure sentinel")):{active:null,jobs:[]});
  ui.document.querySelector('[data-action="duplicates"]').click();await until(()=>!ui.$("maintenance-error").hidden);
  assert.doesNotMatch(ui.document.body.textContent,/private failure sentinel/);
  const technical=ui.$("maintenance-error").querySelector("details");assert.equal(technical.open,false);assert.match(technical.textContent,/MAINTENANCE_FAILED/);
  assert.match(ui.$("maintenance-error").querySelector("p").textContent,/检查/);assert.equal(ui.calls.filter(c=>c.options?.method==="POST").length,1);
});
