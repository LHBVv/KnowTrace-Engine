"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { JSDOM } = require("jsdom");
const fs = require("node:fs"), path = require("node:path");
const script = fs.readFileSync(path.resolve(__dirname, "../../src/kb_agent/web/theme.js"), "utf8");

test("theme choice affects appearance only and survives a page change", async t => {
  const dom = new JSDOM('<button data-theme-toggle>深色</button><textarea id="question">自编问题</textarea>', {url:"http://127.0.0.1/", runScripts:"outside-only"});
  t.after(() => dom.window.close());
  const w = dom.window;
  w.eval(script);
  await new Promise(done => setImmediate(done));
  const button = w.document.querySelector("button");
  button.click();
  assert.equal(w.document.documentElement.dataset.theme, "dark");
  assert.equal(button.getAttribute("aria-label"), "切换到浅色");
  assert.equal(button.title,"切换到浅色"); assert.ok(button.querySelector("svg circle"));
  assert.equal(w.localStorage.length, 1);
  assert.equal(w.localStorage.getItem("knowtrace-theme"), "dark");
  assert.equal(w.document.querySelector("textarea").value, "自编问题");
  button.click();
  assert.equal(w.document.documentElement.dataset.theme, "light");
  assert.equal(button.title,"切换到深色"); assert.equal(button.querySelector("svg circle"),null);
});

test("a blocked appearance store still allows theme switching", async t => {
  const dom = new JSDOM('<button data-theme-toggle></button>', {runScripts:"outside-only"});
  t.after(() => dom.window.close());
  dom.window.eval(script);
  await new Promise(done => setImmediate(done));
  dom.window.document.querySelector("button").click();
  assert.equal(dom.window.document.documentElement.dataset.theme, "dark");
});
