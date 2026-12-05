"use strict";

// Opt-in browser check against an isolated, running KnowTrace API. Only the
// import-state responses are simulated; the workbench and its assets are served by the engine.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");
const { chromium } = require("playwright");

const first = "a".repeat(32), next = "b".repeat(32);
function snapshot(active, finished) {
  const jobs = [first, next].filter(id => active === id || finished.includes(id)).map(id => ({
    job_id: id, state: active === id ? "running" : "succeeded", total: 1,
    counts: { succeeded: Number(active !== id), pending: 0, running: Number(active === id),
      skipped: 0, permanent_failed: 0, retryable_failed: 0 },
    can_cancel: active === id, can_retry: false,
  }));
  return { enabled: true, available: true, active: active && { job_id: active, stage: "running" },
    jobs, documents: [], total: 0, offset: 0, limit: 50, error_code: null };
}

async function main() {
  const [, , origin, output] = process.argv;
  assert.match(origin ?? "", /^http:\/\/127\.0\.0\.1:\d+$/, "Pass the loopback API origin and a new evidence directory");
  fs.mkdirSync(output); // Each run preserves its own evidence, including failures.
  const receipt = { origin, stateResponses: [], blocked: [], errors: [], liveAssets: [], passed: false };
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  let releaseRead, signalRead;
  const held = new Promise(resolve => { releaseRead = resolve; });
  const secondRead = new Promise(resolve => { signalRead = resolve; });
  try {
    receipt.browser = browser.version();
    const context = await browser.newContext({ serviceWorkers: "block" });
    // Probe the real API before substituting the state transitions of the two fictional jobs.
    const initial = await context.request.get(origin + "/library/state?offset=0", { maxRedirects: 0 });
    assert.equal(initial.status(), 200);
    const state = await initial.json();
    assert.ok(state.enabled && state.available && !state.active && !state.total && !state.jobs.length);
    receipt.emptyLibraryVerified = true;
    const page = await context.newPage();
    page.on("pageerror", error => receipt.errors.push(error.message));
    page.on("response", response => {
      const url = new URL(response.url());
      if (response.status() === 200 && ["/", "/library", "/assets/library.js", "/assets/library-view.js"].includes(url.pathname))
        receipt.liveAssets.push(url.pathname);
    });
    let reads = 0;
    await context.route("**/*", async route => {
      const req = route.request(), url = new URL(req.url());
      if (url.origin !== origin || req.method() !== "GET") {
        receipt.blocked.push(req.method() + " " + url.pathname);
        return route.abort();
      }
      if (url.pathname !== "/library/state") return route.continue();
      const read = ++reads;
      if (read === 2) { signalRead(); await held; }
      const data = read === 1 ? snapshot(first, []) : read === 2 ? snapshot(next, [first]) : snapshot(null, [first, next]);
      receipt.stateResponses.push(data.active?.job_id ?? "finished");
      return route.fulfill({ json: data });
    });
    await page.goto(origin + "/");
    await page.locator('nav a[href="/library"]').click();
    const stop = page.locator("#progress-stop");
    await stop.waitFor({ state: "visible" });
    // Wait for the automatic refresh to be in flight while job A is still on screen.
    await page.waitForFunction(() => document.querySelector(".service-panel").dataset.checking === "true"
      && !document.getElementById("import-progress").hidden && !document.getElementById("progress-stop").disabled);
    await Promise.race([secondRead, delay(6000, null, { ref: false }).then(() => {
      throw new Error("Automatic second state request never reached the fixture");
    })]);
    assert.equal(reads, 2, "Expected the in-flight automatic second GET");
    await stop.click();
    assert.ok(await stop.isDisabled(), "Stop must be queued while that read is in flight");
    releaseRead();
    await page.locator('[data-cancel="' + next + '"]').waitFor({ state: "attached" });
    // No focus, reload or manual refresh after the stale stop is discarded.
    await page.locator("#import-progress").waitFor({ state: "hidden", timeout: 6000 });
    assert.deepEqual(receipt.stateResponses, [first, next, "finished"]);
    assert.equal(await page.locator("#import-jobs article").count(), 2);
    assert.equal(await page.locator("#import-jobs article").filter({ hasText: "导入完成" }).count(), 2);
    assert.deepEqual(receipt.blocked, []);
    assert.deepEqual(receipt.errors, []);
    for (const asset of ["/", "/library", "/assets/library.js", "/assets/library-view.js"]) assert.ok(receipt.liveAssets.includes(asset), asset);
    receipt.passed = true;
  } catch (error) {
    receipt.failure = error.message;
    throw error;
  } finally {
    releaseRead();
    fs.writeFileSync(path.join(output, "receipt.json"), JSON.stringify(receipt, null, 2) + "\n");
    await browser.close();
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
