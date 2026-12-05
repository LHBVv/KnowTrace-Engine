"use strict";

const $ = (id) => document.getElementById(id);
const ui = { data: null, loading: false, posting: false, timer: null, offset: 0, detail: null, detailEpoch: 0, readEpoch: 0, needsRefresh: false, initialDetailOpened: false, stopping: null };
const view = window.KnowTraceLibraryView;
const states = { queued: "等待开始", running: "正在处理文件", indexing: "正在建立检索数据", succeeded: "导入完成", completed_with_errors: "已结束，部分文件未完成", retryable_failed: "导入未完成，可重试", pending: "待处理", skipped: "已跳过", permanent_failed: "需要修正后重新导入" };
const stages = { pending: "待处理", preflight: "检查文件", parsing: "解析文档", model_loading: "准备本机资料查找", chunking: "整理资料文字", publishing: "保存内容", done: "已处理" };
const indexStages = { opening: "检查已有检索数据", embedding: "准备资料查找", keyword: "建立关键词检索数据", validating: "校验检索数据", publishing: "发布检索数据", ready: "检索数据已就绪" };
const errors = {
  IMPORT_BUSY: "有问答或导入正在运行，请等待结束后再试。",
  IMPORT_CANCELLED: "任务已停止，已保存的内容保留。可以继续未完成部分。",
  IMPORT_CANCEL_FAILED: "尚未确认任务已停止，正在自动核对；仍无法恢复时请重启服务。",
  IMPORT_RESTORING: "文件处理已结束，正在恢复检索，请等待检查完成。",
  IMPORT_PARSE_FAILED: "解析文档时失败。请确认文件能正常打开，再重试；重复失败时可先导入其他文件。",
  IMPORT_PARSER_FAILED: "文档解析进程异常退出，可重试。重复失败时请记录格式和问题编号。",
  IMPORT_PARSER_UNAVAILABLE: "缺少此格式的解析组件，请检查应用安装是否完整。",
  IMPORT_OCR_UNAVAILABLE: "配置已启用 OCR，但 OCR 组件未安装、版本不符或无法启动。请安装 ocr 附加依赖后重试，或在配置中关闭 OCR。",
  IMPORT_PROCESS_FAILED: "文件处理发生异常，旧任务未记录具体失败步骤。请重试以获取新的阶段与问题编号。",
  IMPORT_CHUNK_FAILED: "整理资料文字时失败，请重试；重复失败时请记录文件格式与问题编号。",
  IMPORT_MODEL_LOAD_FAILED: "本地检索模型校验或加载失败，请检查模型配置、文件完整性与可用内存。",
  IMPORT_MEMORY_LIMIT: "处理时内存不足，请关闭占用内存较多的程序后继续任务。",
  IMPORT_STORAGE_FAILED: "保存内容失败，请检查数据目录可写、磁盘空间充足后重试。",
  IMPORT_PARSED_SIZE_LIMIT: "提取的文字超过当前处理上限，请拆分文档后重新导入。",
  IMPORT_FORMAT_UNSUPPORTED: "此文件格式暂不支持，请选择 TXT、MD、PDF、DOCX、PPTX 或 XLSX。",
  IMPORT_INTERRUPTED: "上次处理被中断，可以继续未完成部分。",
  IMPORT_CORPUS_CHANGED: "建立检索数据期间资料状态变化，请刷新后继续任务。",
  INDEX_EMBEDDING_FAILED: "准备资料查找失败，已完成批次可在重试时复用。请检查模型与可用内存。",
  INDEX_CHUNK_TOO_LONG: "存在超过模型长度上限的片段，请记录问题编号请维护者检查资料处理方式。",
  INDEX_MEMORY_LIMIT: "建立检索数据时内存不足，关闭占用内存较多的程序后重试。",
  INDEX_BUILD_FAILED: "检索数据写入或构建失败，请检查磁盘空间与数据目录权限后重试。",
  INDEX_VECTOR_INVALID: "模型输出的向量校验失败，请检查模型文件和配置。",
  INDEX_CONTENT_INVALID: "已发布检索数据校验失败，需要修复检索数据；重复导入不会自动覆盖损坏检索数据。",
  INDEX_MANIFEST_INVALID: "检索数据记录损坏，需要修复检索数据。",
  INDEX_OPEN_FAILED: "无法打开检索数据，请检查数据目录权限和磁盘状态。",
  INDEX_FINGERPRINT_MISMATCH: "检索数据与当前模型或切块配置不一致，请恢复原配置。",
  LIBRARY_WORKER_FAILED: "导入子进程启动失败或异常退出，请关闭占用内存较多的程序后重试。",
  LIBRARY_CLEANUP_FAILED: "未能确认导入进程已退出，已暂停新导入。请重启服务。",
  IMPORT_DOCUMENT_AMBIGUOUS: "此路径已有多条资料记录，已停止导入，请先检查资料记录。",
  IMPORT_ARCHIVE_INVALID: "ZIP 结构损坏或成员校验失败，请使用完整可读的压缩包。",
  IMPORT_ARCHIVE_PATH_INVALID: "ZIP 含有越界、重名或有歧义的成员路径，未展开。请整理后重新打包。",
  IMPORT_ARCHIVE_UNSUPPORTED: "此 ZIP 使用暂不支持的分卷、ZIP64、自解压或名称编码扩展，请重新打包为普通 ZIP。",
  IMPORT_ARCHIVE_LIMIT: "ZIP 超过成员数量、大小、压缩比或处理时间上限，请拆分后重选。",
  IMPORT_ARCHIVE_CHANGED: "压缩包或其当前导入清单已变化，不能继续旧任务。请通过命令行重新导入 ZIP。",
  IMPORT_ARCHIVE_IDENTITY_CONFLICT: "此来源已有其他类型的资料记录，请检查来源后重试。",
  LIBRARY_DESKTOP_REQUIRED: "当前服务未启用资料管理，请检查启动配置。",
  IMPORT_ENCRYPTED: "文件已加密，未尝试解密。",
  IMPORT_NO_TEXT: "没有提取到可用文字，可能需要可读的文本版本。",
  IMPORT_PARSE_TIMEOUT: "解析超时，可以重试；重复失败时请检查文件。",
  IMPORT_INPUT_CHANGED: "处理期间文件发生变化，请确认文件后重试。",
  IMPORT_DOCUMENT_CHANGED: "资料位置或版本已经变化，请通过命令行重新导入文件。",
  IMPORT_MODEL_MISMATCH: "资料使用另一套检索配置。请先恢复原配置，或到“设置与维护”更新检索数据后重新导入。",
  IMPORT_CONFIG_MISMATCH: "配置与任务创建时不同，请恢复原配置或创建新任务。",
  IMPORT_INDEX_FAILED: "内容已保存，检索数据尚未完成，可重试建立检索数据。",
  IMPORT_PDF_PREFLIGHT_LIMIT: "PDF结构预检超出当前限制，请检查文件或使用较小的可读文档。",
  IMPORT_SOURCE_UNAVAILABLE: "文件可能被移动、删除或占用，请检查后重试。",
  IMPORT_PARSE_INVALID: "文件内容无法解析，请修正后重新导入。",
  IMPORT_PDF_INVALID: "PDF结构无效，未尝试自动修复。",
  IMPORT_OFFICE_CONTAINER_INVALID: "Office文件结构无效或受保护，请检查可读版本。",
  IMPORT_FILE_SIZE_LIMIT: "文件超出当前大小限制。",
  IMPORT_OFFICE_SIZE_LIMIT: "Office文件展开后超出大小限制。",
  LIBRARY_RETRIEVAL_RESTART_FAILED: "导入已结束，但检索进程未能恢复。请重启服务。",
  IMPORT_TERMINAL: "任务已经结束。修正文件后，请通过命令行重新导入。",
  NETWORK_FAILED: "与本机服务的连接中断，已保留最近状态，正在自动核对。页面不会重复提交导入。",
  VIEW_INVALID: "收到的进度无法显示，请刷新或检查应用版本。",
  DOCUMENT_METADATA_INVALID: "请勾选要修改的属性，检查日期和文字长度后再保存。",
  DOCUMENT_DRAFT_UNSAVED: "请先保存或取消正在编辑的属性，再选择其他资料。",
  DOCUMENT_DELETED: "资料已移除，列表会更新，原文件仍保留。",
  DOCUMENT_NOT_FOUND: "这份资料已不存在，请从当前列表重新选择。",
  DOCUMENT_HASH_MISMATCH: "文件内容与原记录不同，请正常重新导入。",
  LIBRARY_FILTER_INVALID: "搜索或筛选内容无法使用，请调整后再试。",
  MAINTENANCE_REQUEST_INVALID: "选择的资料或操作已变化，请重新核对列表。",
  MAINTENANCE_FAILED: "移除或更新没有完整完成。已生效的移除保留，请到设置与维护查看操作并修复资料查找。",
  MAINTENANCE_CANCELLED: "已按你的要求停止，移除或更新没有完整完成。已生效的移除保留，请到设置与维护查看操作并修复资料查找。",
};
const id = (value) => typeof value === "string" && /^[0-9a-f]{32}$/.test(value);
const number = (value) => Number.isSafeInteger(value) && value >= 0;
const tableSkips = { pdf_table_pages_skipped_structure_error: "页面结构异常", pdf_table_pages_skipped_resource_limit: "单页表格超出资源上限", pdf_table_pages_skipped_parser_error: "表格识别出错", pdf_table_pages_skipped_document_limit: "全文表格达到累计上限" };
const contentSkips = new Set(["pdf_table_pages_skipped", "pptx_invalid_graphics", "pdf_ocr_pages_failed", ...Object.keys(tableSkips)]);
const skippedValid = (value) => value === null || value === undefined || (typeof value === "object" && !Array.isArray(value) && Object.entries(value).every(([key, count]) => contentSkips.has(key) && number(count)));
const skippedAny = (value) => Boolean(value) && Object.values(value).some((count) => count > 0);
function skippedText(skipped) {
  const parts = [];
  if (skipped.pdf_table_pages_skipped) parts.push(`${skipped.pdf_table_pages_skipped} 页的表格未提取（${Object.keys(tableSkips).filter((key) => skipped[key]).map((key) => `${tableSkips[key]} ${skipped[key]} 页`).join("、") || "原因未记录"}），这些页的文字已保存`);
  if (skipped.pptx_invalid_graphics) parts.push(`${skipped.pptx_invalid_graphics} 个图表或 SmartArt 结构无效，已跳过`);
  if (skipped.pdf_ocr_pages_failed) parts.push(`${skipped.pdf_ocr_pages_failed} 页没有文字层，文字识别（OCR）失败，这些页没有文字`);
  return parts.length ? `部分内容未提取：${parts.join("；")}。` : "部分内容未提取。";
}
const skipReasons = { excluded: "按本次规则排除", restricted: "受规则限制、链接或身份冲突", subfolder: "未包含子文件夹", depth_limit: "目录层数达到上限", unsupported: "不支持的格式", size_limit: "大小或压缩比超限", unavailable: "无法访问", archive_link: "链接或特殊成员", encrypted: "加密成员", nested_archive: "包内压缩包", compression: "不支持的压缩算法" };
Object.assign(skipReasons, { image: "图片（暂不识别文字）", visio: "Visio（暂不解析）", archive_unsupported: "暂不支持的压缩格式" });
function node(tag, text, cls) { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; }
function error(code) { const e = new Error("Library request failed"); e.code = typeof code === "string" && /^[A-Z][A-Z0-9_]{0,63}$/.test(code) ? code : "VIEW_INVALID"; return e; }
function explanation(code) { return errors[code] || "操作未能完成。请检查资料和剩余空间，或到设置与维护查看操作记录。"; }
function appendTechnical(parent, code, identifier) { const details = node("details", undefined, "technical-details"); details.append(node("summary", "技术详情")); if (/^[A-Z][A-Z0-9_]{0,63}$/.test(code || "")) details.append(node("code", code)); if (id(identifier)) details.append(node("code", `任务标识：${identifier}`)); parent.append(details); }
function showError(code) { const panel = $("library-error"); panel.hidden = !code; panel.replaceChildren(); if (code) { const safe = error(code).code; panel.append(node("p", explanation(safe))); appendTechnical(panel, safe); } }
async function json(url, options = {}) {
  const controller = new AbortController(), timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal, cache: "no-store", credentials: "same-origin", redirect: "error" });
    let value; try { value = await response.json(); } catch { throw error("VIEW_INVALID"); }
    if (!response.ok) { const e = error(value?.error_code); e.status = response.status; throw e; }
    return value;
  } catch (e) { throw e.code && typeof e.code === "string" ? e : error("NETWORK_FAILED"); }
  finally { clearTimeout(timeout); }
}
function controls() {
  const data = ui.data;
  document.querySelectorAll("[data-retry]").forEach((button) => { button.disabled = ui.loading || ui.posting || !data?.available || !!data?.active || data?.busy; });
  // Stop stays clickable during background reads; requestStop sends it once the read ends.
  document.querySelectorAll("[data-cancel]").forEach((button) => { button.disabled = ui.posting || !!ui.stopping || data?.active?.stage === "cancelling"; });
  $("previous-documents").disabled = ui.loading || ui.posting || !data?.offset;
  $("next-documents").disabled = ui.loading || ui.posting || !data?.total || data.offset + 50 >= data.total;
  if (data?.enabled) updateImportProgress(data);
  view?.controls();
}
function validateJob(job, detail = false) {
  if (!id(job?.job_id) || !(job.state in states) || !number(job.total) || !job.counts || !["succeeded", "skipped", "permanent_failed", "retryable_failed", "pending", "running"].every((key) => number(job.counts[key]))) throw error("VIEW_INVALID");
  if (detail && (!Array.isArray(job.items) || job.items.some((item) => typeof item.name !== "string" || !(item.state in states) || !(item.stage in stages) || !skippedValid(item.skipped)))) throw error("VIEW_INVALID");
  if (job.partial !== undefined && (!number(job.partial) || job.partial > job.counts.succeeded)) throw error("VIEW_INVALID");
  if (job.progress && (!(job.progress.phase in indexStages) || !["completed", "total", "reused"].every((key) => number(job.progress[key])) || job.progress.completed > job.progress.total || job.progress.reused > job.progress.completed)) throw error("VIEW_INVALID");
  if (job.failures && (!Array.isArray(job.failures) || job.failures.some((item) => !number(item.ordinal) || !(item.stage in stages) || typeof item.error_code !== "string"))) throw error("VIEW_INVALID");
}
function validate(data) {
  if (typeof data?.enabled !== "boolean") throw error("VIEW_INVALID");
  if (!data.enabled) return;
  if (typeof data.available !== "boolean" || !Array.isArray(data.jobs) || !Array.isArray(data.documents) || !number(data.total) || !number(data.offset) || data.limit !== 50 || (data.active && (!id(data.active.job_id) || !["preparing", "running", "restoring", "cancelling"].includes(data.active.stage)))) throw error("VIEW_INVALID");
  data.jobs.forEach((job) => validateJob(job));
  const documentIds = new Set();
  if (data.documents.some((doc) => { const invalid = !id(doc.doc_id) || documentIds.has(doc.doc_id) || typeof doc.name !== "string" || !(doc.processing_state in states) || !number(doc.revision) || ![false,true,0,1].includes(doc.deleted); documentIds.add(doc.doc_id); return invalid; })) throw error("VIEW_INVALID");
  if (data.active?.doc_ids && (!Array.isArray(data.active.doc_ids) || data.active.doc_ids.some(value => !id(value)) || data.active.doc_ids.length > 1000)) throw error("VIEW_INVALID");
}
function updateImportProgress(data) {
  const job = data.jobs.find(j => j.job_id === data.active?.job_id), active = data.active;
  $("import-progress").hidden = !active;
  if (!active) {
    const finished = data.jobs.find(j => j.job_id === ui.activeImportId);
    if (finished && !["pending", "running", "indexing"].includes(finished.state)) { ui.activeImportId = null; view.importFinished(finished); }
    return;
  }
  const bar = $("import-progress-bar");
  if (active.kind === "maintenance") {
    const removal = active.action === "delete";
    $("import-progress-title").textContent = active.stage === "cancelling" ? removal ? "正在停止移除" : "正在停止更新" : removal ? active.stage === "restoring" ? "资料已移除，正在恢复问答" : "正在移除资料" : "正在更新知识库";
    $("import-progress-count").textContent = active.doc_ids?.length ? `本次 ${active.doc_ids.length} 份` : "";
    bar.removeAttribute("value"); $("progress-detail").hidden = true;
    $("progress-stop").hidden = !["preparing", "running"].includes(active.stage); $("progress-stop").disabled = ui.posting || !!ui.stopping;
    return;
  }
  ui.activeImportId = active.job_id;
  $("import-progress-title").textContent = active.stage === "restoring" ? "文件已处理，正在恢复问答" : active.stage === "cancelling" ? "正在停止导入" : job?.state === "indexing" ? "文件已处理，正在准备问答" : "正在导入";
  const done = job ? job.counts.succeeded + job.counts.skipped + job.counts.permanent_failed + job.counts.retryable_failed : 0;
  $("import-progress-count").textContent = job ? `${done} / ${job.total} 个文件${job.progress ? ` · ${indexStages[job.progress.phase]} ${job.progress.completed}/${job.progress.total}` : ""}` : "准备中";
  if (job?.progress) { bar.max = Math.max(1, job.progress.total); bar.value = job.progress.completed; }
  else if (job) { bar.max = Math.max(1, job.total); bar.value = done; }
  else bar.removeAttribute("value");
  $("progress-detail").hidden = !job; $("progress-detail").disabled = ui.posting;
  $("progress-stop").hidden = !job?.can_cancel; $("progress-stop").disabled = ui.posting || !!ui.stopping || active.stage === "cancelling";
}
function requestStop(identifier) {
  if (!id(identifier) || ui.stopping) return;
  ui.stopping = identifier; controls();
  if (!ui.loading && !ui.posting) sendStop();
}
function sendStop() {
  const identifier = ui.stopping, active = ui.data?.active, job = ui.data?.jobs.find((j) => j.job_id === identifier);
  ui.stopping = null;
  // Re-check against the latest state: never redirect a queued stop to a different or finished task.
  if (active?.job_id === identifier && ["preparing", "running"].includes(active.stage)) void mutate(active.kind === "maintenance" ? `/library/maintenance/${identifier}/cancel` : `/library/imports/${identifier}/cancel`, {});
  else if (!active && job?.can_cancel) void mutate(`/library/imports/${identifier}/cancel`, {});
  else controls();
}
function renderJobs(data) {
  updateImportProgress(data);
  const container = $("import-jobs"); container.replaceChildren();
  if (!data.jobs.length) container.append(node("p", "还没有导入任务。", "empty-state"));
  for (const job of data.jobs) {
    const card = node("article", undefined, "import-job");
    const running = data.active?.job_id === job.job_id;
    const interrupted = !running && ["running", "indexing"].includes(job.state);
    const title = running && data.active.stage === "cancelling" ? "正在停止导入并释放资源…" : running && data.active.stage === "restoring" ? "处理已结束，正在检查检索数据" : running && data.active.stage === "preparing" ? "正在释放检索模型，准备导入" : interrupted ? "上次处理已中断，可继续" : job.error_code === "IMPORT_CANCELLED" ? "任务已停止" : states[job.state];
    card.append(node("h3", title), node("p", `${job.total} 个文件`, "library-hint"));
    const done = job.counts.succeeded + job.counts.skipped + job.counts.permanent_failed + job.counts.retryable_failed;
    card.append(node("p", `文件已处理 ${done} / ${job.total} · 已保存 ${job.counts.succeeded} · 未完成 ${job.counts.skipped + job.counts.permanent_failed + job.counts.retryable_failed}`, "job-counts"));
    if (job.partial) card.append(node("p", `已保存的文件中有 ${job.partial} 份部分内容未提取，原因见逐文件进度。`, "library-hint"));
    if (job.coverage) card.append(node("p", `预览候选 ${job.coverage.candidates} · 本次确认 ${job.coverage.selected}；预览跳过：${Object.entries(job.coverage.skipped_counts || {}).map(([reason, count]) => `${skipReasons[reason] || "其他"} ${count}`).join("、") || "无"}。目录排除按目录计数，未枚举内部文件。`, "library-hint"));
    const progress = node("progress"); progress.max = Math.max(1, job.total); progress.value = done; progress.setAttribute("aria-label", "文件处理进度，检索数据另行建立"); card.append(progress);
    if (job.state === "indexing") card.append(node("p", running ? "文件处理结束，正在建立检索数据。" : "检索数据尚未完成，可以继续上次任务。", "library-hint"));
    if (number(job.elapsed_seconds)) card.append(node("p", `本次处理已用 ${Math.floor(job.elapsed_seconds / 60)} 分 ${job.elapsed_seconds % 60} 秒`, "library-hint"));
    if (running && job.current_item) card.append(node("p", `第 ${job.current_item.ordinal} 个文件：${stages[job.current_item.stage] || "处理中"}`, "library-hint"));
    if (job.progress) {
      const p = job.progress;
      card.append(node("p", `${indexStages[p.phase]} · 检索数据 ${p.completed} / ${p.total} · 复用 ${p.reused} 个`, "job-counts"));
      const indexProgress = node("progress"); indexProgress.max = Math.max(1, p.total); indexProgress.value = p.completed; indexProgress.setAttribute("aria-label", "检索数据片段进度"); card.append(indexProgress);
      if (number(p.eta_seconds)) card.append(node("p", `检索数据预计还需约 ${Math.max(1, Math.ceil(p.eta_seconds / 60))} 分钟`, "library-hint"));
    }
    for (const item of job.failures || []) { card.append(node("p", `第 ${item.ordinal} 个文件${item.stage !== "done" ? ` · ${stages[item.stage]}时未完成` : ""}：${explanation(item.error_code)}`, "library-hint")); appendTechnical(card, item.error_code); }
    const code = job.run_error || job.error_code;
    if (code) { card.append(node("p", explanation(code), "library-hint")); appendTechnical(card, code, job.job_id); }
    if (job.state === "completed_with_errors") card.append(node("p", "查看逐文件原因；修正后通过命令行重新导入。", "library-hint"));
    const actions = node("div", undefined, "job-actions"), inspect = node("button", "查看逐文件进度", "text-button"); inspect.type = "button";
    inspect.addEventListener("click", () => openDetail(job.job_id)); actions.append(inspect);
    if (job.can_retry && !data.active) {
      const retry = node("button", job.counts.succeeded === job.total ? "重试建立检索数据" : "继续未完成部分", "text-button"); retry.type = "button"; retry.dataset.retry = job.job_id;
      retry.addEventListener("click", () => mutate(`/library/imports/${job.job_id}/retry`, {})); actions.append(retry);
    }
    if (job.can_cancel) {
      const cancel = node("button", running ? "停止本次导入" : "停止此任务", "text-button"); cancel.type = "button"; cancel.dataset.cancel = job.job_id;
      cancel.addEventListener("click", () => requestStop(job.job_id)); actions.append(cancel);
    }
    card.append(actions); container.append(card);
  }
}
function render(data) {
  ui.data = data;
  $("library-qa-note").hidden = data.enabled;
  document.querySelector(".service-panel").hidden = data.enabled && data.available;
  if (!data.enabled) {
    $("library-qa-note").textContent = "当前服务使用自编示例。启动服务时选择资料库，可查询已导入资料。";
    $("library-title").textContent = "当前服务未启用资料管理";
    $("library-status").textContent = "当前服务仅提供自编示例问答。";
    controls(); return;
  }
  $("library-title").textContent = data.active ? "导入任务正在运行" : data.available ? "资料管理已准备好" : "资料管理暂不可用";
  $("library-status").textContent = data.active ? "可查看进度。任务结束后会检查更新后的检索数据。" : "可查看已导入资料，或继续未完成的任务。";
  renderJobs(data);
  view.render(data);
  $("document-page").textContent = `${Math.floor(data.offset / 50) + 1} / ${Math.max(1, Math.ceil(data.total / 50))}`;
  $("document-page").parentElement.hidden = data.total <= 50 && data.offset === 0;
  $("previous-documents").disabled = data.offset === 0; $("next-documents").disabled = data.offset + 50 >= data.total;
  showError(data.error_code);
  controls();
}
async function loadDetail() {
  const job = ui.detail, epoch = ++ui.detailEpoch;
  if (!job) return;
  try {
    const data = await json(`/library/imports/${job}`); validateJob(data, true);
    if (epoch !== ui.detailEpoch || job !== ui.detail) return;
    if (data.job_id !== job) throw error("VIEW_INVALID");
    const list = $("job-detail"); list.replaceChildren();
    for (const item of data.items) {
      const partial = item.state === "succeeded" && skippedAny(item.skipped);
      const row = node("div", undefined, "file-progress"); row.append(node("strong", item.name), node("span", item.state === "running" ? stages[item.stage] : item.state === "succeeded" ? (partial ? "内容已保存，部分未提取" : "内容已保存") : states[item.state]));
      if (partial) row.append(node("p", skippedText(item.skipped), "library-hint"));
      if (item.error_code) { row.append(node("p", explanation(item.error_code), "library-hint")); appendTechnical(row, item.error_code); } list.append(row);
    }
  } catch (e) {
    if (epoch === ui.detailEpoch) {
      if (!$("job-detail").querySelector(".file-progress")) $("job-detail").replaceChildren(node("p", "未能读取本次任务的文件进度，请刷新后重试。", "library-hint"));
      showError(e.code);
    }
  }
}
function openDetail(job) { ui.detail = job; $("job-detail").replaceChildren(node("p", "正在读取文件进度…", "library-hint")); $("job-detail-panel").hidden = false; $("job-detail-title").textContent = "逐文件进度"; $("job-detail-title").focus(); loadDetail(); }
async function refresh() {
  if (ui.loading || ui.posting) return;
  const ticket = ++ui.readEpoch, url = view.stateUrl(ui.offset); ui.needsRefresh = false;
  clearTimeout(ui.timer); ui.loading = true; document.querySelector(".service-panel").dataset.checking = "true"; controls();
  try { const data = await json(url); validate(data); if (ticket !== ui.readEpoch || url !== view.stateUrl(ui.offset)) { ui.needsRefresh = true; return; } render(data); await loadDetail(); }
  catch (e) { if (ticket === ui.readEpoch) showError(e.code); }
  finally {
    ui.loading = false; document.querySelector(".service-panel").dataset.checking = "false"; controls();
    if (ui.stopping && !ui.posting) sendStop();
    // A sent stop refreshes after its POST; a discarded stop still needs this read's next poll.
    if (!ui.posting) {
      if (ui.needsRefresh) { void refresh(); }
      else { ui.timer = setTimeout(() => { if (!document.hidden) void refresh(); else ui.timer = setTimeout(refresh, 15000); }, ui.data?.active ? 1500 : 15000); }
    }
    if (ui.data?.enabled && !ui.needsRefresh) await view.checkRemoval(ui.data);
    if (!ui.initialDetailOpened && ui.data?.available && !ui.data.busy && !ui.data.active) { ui.initialDetailOpened = true; view.openInitial(); }
  }
}
async function mutate(url, body) {
  if (ui.posting || ui.loading) return;
  clearTimeout(ui.timer); ui.posting = true; controls(); showError(null);
  let code, result, rejected = false;
  ui.mutationRejection = null;
  try { result = await json(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
  catch (e) { code = e.code; rejected = [404,409,422,503].includes(e.status); if (rejected) ui.mutationRejection = {url,code}; }
  finally { ui.posting = false; await refresh(); if (code) showError(code); controls(); }
  return code ? undefined : result;
}
window.addEventListener("focus", () => void refresh());
$("close-job-detail").addEventListener("click", () => { ui.detail = null; ui.detailEpoch += 1; $("job-detail-panel").hidden = true; });
$("previous-documents").addEventListener("click", () => { if (!view.canLeave()) return; view.clearSelection(); ui.offset = Math.max(0, (ui.data?.offset || 0) - 50); refresh(); });
$("next-documents").addEventListener("click", () => { if (!view.canLeave()) return; view.clearSelection(); ui.offset = (ui.data?.offset || 0) + 50; refresh(); });
$("progress-detail").addEventListener("click", () => ui.data?.active && openDetail(ui.data.active.job_id));
$("progress-stop").addEventListener("click", () => requestStop(ui.data?.active?.job_id));
view.install({ json, mutate, refresh, error:showError, explain:explanation, invalid:() => error("VIEW_INVALID"), busy:() => ui.loading || ui.posting,
  removalRejected:() => ui.mutationRejection?.url === "/library/maintenance" ? ui.mutationRejection.code : null,
  filtersChanged:() => { ui.offset = 0; ui.readEpoch++; ui.needsRefresh = true; void refresh(); },
  controlsChanged:controls,
});
refresh();
