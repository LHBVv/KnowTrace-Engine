"use strict";

// Model and source strings are untrusted text. Never turn them into HTML or URLs.
const byId = (id) => document.getElementById(id);
const question = byId("question");
const submit = byId("submit-question");
const examples = Array.from(document.querySelectorAll("[data-example]"));
const sampleExamples = examples.map((button) => ({ question: button.dataset.example, title: button.querySelector("strong").textContent, description: button.lastElementChild.textContent }));
const financialDemoExamples = [
  { question: "示例科技2025年和2024年的营业收入分别是多少？", title: "比较两年的营业收入", description: "查看回答与逐条引用。" },
  { question: "示例科技2025年的营业收入与净利润分别是多少？", title: "看看资料缺了什么", description: "有营业收入，没有净利润。" },
  { question: "示例科技2025年末的股价是多少？", title: "资料没有就说明", description: "示例资料没有披露股价。" },
];
const state = { ready: false, busy: false, pending: false, checking: false, epoch: 0, citation: 0, recoveryNeeded: true, recoveryTicket: 0, recovering: false, latestTask: null, elapsedBase: 0, elapsedObserved: 0, sample: false, demo: false };
state.taskCapability = null;
state.taskId = null;
state.cancelling = false;
let lastCitationButton = null;
const net = { capable: false, settings: null, epoch: 0, loading: false, temporaryDomains: [], blockedAction: false };
const conversations = { capable: false, loaded: false, loading: false, mutating: null, selected: "", current: null, epoch: 0, offset: 0, before: null, oldest: null, editing: false };
const messages = {
  CONVERSATION_CONTEXT_UNAVAILABLE: ["这条问答的历史语境已不可用", "关联历史或资料版本已变化。旧回答和引用已清除，请重新读取会话后提问。"],
  CONVERSATION_CHANGED: ["会话说明已变化", "本次没有沿用旧语境。请重新读取会话并核对讨论对象后提问。"],
  CONVERSATION_NOT_FOUND: ["对话已不存在", "请选择其他对话或单次提问；回到此窗口时会更新对话列表。"],
  RUN_DELETED: ["这条问答记录已删除", "已清除页面中的旧回答和引用。已输入的问题仍保留。"],
  WEB_DISABLED: ["公开网页搜索未开启", "本次没有搜索。请取消联网选项继续用本地资料回答，或到网页搜索设置启用。"],
  WEB_QA_UNAVAILABLE: ["此入口暂不支持联网问答", "请检查当前服务的联网配置，或取消本次联网选项。"],
  WEB_CREDENTIAL_MISSING: ["尚未配置 DeepSeek 密钥", "请在服务环境中配置搜索密钥，再重新读取设置。"],
  WEB_POLICY_CHANGED: ["网页搜索设置已变化", "本次未继续使用旧范围，请重新读取设置后再提问。"],
  WEB_QUERY_INVALID: ["请检查公开查询", "请输入一到两条不重复的公开查询，每条最多 256 字。"],
  WEB_QUERY_BLOCKED: ["公开查询未发送", "查询包含受限词、路径或疑似密钥，请修改后重新提交。"],
  WEB_DOMAIN_DENIED: ["网站范围不可用", "请重新读取网页搜索设置，检查可信网站与排除名单。"],
  WEB_SETTINGS_UNAVAILABLE: ["网页搜索设置不可用", "请检查网页搜索设置后重新读取。"],
  WEB_ACCESS_BLOCKED: ["联网引用暂不可访问", "联网已关闭、来源权限已变化或保存的网页依据无法核验。旧答案和引用已清除，请检查设置与资料权限。"],
  QA_CANCELLED: ["本次问答已停止", "问题已保留，没有展示本次未完成的回答。请查看服务状态后再提问。"],
  QA_TIMEOUT: ["本次问答达到等待上限", "问题已保留。请查看服务状态后再决定是否提问。"],
  QA_STRATEGY_INVALID: ["此查找方式暂不可用", "请重新检查服务状态，再选择可用的查找方式。"],
  QA_CLEANUP_FAILED: ["本次运行的清理未能确认", "请重启服务，再提交问题。"],
  LIBRARY_EMPTY: ["还没有可检索资料", "请通过命令行导入资料，处理完成后即可提问。"],
  LIBRARY_INDEX_NOT_READY: ["检索数据暂不可用", "请前往资料管理查看未完成任务并继续准备检索数据。若检索数据损坏，请保留数据并联系维护者。"],
  LIBRARY_ACCESS_BLOCKED: ["资料库已变化或不可用", "本次未继续使用旧资料。请重新读取资料库；已删除或版本变化的资料，其历史引用不再展示。"],
  LIBRARY_MODEL_MISMATCH: ["检索型号与资料库不一致", "请先恢复导入时的检索配置，或到“设置与维护”的高级选项更新检索数据。"],
  LIBRARY_CORPUS_CHANGED: ["资料库在处理期间发生变化", "本次结果未返回。请等待导入完成，检查状态后重新提交。"],
  LIBRARY_UNAVAILABLE: ["资料库暂不可用", "请检查资料管理中的任务状态；若重启后仍失败，请保留数据并联系维护者。"],
  QA_BUSY: ["另一个任务正在处理", "请等待当前任务结束，再重新提交。此问题尚未加入队列。"],
  QA_NOT_READY: ["服务还没有准备好", "请查看上方服务状态，准备好后再提交。问题已保留。"],
  RETRIEVAL_NOT_READY: ["资料检索暂不可用", "如果等待后仍不可用，请检查本机检索模型并重启问答服务。"],
  RETRIEVAL_FAILED: ["资料检索未能完成", "请检查本机检索模型并重启问答服务，再尝试提问。"],
  RETRIEVAL_TIMEOUT: ["资料检索等待超时", "请重启问答服务后再试。此问题没有获得有效回答。"],
  LLM_CONNECTION_FAILED: ["暂时连接不到回答服务", "请确认配置的模型服务仍可访问，重新检查状态后再提交。"],
  LLM_NOT_READY: ["回答服务还没有准备好", "请检查配置的模型服务是否已就绪，再重新检查服务状态。"],
  LLM_TIMEOUT: ["回答服务等待超时", "本次没有获得完整回答，后台可能仍在处理。请先检查服务状态，不要连续重发。"],
  QUESTION_TOO_LONG: ["这个问题对检索模型来说太长了", "请缩短描述，一次聚焦一个问题，再提交。检索服务仍可继续使用。"],
  QUESTION_INVALID: ["请检查问题内容", "请输入一个不超过 1000 字符的完整问题。"],
  QUESTION_OUT_OF_SCOPE: ["这个问题超出了资料查询的范围", "本系统只做公开资料的查询与出处核对，不提供投资建议、买卖时机或股价、收益预测。可以改问资料里写明的事实，例如某年的营业收入、某日的收盘价、管理层对经营情况的说明。"],
  REQUEST_INVALID: ["请检查问题内容", "请输入一个不超过 1000 字符的完整问题。"],
  REQUEST_TOO_LARGE: ["问题内容过长", "请缩短问题后再提交。"],
  LLM_CONTEXT_EXCEEDED: ["这次资料超出了模型可处理的长度", "没有自动删减依据。请尝试更聚焦的问题，或请开发者检查输入预算。"],
  ANSWER_INVALID: ["这次回答未通过格式或引用检查", "没有展示未通过检查的内容。你可以修改问题后再次提交。"],
  LLM_RESPONSE_INVALID: ["回答服务返回了无法使用的结果", "请检查配置的模型服务，再尝试提交。没有展示未校验的回答。"],
  LLM_RESPONSE_TOO_LARGE: ["回答服务返回的内容过大", "请尝试更具体的问题，或请开发者检查本次记录。"],
  RUN_STORAGE_FAILED: ["本次问答记录未能保存", "请检查本机数据目录的空间和写入权限。此结果尚不能作为可回查的回答。"],
  NETWORK_FAILED: ["与问答服务的连接中断了", "问题已保留，后台可能仍在处理。请先重新检查服务，再决定是否提交；页面不会自动重发。"],
  VIEW_INVALID: ["收到的结果无法正确显示", "请检查问答服务版本后再试。问题已保留，没有展示不完整的结果。"],
};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function failure(code, requestId) {
  const error = new Error("Controlled request failure");
  error.code = typeof code === "string" && /^[A-Z_]{1,64}$/.test(code) ? code : "VIEW_INVALID";
  error.requestId = typeof requestId === "string" && /^[0-9a-f]{32}$/.test(requestId) ? requestId : null;
  return error;
}

async function getJSON(path, options = {}, timeout = 10000, allowUnavailable = false) {
  const controller = new AbortController();
  const timer = timeout ? setTimeout(() => controller.abort(), timeout) : null;
  try {
    const response = await fetch(path, { ...options, signal: controller.signal, cache: "no-store", credentials: "same-origin", redirect: "error" });
    let data;
    try { data = await response.json(); } catch { throw failure("VIEW_INVALID"); }
    if (!response.ok && !(allowUnavailable && response.status === 503)) {
      throw failure(data?.error_code, data?.request_id);
    }
    return data;
  } catch (error) {
    if (error.code && typeof error.code === "string") throw error;
    throw failure("NETWORK_FAILED");
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function updateInput() {
  const length = Array.from(question.value).length;
  byId("char-count").textContent = `${length} / 1000`;
  const invalid = length > 1000;
  byId("input-validation").hidden = !invalid;
  byId("input-validation").textContent = invalid ? "请将问题缩短到 1000 字符以内。" : "";
  question.setAttribute("aria-invalid", String(invalid));
  question.readOnly = state.pending;
  byId("qa-strategy").disabled = state.pending;
  submit.disabled = state.recovering || (state.taskCapability && state.recoveryNeeded) || conversationBlocksQuestion() || state.deleting || state.pending || !networkCanSubmit() || !state.ready || state.busy || invalid || !question.value.trim();
  submit.textContent = state.pending ? "正在处理…" : "查找答案 ↗";
  for (const button of examples) button.disabled = state.pending;
  networkControls();
  conversationControls();
}

// Built-in sample questions only fit the sample corpus, and only until something is asked.
function syncExamples() { byId("example-questions").hidden = !state.sample || !byId("result").hidden; }

function setExampleCopy(demo) {
  const copy = demo ? financialDemoExamples : sampleExamples;
  examples.forEach((button, index) => {
    button.dataset.example = copy[index].question;
    button.querySelector("strong").textContent = copy[index].title;
    button.lastElementChild.textContent = copy[index].description;
  });
}

async function checkReady() {
  if (state.checking) return;
  state.checking = true;
  document.querySelector(".service-panel").dataset.checking = "true";
  let title, detail, dot;
  try {
    const data = await getJSON("/ready", {}, 10000, true);
    if (!["ready", "busy", "index_ready", "model_ready"].every((key) => typeof data?.[key] === "boolean")) throw failure("VIEW_INVALID");
    state.busy = data.busy;
    const library = data.corpus === "library";
    const demo = !library && data.demo === "synthetic-financial-v1";
    state.demo = demo;
    const capability = data.qa_tasks;
    if (capability !== undefined && (typeof capability?.enabled !== "boolean" || !Array.isArray(capability.strategies) || !capability.strategies.includes("fixed") || !capability.strategies.includes(capability.default_strategy) || capability.strategies.some((mode) => !["auto", "fixed", "agent"].includes(mode)))) throw failure("VIEW_INVALID");
    state.taskCapability = library && capability?.enabled ? capability : null;
    setConversationCapability(!!state.taskCapability && data.conversations?.enabled === true);
    const agentEnabled = state.taskCapability?.strategies.includes("agent") === true;
    const capable = agentEnabled && data.network?.network_qa === true;
    if (net.capable && !capable) invalidateNetwork();
    net.capable = capable;
    const agentAppeared = agentEnabled && byId("strategy-settings").hidden;
    byId("strategy-settings").hidden = !agentEnabled;
    if (!agentEnabled && !state.pending) byId("qa-strategy").value = "fixed";
    if (agentAppeared && !state.pending) byId("qa-strategy").value = state.taskCapability.default_strategy;
    if (data.corpus !== undefined && !["library", "builtin-synthetic-v1"].includes(data.corpus)) throw failure("VIEW_INVALID");
    if (library && data.library && (!["ready", "empty", "unavailable"].includes(data.library.state) || !Number.isSafeInteger(data.library.documents) || data.library.documents < 0)) throw failure("VIEW_INVALID");
    byId("corpus-title").textContent = library ? "已导入的资料" : "自编示例知识库";
    byId("corpus-description").textContent = library ? (data.library?.state === "ready" && !data.importing ? `${data.library.documents} 份资料可检索。` : "请通过命令行导入资料，在资料管理中查看处理结果。") : "7 条示例资料，涵盖交付、库存、报销与设备维修。";
    byId("intro-description").textContent = library ? "从已导入资料中查找答案，点开每条引用，核对原文。" : "从示例资料中查找答案，点开每条引用，核对原文。";
    if (net.capable) {
        byId("intro-description").textContent = "从已导入资料查找答案，也可补查公开网页；点开引用核对来源。";
    }
    byId("corpus-footer").textContent = library ? "使用已导入资料 · 模型服务由运行配置指定" : "示例资料完全自编 · 模型服务由运行配置指定";
    if (demo) {
      byId("corpus-title").textContent = "自编财务演示资料";
      byId("corpus-description").textContent = "2 段完全自编的财务资料，仅用于界面演示。";
      byId("intro-description").textContent = "演示模式：自编财务资料与预设响应，未运行检索或生成模型。";
      byId("corpus-footer").textContent = "界面演示 · 自编资料与预设响应 · 未运行检索或生成模型";
    }
    setExampleCopy(demo);
    const empty = library && data.library?.state === "empty" && data.importing !== true;
    byId("empty-library-guide").hidden = !empty;
    state.sample = !library;
    syncExamples();
    byId("library-action").hidden = true;
    question.placeholder = library ? "请输入一个与已导入资料有关的具体问题" : "例如：员工提交差旅报销，需要准备哪些材料？";
    if (demo) question.placeholder = financialDemoExamples[0].question;
    state.ready = data.ready && data.index_ready && data.model_ready;
    state.busy = data.busy;
    if (data.requires_restart === true) {
      title = "需要重启服务";
      detail = "本次后台计算或清理状态未能确认。请重启服务，再提交问题。";
      dot = "unavailable";
      state.ready = false;
    } else if (data.importing === true) {
      title = "正在导入资料";
      detail = "资料检索已暂时停用，导入结束后会检查更新后的检索数据。可前往资料管理查看进度。";
      dot = "busy";
      state.ready = false;
    } else if (library && data.library && data.library.state !== "ready") {
      [title, detail] = messages[data.library.error_code] || messages.LIBRARY_UNAVAILABLE;
      dot = "unavailable";
      state.ready = false;
    } else if (state.ready && !state.busy) {
      title = demo ? "演示模式 · 自编财务资料与预设响应" : "已准备好，可以提问";
      detail = demo ? "2 段自编资料，响应已预设；未运行检索或生成模型。" : "资料检索与配置的模型服务均已就绪。";
      dot = "";
    } else if (state.ready) {
      title = demo ? "正在演示问答流程" : "正在处理问题";
      detail = demo ? "正在展示预设响应，未运行检索或生成模型。" : "当前问题仍在处理，下面显示阶段与已用时间。";
      dot = "busy";
    } else {
      title = "服务尚未就绪";
      detail = `${data.index_ready ? "资料检索已就绪" : "资料检索暂不可用"} · ${data.model_ready ? "回答服务已就绪" : "回答服务暂不可用"}。可稍后重新检查，或查看启动帮助。`;
      dot = "unavailable";
    }
  } catch {
    state.ready = false;
    state.busy = false;
    title = "暂时无法确认服务状态";
    detail = "请确认问答服务仍在运行，然后重新检查。已输入的问题会留在页面中。";
    dot = "unavailable";
  } finally {
    byId("service-title").textContent = title;
    byId("service-detail").textContent = detail;
    byId("service-dot").className = `status-dot ${dot}`;
    state.checking = false;
    if (state.recoveryNeeded && state.taskCapability && !state.pending && !state.recovering) void recoverLatestTask();
    document.querySelector(".service-panel").dataset.checking = "false";
    document.querySelector(".service-panel").hidden = dot !== "unavailable" && !state.demo;
    byId("startup-help").hidden = dot !== "unavailable";
    updateInput();
  }
}

const isId = (value) => typeof value === "string" && /^[0-9a-f]{32}$/.test(value);
const isEvidenceId = (value) => typeof value === "string" && /^E[1-9][0-9]*\.S[1-9][0-9]*$/.test(value);
const isStrings = (value) => Array.isArray(value) && value.every((item) => typeof item === "string");

function webSourceValid(source, citation) {
  if (source.source_type !== "web") return (source.source_type === undefined || source.source_type === "local") && citation.scope !== "web_snapshot" && source.url == null && source.fetched_at == null;
  const validURL = (value) => {
    if (typeof value !== "string") return false;
    try { const url = new URL(value); return url.protocol === "https:" && !!url.hostname && !url.username && !url.password; }
    catch { return false; }
  };
  return citation.scope === "web_snapshot" && validURL(source.url) && validURL(source.original_url) &&
    typeof source.fetched_at === "string" && Number.isFinite(Date.parse(source.fetched_at)) &&
    source.published_at === null && typeof source.page_truncated === "boolean" &&
    typeof source.extractor_version === "string" && Number.isSafeInteger(citation.start) &&
    Number.isSafeInteger(citation.end) && citation.start >= 0 && citation.end > citation.start &&
    citation.end - citation.start === Array.from(citation.supporting_quote).length;
}

const accessBlocked = (code) => ["LIBRARY_ACCESS_BLOCKED", "WEB_ACCESS_BLOCKED", "RUN_DELETED", "CONVERSATION_CONTEXT_UNAVAILABLE", "CONVERSATION_NOT_FOUND"].includes(code);

function invalidateHistory(code) {
  const deletable = state.deleteRun;
  byId("memory-note").hidden = true;
  byId("memory-note").textContent = "";
  byId("conversation-history").replaceChildren();
  state.epoch += 1;
  closeCitation(false);
  offerProcess(null);
  if (code !== "RUN_DELETED") offerDeletion(deletable);
  state.displayedRun = null;



  for (const id of ["claims", "missing-info", "answer-note", "source-notes", "evidence-note", "figure-note", "answer-sources"]) byId(id).replaceChildren();
  clearNetworkFindings();
  if (conversations.capable || code.startsWith("CONVERSATION_")) byId("asked-question").textContent = "";
  byId("answer-content").hidden = true;
  byId("missing-section").hidden = true;
  byId("source-notes").hidden = true;
  byId("evidence-note").hidden = true;
  byId("result-status").textContent = "历史内容不可用";
  const [title, detail] = messages[code];
  byId("failure-title").textContent = title;
  byId("failure-detail").textContent = detail;
  byId("failure-code").textContent = code;
  byId("failure").hidden = false;
}

function validCitation(citation, answer) {
  return citation && citation.request_id === answer.request_id && citation.snapshot_id === answer.snapshot_id &&
    isEvidenceId(citation.evidence_id) && typeof citation.supporting_quote === "string" &&
    typeof citation.source?.source === "string" && typeof citation.source.location === "string" && webSourceValid(citation.source, citation) &&
    citation.quote_origin === "program_resolved_from_sent_evidence" && citation.semantic_review === "pending";
}

function validateAnswer(answer) {
  if (!answer || !isId(answer.request_id) || !isId(answer.snapshot_id) ||
      !["supported", "insufficient"].includes(answer.status) || !Array.isArray(answer.claims) ||
      !isStrings(answer.missing_info) || answer.semantic_review !== "pending" ||
      !["passed", "not_applicable"].includes(answer.reference_check)) throw failure("VIEW_INVALID");
  if (answer.status === "supported" && (answer.claims.length === 0 || answer.reference_check !== "passed")) throw failure("VIEW_INVALID", answer.request_id);
  if (answer.source_notes !== undefined && (!Array.isArray(answer.source_notes) || answer.source_notes.length > 1 ||
      answer.source_notes.some((note) => !["NETWORK_INCOMPLETE", "LOCAL_FALLBACK"].includes(note?.code) || !Array.isArray(note.failures)))) throw failure("VIEW_INVALID");
  if (answer.omitted_evidence !== undefined && (!Number.isInteger(answer.omitted_evidence) || answer.omitted_evidence < 0 || answer.omitted_evidence > 5)) throw failure("VIEW_INVALID");
  if (answer.partial !== undefined && (typeof answer.partial !== "boolean" || (answer.partial && (answer.status !== "supported" || !answer.missing_info.length)))) throw failure("VIEW_INVALID");
  if (answer.network_summary !== undefined && (!Array.isArray(answer.network_summary) || answer.network_summary.length > 32 || answer.network_summary.some(item =>
      typeof item?.clue_id !== "string" || !item.clue_id || typeof item.text !== "string" || !item.text.trim() || item.text.length > 2048 || !["WEB_REVIEW_INCOMPLETE", "WEB_REVIEW_UNSUPPORTED"].includes(item.reason) || !Array.isArray(item.sources) || item.sources.length > 10 || item.sources.some(source => !validPublicSource(source))))) throw failure("VIEW_INVALID");
  if (answer.network_findings_hidden !== undefined && typeof answer.network_findings_hidden !== "boolean") throw failure("VIEW_INVALID");
  if (answer.network_queries !== undefined && (!Array.isArray(answer.network_queries) || answer.network_queries.length > 2 || new Set(answer.network_queries.map(item => item?.query_id)).size !== answer.network_queries.length || answer.network_queries.some(item => !["Q1", "Q2"].includes(item?.query_id) || typeof item.query !== "string" || !item.query.trim() || [...item.query].length > 256))) throw failure("VIEW_INVALID");
  if (answer.blocked_sources !== undefined && (!Array.isArray(answer.blocked_sources) || answer.blocked_sources.length > 10 || answer.blocked_sources.some(source =>
      !validPublicSource(source) || typeof source.host !== "string" || new URL(source.url).hostname !== source.host))) throw failure("VIEW_INVALID");
  for (const claim of answer.claims) {
    if (typeof claim.text !== "string" || !["fact", "inference"].includes(claim.kind) ||
        !isStrings(claim.evidence_ids) || !claim.evidence_ids.length || !Array.isArray(claim.citations) ||
        claim.citations.length !== claim.evidence_ids.length ||
        !claim.citations.every((citation, index) => validCitation(citation, answer) && citation.evidence_id === claim.evidence_ids[index]) ||
        (claim.unsupported_figures !== undefined && (!isStrings(claim.unsupported_figures) || claim.unsupported_figures.length > 20)) ||
        (claim.figure_mismatches !== undefined && (!Array.isArray(claim.figure_mismatches) || claim.figure_mismatches.length > 20 ||
          claim.figure_mismatches.some((item) => typeof item?.figure !== "string" || !["unit", "period", "scope"].includes(item.check) ||
            ![undefined, null, "unstated"].includes(item.reason)))) ||
        (claim.calculations !== undefined && (!Array.isArray(claim.calculations) || claim.calculations.length > 8 ||
          claim.calculations.some((item) => typeof item?.id !== "string" || !/^K[1-9][0-9]{0,2}$/.test(item.id) ||
            typeof item.result !== "string" || typeof item.formula !== "string")))) {
      throw failure("VIEW_INVALID", answer.request_id);
    }
  }
}

function validPublicSource(source) {
  if (typeof source?.title !== "string" || source.title.length > 1024 || typeof source.url !== "string" || source.url.length > 4096 || /[\u0000-\u0020]/.test(source.url)) return false;
  try {
    const url = new URL(source.url);
    return ["http:", "https:"].includes(url.protocol) && !url.username && !url.password && /^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,63}$/i.test(url.hostname);
  } catch { return false; }
}
function publicSourceAddress(source) {
  const address = element("label", source.title || "来源网页", "public-source-address");
  address.append(element("span", "网址（可选择复制）", "library-hint"));
  const field = element("input");
  field.type = "text"; field.readOnly = true; field.value = new URL(source.url).href;
  address.append(field);
  return address;
}
function clearNetworkFindings() {
  for (const id of ["web-search-summary-items", "blocked-source-items", "blocked-source-status", "network-query-items"]) byId(id).replaceChildren();
  byId("web-search-summary").hidden = true; byId("blocked-sources").hidden = true; byId("network-findings-hidden").hidden = true;
  byId("network-queries").hidden = true;
}
const incompleteReasons = {
  WEB_SEARCH_NOT_ATTEMPTED: "本次有公开查询尚未执行，不代表没有相关资料。",
  WEB_TIMEOUT: "搜索或网页读取达到等待上限，部分公开资料未取得。",
  WEB_SEARCH_INVALID: "搜索服务返回的格式无法完整解析，部分结果未能使用。",
  WEB_SOURCES_BLOCKED: "部分来源网站不在本次允许范围内，尚未读取原文。",
  WEB_ALL_SOURCES_BLOCKED: "找到的网页都不在本次可信网站范围内，未读取原文。",
  WEB_CLUES_LIMITED: "部分搜索摘要超过可处理的长度或条数，已整条略去；其余来源仍可核对。",
  WEB_DOMAIN_DENIED: "来源网站未获允许或在排除名单中，尚未读取原文。",
  WEB_URL_DENIED: "来源网址不符合本次允许范围，尚未读取原文。",
  WEB_REVIEW_INCOMPLETE: "部分搜索线索尚未完成原文核对。",
  WEB_REVIEW_UNSUPPORTED: "当前读取的原文未能支持部分搜索线索。",
  WEB_SEARCH_NO_SOURCES: "搜索服务没有返回可核对的来源链接，不代表公开资料不存在。",
  WEB_SEARCH_TOOL_FAILED: "搜索服务未能完成本次搜索。",
  WEB_SEARCH_FAILED: "搜索服务请求未完成，未自动重新发送。",
  WEB_SERVICE_LIMIT: "搜索服务额度或请求频率受限，部分公开资料未取得。",
  WEB_PAGE_UNAVAILABLE: "部分来源网页暂时无法读取。",
  WEB_PAGE_EMPTY: "部分来源网页未能提取到可核对的正文。",
  WEB_CONTENT_UNSUPPORTED: "部分来源网页的格式暂不支持读取。",
  WEB_ENCODING_UNSUPPORTED: "部分来源网页的文字编码暂不支持。",
  WEB_REDIRECT_DENIED: "来源网页跳转到了本次未允许的地址，未继续读取。",
  WEB_RESPONSE_TOO_LARGE: "部分来源网页超过读取容量，未继续读取。",
  WEB_FETCH_LIMIT: "本次网页读取次数已用完，仍有来源未读取。",
  WEB_SEARCH_LIMIT: "本次搜索次数已用完，仍可能缺少公开信息。",
  WEB_CREDENTIAL_REJECTED: "搜索服务未接受密钥，未取得完整公开资料。",
};
function showNetworkFindings(answer, epoch) {
  clearNetworkFindings();
  const summaries = answer.network_summary || [], blocked = answer.blocked_sources || [];
  const queries = answer.network_queries || [];
  byId("network-queries").hidden = queries.length === 0;
  for (const item of queries) byId("network-query-items").append(element("li", `${item.query_id}：${item.query}`));
  byId("network-findings-hidden").hidden = answer.network_findings_hidden !== true;
  byId("web-search-summary").hidden = summaries.length === 0;
  for (const item of summaries) {
    const card = element("article", undefined, "network-summary-item");
    card.append(element("p", item.text), element("p", item.reason === "WEB_REVIEW_UNSUPPORTED" ? "当前原文未支持这条说法；请自行核对来源。" : "尚未完成原文核对。", "library-hint"));
    const list = element("ul");
    for (const source of item.sources) { const li = element("li"); li.append(publicSourceAddress(source)); list.append(li); }
    card.append(list); byId("web-search-summary-items").append(card);
  }
  byId("blocked-sources").hidden = blocked.length === 0;
  const groups = new Map();
  for (const source of blocked) {
    if (!groups.has(source.host)) groups.set(source.host, []);
    groups.get(source.host).push(source);
  }
  byId("blocked-sources-title").textContent = `有 ${blocked.length} 条来源网页未获允许（${groups.size} 个网站）`;
  for (const [host, sources] of groups) {
    const source = sources[0];
    const card = element("article", undefined, "blocked-source-item");
    card.append(element("p", `${host} · ${sources.length} 条受阻来源`));
    const links = element("ul");
    for (const item of sources) { const li = element("li"); li.append(publicSourceAddress(item)); links.append(li); }
    card.append(links);
    const actions = element("div", undefined, "network-actions");
    for (const [persist, label] of [[false, "仅下一次允许"], [true, "加入可信网站名单"]]) {
      const button = element("button", label, "text-button"); button.type = "button"; button.dataset.blockedHost = source.host;
      button.addEventListener("click", () => void prepareBlockedSource(answer, source, persist, epoch)); actions.append(button);
    }
    card.append(actions); byId("blocked-source-items").append(card);
  }
  networkControls();
}

function closeCitation(returnFocus = true) {
  state.citation += 1;
  byId("source-panel").hidden = true;
  document.querySelector(".qa-layout").classList.remove("has-source");
  byId("source-content").replaceChildren();
  document.querySelectorAll(".citation-button").forEach((button) => button.setAttribute("aria-expanded", "false"));
  if (returnFocus && lastCitationButton?.isConnected) lastCitationButton.focus();
}

async function showCitation(answer, citation, number, button, epoch) {
  if (epoch !== state.epoch || state.pending) return;
  closeCitation(false);
  const ticket = state.citation;
  lastCitationButton = button;
  button.setAttribute("aria-expanded", "true");
  const panel = byId("source-panel"), content = byId("source-content");
  panel.hidden = false;
  document.querySelector(".qa-layout").classList.add("has-source");
  byId("source-title").textContent = `引用原文 [${number}]`;
  content.replaceChildren(element("p", "正在读取本次回答保存的原文…", "source-meta"));
  byId("source-title").focus();
  try {
    const found = await getJSON(`/runs/${answer.request_id}/citations/${citation.evidence_id}`);
    if (epoch !== state.epoch || ticket !== state.citation) return;
    if (!validCitation(found, answer) || found.evidence_id !== citation.evidence_id) throw failure("VIEW_INVALID");
    if (found.source.source_type === "web") {
      const source = found.source;
      content.replaceChildren(
        element("p", `网页 · ${source.source} · 本次回答保存的原文`, "source-meta"),
        element("p", `网址：${source.url}`, "source-meta"),
        element("p", `抓取时间：${source.fetched_at} · 发布时间：未知`, "source-meta"),
        element("p", `引用范围：第 ${found.start + 1}–${found.end} 个字符`, "source-meta"),
        element("blockquote", found.supporting_quote, Array.from(found.supporting_quote).length >= 80 ? "quote-wide" : ""));
      if (source.original_url !== source.url) content.append(element("p", `原始网址：${source.original_url}`, "source-meta"));
      if (source.page_truncated) content.append(element("p", "网页较长，仅保存了部分正文；不能据此判断其余内容。", "answer-note"));
    } else {
      content.replaceChildren(element("p", `本地资料 · ${found.source.source} · ${found.source.location} · 本次回答保存的原文`, "source-meta"), element("blockquote", found.supporting_quote, Array.from(found.supporting_quote).length >= 80 ? "quote-wide" : ""));
    }
    if (found.context != null) {
      const context = found.context, chars = typeof context.text === "string" ? Array.from(context.text) : [];
      const before = context.quote_start, end = context.quote_end;
      if (context.origin !== "saved_sent_catalog" || chars.length > 1400 || !Number.isSafeInteger(before) || !Number.isSafeInteger(end) || before < 0 || before > 200 || end < before || end > chars.length || chars.length - end > 200 || chars.slice(before, end).join("") !== found.supporting_quote || context.start !== found.start - before || context.end !== found.end + chars.length - end) throw failure("VIEW_INVALID");
      const original = element("div", undefined, "source-context");
      original.append(element("span", chars.slice(0, before).join(""), "context-before"), element("mark", found.supporting_quote, end - before >= 80 && (end - before) / chars.length >= 0.8 ? "quote-wide" : ""), element("span", chars.slice(end).join(""), "context-after"));
      content.querySelector("blockquote").replaceWith(original);
      content.append(element("p", "高亮为本条依据；前后文字来自本次已保存并用于回答的片段。", "source-meta"));
    } else content.append(element("p", "本次记录没有可显示的相邻上下文；这里保留当时引用的原文。", "source-meta"));
    if (found.review_required) content.prepend(element("p", "来源已更新或位置/范围已变化，这份历史回答待复核。下方保留当时的依据。", "answer-note"));
    if (Array.isArray(found.equivalent_sources)) {
      const alternatives = found.equivalent_sources.filter((source) => typeof source?.source === "string" && typeof source.location === "string" &&
        (source.source_id !== found.source.source_id || source.location !== found.source.location));
      if (alternatives.length) content.append(element("p", `同内容的其他出处：${alternatives.map((source) => `${source.source} · ${source.location}`).join("；")}`, "equivalent"));
    }
  } catch (error) {
    if (epoch !== state.epoch || ticket !== state.citation) return;
    if (accessBlocked(error.code)) {
      invalidateHistory(error.code);
      return;
    }
    content.replaceChildren(element("p", "这条引用暂时无法读取，可能是记录不可用或服务连接中断。没有用其他资料替换它。", "source-meta"));
    const retry = element("button", "重新读取引用", "text-button");
    retry.type = "button";
    retry.addEventListener("click", () => showCitation(answer, citation, number, button, epoch));
    content.append(retry);
  }
}

async function renderAnswer(answer, epoch) {
  validateAnswer(answer);
  offerProcess(answer.request_id);
  state.displayedRun = answer.request_id;



  const insufficient = answer.status === "insufficient";
  const partial = !insufficient && answer.partial === true;  // #64
  byId("result-status").textContent = insufficient ? "资料不足" : partial ? "部分回答" : "回答完成";
  byId("answer-note").className = `answer-note ${insufficient || partial ? "insufficient" : ""}`;
  byId("answer-note").textContent = insufficient ? "当前资料不足，暂时无法给出完整回答。" : partial ? "只回答了问题的一部分，缺少的内容列在下方“还缺少的信息”里。" : "";
  byId("answer-note").hidden = !insufficient && !partial;
  byId("source-notes").hidden = !answer.source_notes?.length;
  const sourceNote = answer.source_notes?.some((note) => note.code === "LOCAL_FALLBACK") ? "本次深入查找未完成，回答仅依据快速回答取得的本地资料。" : answer.source_notes?.length ? "联网检索未完整完成，回答仅依据已取得的资料；仍可能缺少相关公开信息。" : "";
  const reasons = [...new Set((answer.source_notes || []).flatMap(note => note.failures.map(item => incompleteReasons[item?.error_code]).filter(Boolean)))];
  byId("source-notes").replaceChildren(...[sourceNote, ...reasons].filter(Boolean).map(text => element("p", text)));
  const omitted = answer.omitted_evidence || 0;
  byId("evidence-note").hidden = !omitted;
  byId("evidence-note").textContent = omitted ? `为放进模型一次能读的长度，有 ${omitted} 段相关度较低的资料没有发送，回答只依据其余资料。` : "";
  // #29: figures the cited text does not give stay in the answer, flagged for checking.
  const unchecked = [...new Set(answer.claims.flatMap((claim) => claim.unsupported_figures || []))];
  // #29 steps 3-5: cited figures in another unit, of another period or of the other statement.
  const mismatched = [...new Set(answer.claims.flatMap((claim) => (claim.figure_mismatches || []).map((item) =>
    `${item.figure}（${item.check === "unit" ? "单位" : item.check === "period" ? "期间" : item.reason === "unstated" ? "所引是母公司报表" : "合并/母公司口径"}）`)))];
  // #86: figures the agent's calculator computed from the cited evidence, with their formulas.
  const calculated = [...new Map(answer.claims.flatMap((claim) => claim.calculations || []).map((item) => [item.id, item])).values()];
  const figureNotes = [
    unchecked.length ? `这些数没有在所引原文里找到，可能是模型算出或写错的，请点开出处核对：${unchecked.join("、")}` : "",
    mismatched.length ? `这些数和所引原文对不上，请点开出处核对：${mismatched.join("、")}` : "",
    calculated.length ? `这些数由程序按所引原文推算：${calculated.map((item) => `${item.result}（${item.formula}）`).join("；")}` : "",
  ].filter(Boolean);
  byId("figure-note").hidden = !figureNotes.length;
  byId("figure-note").textContent = figureNotes.join(" ");
  showNetworkFindings(answer, epoch);
  const claims = byId("claims");
  claims.replaceChildren();
  let paragraph = element("p", undefined, "answer-prose");
  claims.append(paragraph);
  const sourceList = byId("answer-sources"); sourceList.replaceChildren();
  byId("answer-source-list").open = false;
  byId("answer-source-list").hidden = answer.claims.length === 0;
  const numbers = new Map();
  let paragraphClaims = 0, paragraphLength = 0;
  for (const [index, claim] of answer.claims.entries()) {
    if (paragraphClaims >= 3 || paragraphLength >= 240) {
      paragraph = element("p", undefined, "answer-prose"); claims.append(paragraph);
      paragraphClaims = 0; paragraphLength = 0;
    }
    const block = element("span", undefined, "claim");
    const kind = claim.kind === "inference" ? "inference" : "fact";
    const characters = Array.from(claim.text), last = characters.pop() ?? "";
    const text = element("span", characters.join(""), kind);
    // The final character and the citation marks share a no-wrap span so a mark never starts a line alone.
    const end = element("span", undefined, "claim-end"), tail = element("span", last, kind);
    if (claim.kind === "inference") {
      text.title = claim.evidence_ids.length > 1 ? "由多处资料推出" : "根据所引资料归纳或推断";
      text.tabIndex = 0;
      text.setAttribute("aria-label", `归纳分析：${claim.text}（${text.title}）`);
      tail.title = text.title; tail.setAttribute("aria-hidden", "true");
    }
    end.append(tail);
    block.append(text, end);
    const next = answer.claims[index + 1];
    const sameNext = next && claim.evidence_ids.join("\0") === next.evidence_ids.join("\0") && paragraphClaims < 2 && paragraphLength + claim.text.length < 240;
    for (const citation of claim.citations) {
      if (!numbers.has(citation.evidence_id)) {
        numbers.set(citation.evidence_id, numbers.size + 1);
        sourceList.append(element("li", `[${numbers.size}] ${citation.source.source_type === "web" ? "网页" : "本地资料"} · ${citation.source.source} · ${citation.source.location}`));
      }
      const number = numbers.get(citation.evidence_id);
      if (sameNext) continue; // One superscript group covers these adjacent supported statements.
      const button = element("button", `[${number}]`, "citation-button");
      button.setAttribute("aria-label", `引用 [${number}] · ${citation.source.source_type === "web" ? "网页" : "本地资料"} · ${citation.source.source}`);
      button.title = `${citation.source.source} · ${citation.source.location}`;
      button.type = "button";
      button.setAttribute("aria-expanded", "false");
      button.setAttribute("aria-controls", "source-panel");
      button.addEventListener("click", () => showCitation(answer, citation, number, button, epoch));
      const superscript = element("sup"); superscript.append(button); end.append(superscript);
    }
    paragraph.append(block);
    if (next && paragraphClaims < 2 && paragraphLength + claim.text.length < 240 && /[A-Za-z0-9][.!?:;,]?$/u.test(claim.text) && /^[A-Za-z0-9]/.test(next.text)) paragraph.append(document.createTextNode(" "));
    paragraphClaims += 1; paragraphLength += claim.text.length;
  }
  byId("missing-section").hidden = answer.missing_info.length === 0;
  byId("missing-info").replaceChildren(...answer.missing_info.map((item) => element("li", item)));
  byId("answer-content").hidden = false;
  byId("question-label").textContent = "继续提问";
  if (state.pending && question.value === byId("asked-question").textContent) { question.value = ""; updateInput(); }
  if (conversations.capable) {
    const report = showMemoryReport(answer.request_id, epoch);
    if (state.pending) await report;
  }
}

async function ask(event) {
  event.preventDefault();
  if (state.pending || submit.disabled) return;
  const text = question.value.trim();
  const conversationId = conversations.selected;
  let networkRequest;
  try { networkRequest = takeNetworkRequest(); }
  catch (error) {
    invalidateNetwork(); byId("qa-network-status").textContent = networkNote(error.code); updateInput(); return;
  }
  const previousTask = state.latestTask;
  state.recoveryTicket += 1;
  state.pending = true;
  state.taskId = null;
  state.cancelling = false;
  state.displayedRun = null;

  const epoch = ++state.epoch;
  offerProcess(null);
  closeCitation(false);
  updateInput();
  byId("memory-note").hidden = true;
  byId("memory-note").textContent = "";
  byId("result").hidden = false; syncExamples();
  byId("asked-question").textContent = text;
  byId("waiting").hidden = false;
  byId("failure").hidden = true;
  byId("failure-diagnostics").open = false;
  byId("answer-content").hidden = true;
  clearNetworkFindings();
  byId("result-status").textContent = "正在处理";
  byId("qa-control-status").textContent = "";
  byId("qa-progress").textContent = "正在查找资料并组织回答";
  byId("cancel-question").hidden = true;
  byId("result").setAttribute("aria-busy", "true");
  byId("result-title").focus();
  const started = performance.now();
  state.elapsedBase = 0; state.elapsedObserved = started;
  const tick = () => { if (epoch === state.epoch && state.pending) showElapsed(); };
  tick();
  const timer = setInterval(tick, 1000);
  try {
    // A task ID permits server-side cancellation. Never retry a question POST.
    let answer;
    if (state.taskCapability) {
      const startedTask = await getJSON("/qa/tasks", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: text, strategy: byId("qa-strategy").value, ...(networkRequest ? { network: networkRequest } : {}), ...(conversationId ? { conversation_id: conversationId } : {}) }) });
      if (typeof startedTask?.task_id !== "string" || !/^[0-9a-f]{32}$/.test(startedTask.task_id)) throw failure("VIEW_INVALID");
      if (epoch !== state.epoch) return;
      state.taskId = startedTask.task_id;
      state.latestTask = state.taskId;
      byId("cancel-question").hidden = false;
      byId("cancel-question").disabled = false;
      answer = await waitForTask(state.taskId, epoch);
    } else {
      answer = await getJSON("/qa", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: text }) }, 0);
    }
    if (epoch !== state.epoch) return;
    await renderAnswer(answer, epoch);
  } catch (error) {
    if (epoch !== state.epoch) return;
    if (state.taskCapability && !state.taskId && ["NETWORK_FAILED", "VIEW_INVALID"].includes(error.code)) {
      // A lost POST receipt is reconciled with GET, never by another question POST.
      state.pending = false; state.recoveryNeeded = true;
      if (await recoverLatestTask(previousTask)) return;
      if (epoch !== state.epoch) return;
    }
    const [title, detail] = messages[error.code] || ["这次问答未能完成", "问题已保留。请检查服务状态后再试，页面不会自动重新提交。"];
    byId("failure-title").textContent = title;
    byId("failure-detail").textContent = detail;
    byId("failure-code").textContent = `${error.code || "VIEW_INVALID"}${error.requestId ? ` · ${error.requestId}` : ""}`;
    byId("failure").hidden = false;
    offerProcess(error.requestId);
    byId("result-status").textContent = "未完成";
  } finally {
    clearInterval(timer);
    if (epoch !== state.epoch) return;
    byId("waiting").hidden = true;
    byId("result").setAttribute("aria-busy", "false");
    state.pending = false;
    state.taskId = null;
    byId("cancel-question").hidden = true;
    // Require a fresh readiness check before enabling another generation.
    state.ready = false;
    updateInput();
    await checkReady();
    if (conversationId && conversations.capable && conversations.selected === conversationId) await loadConversation(conversationId, { reset: false });
  }
}

const phaseText = {
  queued: "已提交，准备查找", readiness: "正在检查服务", retrieval: "正在查找资料",
  agent_plan: "正在选择下一步查找", agent_tool: "正在补充查找依据",
  memory_summary: "正在整理本地会话语境",
  agent_fallback: "正在转为快速回答", payload: "正在阅读原文", evidence_fit: "按长度精简依据",
  generation: "正在生成回答", citation: "正在整理引用", saving: "正在保存本次结果",
  finished: "本次运行已结束",
};
// #96: the evidence found for the answer still being written; it is checked only later.
function showFound(items) {
  const box = byId("qa-evidence");
  if (items === undefined || Array.isArray(items) && !items.length) { box.hidden = true; box.replaceChildren(); return; }
  if (!Array.isArray(items) || items.length > 32 || items.some(item => typeof item?.evidence_id !== "string" || typeof item.source !== "string" || typeof item.location !== "string")) throw failure("VIEW_INVALID");
  box.replaceChildren(element("p", `已找到 ${items.length} 处资料，正在据此写回答；核对通过的才会作为证据显示：`, "source-meta"), ...items.map(item => element("p", `${item.evidence_id} · ${item.source} · ${item.location}`, "source-meta")));
  box.hidden = false;
}
const toolText = { web_search: "搜索公开问题", fetch_page: "阅读网页快照", review_web: "AI 核对一条线索", keyword_search: "查找问题文本", vector_search: "查找相关内容", document_outline: "查看资料目录", read_context: "阅读上下文", search_each_filing: "逐份公告查找", calculate: "按原文推算", load_skill: "读取做法说明", list_filings: "查看资料目录（MCP）", relation_lookup: "查询公司关系", finish: "完成选证" };

function offerDeletion(identifier) {
  state.deleteRun = isId(identifier) ? identifier : null;
  byId("delete-run-panel").hidden = !state.deleteRun;
  byId("answer-more").hidden = !state.deleteRun;
  byId("answer-more").open = false;
  byId("delete-run-consent").checked = false;
  byId("delete-run").disabled = true;
  byId("delete-run-status").textContent = "";
  byId("delete-run-progress").setAttribute("href", "/maintenance");
}

byId("delete-run-consent").addEventListener("change", () => {
  byId("delete-run").disabled = !state.deleteRun || state.pending || state.deleting || !byId("delete-run-consent").checked;
});
byId("delete-run").addEventListener("click", async () => {
  const identifier = state.deleteRun;
  if (!identifier || state.pending || state.deleting || conversations.loading || !byId("delete-run-consent").checked) return;
  state.deleting = true;
  // User intent invalidates in-flight history immediately, including a lost POST reply.
  invalidateHistory("RUN_DELETED");
  byId("failure").hidden = true;
  byId("asked-question").textContent = "";
  byId("result-status").textContent = "正在请求删除";
  offerDeletion(identifier);
  const epoch = state.epoch;
  byId("delete-run-consent").checked = false;
  byId("delete-run").disabled = true;
  byId("delete-run-status").textContent = "正在提交删除请求…";
  updateInput();
  try {
    const reply = await getJSON("/library/maintenance", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "delete_run", run_id: identifier, confirmed: true }) }, 0);
    if (epoch !== state.epoch || state.deleteRun !== identifier) return;
    if (!isId(reply?.job_id)) throw failure("VIEW_INVALID");
    invalidateHistory("RUN_DELETED");
    byId("failure").hidden = true;
    byId("asked-question").textContent = "";
    byId("result-status").textContent = "删除已提交";
    byId("delete-run-panel").hidden = false;
    byId("answer-more").hidden = false;
    byId("answer-more").open = true;
    byId("delete-run-progress").setAttribute("href", `/maintenance?job=${reply.job_id}`);
    byId("delete-run-status").textContent = "删除任务已提交，页面内容已清除。请到维护页确认完成；若中断或失败，可重试清理。";
  } catch {
    if (epoch === state.epoch && state.deleteRun === identifier) byId("delete-run-status").textContent = "删除结果尚未确认。请到维护页查看任务；若没有任务，待其他操作结束后重新勾选并提交。";
  } finally { state.deleting = false; updateInput(); }
});

function usageLines(value) {
  if (typeof value?.recorded !== "boolean" || Object.keys(value).sort().join(",") !== "receipt,recorded") throw failure("VIEW_INVALID");
  if (!value.recorded) {
    if (value.receipt !== null) throw failure("VIEW_INVALID");
    return ["此记录未保存搜索用量，不代表零费用。"];
  }
  const receipt = value.receipt;
  if (receipt?.version !== "deepseek-usage-v1" || Object.keys(receipt).sort().join(",") !== "queries,version" || !Array.isArray(receipt.queries) || receipt.queries.length > 2) throw failure("VIEW_INVALID");
  const seen = new Set(), lines = [];
  const count = (n) => Number.isSafeInteger(n) && n >= 0 && n <= 1000000000;
  const names = {input_tokens:"输入", output_tokens:"输出", cache_read_input_tokens:"缓存读取", cache_creation_input_tokens:"缓存创建"};
  for (const row of receipt.queries) {
    if (Object.keys(row).sort().join(",") !== "query_id,usage,usage_state" || !["Q1","Q2"].includes(row.query_id) || seen.has(row.query_id) || !["reported","unknown","invalid"].includes(row.usage_state)) throw failure("VIEW_INVALID");
    seen.add(row.query_id);
    const u = row.usage;
    if (row.usage_state !== "reported") {
      if (u !== null) throw failure("VIEW_INVALID");
      lines.push(`${row.query_id}：${row.usage_state === "invalid" ? "服务端用量格式无效" : "未收到可确认的服务端用量"}，不能按零费用计算。`); continue;
    }
    if (!u || Array.isArray(u) || !Object.keys(u).length || Object.keys(u).some(k => !Object.hasOwn(names,k) && k !== "server_tool_use")) throw failure("VIEW_INVALID");
    for (const k of Object.keys(names)) if (Object.hasOwn(u,k) && !count(u[k])) throw failure("VIEW_INVALID");
    if (u.server_tool_use !== undefined && (!u.server_tool_use || Object.keys(u.server_tool_use).join(",") !== "web_search_requests" || !count(u.server_tool_use.web_search_requests))) throw failure("VIEW_INVALID");
    lines.push(`${row.query_id}：服务端搜索 ${u.server_tool_use?.web_search_requests ?? "未返回"} 次；${Object.entries(names).map(([key,label]) => `${label} token ${u[key] ?? "未返回"}`).join("；")}。`);
  }
  return [...(lines.length ? lines : ["此问答未登记公开搜索尝试。"]), "以上是服务端返回计数，不是账单金额；本地尝试配额另行计数。失败或取消也可能产生费用。"];
}
async function showNetworkUsage(identifier, epoch, ticket) {
  try {
    const value = await getJSON(`/runs/${identifier}/network-usage`);
    const lines = usageLines(value);
    if (epoch !== state.epoch || ticket !== state.usageTicket || state.processRun !== identifier) return;
    byId("network-usage-content").replaceChildren(...lines.map(line => element("p", line)));
  } catch {
    if (epoch !== state.epoch || ticket !== state.usageTicket || state.processRun !== identifier) return;
    byId("network-usage-content").textContent = "暂时无法读取联网用量，不能据此认定没有费用。不会重新搜索。";
  }
}

byId("network-usage").addEventListener("toggle", () => {
  state.usageTicket = (state.usageTicket || 0) + 1;
  byId("network-usage-content").replaceChildren();
  if (byId("network-usage").open && state.processRun) void showNetworkUsage(state.processRun, state.epoch, state.usageTicket);
});

function offerProcess(identifier) {
  offerDeletion(identifier);
  state.processRun = typeof identifier === "string" && /^[0-9a-f]{32}$/.test(identifier) ? identifier : null;
  state.processTicket = (state.processTicket || 0) + 1;
  byId("network-usage").hidden = true;
  byId("network-usage").open = false;
  byId("network-usage-content").replaceChildren();
  state.usageTicket = (state.usageTicket || 0) + 1;
  if (state.processRun) void discoverNetworkUsage(state.processRun, state.epoch, state.usageTicket);

  byId("process-section").hidden = !state.processRun;
  byId("process-content").hidden = true;
  byId("process-content").replaceChildren();
  byId("show-process").disabled = false;
  byId("show-process").setAttribute("aria-expanded", "false");
}

async function discoverNetworkUsage(identifier, epoch, ticket) {
  try {
    const value = await getJSON(`/runs/${identifier}/network-usage`);
    usageLines(value); // Validate the receipt without interpreting absent counts as zero.
    if (epoch !== state.epoch || ticket !== state.usageTicket || identifier !== state.processRun) return;
    byId("network-usage").hidden = !(value.recorded && value.receipt.queries.length > 0);
  } catch { /* An offline/legacy answer has no search-usage section. No search is retried. */ }
}

function renderProcess(data, identifier) {
  if (data?.version !== 1 || data.request_id !== identifier || !["completed", "failed", "cancelled"].includes(data.state) || !["agent", "fallback", "fixed"].includes(data.mode) || !Array.isArray(data.steps) || data.steps.length > 16 || !Array.isArray(data.events) || !Array.isArray(data.evidence)) throw failure("VIEW_INVALID");
  const content = document.createDocumentFragment();
  const mode = { agent: "深入查找", fallback: "深入查找后转为快速回答", fixed: "快速回答" };
  content.append(element("p", `${mode[data.mode]} · ${data.state === "completed" ? "已完成" : "未完成"}${Number.isFinite(data.elapsed_ms) ? ` · ${(data.elapsed_ms / 1000).toFixed(1)} 秒` : ""}`, "source-meta"));
  content.append(element("p", "这里记录查找动作、找到的文字与最终候选依据。查到的文字不一定被答案采用；模型的选证判断仍需结合引用核对。资料库或资料版本变化后，旧过程将停止展示。", "source-meta"));
  const decisionText = { answer_ready: "已有候选依据", source_gap: "原文指出资料缺项", lookup_incomplete: "查找未完成，转为快速回答" };
  const names = { query_id: "查询编号", result_id: "搜索结果编号", clue_id: "待核实线索编号", context_id: "核对的片段编号", query: "查询词", top_k: "最多返回", ref_id: "片段编号", start: "起始字符", max_chars: "最多读取字符", doc_id: "资料编号", offset: "目录起点", limit: "目录条数", context_ids: "选中上下文", status: "选证状态", decision: "选证判断" };
  function showEvidence(parent, item) {
    if (typeof item?.text !== "string" || typeof item.source?.source !== "string") throw failure("VIEW_INVALID");
    const web = item.source.source_type === "web";
    parent.append(element("p", `${web ? "网页" : "本地资料"} · ${item.id || item.context_id || ""} · ${item.source.source} · ${item.source.location || ""}${Number.isSafeInteger(item.start) ? ` · 字符 ${item.start}–${item.end}` : ""}`, "source-meta"), element("blockquote", item.text));
    if (web) {
      if (typeof item.source.url !== "string" || typeof item.source.original_url !== "string" || typeof item.source.fetched_at !== "string" || !Number.isFinite(Date.parse(item.source.fetched_at)) || item.source.published_at !== null || typeof item.source.page_truncated !== "boolean") throw failure("VIEW_INVALID");
      parent.append(element("p", `抓取时间：${item.source.fetched_at} · 发布时间：未知`, "source-meta"));
      if (item.source.original_url !== item.source.url) parent.append(element("p", `原始网址：${item.source.original_url}`, "source-meta"));
      if (item.source.page_truncated) parent.append(element("p", "整页未完整保存，不能据此判断其余内容。", "source-meta"));
    }
    if (item.truncated) parent.append(element("p", `此处仅返回原文的一部分${item.next_start !== null ? `，后续起点 ${item.next_start}` : ""}。`, "source-meta"));
  }
  for (const step of data.steps) {
    const tool = step?.action?.tool;
    if (!Object.hasOwn(toolText, tool) || !Number.isSafeInteger(step.step) || !Number.isFinite(step.elapsed_ms) || !step.action.arguments || typeof step.action.arguments !== "object") throw failure("VIEW_INVALID");
    const card = element("details", undefined, "process-step");
    card.append(element("summary", `第 ${step.step} 步 · ${toolText[tool]} · ${(step.elapsed_ms / 1000).toFixed(2)} 秒`));
    for (const [key, value] of Object.entries(step.action.arguments)) {
      if (!Object.hasOwn(names, key)) continue;
      card.append(element("p", `${names[key]}：${key === "decision" ? decisionText[value] || value : Array.isArray(value) ? value.join("、") : value}`, "source-meta"));
    }
    if (step.error_code) { card.append(element("p", "这一步未完成，可查看技术详情。", "source-meta")); const details = element("details",undefined,"technical-details"); details.append(element("summary","技术详情"),element("code",/^[A-Z][A-Z0-9_]{0,63}$/.test(step.error_code) ? step.error_code : "VIEW_INVALID")); card.append(details); }
    if (step.finish_check) { const gaps = [...(step.finish_check.missing_years || []).map(year => `${year} 年`), ...(step.finish_check.missing_companies || [])]; card.append(element("p", `程序核对：所选原文里没有出现 ${gaps.join("、") || "问题提到的内容"}，这次没有结束，退回补查。`, "source-meta")); }
    const result = step.result;
    if (result) {
      if (tool === "web_search" && result.query !== undefined) {
        if (typeof result.query !== "string" || !result.query.trim() || [...result.query].length > 256) throw failure("VIEW_INVALID");
        card.append(element("p", `尝试查询词：${result.query}`, "source-meta"));
      }
      if (result.available === false && ["web_search", "fetch_page"].includes(tool)) {
        card.append(element("p", "公开检索未能完成，已记录缺项；失败可能发生在发送前，不能据此确认服务端已收到查询。", "source-meta"));
      } else if (tool === "web_search") {
        if (!Array.isArray(result.hits)) throw failure("VIEW_INVALID");
        for (const hit of result.hits) {
          if (typeof hit.title !== "string" || typeof hit.url !== "string") throw failure("VIEW_INVALID");
          card.append(element("p", `${hit.title} · ${hit.url}`, "source-meta"));
        }
        if (result.unverified_clues !== undefined) {
          if (!Array.isArray(result.unverified_clues) || result.unverified_clues.length > 16) throw failure("VIEW_INVALID");
          card.append(element("p", "以下是 DeepSeek 返回的待核实线索，不能直接作为答案依据。逐条核对结果见后续步骤；未核实的内容不会进入网络证据。", "source-meta"));
          for (const clue of result.unverified_clues) {
            if (typeof clue.clue_id !== "string" || typeof clue.text !== "string") throw failure("VIEW_INVALID");
            card.append(element("p", clue.clue_id, "source-meta"), element("blockquote", clue.text));
          }
        }
      } else if (tool === "review_web") {
        if (!["supported", "unsupported"].includes(result.verdict) || typeof result.clue_id !== "string") throw failure("VIEW_INVALID");
        card.append(element("p", result.verdict === "supported" ? "AI 判断当前原文支持这条线索；程序已核对引文位置。仍需结合出处判断真实性。" : "当前片段未能支持这条线索，不作为网络证据；这不代表整页或其他来源都没有依据。", "source-meta"));
        if (result.verdict === "supported") showEvidence(card, result.context);
        else if (result.context !== undefined) throw failure("VIEW_INVALID");
      } else if (["keyword_search", "vector_search", "search_each_filing"].includes(tool) || tool === "document_outline") {
        const hits = tool === "document_outline" ? result.positions : result.hits;
        if (!Array.isArray(hits)) throw failure("VIEW_INVALID");
        card.append(element("p", `返回 ${hits.length} 条${result.next_offset != null ? `；后续目录起点 ${result.next_offset}` : ""}`, "source-meta"));
        if (tool === "search_each_filing" && Array.isArray(result.filings)) card.append(element("p", `${result.company || ""} 共 ${result.filings_total ?? result.filings.length} 份公告，逐份查了 ${result.filings.length} 份：${result.filings.map((f) => `${f.date || f.year || "?"} ${f.kind || ""}（${f.hits} 处）`).join("、")}`, "source-meta"));
        for (const hit of hits) {
          if (typeof hit.source !== "string" || typeof hit.location !== "string") throw failure("VIEW_INVALID");
          card.append(element("p", `${hit.ref_id} · ${hit.source} · ${hit.location}`, "source-meta"));
          if (typeof hit.preview === "string") card.append(element("blockquote", hit.preview));
          if (hit.preview_truncated) card.append(element("p", "预览已截短，完整内容需继续阅读。", "source-meta"));
        }
      } else if (["read_context", "fetch_page"].includes(tool)) {
        if (result.context_prefix) card.append(element("p", result.context_prefix, "source-meta"));
        showEvidence(card, result.context);
      } else if (tool === "calculate") {
        const calculation = result.calculation;
        if (calculation && typeof calculation.formula === "string") card.append(element("p", `${calculation.calculation_id} · ${calculation.formula}（程序按所读原文推算）`, "source-meta"));
        else if (typeof result.refused === "string") card.append(element("p", `未计算：${result.refused}`, "source-meta"));
        else throw failure("VIEW_INVALID");
      } else if (tool === "load_skill") {
        if (typeof result.skill !== "string") throw failure("VIEW_INVALID");
        card.append(element("p", `读取做法说明 ${result.skill}：只是口径与查找方法，不是证据。`, "source-meta"));
      } else if (tool === "list_filings") {
        if (result.available === false) card.append(element("p", `资料目录暂不可用：${typeof result.error_code === "string" ? result.error_code : "VIEW_INVALID"}`, "source-meta"));
        else if (Array.isArray(result.filings)) {
          card.append(element("p", `目录里有 ${result.total} 份${result.truncated ? "（只列出前 50 份）" : ""}，只是目录、不是证据。`, "source-meta"));
          for (const filing of result.filings) card.append(element("p", [filing.company || filing.stock_abbr || "公司未知", filing.report_year || "年份未知", filing.report_type || "类型未知", filing.file_name].join(" · "), "source-meta"));
        } else throw failure("VIEW_INVALID");
      } else if (tool === "relation_lookup") {
        if (typeof result.refused === "string") card.append(element("p", `关系库没有给出结果：${result.refused}`, "source-meta"));
        else {
          const rows = Array.isArray(result.relations) ? result.relations : Array.isArray(result.sections) ? result.sections.flatMap(section => Array.isArray(section.relations) ? section.relations : []) : null;
          if (rows === null) throw failure("VIEW_INVALID");
          card.append(element("p", `找到 ${rows.length} 条关系${result.truncated && Number.isInteger(result.total) ? `（结果较长，已精简出处${result.total > rows.length ? `，只列出 ${rows.length}/${result.total} 条` : ""}）` : ""}，只是线索、不是证据，回答前要读原文。`, "source-meta"));
          for (const row of rows) card.append(element("p", [row.subject, row.predicate, row.object].map(value => typeof value === "string" ? value : "未知").join(" · "), "source-meta"));
        }
      } else {
        if (!Array.isArray(result.contexts)) throw failure("VIEW_INVALID");
        for (const item of result.contexts) showEvidence(card, item);
      }
    }
    content.append(card);
  }
  const stages = element("details", undefined, "process-step");
  stages.append(element("summary", "各阶段耗时与结束原因"));
  for (const event of data.events) {
    if (typeof event.stage !== "string" || !Number.isFinite(event.elapsed_ms)) throw failure("VIEW_INVALID");
    const extra = [event.error_code, event.reason].filter(Boolean).join(" · ");
    stages.append(element("p", `${phaseText[event.stage] || "其他阶段"}${event.step ? ` · 第 ${event.step} 步` : ""} · ${(event.elapsed_ms / 1000).toFixed(2)} 秒`, "source-meta"));
    if (extra) { const details=element("details",undefined,"technical-details"); details.append(element("summary","技术详情")); for(const [code,isReason] of [[event.error_code,false],[event.reason,true]].filter(([code])=>code)) details.append(element("code",/^[A-Z][A-Z0-9_]{0,63}$/.test(code) || isReason && ["selected","budget","output_limit","time_limit","invalid_selection","empty_selection"].includes(code) ? code : "VIEW_INVALID")); stages.append(details); }
  }
  content.append(stages);
  const selected = element("details", undefined, "process-step");
  selected.append(element("summary", `最终候选依据（${data.evidence.length} 条）`));
  for (const item of data.evidence) showEvidence(selected, item);
  content.append(selected);
  return content;
}

byId("show-process").addEventListener("click", async () => {
  const identifier = state.processRun, epoch = state.epoch;
  if (!identifier || state.pending) return;
  const ticket = ++state.processTicket;
  const content = byId("process-content"), button = byId("show-process");
  if (!content.hidden) {
    content.hidden = true;
    content.replaceChildren();
    button.setAttribute("aria-expanded", "false");
    return;
  }
  content.hidden = false;
  content.replaceChildren(element("p", "正在读取本次问答过程…", "source-meta"));
  button.disabled = true;
  button.setAttribute("aria-expanded", "true");
  try {
    const data = await getJSON(`/runs/${identifier}/process`);
    if (epoch !== state.epoch || ticket !== state.processTicket) return;
    content.replaceChildren(renderProcess(data, identifier));
  } catch (error) {
    if (epoch !== state.epoch || ticket !== state.processTicket) return;
    if (accessBlocked(error.code)) {
      invalidateHistory(error.code);
      return;
    }
    if (error.code === "WEB_PROCESS_UNAVAILABLE") {
      content.replaceChildren(element("p", "这次混合问答的过程暂不可查看，仍可点开引用核对已保存的依据。", "source-meta"));
      return;
    }
    content.replaceChildren(element("p", ["LIBRARY_ACCESS_BLOCKED", "LIBRARY_CORPUS_CHANGED"].includes(error.code) ? "资料库或处理权限已变化，旧问答过程不再展示。可重新提问查看当前资料下的过程。" : "本次问答过程暂时无法读取。收起后可再次读取；不会重新提交问题。", "source-meta"));
  } finally {
    if (epoch === state.epoch && ticket === state.processTicket) button.disabled = false;
  }
});

function showElapsed() {
  byId("elapsed").textContent = `已用 ${Math.floor((state.elapsedBase + performance.now() - state.elapsedObserved) / 1000)} 秒`;
}

async function recoverLatestTask(excludeId = null) {
  if (!state.taskCapability || state.pending || state.deleting || state.recovering || conversations.mutating !== null) return false;
  const ticket = ++state.recoveryTicket;
  const discoveryEpoch = state.epoch;
  state.recovering = true; updateInput();
  let epoch = null, timer = null, identifier = null;
  try {
    const discovery = await getJSON("/qa/tasks");
    if (ticket !== state.recoveryTicket || discoveryEpoch !== state.epoch || conversations.mutating !== null) return false;
    if (!discovery || !Object.hasOwn(discovery, "task")) throw failure("VIEW_INVALID");
    const task = discovery.task;
    if (task === null) { state.latestTask = null; state.recoveryNeeded = false; return false; }
    if (!isId(task?.task_id) || task.request_id !== task.task_id) throw failure("VIEW_INVALID");
    state.latestTask = task.task_id;
    state.recoveryNeeded = false;
    if (task.task_id === excludeId) return false;
    identifier = task.task_id;
    epoch = ++state.epoch;
    conversations.epoch += 1; conversations.loading = false;
    state.pending = true; state.taskId = identifier; state.cancelling = false;
    state.displayedRun = null;
    closeCitation(false); offerProcess(null); offerDeletion(null);
    byId("memory-note").hidden = true; byId("memory-note").textContent = "";
    byId("claims").replaceChildren(); byId("asked-question").textContent = "";
    question.value = "";
    byId("result").hidden = false; byId("waiting").hidden = false; syncExamples();
    byId("failure").hidden = true; byId("answer-content").hidden = true;
    byId("result-status").textContent = "正在恢复本次问答";
    byId("qa-progress").textContent = "正在读取本机保存的问题";
    byId("qa-control-status").textContent = "";
    byId("result").setAttribute("aria-busy", "true");
    byId("cancel-question").hidden = false; byId("cancel-question").disabled = false;
    state.elapsedBase = 0; state.elapsedObserved = performance.now(); showElapsed();
    timer = setInterval(() => { if (epoch === state.epoch && state.pending) showElapsed(); }, 1000);
    updateInput();
    const answer = await waitForTask(identifier, epoch, true);
    if (epoch !== state.epoch || state.taskId !== identifier) return true;
    await renderAnswer(answer, epoch);
    return true;
  } catch (error) {
    if (ticket !== state.recoveryTicket || epoch !== null && epoch !== state.epoch) return false;
    if (epoch === null) {
      byId("service-detail").textContent = "暂时无法恢复本次任务，请重新检查；页面不会重新提交问题。";
      return false;
    }
    if (accessBlocked(error.code)) {
      state.pending = false; state.taskId = null; byId("waiting").hidden = true;
      byId("cancel-question").hidden = true; byId("result").setAttribute("aria-busy", "false");
      invalidateHistory(error.code);
    } else {
      const [title, detail] = messages[error.code] || ["暂时无法恢复这次问答", "请重新检查服务状态，页面不会重新提交问题。"];
      byId("failure-title").textContent = title; byId("failure-detail").textContent = detail;
      byId("failure-code").textContent = error.code || "VIEW_INVALID";
      byId("failure").hidden = false; byId("result-status").textContent = "未完成";
    }
    return true;
  } finally {
    if (timer !== null) clearInterval(timer);
    if (ticket === state.recoveryTicket) state.recovering = false;
    if (epoch !== null && epoch === state.epoch && state.taskId === identifier) {
      state.pending = false; state.taskId = null; state.ready = false;
      byId("waiting").hidden = true; byId("cancel-question").hidden = true;
      byId("result").setAttribute("aria-busy", "false");
      const conversationEpoch = conversations.epoch;
      updateInput(); await checkReady();
      if (ticket === state.recoveryTicket && epoch === state.epoch && conversationEpoch === conversations.epoch && conversations.capable && conversations.selected && !conversationLocked()) {
        await loadConversation(conversations.selected, {reset:false});
      }
      if (ticket === state.recoveryTicket && epoch === state.epoch && conversations.capable && !conversations.loaded && !conversationLocked()) await loadConversations();
    } else if (ticket === state.recoveryTicket) {
      updateInput();
      if (conversations.capable && !conversations.loaded && !conversationLocked()) void loadConversations();
    }
  }
}

async function waitForTask(identifier, epoch, recoverQuestion = false) {
  let questionLoaded = !recoverQuestion;
  while (state.pending && state.epoch === epoch) {
    let task;
    try { task = await getJSON(`/qa/tasks/${identifier}`); }
    catch (error) {
      if (!["NETWORK_FAILED", "QA_BUSY"].includes(error.code)) throw error;
      if (state.epoch !== epoch || state.taskId !== identifier) throw failure("VIEW_INVALID");
      byId("qa-control-status").textContent = "暂时无法取得进度，仍在检查本次运行。页面不会重新提交问题。";
      await new Promise((done) => setTimeout(done, 1000));
      continue;
    }
    if (state.epoch !== epoch || state.taskId !== identifier) throw failure("VIEW_INVALID");
    if (task?.task_id !== identifier || task.request_id !== identifier || !["queued", "running", "cancelling", "completed", "cancelled", "failed"].includes(task.state) || !Object.hasOwn(phaseText, task.stage) || !Number.isSafeInteger(task.step) || task.step < 0 || task.step > 16 || task.tool !== null && !Object.hasOwn(toolText, task.tool)) throw failure("VIEW_INVALID");
    if (!Number.isSafeInteger(task.elapsed_ms) || task.elapsed_ms < 0) throw failure("VIEW_INVALID");
    state.elapsedBase = task.elapsed_ms; state.elapsedObserved = performance.now(); showElapsed();
    byId("qa-progress").textContent = task.tool === "read_context" || task.tool === "fetch_page" ? "正在阅读原文" : phaseText[task.stage];
    if (!questionLoaded) {
      let saved;
      try { saved = await getJSON(`/qa/tasks/${identifier}/question`); }
      catch (error) {
        if (!["NETWORK_FAILED", "QA_BUSY"].includes(error.code)) throw error;
        if (state.epoch !== epoch || state.taskId !== identifier) throw failure("VIEW_INVALID");
        byId("qa-control-status").textContent = "暂时无法读取已保存的问题，仍在检查本次运行。页面不会重新提交。";
        await new Promise(done => setTimeout(done, 1000));
        continue;
      }
      if (state.epoch !== epoch || state.taskId !== identifier) throw failure("VIEW_INVALID");
      if (saved?.task_id !== identifier || typeof saved.ready !== "boolean" ||
          saved.conversation_id !== null && !isId(saved.conversation_id) ||
          saved.ready && (typeof saved.question !== "string" || !saved.question.trim() || Array.from(saved.question).length > 1000) ||
          !saved.ready && saved.question !== null) throw failure("VIEW_INVALID");
      if (saved.ready) {
        questionLoaded = true;
        byId("result-status").textContent = "正在处理";
        byId("asked-question").textContent = saved.question; question.value = saved.question;
        if (conversations.capable) {
          conversations.selected = saved.conversation_id || "";
          conversations.before = null;
          conversations.current = null;
          conversationSelection();
        }
        updateInput();
      }
    }
    showFound(task.evidence);
    if (!state.cancelling && task.state !== "cancelling") byId("qa-control-status").textContent = questionLoaded ? "" : "正在等待本机初始记录保存，页面不会重新提交。";
    byId("qa-progress").textContent = task.tool === "read_context" || task.tool === "fetch_page" ? "正在阅读原文" : phaseText[task.stage];
    if (task.state === "cancelling") {
      state.cancelling = true;
      byId("cancel-question").disabled = true;
      byId("qa-control-status").textContent = "正在停止本次问答，等待后台确认。";
    }
    if (task.state === "completed") {
      if (!questionLoaded) throw failure("RUN_NOT_FOUND", identifier);
      if (task.result?.request_id !== identifier) throw failure("VIEW_INVALID");
      return task.result;
    }
    if (["cancelled", "failed"].includes(task.state)) {
      if (task.requires_restart) byId("qa-control-status").textContent = "后台计算状态未能确认，请重启服务。";
      throw failure(task.error_code || "VIEW_INVALID", identifier);
    }
    await new Promise((done) => setTimeout(done, 500));
  }
  throw failure("VIEW_INVALID");
}

byId("cancel-question").addEventListener("click", async () => {
  const identifier = state.taskId, epoch = state.epoch;
  if (!identifier || !state.pending || state.cancelling) return;
  state.cancelling = true;
  byId("cancel-question").disabled = true;
  byId("qa-control-status").textContent = "正在请求停止，等待后台确认。";
  try {
    const reply = await getJSON(`/qa/tasks/${identifier}/cancel`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    if (state.epoch !== epoch || state.taskId !== identifier) return;
    if (reply?.task_id !== identifier) throw failure("VIEW_INVALID");
    byId("qa-control-status").textContent = reply.state === "cancelling" ? "正在停止本次问答，等待后台确认。" : "正在确认本次运行的最终状态。";
  } catch {
    if (state.epoch !== epoch || state.taskId !== identifier) return;
    state.cancelling = false;
    byId("cancel-question").disabled = false;
    byId("qa-control-status").textContent = "停止请求未能确认，本次运行可能仍在进行；可重试停止，页面继续检查进度。";
  }
});

function networkPost(url, body) { return getJSON(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
function invalidateNetwork() { net.epoch += 1; net.loading = false; }
function publicQueries() { return byId("qa-public-queries").value.split(/\r?\n/).map(value => value.trim()).filter(Boolean); }
function networkCanSubmit() {
  if (!byId("qa-network-use").checked) return true;
  const queries = publicQueries();
  return net.capable && !!state.taskCapability && byId("qa-strategy").value === "agent" &&
    !!net.settings?.settings_valid && net.settings.policy.enabled && net.settings.credential_configured &&
    !net.loading && !net.blockedAction && queries.length > 0 && queries.length <= 2 &&
    queries.every(value => Array.from(value).length <= 256) && new Set(queries.map(value => value.toLowerCase())).size === queries.length &&
    net.settings.policy.allowed_domains.some(host => !deniedHost(host, net.settings.policy));
}
function networkControls() {
  const chosen = byId("qa-network-use").checked;
  byId("qa-network").hidden = !net.capable && !chosen;
  byId("qa-network-fields").hidden = !chosen;
  byId("qa-network-use").disabled = state.pending || state.deleting;
  for (const id of ["qa-public-queries", "qa-source-mode"]) byId(id).disabled = state.pending;
  byId("qa-network-reload").disabled = state.pending || net.loading || net.blockedAction;
  for (const button of document.querySelectorAll("[data-blocked-host]")) button.disabled = state.pending || state.deleting || net.blockedAction || !net.capable;
}
function networkNote(code) {
  const notes = {
    WEB_DISABLED: "请先到网页搜索设置启用公开网页搜索，或取消本次联网选项。",
    WEB_SETTINGS_STALE: "设置已变化，请重新读取范围。",
    WEB_SETTINGS_UNAVAILABLE: "未能读取网页搜索设置，请检查当前服务配置后重新读取。",
    WEB_QUERY_INVALID: "请手动填写一到两条不重复的公开问题，每条最多256字。",
    WEB_QUERY_BLOCKED: "问题文本包含禁止外发内容、路径或疑似密钥，请修改后提交。",
    WEB_DOMAIN_DENIED: "没有可用的网站范围，请检查网页搜索设置。",
    WEB_POLICY_CHANGED: "设置已变化，请重新读取范围。",
  };
  return notes[code] || "联网请求未能完成，请检查范围和公开问题后重试。";
}
function deniedHost(host, policy) {
  return policy.denied_domains.some(denied => host === denied || host.endsWith("." + denied));
}
async function loadNetwork() {
  invalidateNetwork(); net.settings = null;
  const ticket = net.epoch;
  net.loading = true; byId("qa-network-status").textContent = "正在读取联网范围…"; updateInput();
  try {
    const value = await getJSON("/network/state");
    if (ticket !== net.epoch || !byId("qa-network-use").checked) return;
    if (!isId(value?.revision) || typeof value.settings_valid !== "boolean" || typeof value.credential_configured !== "boolean" || value.capabilities?.network_qa !== true || typeof value.policy?.enabled !== "boolean" || value.policy.provider !== "deepseek" || !isStrings(value.policy.allowed_domains) || !isStrings(value.policy.denied_domains)) throw failure("VIEW_INVALID");
    if (value.policy.include_subdomains !== undefined && typeof value.policy.include_subdomains !== "boolean") throw failure("VIEW_INVALID");
    net.settings = value;
    const domains = value.policy.allowed_domains.filter(host => !deniedHost(host, value.policy));
    byId("qa-network-status").textContent = !value.settings_valid ? "保存的设置不可用，请在网页搜索设置中修复。" : !value.policy.enabled ? networkNote("WEB_DISABLED") : !domains.length ? networkNote("WEB_DOMAIN_DENIED") : `DeepSeek · 本机打开范围：${domains.join("、")}${value.policy.include_subdomains ? "（含下级域名）" : "（精确域名）"}。${value.credential_configured ? "密钥已配置，搜索时检查可用性。" : "尚未配置搜索密钥，请在服务环境中配置后重新读取。"}`;
  } catch (error) { if (ticket === net.epoch) byId("qa-network-status").textContent = networkNote(error.code); }
  finally { if (ticket === net.epoch) { net.loading = false; updateInput(); } }
}
async function prepareBlockedSource(answer, source, persist, epoch) {
  if (state.pending || state.deleting || net.blockedAction || !net.capable || epoch !== state.epoch || state.displayedRun !== answer.request_id) return;
  net.blockedAction = true; updateInput();
  const current = () => epoch === state.epoch && state.displayedRun === answer.request_id;
  try {
    byId("qa-network-use").checked = true; byId("qa-strategy").value = "agent";
    await loadNetwork();
    if (!current()) return;
    if (!net.settings?.settings_valid) throw failure("WEB_SETTINGS_UNAVAILABLE");
    const policy = net.settings.policy;
    if (deniedHost(source.host, policy)) throw failure("WEB_DOMAIN_DENIED");
    if (persist) {
      const domains = [...new Set([...policy.allowed_domains, source.host])];
      await networkPost("/network/settings", { revision: net.settings.revision, policy: { ...policy, allowed_domains: domains } });
      if (!current()) return;
      await loadNetwork();
      if (!current()) return;
      net.temporaryDomains = net.temporaryDomains.filter(host => host !== source.host);
    } else net.temporaryDomains = [...new Set([...net.temporaryDomains, source.host])];
    if (!question.value.trim()) question.value = byId("asked-question").textContent;
    byId("blocked-source-status").textContent = `${source.host}${persist ? " 已加入可信网站名单" : " 已加入下一次的临时允许范围（仅此精确域名）"}。请检查公开问题后提交新问题；本次旧任务不会重新执行。`;
    byId("qa-public-queries").focus();
  } catch (error) {
    if (current()) byId("blocked-source-status").textContent = error.code === "WEB_DOMAIN_DENIED" ? "此网站在排除范围中；请到网页搜索设置核对排除名单，不会自动取消排除。" : "网站范围调整未能确认。请到网页搜索设置核对保存结果，再提交新问题；不会自动重复保存或搜索。";
  } finally { net.blockedAction = false; updateInput(); }
}
function takeNetworkRequest() {
  if (!byId("qa-network-use").checked) return null;
  if (!networkCanSubmit()) throw failure("WEB_QUERY_INVALID");
  const request = {
    queries: publicQueries(), source_mode: byId("qa-source-mode").value,
    selected_domains: net.settings.policy.allowed_domains.filter(host => !deniedHost(host, net.settings.policy)),
    temporary_domains: [...net.temporaryDomains],
  };
  invalidateNetwork();
  byId("qa-network-use").checked = false;
  net.settings = null; net.temporaryDomains = [];
  return request;
}
byId("qa-network-use").addEventListener("change", () => {
  if (byId("qa-network-use").checked) { byId("qa-strategy").value = "agent"; void loadNetwork(); }
  else { invalidateNetwork(); net.settings = null; net.temporaryDomains = []; updateInput(); }
});
byId("qa-strategy").addEventListener("change", () => {
  if (byId("qa-strategy").value !== "agent") { invalidateNetwork(); byId("qa-network-use").checked = false; net.settings = null; net.temporaryDomains = []; }
  updateInput();
});
for (const id of ["qa-public-queries", "qa-source-mode"]) byId(id).addEventListener("input", updateInput);
byId("qa-network-reload").addEventListener("click", () => { if (!byId("qa-network-reload").disabled) void loadNetwork(); });
window.addEventListener("pagehide", () => {
  state.recoveryTicket += 1; state.recovering = false; state.recoveryNeeded = true;
  state.epoch += 1; state.pending = false; state.taskId = null;
  byId("waiting").hidden = true; byId("cancel-question").hidden = true;
  byId("result").setAttribute("aria-busy", "false");
  clearConversationView(); question.value = "";
  invalidateNetwork(); net.settings = null; net.loading = false; net.temporaryDomains = [];
  byId("qa-network-use").checked = false; updateInput();
});
window.addEventListener("pageshow", event => { if (event.persisted) { invalidateNetwork(); net.settings = null; net.loading = false; net.temporaryDomains = []; byId("qa-network-use").checked = false; updateInput(); void checkReady(); } });

byId("question-form").addEventListener("submit", ask);
question.addEventListener("input", updateInput);
question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.isComposing && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    if (!submit.disabled) byId("question-form").requestSubmit();
  }
});
for (const button of examples) button.addEventListener("click", () => {
  if (state.pending) return;
  invalidateNetwork();
  question.value = button.dataset.example;
  updateInput();
  question.focus();
});
window.addEventListener("focus", async () => {
  if (state.pending || state.recovering) return;
  await checkReady();
  if (net.capable && !state.pending) await loadNetwork();
  if (conversations.capable && !conversationLocked() && !conversations.editing) {
    await loadConversations(conversations.offset);
    if (conversations.selected) await loadConversation(conversations.selected, { before: conversations.before, reset: false });
  }
});
byId("close-source").addEventListener("click", () => closeCitation());
document.addEventListener("keydown", (event) => { if (event.key === "Escape" && !byId("source-panel").hidden) closeCitation(); });

function conversationSelection() {
  for (const button of byId("conversation-list").querySelectorAll("button")) button.setAttribute("aria-current", String(button.dataset.conversation === conversations.selected));
}
function conversationLocked() { return state.pending || state.deleting || state.busy || state.recovering || state.taskCapability && state.recoveryNeeded || conversations.loading || conversations.mutating !== null; }
function conversationBlocksQuestion() { return conversations.loading || conversations.editing || (!!conversations.selected && !conversations.current); }
function conversationControls() {
  const locked = conversationLocked();
  for (const button of byId("conversation-list").querySelectorAll("button")) button.disabled = locked || conversations.editing;
  for (const id of ["new", "prev", "next"]) byId(`conversation-${id}`).disabled = locked || conversations.editing;
  for (const id of ["edit", "older", "latest"]) byId(`conversation-${id}`).disabled = locked || conversations.editing || !conversations.selected;
  for (const id of ["clear", "delete"]) byId(`conversation-${id}`).disabled = locked || conversations.editing || !conversations.current || !byId("conversation-consent").checked;
  byId("conversation-consent").disabled = locked || conversations.editing;
  if (state.pending || state.busy || state.recovering) byId("conversation-status").textContent = "回答完成后可切换对话。";
  else if (byId("conversation-status").textContent === "回答完成后可切换对话。") byId("conversation-status").textContent = "";
  byId("conversation-fields").disabled = locked;
  byId("conversation-save").disabled = locked || conversations.uncertain === true;
  byId("input-help").textContent = conversations.selected ? "追问会参考前几轮来理解你的意思；事实依据会重新查找。" : "单次提问不参考之前的对话 · Ctrl / ⌘ + Enter 提交";
}
function clearConversationView() {
  state.epoch += 1;
  closeCitation(false); offerProcess(null);
  state.displayedRun = null;


  for (const id of ["claims", "asked-question", "missing-info", "answer-note", "source-notes", "evidence-note", "answer-sources", "memory-note"]) byId(id).replaceChildren();
  byId("evidence-note").hidden = true;
  clearNetworkFindings();
  byId("memory-note").hidden = true;
  byId("answer-content").hidden = true;
  byId("result").hidden = true; syncExamples();
  byId("question-label").textContent = "提问";
  invalidateNetwork();
}
function setConversationCapability(enabled) {
  if (enabled === conversations.capable) {
    return;
  }
  conversations.capable = enabled;
  byId("conversation-panel").hidden = !enabled;
  byId("conversation-list-panel").hidden = !enabled;
  if (!enabled) {
    conversations.epoch += 1; conversations.loading = false; conversations.loaded = false;
    conversations.selected = ""; conversations.current = null; conversations.editing = false;
    byId("conversation-form").hidden = true; byId("conversation-history").replaceChildren();
    if (!state.pending) clearConversationView();
  } else if (!conversationLocked()) void loadConversations();
}
function validConversation(value) {
  if (!value || !isId(value.conversation_id) || !["generation", "revision"].every(k => Number.isSafeInteger(value[k]) && value[k] >= 0)) throw failure("VIEW_INVALID");
  for (const [field, max] of [["title", 120], ["project_scope", 120], ["topic", 200], ["constraints", 1000]]) {
    if (typeof value[field] !== "string" || Array.from(value[field]).length > max || (field === "title" && !value[field].trim())) throw failure("VIEW_INVALID");
  }
  return Object.fromEntries(["conversation_id", "generation", "revision", "title", "project_scope", "topic", "constraints"].map(k => [k, value[k]]));
}
function conversationFailure(error) {
  byId("conversation-status").textContent = (error.code?.startsWith("CONVERSATION_") ? messages[error.code]?.join("。") : null) || (error.code === "QA_BUSY" ? "回答完成后可切换对话。" : "对话操作未能确认。回到此窗口时会自动核对保存结果，页面不会自动重复提交。");
}
async function loadConversations(offset = 0) {
  if (!conversations.capable || conversationLocked()) return;
  const ticket = ++conversations.epoch;
  conversations.loading = true; updateInput();
  try {
    const data = await getJSON(`/conversations?offset=${offset}`);
    if (ticket !== conversations.epoch) return;
    if (!Array.isArray(data?.conversations) || data.conversations.length > 50) throw failure("VIEW_INVALID");
    const rows = data.conversations.map(validConversation);
    if (new Set(rows.map(r => r.conversation_id)).size !== rows.length) throw failure("VIEW_INVALID");
    conversations.offset = offset; conversations.loaded = true;
    const list = byId("conversation-list"); list.replaceChildren();
    function addConversation(title, id) {
      const button = element("button", title, "conversation-item"); button.type = "button";
      button.dataset.conversation = id;
      button.addEventListener("click", () => void loadConversation(id)); list.append(button);
    }
    addConversation("单次提问（不参考之前的对话）", "");
    if (conversations.selected && !rows.some(r => r.conversation_id === conversations.selected)) addConversation(conversations.current?.title || "当前对话（请重新读取）", conversations.selected);
    for (const row of rows) addConversation(row.title, row.conversation_id);
    conversationSelection();
    byId("conversation-prev").hidden = offset === 0;
    byId("conversation-next").hidden = rows.length < 50;
    byId("conversation-status").textContent = state.pending || state.busy ? "回答完成后可切换对话。" : "";
  } catch (error) { if (ticket === conversations.epoch) conversationFailure(error); }
  finally { if (ticket === conversations.epoch) { conversations.loading = false; updateInput(); } }
}
function displayConversation(row) {
  conversations.current = validConversation(row);
  byId("conversation-current").hidden = false;
  byId("conversation-description").textContent = `${row.title}\n项目标签：${row.project_scope || "未设置"}\n讨论对象：${row.topic || "未设置"}\n明确约束：${row.constraints || "未设置"}`;
}
async function loadConversation(id, { before = null, showRun = null, reset = true } = {}) {
  if (!conversations.capable || conversationLocked() || conversations.editing) return;
  if (id && !isId(id)) { conversationFailure(failure("VIEW_INVALID")); return; }
  const displayedRun = reset ? null : state.displayedRun;
  const ticket = ++conversations.epoch;
  conversations.loading = true; conversations.selected = id; conversations.current = null;
  conversations.before = before;
  conversationSelection();
  byId("conversation-consent").checked = false;
  byId("conversation-history").replaceChildren();
  byId("conversation-description").textContent = "";
  byId("conversation-current").hidden = !id;
  if (reset) clearConversationView();
  updateInput();
  if (!id) { conversations.loading = false; updateInput(); return; }
  const epoch = state.epoch;
  try {
    const data = await getJSON(`/conversations/${id}${before === null ? "" : "?before=" + before}`);
    if (ticket !== conversations.epoch || conversations.selected !== id) return;
    const row = validConversation(data);
    if (row.conversation_id !== id || !Array.isArray(data.turns) || data.turns.length > 50) throw failure("VIEW_INVALID");
    const seen = new Set();
    for (const turn of data.turns) {
      if (!isId(turn?.run_id) || !Number.isSafeInteger(turn.sequence) || turn.sequence < 1 || seen.has(turn.run_id)) throw failure("VIEW_INVALID");
      seen.add(turn.run_id);
      if (turn.error_code !== undefined) {
        if (turn.error_code !== "CONVERSATION_HISTORY_UNAVAILABLE") throw failure("VIEW_INVALID");
      } else {
        if (typeof turn.question !== "string" || Array.from(turn.question).length > 1000 || typeof turn.source_review_required !== "boolean" || turn.result?.request_id !== turn.run_id) throw failure("VIEW_INVALID");
        validateAnswer(turn.result);
      }
    }
    displayConversation(row);
    conversations.oldest = data.turns.length ? Math.min(...data.turns.map(t => t.sequence)) : null;
    byId("conversation-older").hidden = data.turns.length < 50;
    byId("conversation-latest").hidden = before === null;
    const history = byId("conversation-history");
    for (const turn of data.turns) {
      const li = element("li");
      if (turn.error_code) li.textContent = "这轮历史已不可用，请检查资料及会话状态。";
      else {
        const button = element("button", turn.question + (turn.source_review_required ? "（资料有更新，请复核）" : ""), "text-button"); button.type = "button";
        button.addEventListener("click", () => void loadConversation(id, { before, showRun: turn.run_id })); li.append(button);
      }
      history.append(li);
    }
    if (!data.turns.length) history.append(element("li", "这个对话还没有问答，在输入框提出第一个问题吧。"));
    byId("conversation-status").textContent = "";
    if (displayedRun && epoch === state.epoch) {
      const currentTurn = data.turns.find(t => t.run_id === displayedRun);
      if (!currentTurn || currentTurn.error_code) throw failure("CONVERSATION_CONTEXT_UNAVAILABLE");
    }
    if (showRun && epoch === state.epoch) {
      const turn = data.turns.find(t => t.run_id === showRun);
      if (!turn || turn.error_code) throw failure("CONVERSATION_CONTEXT_UNAVAILABLE");
      byId("result").hidden = false; byId("failure").hidden = true; syncExamples();
      byId("asked-question").textContent = turn.question;
      await renderAnswer(turn.result, epoch);
      byId("result-title").focus();
    }
  } catch (error) {
    if (ticket === conversations.epoch) {
      conversations.current = null;
      byId("conversation-history").replaceChildren();
      conversationFailure(error);
      if (accessBlocked(error.code) && epoch === state.epoch) invalidateHistory(error.code);
    }
  } finally { if (ticket === conversations.epoch) { conversations.loading = false; updateInput(); } }
}
function editConversation(existing) {
  if (conversationLocked() || (existing && !conversations.current)) return;
  conversations.editing = true;
  byId("conversation-details").open = true;
  conversations.uncertain = false;
  const row = existing ? conversations.current : { title: "", project_scope: "", topic: "", constraints: "" };
  byId("conversation-form").hidden = false; byId("conversation-form").dataset.mode = existing ? "edit" : "new";
  byId("conversation-form-title").textContent = existing ? "修改对话说明" : "新对话";
  for (const [id, field] of [["title", "title"], ["scope", "project_scope"], ["topic", "topic"], ["constraints", "constraints"]]) byId(`conversation-${id}`).value = row[field];
  byId("conversation-scope").readOnly = existing;
  invalidateNetwork(); updateInput(); byId("conversation-title").focus();
}
async function mutateConversation(action) {
  if (conversationLocked() || !conversations.capable) return;
  if (action === "save" && conversations.uncertain) return;
  const current = conversations.current, creating = action === "save" && byId("conversation-form").dataset.mode === "new";
  if (!creating && !current) return;
  if (["clear", "delete"].includes(action) && !byId("conversation-consent").checked) return;
  let body, route, method;
  if (action === "save") {
    body = { title: byId("conversation-title").value.trim(), topic: byId("conversation-topic").value, constraints: byId("conversation-constraints").value };
    if (!body.title) return;
    if (creating) body.project_scope = byId("conversation-scope").value;
    else body.revision = current.revision;
    route = creating ? "/conversations" : `/conversations/${current.conversation_id}`; method = creating ? "POST" : "PATCH";
  } else { body = { revision: current.revision }; route = `/conversations/${current.conversation_id}${action === "clear" ? "/clear" : ""}`; method = action === "clear" ? "POST" : "DELETE"; }
  const ticket = ++conversations.epoch;
  conversations.loading = true; conversations.mutating = ticket;
  clearConversationView(); byId("conversation-history").replaceChildren(); byId("conversation-consent").checked = false; updateInput();
  byId("conversation-description").textContent = "";
  if (["clear", "delete"].includes(action)) for (const field of ["title", "scope", "topic", "constraints"]) byId(`conversation-${field}`).value = "";
  try {
    const data = await getJSON(route, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (ticket !== conversations.epoch) return;
    if (action === "delete") { if (data?.deleted !== true || data.conversation_id !== current.conversation_id) throw failure("VIEW_INVALID"); conversations.selected = ""; conversations.current = null; byId("conversation-current").hidden = true; }
    else {
      const row = validConversation(data);
      if (!creating && (row.conversation_id !== current.conversation_id || row.project_scope !== current.project_scope)) throw failure("VIEW_INVALID");
      conversations.selected = row.conversation_id; conversations.current = row;
    }
    conversations.editing = false; byId("conversation-form").hidden = true;
    conversations.loading = false; conversations.mutating = null;
    await loadConversations();
    if (conversations.selected) await loadConversation(conversations.selected);
  } catch (error) {
    if (ticket === conversations.epoch) {
      conversations.current = null; conversationFailure(error);
      if (action === "save") {
        conversations.uncertain = true;
        byId("conversation-status").textContent += " 已保留编辑框内容；请先取消编辑，回到此窗口后会核对结果，不会重复保存。";
      }
    }
  } finally {
    if (conversations.mutating === ticket) conversations.mutating = null;
    if (ticket === conversations.epoch) conversations.loading = false;
    updateInput();
  }
}
async function showMemoryReport(identifier, epoch) {
  byId("memory-note").hidden = true; byId("memory-note").textContent = "";
  try {
    const data = await getJSON(`/runs/${identifier}/trace`);
    if (epoch !== state.epoch || state.displayedRun !== identifier) return;
    if (data?.request_id !== identifier) throw failure("VIEW_INVALID");
    const report = data.memory_context;
    if (report === undefined) return;
    if (!["available", "skipped", "final_retained", "final_dropped"].every(k => Number.isSafeInteger(report?.[k]) && report[k] >= 0 && report[k] <= (k === "skipped" ? 20 : 6)) || report.final_retained + report.final_dropped !== report.available) throw failure("VIEW_INVALID");
    // #42: with a history budget, some turns keep only their questions and some go by the budget.
    const compressed = Number.isSafeInteger(report.compressed) && report.compressed > 0 ? report.compressed : 0;
    const byBudget = Number.isSafeInteger(report.budget_dropped) && report.budget_dropped > 0 ? Math.min(report.budget_dropped, report.final_dropped) : 0;
    const byCapacity = report.final_dropped - byBudget;
    byId("memory-note").textContent = `本轮参考 ${report.final_retained} 条历史语境，仍以本轮证据回答。${compressed ? `其中 ${compressed} 条较早问答按历史预算只保留问题。` : ""}${byBudget ? `按历史预算略去 ${byBudget} 条历史。` : ""}${byCapacity ? `因模型容量略去 ${byCapacity} 条历史。` : ""}${report.skipped ? `${report.skipped} 轮历史未通过复用检查，未带入。` : ""}`;
    byId("memory-note").hidden = false;
  } catch (error) { if (epoch === state.epoch && state.displayedRun === identifier) { if (accessBlocked(error.code)) invalidateHistory(error.code); else { byId("memory-note").textContent = "暂时无法读取本轮历史参考情况。"; byId("memory-note").hidden = false; } } }
}
byId("conversation-prev").addEventListener("click", () => void loadConversations(Math.max(0, conversations.offset - 50)));
byId("conversation-next").addEventListener("click", () => void loadConversations(conversations.offset + 50));
byId("conversation-older").addEventListener("click", () => void loadConversation(conversations.selected, { before: conversations.oldest }));
byId("conversation-latest").addEventListener("click", () => void loadConversation(conversations.selected));
byId("conversation-new").addEventListener("click", () => editConversation(false));
byId("conversation-edit").addEventListener("click", () => editConversation(true));
byId("conversation-cancel").addEventListener("click", () => { if (conversationLocked()) return; conversations.editing = false; byId("conversation-form").hidden = true; updateInput(); });
byId("conversation-form").addEventListener("submit", event => { event.preventDefault(); void mutateConversation("save"); });
for (const action of ["clear", "delete"]) byId(`conversation-${action}`).addEventListener("click", () => void mutateConversation(action));
byId("conversation-consent").addEventListener("change", conversationControls);
window.addEventListener("pageshow", event => {
  if (!event.persisted) return;
  byId("conversation-history").replaceChildren();
  byId("conversation-description").textContent = "";
  // Keep ownership of an in-flight task or mutation; its reply performs the refresh.
  if (state.pending || state.recovering || state.recoveryNeeded || conversations.mutating !== null) return;
  conversations.epoch += 1; conversations.loading = false;
  conversations.editing = false; byId("conversation-form").hidden = true;
  clearConversationView(); byId("conversation-history").replaceChildren();
  if (conversations.capable && conversations.selected) void loadConversation(conversations.selected);
});

async function pollReady() {
  if (!document.hidden && !state.pending && !state.recovering && !conversations.editing) await checkReady();
  setTimeout(pollReady, 15000);
}
updateInput();
void checkReady();
setTimeout(pollReady, 15000);
