# KnowTrace · 上市公司公告与年报的可核对问答

从几百页的年报和公告里查数字、做对比：回答里的每条结论都标明出处，可点开文件、页码或表格核对。程序检查引用编号和财务数字，还可启用逐条支持校验。资料里没有的，就明说没有。

> 在 KnowTrace 网页中上传年报、提问，点击回答中的引用可以查看 PDF 原页上的对应分句。网页、登录和知识库权限由 Go 服务提供，本仓库的 Python 引擎负责导入、检索和问答。

## 适合谁、解决什么问题

面向研究员、分析师，以及要查公开资料的咨询顾问。常见的麻烦是：

- 一份年报两三百页，要找的数字散在正文、财务报表和附注里；
- 跨年份、跨公司对比时，单位、期间和口径（合并还是母公司）很容易弄混；
- 网上的消息很多，但要以交易所和公司的正式公告为准；
- 通用的聊天机器人会编数字，也说不清出处。

KnowTrace 只做资料查询、整理和出处核对，不给投资建议。问“值不值得买”“明年股价会不会涨”这类要建议或预测的问题，会直接说明不在服务范围，并提示可以改问资料里写明的事实；判断只看提问意图，“买入返售金融资产”“投资收益”“预计负债”这类报表项目照常回答。

## 一个问题是怎么被回答的

1. **找资料**：在导入的年报、公告里检索，记住页码、表格和单元格位置。找到后、回答写好之前，页面先列出这次会看哪几份资料的哪几页；这时只是“去哪儿看”，核对通过的才会作为证据出现在回答里。
2. **写回答**：模型只能用 [1]、[2] 这样的编号引用找到的原文，程序再把编号还原成原文位置，点开就能核对。
3. **核对出处**：程序回填并校验引用。若数值缺少原文支持，或能判明金额单位、报告期、合并或母公司口径有冲突，会保留结论并提示核对。语义层面的逐条支持校验可另外开启，默认关闭。
4. **资料不足就说明**：找不到依据时，说清缺的是什么，而不是编一个答案；只答出一部分时（比如有当年数、缺上年数），回答标为“部分回答”，并列出还缺的信息。
5. **联网补查**：需要时上网查，但搜索结果只当线索；打开网页、保存快照、逐条核实后才作为依据。
6. **可以回看**：答案、引用和查找过程都能回看；资料改了或删了，引用它的旧答案会标为过期。

## 界面演示

以下是本仓库的源码工作台，使用完全自编的财务资料与预设回答，展示问答、引用回查和缺失信息提示。演示不调用检索或生成模型，截图不作为模型效果或 Server 联调的验收证据。

回答中的每条引用可以展开，查看回答时保存的原文与页码：

![自编演示：营业收入回答与引用原文](assets/readme-answer.jpg)

资料只支持问题的一部分时，页面列出还缺少的信息：

![自编演示：部分回答与缺失信息](assets/readme-partial.jpg)

用 Python 3.12 和 [uv](https://docs.astral.sh/uv/) 即可在本机重现。进入仓库根目录，安装锁定的基础依赖并启动工作台。演示无需模型权重、API 密钥或 Docker。

```bash
uv sync --locked --python 3.12 --no-dev
uv run --no-sync python scripts/demo_web.py
```

打开 `http://127.0.0.1:8765`，选择页面上的财务示例并提交。每次启动使用独立临时目录，退出后清理，不读取已有资料库或密钥；其他问题会说明演示没有预设答案。

## 架构

```mermaid
flowchart LR
    user["研究员"] --> web["网页"]
    web --> server["KnowTrace Server<br/>Go：登录、权限、模型网关、异步导入"]
    server -- gRPC --> engine
    subgraph engine["KnowTrace 引擎（本仓库，Python）"]
        direction TB
        parse["解析<br/>表格、OCR、图表"] --> index["切块与索引"]
        index --> retrieve["检索<br/>向量＋关键词融合、重排、按公司和报告期过滤"]
        retrieve --> answer["回答<br/>固定流程或 Agent，自动分流"]
        report["LangGraph 报告<br/>逐节写作、人工审核"] --> answer
        supervisor["Supervisor<br/>按角色分工、共享预算"] --> answer
        parse --> kg["GraphRAG 实体关系库"]
        answer --> lookup["relation_lookup"] --> kg
        answer --> catalog["MCP 客户端<br/>list_filings 公告目录"]
        snapshot["冻结行情快照"] --> market["日行情文档"] --> index
        snapshot --> quote["MCP 行情服务<br/>market_quote"]
        answer --> check["核对<br/>引用、数值、单位、期间与口径"]
        check -.-> eval["离线评测<br/>过程、检索、断言、整题"]
    end
    client["外部 MCP 客户端"] --> mcp["stdio / Streamable HTTP<br/>只读 search_filings"]
    mcp --> retrieve
    engine --> pg[("PostgreSQL＋pgvector")]
    engine --> models["模型服务<br/>OpenAI 兼容"]
```

## 快速开始

本仓库可独立运行上面的自编演示和下面的 gRPC 引擎。有 KnowTrace Server 源码时，还可运行带登录和知识库权限的完整网页。准备 Node.js 和 Docker Compose，在 Server 仓库配置 `KNOWTRACE_ENGINE_REPO`、只读的 BGE-M3 分词器，以及生成、向量化和重排服务的密钥。运行 `node scripts/demo.mjs --engine`，打开启动时显示的网页地址，上传公开年报，等资料显示就绪后提问。

**只启动引擎**时，Compose 运行 PostgreSQL 和 Python gRPC，默认使用托管的向量化、重排及生成服务，无需显卡。在仓库根目录执行上面的 `uv sync`，然后准备 BGE-M3 分词器。已有同版本文件时可以直接复制这五个文件到 `.cache/models/bge-m3/`，首次下载可运行：

```bash
uvx --from huggingface-hub==1.30.0 hf download BAAI/bge-m3 config.json tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model --revision 5617a9f61b028005a4858fdac845db406aefb181 --local-dir .cache/models/bge-m3
```

创建只读挂载的资料目录（可以为空），并设置数据库密码、gRPC 服务令牌及三项模型密钥。数据库密码会拼入连接地址，请使用独立生成的随机十六进制串。下列命令按终端逐项读取。如果选择将 [.env.example](.env.example) 复制为 `.env` 并填写，Compose 会自动读取，只需执行建目录的第一行。

Bash：

```bash
mkdir -p data/public
for name in KNOWTRACE_DB_PASSWORD KNOWTRACE_ENGINE_TOKEN KNOWTRACE_LLM_API_KEY KNOWTRACE_EMBEDDING_API_KEY KNOWTRACE_RERANK_API_KEY; do
  read -rsp "$name: " value && export "$name=$value"
  printf '\n'
done
unset value
```

Windows PowerShell 5.1 或 PowerShell 7：

```powershell
New-Item -ItemType Directory -Force data/public | Out-Null
foreach ($name in 'KNOWTRACE_DB_PASSWORD','KNOWTRACE_ENGINE_TOKEN','KNOWTRACE_LLM_API_KEY','KNOWTRACE_EMBEDDING_API_KEY','KNOWTRACE_RERANK_API_KEY') {
    $credential = [pscredential]::new($name, (Read-Host $name -AsSecureString))
    [Environment]::SetEnvironmentVariable($name, $credential.GetNetworkCredential().Password, 'Process')
}
```

生成本机开发用 TLS 证书。Linux 原生 Docker 默认以 UID 10001 运行引擎；若该用户无法读取挂载的密钥，可在生成后用 `setfacl -m u:10001:r storage/grpc-tls/server.key` 授予读取权限。然后启动服务。

```bash
uv run --no-sync python scripts/dev_grpc_cert.py
docker compose --profile engine up -d --build
```

引擎在 `127.0.0.1:50051` 提供导入、检索、问答和运行记录查询。客户端使用 `storage/grpc-tls/server.crt` 验证 TLS，并用 `KNOWTRACE_ENGINE_TOKEN` 认证。[接口定义](proto/knowtrace/engine/v1/engine.proto) · [Compose 默认配置](docker/engine.toml)

小文件可随 `SubmitImport` 提交，整个请求上限为 4 MiB。较大的年报使用 `SubmitImportStream`，先发文件信息，再按顺序发送至多 1 MiB 的分块。单个原件上限为 200 MiB。中断后可用同一请求号从头重传。如果上次已受理，校验通过后会返回原任务。

## 评测结果

公开题集 v1.5 使用 134 份文件，其中 122 份是公司披露文件，12 份是由冻结快照生成的日行情资料。218 个用例共 247 轮，含 209 轮主集和 38 轮问法变体。

评测按四层定位错误：Agent 是否用对工具、检索是否找齐必答点的证据、断言是否得到所引原文支持、整轮是否答全且可核对。terra v4 对 207 条金标各判两遍，误接受 4/130（3.1%），误拒 9/284（3.2%）。它与 Claude Sonnet 在 206 个可比较单元上的二分类一致率为 96.1%（κ = 0.910）。带评委的评测先用固定样例检查评分漂移。坏例按出错层归因、改写成题并记录审核结果。首批 12 道候选中有 11 道进入回流集，单独保存，等待下一版题集的交叉审核。[题集说明与评分边界](eval/public_filings/DATASET_CARD.md)

| 看什么 | 结果 |
|---|---|
| 混合检索 对 只用向量（v1.4，66 题） | 要点召回@5 86.9% → 95.1%，9 题变好，0 题变差 |
| 同样的对比放到更难的 v1.5（212 轮） | 72.3% → 79.0% |
| 可核对通过率（v1.5，没调过参的 162 轮，三轮） | 固定流程 75.9%，Agent 77.8%，差距不显著 |
| 分流（回放，不是实跑） | 77.2%，每题费用约为全走 Agent 的三分之一 |
| 换一种问法（38 个变体，114 次比较） | 结论一致率：固定流程 85.1%，Agent 93.9% |
| 加入 42 份无关公司的公告 | 默认配置下检索结果逐题不变 |
| 资料里藏指令（两批写法，共 90 次） | 没有一次被带偏；样本小，题是自编的，不能当成“抗注入”的结论 |
| 英文年报（没改任何规则，24 题） | 答对约 83%，但认不出公司和年份，回答全是中文 |
| 多轮追问带上下文 对 每轮单独问（15 组，29 轮追问） | 追问答对 13.8% → 51.7%，12 轮变好、1 轮变差 |

同一配置重复跑，通过率也能差 7 分；单轮比较小于约 8 分的差距，这里都不算结论。

## 能力一览

| 能力 | 状态 |
|---|---|
| 导入 PDF、Word、PPT、Excel、TXT/MD；保留页码与单元格位置 | ✅ 已实现 |
| 读取 PPT 图表的已保存数据、SmartArt 文字和演讲者备注；分别标明幻灯片与内容位置 | ✅ 已实现；幻灯片里的图片文字暂不支持 |
| 年报财务表格的结构化提取：保留单元格位置、合并来源与原文表头、单位和期间；有充分线索时连接跨页片段 | ✅ 已实现 |
| 父子切块（可选）：用小片段查找、把所在的大段原文交给模型；每份资料标上公司、股票代码、报告期与类型（从资料自己的封面和前几页读，读不到就标未知） | 🧪 已实现，默认不开：对照没有提升 |
| 带编号引用的回答，点开引用核对原文；资料不足时说明缺什么；回答放不下时舍弃相关度最低的资料并注明 | ✅ 已实现 |
| “深入查找”：多次查找并阅读上下文，可查看过程、中途停止 | v1.5 未调参与留出的 162 轮，三轮平均通过率 77.8%，与固定流程的 75.9% 差异不显著 |
| “自动选择”（默认）：查一个数走快速回答，比较和开放的问题走深入查找；也可以手动指定 | 🧪 已实现，只做过回放对照 |
| 查询更正、替换或修订公告时，对照版本和数字 | 默认 `filing_versions = "asked"`。提问涉及更正的指标或被替换的报告期时，补取新公告证据。更正专项只在 8 家公司的公告上验证过 |
| 多轮追问：延续讨论对象，资料改了或删了，旧答案失效 | ✅ 已实现 |
| 联网补查：线索与证据分开，网页逐条核实后才作为依据 | 🧪 已实现，完整联网问答待验证 |
| 生成后逐条检查结论是否被引文支持 | 🧪 已实现，默认关闭 |
| 核对财务数字 | 标出缺少依据的数值，以及可判定的金额单位、报告期、合并或母公司口径错配，保留原结论。跨页缺表头、复杂表头和同句跨期比较仍需回查原表 |
| 用 LangGraph 写公司简报或对比报告 | 规划提纲、逐节问答，程序评审可退回重写；提纲可选人工审核，终稿经人工确认后导出带脚注的 Markdown。SQLite 检查点支持断点续跑。通过资料库模式的 FastAPI `/reports` 接口调用 |
| Supervisor 多 Agent 分工 | 在资料库模式使用非 `legacy-small` 检索配置时，可经 FastAPI `/multi-agent` 调用。默认仅在计划涉及财务、公告、同行中的多类角色时拆分。子任务的 `ToolProfile` 只缩小权限，主管在派发每个子任务前检查累计模型调用数、token 和耗时，预算用尽时列出剩余子任务。13 道多公司题、三轮等预算实测未优于单 Agent |
| GraphRAG 关系查询 | 从披露原文抽取带出处的股东、子公司、高管等关系，生成社区摘要。`agent_relation_lookup` 默认开启，只有为当前语料构建了关系库才提供 `relation_lookup`。关系结果用于定位原文，回答引用回读的原文 |
| 通过 MCP 使用检索、目录和行情 | 服务端通过 stdio 或 Streamable HTTP 提供 `search_filings`，须用 `--public-library` 确认只含公开或自编资料。引擎可作客户端经 `mcp_catalog` 调用 `list_filings` 读取公告目录，开关 `agent_mcp_catalog` 默认关闭。独立工具 `market_quote` 可查冻结快照中的单日行情，问答引用已导入的日行情文档 |
| 复核问答质量 | 公开题集可按工具过程、证据召回、断言支持和整轮通过率回查。[评测结果](#评测结果) |
| 选用 OpenAI 兼容的云端模型服务（也可继续用本机模型） | ✅ 已实现 |
| 引擎一键启动（Docker Compose）与 PostgreSQL＋pgvector 存储 | ✅ 已实现 |
| 给平台层调用的 gRPC 服务 | 支持导入及任务控制、按文档版本删除、检索、问答和运行记录回读；大文件可流式导入 |
| 扫描版 PDF 的文字识别 | 🧪 本机安装 OCR 组后可用，引擎镜像里不带 |
| 登录与知识库权限 | ✅ 由 KnowTrace Server 提供 |

复杂表格和扫描件可能漏读。核对财务数字时，请点开引用，确认原表的单位、报告期和口径。

源码工作台的对话可以展开“之前的问答”，每页最多 50 轮，点“更早的问答”查看旧答案；切回窗口时当前页会保留。

## 你的数据和隐私

- 引擎只导入你指定的资料。工作台演示使用自编数据，公告评测使用公开披露文件。
- 生成模型会收到问题和选中的原文。启用问题改写时，模型还会收到库内的公司名称。托管向量化或重排服务也会收到问题和资料片段，请只对公开或自编资料启用。服务密钥从环境变量读取。
- 启用联网补查时，搜索词会发给搜索服务。通过 MCP 接入时，检索到的原文会返回给客户端，客户端可能使用云端模型。启动 MCP 服务时须用 `--public-library` 确认资料库只含公开或自编资料。

## 关于这个项目

KnowTrace 使用上市公司公开披露文件验证检索与问答能否追溯到原文。行情资料注明来源与日期。回答供资料核对，不构成投资建议。

`eval/` 提供题集、语料清单和评分口径，`scripts/` 提供资料准备、演示和评测入口，`tests/` 包含引擎、接口与仓库守卫的回归测试。

项目自有代码采用 [Apache-2.0](LICENSE)。随源码分发的[公共后缀表](src/kb_agent/network/public_suffix_list.dat) 采用 [MPL-2.0](https://mozilla.org/MPL/2.0/)，[DeepSeek 分词器](src/kb_agent/llm/assets/deepseek_v41_1017/README.md) 保留上游 [MIT 许可](src/kb_agent/llm/assets/deepseek_v41_1017/LICENSE)。年报和公告的权利归原权利人。
