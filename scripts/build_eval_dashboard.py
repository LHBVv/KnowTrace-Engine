"""Static evaluation dashboard from finished runs (#122): plain files, no server, nothing external.

Reads a ``runs.txt`` (``n label strategy split exit directory``) and writes:

- ``index.html``: every run with its configuration, split and numbers;
- ``compare.html``: arm against arm, question by question, with the paired sign test and whether
  the gap clears the detectable effect;
- ``q/<case>-<turn>.html``: regression questions only: the answer of every round, its citations,
  the failed verdicts with the judge's reason, and the agent's steps;
- ``topic-*.html``: the Markdown report sections given with ``--topic NAME=FILE``.

Holdout turns count in totals but get no page, and a blind set never enters: pass only regression
and holdout runs. No page loads anything from the network.
"""

import argparse
import html
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

STYLE = """
:root{--bg:#fff;--text:#1f2328;--muted:#59636e;--line:#d8dee4;--panel:#f6f8fa;--good:#1a7f37;--bad:#cf222e}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--text:#e6edf3;--muted:#9198a1;--line:#30363d;--panel:#161b22;--good:#3fb950;--bad:#f85149}}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1040px;margin:0 auto;padding:16px}
nav{display:flex;flex-wrap:wrap;gap:14px;padding:10px 16px;border-bottom:1px solid var(--line);background:var(--panel)}
a{color:inherit}h1{font-size:22px}h2{font-size:18px;margin-top:28px}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600}td.n{font-variant-numeric:tabular-nums}
.ok{color:var(--good)}.no{color:var(--bad)}.muted{color:var(--muted)}
.card{border:1px solid var(--line);border-radius:6px;padding:10px 12px;margin:10px 0;background:var(--panel)}
pre{white-space:pre-wrap;word-break:break-word;margin:6px 0;font:13px/1.5 ui-monospace,Consolas,monospace}
svg{max-width:100%;height:auto}
"""
Z = 1.96 + 0.84


def esc(value):
    return html.escape(str(value), quote=True)


def page(title, body, topics, depth=0):
    up = "../" * depth
    links = [
        ("index.html", "运行"),
        ("compare.html", "对比"),
        *[(f"topic-{k}.html", k) for k in topics],
    ]
    nav = "".join(f'<a href="{up}{href}">{esc(name)}</a>' for href, name in links)
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(title)}</title><style>{STYLE}</style></head><body>"
        f"<nav>{nav}</nav><main><h1>{esc(title)}</h1>{body}</main></body></html>"
    )


def table(head, rows):
    cells = "".join(f"<th>{esc(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="wrap"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'


def markdown(text):
    """The report sections' Markdown: headings, pipe tables, bullets and paragraphs."""
    out, rows = [], []

    def flush():
        if rows:
            out.append(table(rows[0], [[esc(c) for c in row] for row in rows[2:]]))
            rows.clear()

    for line in text.splitlines():
        if line.startswith("<!--"):
            continue
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        flush()
        heading = re.match(r"(#{1,4}) (.*)", line)
        if heading:
            level = min(len(heading.group(1)) + 1, 4)
            out.append(f"<h{level}>{esc(heading.group(2))}</h{level}>")
        elif line.strip():
            out.append(f"<p>{esc(line.lstrip('- '))}</p>")
    flush()
    return "".join(out)


def load_runs(path, review):
    runs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) != 6 or fields[4] != "0":
            continue
        directory = Path(fields[5])
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        judged = json.loads((directory / review).read_text(encoding="utf-8"))
        rows = {tuple(r["key"].split("/")[:2]): r for r in judged["verifiable"]["rows"]}
        verdicts = defaultdict(list)
        for item in judged.get("judgments", []):
            verdicts[tuple(item["key"].split("/")[:2])].append(item)
        cases = {}
        for case in report["cases"]:
            key = case["case_id"], case["turn_id"]
            if key in rows:
                run = case.get("run") or {}
                cases[key] = dict(
                    wall_ms=case["wall_ms"],
                    question=run.get("question"),
                    result=case.get("result") or {},
                    mode=(run.get("agent") or {}).get("mode"),
                    steps=[
                        (s.get("action") or {}).get("tool") for s in run.get("agent_process") or []
                    ],
                )
        runs.append(
            dict(
                n=fields[0], label=fields[1], strategy=fields[2], split=fields[3],
                dir=directory.name, rows=rows, verdicts=verdicts, cases=cases,
            )
        )  # fmt: skip
    return runs


def run_list(runs):
    rows = []
    for run in runs:
        passed = [bool(r["verifiable"]) for r in run["rows"].values()]
        walls = [c["wall_ms"] / 1000 for c in run["cases"].values()]
        rows.append(
            [
                esc(run["n"]), esc(run["label"]), esc(run["strategy"]), esc(run["split"]),
                str(len(passed)), f"{sum(passed) / max(len(passed), 1):.1%}",
                f"{statistics.median(walls):.1f} 秒" if walls else "—",
                f'<span class="muted">{esc(run["dir"])}</span>',
            ]
        )  # fmt: skip
    return table(["次", "配置", "策略", "划分", "轮数", "可核对通过", "耗时 p50", "目录"], rows)


def per_question(runs):
    """arm -> (case, turn) -> pass of each round."""
    arms = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for key, row in run["rows"].items():
            arms[run["label"]][key].append(bool(row["verifiable"]))
    return arms


def sign_p(better, worse):
    n = better + worse
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2**n)


def pairs(arms):
    """Every pair of arms: the shared questions, moves, sign test and detectable effect."""
    result = []
    names = list(arms)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            keys = sorted(set(arms[a]) & set(arms[b]))
            diffs = {
                k: sum(arms[b][k]) / len(arms[b][k]) - sum(arms[a][k]) / len(arms[a][k])
                for k in keys
            }
            better = [k for k, d in diffs.items() if d > 0]
            worse = [k for k, d in diffs.items() if d < 0]
            values = list(diffs.values())
            gap = statistics.mean(values) if values else 0.0
            detectable = Z * statistics.pstdev(values) / math.sqrt(len(values)) if values else 0.0
            result.append(
                dict(a=a, b=b, turns=len(keys), gap=gap, detectable=detectable, better=better,
                     worse=worse, p=sign_p(len(better), len(worse)))
            )  # fmt: skip
    return result


def compare_page(comparisons, linked):
    def link(key):
        name = "/".join(key)
        return f'<a href="q/{key[0]}-{key[1]}.html">{esc(name)}</a>' if key in linked else esc(name)

    parts = [
        table(
            ["对比", "题数", "差距", "变好", "变差", "p", "最小可检出", "判断"],
            [
                [
                    f"{esc(c['a'])} → {esc(c['b'])}",
                    str(c["turns"]),
                    f"{c['gap'] * 100:+.1f} 分",
                    str(len(c["better"])),
                    str(len(c["worse"])),
                    f"{c['p']:.2f}",
                    f"{c['detectable'] * 100:.1f} 分",
                    '<span class="ok">超出噪声</span>'
                    if abs(c["gap"]) > c["detectable"] and c["p"] < 0.05
                    else '<span class="muted">不能下结论</span>',
                ]
                for c in comparisons
            ],
        )  # fmt: skip
    ]
    for c in comparisons:
        parts.append(f"<h2>{esc(c['a'])} → {esc(c['b'])}</h2>")
        parts.append(
            f'<p class="ok">变好：{" ".join(link(k) for k in c["better"] if k in linked)}</p>'
        )
        parts.append(
            f'<p class="no">变差：{" ".join(link(k) for k in c["worse"] if k in linked)}</p>'
        )
    return "".join(parts)


def question_page(key, runs):
    parts, question = [], None
    for run in runs:
        case = run["cases"].get(key)
        if case is None:
            continue
        question = question or case["question"]
        row = run["rows"][key]
        mark = (
            '<span class="ok">通过</span>'
            if row["verifiable"]
            else '<span class="no">未通过</span>'
        )
        result = case["result"]
        claims = "".join(
            f"<pre>{esc(c.get('text'))}</pre>"
            + "".join(
                f'<p class="muted">引文：{esc((q.get("supporting_quote") or "")[:220])}</p>'
                for q in (c.get("citations") or [])[:2]
            )
            for c in result.get("claims") or []
        )
        failed = "".join(
            f"<li>{esc(v['kind'])}：{esc(v['verdict'])}，{esc(v.get('reason'))}</li>"
            for v in run["verdicts"].get(key, [])
            if v["verdict"] not in ("supported", "direct")
        )
        steps = " → ".join(esc(s) for s in case["steps"])
        parts.append(
            f'<div class="card"><b>{esc(run["label"])}</b> 第 {esc(run["n"])} 次 {mark} '
            f'<span class="muted">{case["wall_ms"] / 1000:.1f} 秒，状态 {esc(result.get("status"))}</span>'
            + (f"<p>过程：{steps}（{esc(case['mode'])}）</p>" if steps else "")
            + claims
            + (f"<p>评委判词：</p><ul>{failed}</ul>" if failed else "")
            + "</div>"
        )
    return f"<p>{esc(question)}</p>" + "".join(parts)


def build(options):
    runs = load_runs(options.runs, options.review)
    out = Path(options.output)
    (out / "q").mkdir(parents=True, exist_ok=True)
    topics = dict(item.split("=", 1) for item in options.topic)
    write = lambda name, text: (out / name).write_text(text, encoding="utf-8")  # noqa: E731
    write("index.html", page("评测运行", run_list(runs), topics))
    regression = [run for run in runs if run["split"] == "regression"]
    linked = {key for run in regression for key in run["cases"]}
    write("compare.html", page("运行对比", compare_page(pairs(per_question(runs)), linked), topics))
    for key in sorted(linked):
        body = question_page(key, regression)
        write(f"q/{key[0]}-{key[1]}.html", page("/".join(key), body, topics, depth=1))
    for name, source in topics.items():
        path = Path(source)
        text = path.read_text(encoding="utf-8")
        body = text if path.suffix == ".svg" else markdown(text)
        write(f"topic-{name}.html", page(name, body, topics))
    return len(linked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--review", default="cloud-review-terra-v4.json")
    parser.add_argument("--topic", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(dict(question_pages=build(options))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
