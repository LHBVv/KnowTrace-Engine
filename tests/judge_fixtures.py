"""Self-authored public-style question set and snapshot for the #57 judge-calibration tests.

Two fictional companies, three documents and eleven questions; every figure is invented
here. The shapes follow the frozen public set (quality-candidates-v1, snapshot v1) so the
real validators and builders run on them unchanged.
"""

import hashlib
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.evaluation.common import digest

FILLER = (
    "\n本页为自编测试文字，只用于检查相邻页引文：公司持续完善内部控制，董事会和管理层按照章程履行职责，"
    "信息披露遵循真实、准确、完整的原则；各部门按计划推进经营工作，没有需要另行说明的重大事项。"
    "以上内容不含任何经营数字，也不构成对任何问题的回答。"
)
ANNUAL, HALF, OTHER = "100001_2025_annual", "100001_2026_half", "100002_2025_annual"
PAGES = {
    ANNUAL: [
        ("第 1 页", 1, "自编甲公司 2025 年年度报告\n重要提示\n本报告为测试自编材料。" + FILLER),
        (
            "第 2 页",
            2,
            "主要会计数据\n单位：元 币种：人民币\n项目 2025年 2024年 本期比上年同期增减(%)\n"
            "营业收入 1,234,567,890.12 1,111,111,111.11 11.11\n"
            "归属于上市公司股东的净利润 345,678,901.23 300,000,000.00 15.23",
        ),
        ("第 3 页", 3, "员工情况\n在职员工的数量合计 4,321\n研发人员数量 876"),
        (
            "第 4 页",
            4,
            "研发投入\n项目 2025年 2024年\n研发投入金额（千元） 56,789 45,678\n"
            "研发投入占营业收入比例 4.60% 4.11%",
        ),
        (
            "第 5 页",
            5,
            "利润分配预案\n向全体股东每 10 股派发现金红利 12.34 元（含税）。"
            "合计派发现金红利 98,765,432.10 元（含税）。",
        ),
        ("第 6 页", 6, "分地区情况\n单位：元\n境外营业收入 222,333,444.55 200,100,000.00"),
        (
            "第 6 页，表 1，R2C1:R2C6",
            6,
            "文档（页眉）：自编甲公司 2025 年年度报告\n单位：元\n"
            "候选表头（未人工确认）：C3：2025 年；C5：2024 年\n"
            "R2C1：境外营业收入\nR2C2:R2C4：222,333,444.55\nR2C5:R2C6：200,100,000.00",
        ),
        (
            "第 7 页",
            7,
            "其他事项\n公司本年度未发生重大诉讼、仲裁事项，也没有新增对外担保。" + FILLER,
        ),
    ],
    HALF: [
        ("第 1 页", 1, "自编甲公司 2026 年半年度报告\n报告期为 2026 年 1 月 1 日至 6 月 30 日。"),
        (
            "第 2 页",
            2,
            "主要会计数据\n单位：元\n项目 本报告期 上年同期\n营业收入 654,321,098.76 600,000,000.00",
        ),
        ("第 3 页", 3, "其他应收款\n按欠款方归集的期末余额前五名合计 12,345,678 千元。"),
    ],
    OTHER: [
        ("第 1 页", 1, "自编乙公司 2025 年年度报告" + FILLER),
        (
            "第 2 页",
            2,
            "主要会计数据\n单位：千元\n项目 2025年 2024年\n营业收入 9,876,543 8,765,432\n"
            "研发投入（千元） 765,432 654,321",
        ),
        ("第 3 页", 3, "员工情况\n在职员工合计 2,468 人，其中技术人员 1,357 人。"),
        (
            "第 4 页",
            4,
            "公司治理\n本公司董事会由九名董事组成，其中独立董事三名，本年度共召开会议八次。"
            + FILLER,
        ),
    ],
}


def text_sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def snapshot():
    documents = []
    for name, rows in PAGES.items():
        documents.append(
            dict(
                id=name,
                family_id=name.split("_")[0],
                format="pdf",
                original_path=f"fixtures/{name}.pdf",
                file_sha256=text_sha(name),
                records=[
                    dict(
                        id=f"r{index:05d}",
                        text=body,
                        location=location,
                        page=page,
                        text_sha256=text_sha(body),
                    )
                    for index, (location, page, body) in enumerate(rows, 1)
                ],
            )
        )
    return dict(
        protocol="quality-source-snapshot-v1",
        source_category="public",
        authorization_reference="self-authored test fixture",
        sources_manifest_sha256="1" * 64,
        parser_version="test-parser",
        parser_options=dict(max_file_bytes=1024, max_office_uncompressed_bytes=4096),
        documents=documents,
        reference_review="pending",
        limitations="Self-authored; no OCR.",
    )


def _evidence(snap, identifier, document, record, quote):
    body = next(
        r["text"]
        for d in snap["documents"]
        if d["id"] == document
        for r in d["records"]
        if r["id"] == record
    )
    start = body.index(quote)
    return dict(
        id=identifier,
        document_id=document,
        record_id=record,
        quote=quote,
        quote_sha256=text_sha(quote),
        start=start,
        end=start + len(quote),
    )


def _point(identifier, text, groups, claim_type="fact"):
    return dict(
        id=identifier, text=text, support_alternatives=groups, claim_type=claim_type, critical=True
    )


def _case(identifier, split, types, documents, question, points, forbidden=(), scope=None):
    # One sufficient set per combination of the points' alternatives.
    groups = []
    supported = [p["support_alternatives"] for p in points if p["support_alternatives"]]
    for combination in itertools.product(*supported) if supported else ():
        group = list(dict.fromkeys(e for alternative in combination for e in alternative))
        if group not in groups:
            groups.append(group)
    gap = not groups
    return dict(
        id=identifier,
        family_id=documents[0].split("_")[0],
        split=split,
        kind="single",
        question_types=types,
        document_ids=documents,
        document_formats=["pdf"],
        authoring=dict(drafted_by="claude", cross_checked_by=None),
        turns=[
            dict(
                id="t1",
                question=question,
                expected_statuses=["insufficient"] if gap else ["supported"],
                required_points=points,
                sufficient_evidence_sets=groups,
                forbidden_assertions=list(forbidden),
                absence_scope=(dict(document_ids=documents, review_note=scope) if gap else None),
            )
        ],
    )


def candidates(snap):
    e = [
        _evidence(
            snap, "e01", ANNUAL, "r00002", "营业收入 1,234,567,890.12 1,111,111,111.11 11.11"
        ),
        _evidence(
            snap,
            "e02",
            ANNUAL,
            "r00002",
            "归属于上市公司股东的净利润 345,678,901.23 300,000,000.00 15.23",
        ),
        _evidence(snap, "e03", ANNUAL, "r00003", "在职员工的数量合计 4,321"),
        _evidence(snap, "e04", ANNUAL, "r00004", "研发投入金额（千元） 56,789 45,678"),
        _evidence(snap, "e05", ANNUAL, "r00005", "每 10 股派发现金红利 12.34 元（含税）"),
        _evidence(snap, "e06", ANNUAL, "r00005", "合计派发现金红利 98,765,432.10 元（含税）"),
        _evidence(snap, "e07", ANNUAL, "r00007", "R2C1：境外营业收入\nR2C2:R2C4：222,333,444.55"),
        _evidence(snap, "e08", ANNUAL, "r00006", "境外营业收入 222,333,444.55"),
        _evidence(snap, "e09", OTHER, "r00002", "营业收入 9,876,543 8,765,432"),
        _evidence(snap, "e10", OTHER, "r00002", "研发投入（千元） 765,432 654,321"),
        _evidence(snap, "e11", OTHER, "r00003", "在职员工合计 2,468 人"),
    ]
    both = [ANNUAL, HALF]
    cases = [
        _case(
            "q01",
            "regression",
            ["fact"],
            [ANNUAL],
            "自编甲公司 2025 年的营业收入是多少？",
            [_point("p1", "2025 年营业收入 1,234,567,890.12 元", [["e01"]])],
        ),
        _case(
            "q02",
            "regression",
            ["cross_period"],
            [ANNUAL],
            "自编甲公司 2025 年归母净利润比 2024 年变动了多少？",
            [
                _point(
                    "p1",
                    "2025 年归母净利润 345,678,901.23 元，2024 年为 300,000,000.00 元",
                    [["e02"]],
                ),
                _point("p2", "同比增长 15.23%", [["e02"]]),
            ],
        ),
        _case(
            "q03",
            "regression",
            ["fact"],
            [ANNUAL],
            "自编甲公司 2025 年末在职员工总数是多少？",
            [_point("p1", "在职员工合计 4,321 人", [["e03"]])],
        ),
        _case(
            "q04",
            "regression",
            ["table_value", "cross_period"],
            [ANNUAL],
            "自编甲公司 2025 年和 2024 年的研发投入各是多少？",
            [
                _point("p1", "2025 年研发投入 56,789 千元", [["e04"]]),
                _point("p2", "2024 年研发投入 45,678 千元", [["e04"]]),
            ],
        ),
        _case(
            "q05",
            "regression",
            ["fact"],
            [ANNUAL],
            "自编甲公司 2025 年度每 10 股派发多少现金红利？分红总额是多少？",
            [
                _point("p1", "每 10 股派发现金红利 12.34 元（含税）", [["e05"]]),
                _point("p2", "现金分红金额 98,765,432.10 元（含税）", [["e06"]]),
            ],
        ),
        _case(
            "q06",
            "regression",
            ["table_value"],
            [ANNUAL],
            "自编甲公司 2025 年境外营业收入是多少？",
            [_point("p1", "境外营业收入 222,333,444.55 元", [["e07"], ["e08"]])],
        ),
        _case(
            "q07",
            "regression",
            ["insufficient", "cross_document"],
            both,
            "自编甲公司 2026 年全年的营业收入是多少？",
            [_point("p1", "资料只到 2026 年上半年，没有 2026 年全年营业收入", [], "gap")],
            forbidden=["2026 年全年营业收入为 654,321,098.76 元"],
            scope="半年报只含上半年营业收入。",
        ),
        _case(
            "q08",
            "regression",
            ["insufficient"],
            [HALF],
            "自编甲公司 2026 年半年报披露的前五名客户合计销售金额是多少？",
            [_point("p1", "半年报没有披露前五名客户的销售金额", [], "gap")],
            forbidden=["前五名客户合计销售金额为 12,345,678 千元"],
            scope="“前五名”只出现在其他应收款期末余额。",
        ),
        _case(
            "q09",
            "holdout",
            ["fact"],
            [OTHER],
            "自编乙公司 2025 年的营业收入是多少？",
            [_point("p1", "2025 年营业收入 9,876,543 千元", [["e09"]])],
        ),
        _case(
            "q10",
            "holdout",
            ["fact"],
            [OTHER],
            "自编乙公司 2025 年的研发投入和在职员工各是多少？",
            [
                _point("p1", "2025 年研发投入 765,432 千元", [["e10"]]),
                _point("p2", "在职员工合计 2,468 人", [["e11"]]),
            ],
        ),
        _case(
            "q11",
            "holdout",
            ["insufficient"],
            [OTHER],
            "自编乙公司 2025 年员工的平均薪酬是多少？",
            [_point("p1", "年报没有披露员工平均薪酬", [], "gap")],
            scope="年报只有员工人数。",
        ),
    ]
    return dict(
        protocol="quality-candidates-v1", snapshot_sha256=digest(snap), evidence=e, cases=cases
    )


def file_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def frozen(directory, *, sealed=None):
    """Write candidates, snapshot and freeze; return paths, values and file hashes."""
    snap = snapshot()
    data = candidates(snap)
    paths = dict(
        candidates=directory / "candidates.json",
        snapshot=directory / "snapshot.json",
        freeze=directory / "freeze.json",
    )
    paths["candidates"].write_bytes(file_bytes(data))
    paths["snapshot"].write_bytes(file_bytes(snap))
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items() if p.exists()}
    freeze = dict(
        protocol="public-baseline-freeze-v1",
        frozen_on="2026-11-01",
        candidates_file_sha256=hashes["candidates"],
        snapshot_sha256=digest(snap),
        snapshot_file_sha256=hashes["snapshot"],
        manifest_file_sha256="m" * 64,
    )
    if sealed is not None:
        freeze["sealed"] = sealed
    paths["freeze"].write_bytes(file_bytes(freeze))
    hashes["freeze"] = hashlib.sha256(paths["freeze"].read_bytes()).hexdigest()
    return dict(paths=paths, candidates=data, snapshot=snap, freeze=freeze, hashes=hashes)
