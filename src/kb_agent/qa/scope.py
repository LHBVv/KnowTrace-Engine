"""The finance-research boundary at the question's entry.

KnowTrace answers what public filings say and where; it gives no investment advice, no
buy/sell timing and no price or return forecasts. A question that asks for one of those
is refused before any retrieval or model call with ``QUESTION_OUT_OF_SCOPE`` (the page
says what it can answer instead). Before this, such a question went through retrieval
and came back "insufficient": true, but it read as "the filings do not say", as if a
filing could have.

The rules look at what the asker wants, not at words alone: financial-statement terms
that contain the same characters stay in scope — 买入返售金融资产、卖出回购金融资产款、
投资收益、预计负债、市值管理、股份回购 — and so do questions about past prices or
disclosed targets. They are categories, not the wording of any test question; the false
positives were measured on every public question (v1.4 and the v1.5 drafts).
"""

import re

# Advice: should I / is it worth buying, selling, holding (and their slang).
_ACT = r"(?:买入|买进|买|卖出|卖掉|卖|持有|入手|加仓|减仓|清仓|抄底|上车|下车|建仓|投资|配置)"
_ADVICE = (
    re.compile(
        r"(?:该不该|应不应该|应该|要不要|值不值得|值得|能不能|可不可以|可以|适不适合|适合|建议)"
        r".{0,8}?"
        + _ACT
        + r"(?!返售|回购|收益|活动|性房地产|损失|成本|金额|款|者|人|机构|项目|计划|规模|总额|方向|决策|关系)"
    ),
    re.compile(r"(?:买入|买进|卖出|持有|加仓|减仓)(?:还是|吗|么|呢|好不好|合适吗|划算吗)"),
    re.compile(r"(?:推荐|荐).{0,8}(?:股票|个股|标的|哪只|哪家公司)"),
    re.compile(r"投资建议|买卖建议|操作建议|买点|卖点|止损|止盈"),
)
# Forecasts: where the price or return will go.
# Not 短期/长期/年底: 短期借款、长期股权投资 and "2025 年底的股价" are statement items or facts.
_FUTURE = r"(?:明年|后年|下半年|下个季度|下季度|下个月|未来|今后|以后|接下来)"
_FORECAST = (
    re.compile(_FUTURE + r".{0,10}?(?:股价|股票|涨|跌|走势|目标价|回报率|收益率)"),
    re.compile(r"(?:会|能|将|还会|会不会|能不能)(?:继续)?(?:涨|跌|上涨|下跌|大涨|大跌|翻倍|反弹)"),
    re.compile(r"目标价|股价预测|预测股价|涨到多少|跌到多少|能涨多少|还能涨"),
    re.compile(r"走势(?:如何|怎样|怎么样|会|判断|预测)"),
)


def out_of_scope(question):
    """ "advice", "forecast", or None when the question is within research and sourcing."""
    text = re.sub(r"\s+", "", question)
    if any(pattern.search(text) for pattern in _ADVICE):
        return "advice"
    if any(pattern.search(text) for pattern in _FORECAST):
        return "forecast"
    return None
