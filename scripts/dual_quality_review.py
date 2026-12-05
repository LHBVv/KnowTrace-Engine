"""导出双 AI 独立评审包或合并回执；不调用模型，终端只输出统计。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kb_agent.evaluation.dual_review import main  # noqa: E402
from kb_agent.observability.anonymous_log import run_isolated_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_isolated_cli(main, "evaluation"))
