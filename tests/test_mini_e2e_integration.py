"""mini 端到端集成冒烟（W0 验收物）：全链路机制正确性。

标记为 integration（预计 2-4 分钟 CPU）。红线断言在脚本内部：
合法率 100%、泄漏检查、round-trip、catalog 约束。
"""

import pytest

pytestmark = pytest.mark.integration


def test_mini_e2e_runs_and_passes_redlines():
    from scripts.local import mini_e2e

    summary = mini_e2e.main()
    # 红线 1：合法率 100%
    assert summary["legal_rate"] == 1.0
    # 指标可计算且在合理范围
    for k in ("Recall@5", "Recall@10", "NDCG@10"):
        assert 0.0 <= summary["metrics"][k] <= 1.0
    # 冷启动分桶至少有样本可评
    assert any(v["n"] > 0 for v in summary["cold_buckets"].values())
