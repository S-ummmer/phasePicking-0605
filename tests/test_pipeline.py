# D:\Github\Mk-project\AI-Picker\tests\test_pipeline.py
"""
单元测试与集成测试
验证核心模块的逻辑正确性（使用模拟数据，无需真实数据集）

测试覆盖：
1. WaveformPreprocessor：滤波、切片、标签生成
2. PhaseNet：前向传播形状正确
3. EQTransformer：三头输出形状正确
4. PostProcessor：阈值过滤、P-S约束
5. PhaseMetrics：评分计算
6. 完整流水线（端到端）
"""

import sys
import os
import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data.preprocessor import WaveformPreprocessor
from data.dataset import MockDataset
from models.phasenet import PhaseNet
from models.eqtransformer import EQTransformer
from postprocessing.picker import ArrivalPicker, PostProcessor
from evaluation.metrics import PhaseMetrics, PickResult


# ===== 测试夹具 =====

@pytest.fixture
def preprocessor():
    return WaveformPreprocessor(
        sampling_rate=100,
        filter_low=1.0,
        filter_high=20.0,
        window_before_p=500,
        window_after_p=2500,
    )


@pytest.fixture
def mock_waveform():
    """生成模拟三分量波形 (3, 6000)"""
    rng = np.random.default_rng(42)
    return rng.normal(0, 0.1, (3, 6000)).astype(np.float32)


# ===== 预处理测试 =====

class TestWaveformPreprocessor:
    def test_output_shape(self, preprocessor, mock_waveform):
        """预处理后波形形状应为(3, 3000)"""
        wf, label, new_p, new_s = preprocessor.process(mock_waveform, p_sample=3000, s_sample=3400)
        assert wf.shape == (3, 3000), f"期望(3,3000)，实际{wf.shape}"
        assert label.shape == (3, 3000)

    def test_p_position_in_window(self, preprocessor, mock_waveform):
        """P波在切片中的位置应固定为window_before_p=500"""
        _, _, new_p, _ = preprocessor.process(mock_waveform, p_sample=3500, s_sample=3900)
        assert new_p == preprocessor.window_before_p, f"P波应在位置500，实际{new_p}"

    def test_label_prob_sum(self, preprocessor, mock_waveform):
        """各时间点标签三通道之和应近似为1"""
        _, label, _, _ = preprocessor.process(mock_waveform, p_sample=3000)
        label_sum = label.sum(axis=0)  # (3000,)
        assert np.allclose(label_sum, 1.0, atol=0.01), "标签通道之和应为1"

    def test_normalize_range(self, preprocessor, mock_waveform):
        """归一化后波形值域应在[-1, 1]"""
        wf, _, _, _ = preprocessor.process(mock_waveform, p_sample=3000)
        assert wf.max() <= 1.0 + 1e-6, f"归一化最大值超过1: {wf.max()}"
        assert wf.min() >= -1.0 - 1e-6, f"归一化最小值低于-1: {wf.min()}"

    def test_no_p_out_of_range(self, preprocessor, mock_waveform):
        """P波靠近边缘时应用零填充，不崩溃"""
        wf, _, _, _ = preprocessor.process(mock_waveform, p_sample=100)  # 靠近开头
        assert wf.shape == (3, 3000)


# ===== PhaseNet测试 =====

class TestPhaseNet:
    def test_output_shape(self):
        """PhaseNet输出形状应为(B, 3, T)"""
        model = PhaseNet(in_channels=3)
        x = torch.randn(4, 3, 3000)
        out = model(x)
        assert out.shape == (4, 3, 3000), f"期望(4,3,3000)，实际{out.shape}"

    def test_output_probability(self):
        """输出各时间点三通道之和应为1（softmax归一化）"""
        model = PhaseNet()
        x = torch.randn(2, 3, 3000)
        out = model(x)
        channel_sum = out.sum(dim=1)  # (2, 3000)
        assert torch.allclose(channel_sum, torch.ones_like(channel_sum), atol=1e-5), \
            "通道之和应为1"

    def test_output_range(self):
        """输出值应在[0, 1]范围内"""
        model = PhaseNet()
        x = torch.randn(2, 3, 3000)
        out = model(x)
        assert out.min() >= 0.0 and out.max() <= 1.0, "输出应在[0,1]"

    def test_predict_arrivals_interface(self):
        """predict_arrivals接口应正常运行"""
        model = PhaseNet()
        x = torch.randn(3, 3000)  # 单样本
        result = model.predict_arrivals(x, p_threshold=0.5)
        assert isinstance(result, dict)
        assert "p_idx" in result and "s_idx" in result


# ===== EQTransformer测试 =====

class TestEQTransformer:
    def test_output_shapes(self):
        """EQTransformer三头输出形状正确"""
        model = EQTransformer(in_channels=3, in_samples=3000)
        x = torch.randn(2, 3, 3000)
        out = model(x)
        assert "detect" in out and "p_prob" in out and "s_prob" in out
        assert out["detect"].shape == (2, 1, 3000)
        assert out["p_prob"].shape == (2, 1, 3000)
        assert out["s_prob"].shape == (2, 1, 3000)

    def test_output_range(self):
        """EQTransformer输出应在[0, 1]（sigmoid激活）"""
        model = EQTransformer()
        x = torch.randn(2, 3, 3000)
        out = model(x)
        for key in ["detect", "p_prob", "s_prob"]:
            assert out[key].min() >= 0.0 and out[key].max() <= 1.0, f"{key}输出超出[0,1]"


# ===== 后处理测试 =====

class TestArrivalPicker:
    def test_detect_clear_p(self):
        """明显P波峰值应被正确检测"""
        picker = ArrivalPicker(p_threshold=0.5, s_threshold=0.5)
        # 在位置500处创建明显峰值
        p_prob = np.zeros(3000)
        p_prob[500] = 0.9
        s_prob = np.zeros(3000)

        result = picker.pick(p_prob, s_prob)
        assert result["p_idx"] == 500, f"预期P波位置500，实际{result['p_idx']}"
        assert result["s_idx"] is None

    def test_below_threshold_returns_none(self):
        """低于阈值时应返回None"""
        picker = ArrivalPicker(p_threshold=0.8)
        p_prob = np.ones(3000) * 0.3  # 全部低于阈值
        s_prob = np.zeros(3000)
        result = picker.pick(p_prob, s_prob)
        assert result["p_idx"] is None


class TestPostProcessor:
    def test_ps_delay_constraint_removes_early_s(self):
        """S波早于P波时，应被丢弃"""
        pp = PostProcessor(p_threshold=0.5, s_threshold=0.5,
                           ps_delay_min=0.5, sampling_rate=100)
        result = {
            "p_idx": 500, "p_time": 5.0, "p_prob": 0.9,
            "s_idx": 400, "s_time": 4.0, "s_prob": 0.8,  # S波早于P波！
        }
        out = pp.apply_ps_constraint(result)
        assert out["s_idx"] is None, "S波早于P波应被丢弃"


# ===== 评估指标测试 =====

class TestPhaseMetrics:
    def test_perfect_prediction(self):
        """完美预测（误差为0）应得满分"""
        metrics = PhaseMetrics(p_tolerance=0.1, s_tolerance=0.2)
        results = [
            PickResult("e1", pred_p_time=5.0, pred_s_time=7.0,
                       true_p_time=5.0, true_s_time=7.0)
        ]
        m = metrics.compute(results)
        assert m["p_precision"] == 1.0 and m["p_recall"] == 1.0
        assert m["s_precision"] == 1.0 and m["s_recall"] == 1.0

    def test_all_missed(self):
        """全部漏报时召回率应为0"""
        metrics = PhaseMetrics()
        results = [
            PickResult("e1", pred_p_time=None, pred_s_time=None,
                       true_p_time=5.0, true_s_time=7.0)
        ]
        m = metrics.compute(results)
        assert m["p_recall"] == 0.0 and m["s_recall"] == 0.0

    def test_contest_score_perfect(self):
        """完美预测比赛得分应接近100"""
        metrics = PhaseMetrics()
        results = [
            PickResult(f"e{i}", pred_p_time=5.0, pred_s_time=7.0,
                       true_p_time=5.0, true_s_time=7.0)
            for i in range(100)
        ]
        m = metrics.compute(results)
        assert m["contest_score"] > 90, f"完美预测比赛分应>90，实际{m['contest_score']}"


# ===== 端到端流水线测试 =====

class TestEndToEnd:
    def test_mock_phasenet_pipeline(self):
        """端到端：模拟数据 → PhaseNet → 后处理 → 评估"""
        preprocessor = WaveformPreprocessor()
        dataset = MockDataset(size=10, preprocessor=preprocessor)

        model = PhaseNet()
        model.eval()

        metrics = PhaseMetrics()
        results = []

        for i in range(len(dataset)):
            item = dataset[i]
            x = item["waveform"].unsqueeze(0)

            with torch.no_grad():
                probs = model(x)

            p_prob = probs[0, 0].numpy()
            s_prob = probs[0, 1].numpy()

            picker = ArrivalPicker(p_threshold=0.3, s_threshold=0.3)
            pick = picker.pick(p_prob, s_prob)

            results.append(PickResult(
                event_id=item["event_id"],
                pred_p_time=pick["p_time"],
                pred_s_time=pick["s_time"],
                true_p_time=item["p_idx"] / 100,
                true_s_time=item["s_idx"] / 100 if item["s_idx"] >= 0 else None,
            ))

        m = metrics.compute(results)
        # 随机初始化的模型不要求高精度，只验证流水线不崩溃
        assert "mean_f1" in m, "评估指标应包含mean_f1"
        assert 0 <= m["contest_score"] <= 100, "比赛得分应在[0,100]"
        print(f"\n[端到端测试] mean_f1={m['mean_f1']:.3f}, contest_score={m['contest_score']:.1f}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
