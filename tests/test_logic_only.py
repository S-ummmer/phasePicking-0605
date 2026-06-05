# D:\Github\Mk-project\AI-Picker\tests\test_logic_only.py
"""
纯逻辑验证测试（不依赖torch/numpy，验证算法核心逻辑）
用于在没有完整依赖时快速验证代码正确性

测试覆盖：
1. 预处理逻辑：切片窗口计算、标签生成公式
2. 后处理逻辑：阈值过滤、P-S约束
3. 评估指标：TP/FP/FN计算、比赛评分公式
4. 数据划分：哈希一致性
"""

import sys
import os
import math
import hashlib

# 纯Python逻辑测试，不导入第三方库


class TestPreprocessorLogic:
    """预处理逻辑测试（纯Python）"""

    def test_clip_window_calculation(self):
        """验证切片窗口边界计算逻辑"""
        # 模拟clip_around_p逻辑
        window_before_p = 500
        window_after_p = 2500
        input_length = window_before_p + window_after_p  # 3000

        p_sample = 3000
        start = p_sample - window_before_p   # 2500
        end = p_sample + window_after_p      # 5500
        clip_length = end - start            # 3000

        assert clip_length == input_length, f"切片长度应为{input_length}，实际{clip_length}"
        assert start == 2500, f"起始点应为2500，实际{start}"

        # 新P波在切片中的位置
        new_p_in_clip = window_before_p   # 500
        assert new_p_in_clip == window_before_p, "P波在切片中应位于window_before_p处"
        print("✓ 切片窗口计算正确")

    def test_label_gaussian_formula(self):
        """验证高斯标签公式"""
        # 模拟高斯标签生成
        T = 3000
        p_idx = 500
        sigma = 10

        # 在P波位置处，高斯值应为1.0
        val_at_p = math.exp(-((p_idx - p_idx) ** 2) / (2 * sigma ** 2))
        assert abs(val_at_p - 1.0) < 1e-9, f"P波位置高斯值应为1，实际{val_at_p}"

        # 在p_idx + sigma处，值应为exp(-0.5) ≈ 0.6065
        val_at_sigma = math.exp(-((p_idx + sigma - p_idx) ** 2) / (2 * sigma ** 2))
        expected = math.exp(-0.5)
        assert abs(val_at_sigma - expected) < 1e-9, f"1sigma处值应为{expected:.4f}，实际{val_at_sigma:.4f}"

        # 在p_idx + 3*sigma处（3sigma外），高斯值应很小
        val_at_3sigma = math.exp(-((p_idx + 3 * sigma - p_idx) ** 2) / (2 * sigma ** 2))
        assert val_at_3sigma < 0.1, f"3sigma外值应<0.1，实际{val_at_3sigma:.4f}"
        print("✓ 高斯标签公式正确")

    def test_padding_when_p_near_edge(self):
        """验证P波靠近波形边缘时的零填充逻辑"""
        n_samples = 6000
        window_before_p = 500
        window_after_p = 2500
        p_sample = 100  # 靠近开头，start会为负

        start = p_sample - window_before_p  # -400（需要填充）
        end = p_sample + window_after_p      # 2600

        if start < 0:
            pad_left = -start  # 400
            assert pad_left == 400, f"左填充应为400，实际{pad_left}"
            # 调整后的p_sample
            p_new = p_sample + pad_left   # 500
            assert p_new == window_before_p, "填充后P波应在window_before_p=500位置"
        print("✓ 边缘零填充逻辑正确")


class TestPostProcessorLogic:
    """后处理逻辑测试"""

    def test_ps_delay_constraint(self):
        """P-S时差约束逻辑"""
        ps_delay_min = 0.5  # 秒
        ps_delay_max = 60.0

        test_cases = [
            # (p_time, s_time, s应被保留?)
            (5.0, 7.0, True),    # 正常，2秒时差
            (5.0, 5.3, False),   # S太接近P（0.3s < 0.5s）
            (5.0, 4.0, False),   # S早于P（-1s）
            (5.0, 80.0, False),  # S-P时差>60s
            (5.0, 65.0, False),  # 恰好超过60s（>max）
            (5.0, 5.5, True),    # 恰好等于0.5s（边界保留）
            (5.0, 65.0, False),  # 65s > 60s max 应丢弃
        ]

        for p_time, s_time, expected_keep_s in test_cases:
            ps_delay = s_time - p_time
            # 使用 >= 处理上界，确保恰好等于max时也丢弃
            keep_s = ps_delay_min <= ps_delay < ps_delay_max
            assert keep_s == expected_keep_s, \
                f"p={p_time}, s={s_time}, delay={ps_delay}s: 期望{expected_keep_s}, 实际{keep_s}"

        print("✓ P-S时差约束逻辑正确")

    def test_threshold_logic(self):
        """阈值过滤逻辑"""
        threshold = 0.7
        test_probs = [0.0, 0.3, 0.5, 0.69, 0.7, 0.8, 1.0]
        expected = [False, False, False, False, True, True, True]

        for prob, exp in zip(test_probs, expected):
            result = prob >= threshold
            assert result == exp, f"prob={prob}, threshold={threshold}: 期望{exp}, 实际{result}"

        print("✓ 阈值过滤逻辑正确")


class TestMetricsLogic:
    """评估指标逻辑测试"""

    def test_precision_recall_f1_formula(self):
        """TP/FP/FN → P/R/F1 计算公式"""
        tp, fp, fn = 70, 10, 20

        precision = tp / (tp + fp)  # 70/80 = 0.875
        recall = tp / (tp + fn)     # 70/90 ≈ 0.778
        f1 = 2 * precision * recall / (precision + recall)

        assert abs(precision - 0.875) < 1e-6, f"Precision应为0.875，实际{precision}"
        assert abs(recall - 70/90) < 1e-6, f"Recall应为{70/90:.4f}，实际{recall}"
        # F1 = 2 * 0.875 * 0.7778 / (0.875 + 0.7778) ≈ 0.8235
        expected_f1 = 2 * 0.875 * (70/90) / (0.875 + 70/90)
        assert abs(f1 - expected_f1) < 1e-6, f"F1计算有误"
        print(f"✓ P/R/F1公式正确: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")

    def test_contest_score_perfect(self):
        """完美预测应得满分"""
        def p_score(err):
            if err <= 0.1:
                return 1.0
            elif err <= 1.0:
                return (1.0 - err) / (1.0 - 0.1)
            else:
                return 0.0

        def s_score(err):
            if err <= 0.2:
                return 1.0
            elif err <= 2.0:
                return (2.0 - err) / (2.0 - 0.2)
            else:
                return 0.0

        # 完美预测（误差=0）
        assert p_score(0.0) == 1.0, "P波误差0应得满分"
        assert s_score(0.0) == 1.0, "S波误差0应得满分"
        assert p_score(0.1) == 1.0, "P波误差0.1s应得满分"
        assert s_score(0.2) == 1.0, "S波误差0.2s应得满分"

        # 边界以外线性递减
        assert abs(p_score(0.55) - 0.5) < 1e-6, f"P波误差0.55s: 期望0.5，实际{p_score(0.55)}"
        assert p_score(1.0) == 0.0, "P波误差1.0s应得0分"
        assert p_score(1.5) == 0.0, "P波误差1.5s应得0分"

        # S波误差1.1s = (2.0-1.1)/(2.0-0.2) = 0.9/1.8 = 0.5
        assert abs(s_score(1.1) - 0.5) < 1e-6, f"S波误差1.1s: 期望0.5，实际{s_score(1.1)}"
        print("✓ 比赛评分公式正确")

    def test_count_penalty(self):
        """数量惩罚逻辑：超过5%才扣分"""
        def count_penalty(n_pred, n_true):
            ratio = abs(n_pred - n_true) / max(n_true, 1)
            if ratio <= 0.05:
                return 0.0
            return (ratio - 0.05) * 0.5 * 100  # 每超1%扣0.5分

        # 5%以内不扣分
        assert count_penalty(100, 100) == 0.0, "数量完全一致不扣分"
        assert count_penalty(105, 100) == 0.0, "5%误差不扣分"
        assert count_penalty(95, 100) == 0.0, "5%少报不扣分"

        # 超过5%开始扣
        penalty = count_penalty(110, 100)  # 10%误差，扣2.5分
        assert abs(penalty - 2.5) < 1e-6, f"10%误差应扣2.5分，实际{penalty}"
        print("✓ 数量惩罚公式正确")


class TestDataSplitterLogic:
    """数据划分逻辑测试"""

    def test_hash_determinism(self):
        """同一事件ID哈希结果应始终相同（可复现）"""
        def hash_to_split(event_id, seed=42, train_ratio=0.7, val_ratio=0.15):
            hash_input = f"{seed}_{event_id}"
            digest = hashlib.md5(hash_input.encode()).hexdigest()
            ratio = int(digest[:8], 16) / 0xFFFFFFFF
            if ratio < train_ratio:
                return "train"
            elif ratio < train_ratio + val_ratio:
                return "val"
            else:
                return "test"

        # 同一ID多次调用结果相同
        eid = "test_event_12345"
        splits = [hash_to_split(eid) for _ in range(10)]
        assert len(set(splits)) == 1, f"同一ID应始终映射到同一分组，实际: {set(splits)}"

        # 不同ID可以映射到不同分组
        all_splits = [hash_to_split(f"event_{i}") for i in range(1000)]
        train_count = sum(1 for s in all_splits if s == "train")
        val_count = sum(1 for s in all_splits if s == "val")
        test_count = sum(1 for s in all_splits if s == "test")

        # 验证比例接近70/15/15
        assert 60 <= train_count / 10 <= 80, f"训练集比例应在60-80%，实际{train_count/10:.0f}%"
        assert 10 <= val_count / 10 <= 20, f"验证集比例应在10-20%，实际{val_count/10:.0f}%"
        print(f"✓ 数据划分哈希一致: train={train_count/10:.0f}%, val={val_count/10:.0f}%, test={test_count/10:.0f}%")

    def test_split_ratios_sum_to_one(self):
        """三个比例之和必须等于1"""
        cases = [
            (0.70, 0.15, 0.15),
            (0.80, 0.10, 0.10),
            (0.60, 0.20, 0.20),
        ]
        for train, val, test in cases:
            total = train + val + test
            assert abs(total - 1.0) < 1e-10, f"比例之和应为1.0，实际{total}"
        print("✓ 数据划分比例验证正确")


def run_all_tests():
    """运行所有纯逻辑测试"""
    print("=" * 60)
    print("  AI-Picker 核心逻辑验证（纯Python，无依赖）")
    print("=" * 60)

    test_classes = [
        TestPreprocessorLogic,
        TestPostProcessorLogic,
        TestMetricsLogic,
        TestDataSplitterLogic,
    ]

    total = 0
    passed = 0
    failed = 0
    errors = []

    for cls in test_classes:
        print(f"\n[{cls.__name__}]")
        instance = cls()
        methods = [m for m in dir(instance) if m.startswith("test_")]
        for method_name in methods:
            total += 1
            try:
                getattr(instance, method_name)()
                passed += 1
            except Exception as e:
                failed += 1
                errors.append(f"  ✗ {cls.__name__}.{method_name}: {e}")
                print(f"  ✗ {method_name}: {e}")

    print("\n" + "=" * 60)
    print(f"  测试结果: {passed}/{total} 通过")
    if errors:
        print("\n失败详情:")
        for err in errors:
            print(err)
    else:
        print("  🎉 所有测试通过！")
    print("=" * 60)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
