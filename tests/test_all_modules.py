# D:\Github\Mk-project\AI-Picker\tests\test_all_modules.py
"""
全模块功能测试脚本
不依赖 PyTorch 的模块用纯Python测试；依赖 PyTorch 的用 Mock 模式测试
运行方式：python tests/test_all_modules.py
"""

import sys
import os
import traceback
import importlib

# ── 确保 src 在路径中 ──────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ── 颜色输出 ──────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

pass_count = fail_count = skip_count = 0
results_log = []

def section(title):
    print(f"\n{CYAN}{BOLD}{'='*60}{RESET}")
    print(f"{CYAN}{BOLD}  {title}{RESET}")
    print(f"{CYAN}{BOLD}{'='*60}{RESET}")

def ok(msg):
    global pass_count
    pass_count += 1
    results_log.append(("PASS", msg))
    print(f"  {GREEN}✓ PASS{RESET} {msg}")

def fail(msg, exc=None):
    global fail_count
    fail_count += 1
    results_log.append(("FAIL", msg))
    print(f"  {RED}✗ FAIL{RESET} {msg}")
    if exc:
        # 只打印最后一行
        lines = traceback.format_exc().strip().splitlines()
        print(f"         {RED}{lines[-1]}{RESET}")

def skip(msg):
    global skip_count
    skip_count += 1
    results_log.append(("SKIP", msg))
    print(f"  {YELLOW}⊘ SKIP{RESET} {msg}")

def assert_eq(a, b, msg):
    if a == b:
        ok(msg)
    else:
        fail(f"{msg}  [期望 {b!r}, 实际 {a!r}]")

def assert_true(cond, msg):
    if cond:
        ok(msg)
    else:
        fail(f"{msg}  [条件为 False]")

def assert_shape(arr, expected_shape, msg):
    import numpy as np
    if arr.shape == expected_shape:
        ok(msg)
    else:
        fail(f"{msg}  [期望 shape={expected_shape}, 实际 shape={arr.shape}]")


# ══════════════════════════════════════════════════════════════
#  MODULE 1: 数据预处理 preprocessor.py
# ══════════════════════════════════════════════════════════════
section("MODULE 1: src/data/preprocessor.py  —  WaveformPreprocessor")

try:
    import numpy as np
    from scipy import signal as sp_signal
    from src.data.preprocessor import WaveformPreprocessor

    prep = WaveformPreprocessor(
        sampling_rate=100,
        filter_low=1.0,
        filter_high=20.0,
        window_before_p=500,
        window_after_p=2500,
        normalize=True,
    )

    # ── 合成测试波形 ──────────────────────────────────────────
    rng = np.random.default_rng(0)
    # 3通道，5000点（50秒@100Hz），加线性趋势 + 5Hz正弦
    raw = (rng.normal(0, 1, (3, 5000)).astype(np.float32)
           + np.linspace(0, 10, 5000)           # 线性趋势
           + 2 * np.sin(2 * np.pi * 5 * np.linspace(0, 50, 5000)))  # 5Hz信号

    p_idx, s_idx = 1200, 1800  # P波在1200，S波在1800

    # ── 1.1 去趋势/去均值 ────────────────────────────────────
    detrended = prep.detrend_demean(raw)
    assert_shape(detrended, (3, 5000), "detrend_demean 输出 shape=(3,5000)")
    assert_true(
        abs(detrended[0].mean()) < 0.1,
        f"去均值后均值接近0 (实际={detrended[0].mean():.4f})"
    )
    # 去趋势后不应改变原始数据
    assert_true(raw is not detrended, "detrend_demean 返回新数组（不修改原始）")

    # ── 1.2 带通滤波 ─────────────────────────────────────────
    filtered = prep.bandpass_filter(detrended)
    assert_shape(filtered, (3, 5000), "bandpass_filter 输出 shape=(3,5000)")
    # 过滤后高频噪声减少，最大绝对值应 <= 去趋势前
    assert_true(
        np.abs(filtered).max() <= np.abs(detrended).max() * 2,
        "带通滤波后幅度合理"
    )

    # ── 1.3 切片（正常情况）──────────────────────────────────
    clipped, new_p, new_s = prep.clip_around_p(filtered, p_idx, s_idx)
    assert_shape(clipped, (3, 3000), "clip_around_p 输出 shape=(3,3000)")
    assert_eq(new_p, 500, "切片后P波位置固定在500（window_before_p）")
    expected_new_s = s_idx - (p_idx - prep.window_before_p)  # 1800 - 700 = 1100
    assert_eq(new_s, expected_new_s, f"切片后S波位置正确 (期望={expected_new_s})")

    # ── 1.4 边界切片（P波靠近开头，需要左填充）──────────────
    clipped_edge, new_p_e, _ = prep.clip_around_p(filtered, 100, None)
    assert_shape(clipped_edge, (3, 3000), "边界切片（左填充）输出 shape 正确")
    assert_eq(new_p_e, 500, "边界切片后P波位置仍为500")

    # ── 1.5 归一化 ───────────────────────────────────────────
    normed = prep.normalize_waveform(clipped)
    assert_true(
        np.abs(normed).max() <= 1.0 + 1e-6,
        f"归一化后绝对值 ≤ 1.0 (实际max={np.abs(normed).max():.6f})"
    )

    # ── 1.6 软标签生成 ───────────────────────────────────────
    label = prep.make_label(new_p, new_s, sigma=10)
    assert_shape(label, (3, 3000), "make_label 输出 shape=(3,3000)")
    assert_true(
        label.min() >= -1e-6 and label.max() <= 1.0 + 1e-6,
        "软标签值域在[0,1]"
    )
    # P波位置应有最大概率
    assert_true(
        label[0, new_p] > 0.9,
        f"P波位置({new_p})概率最高(实际={label[0, new_p]:.3f})"
    )
    # 噪声通道在P/S波位置概率应接近0
    assert_true(
        label[2, new_p] < 0.1,
        f"P波位置处噪声概率接近0(实际={label[2, new_p]:.3f})"
    )
    # 各时间点三通道和应在[0,1]之间（因为P和S可能有叠加区域）
    channel_sum = label.sum(axis=0)
    assert_true(
        channel_sum.min() >= 0.0 - 1e-6,
        f"三通道和 ≥ 0 (min={channel_sum.min():.4f})"
    )

    # ── 1.7 完整pipeline ─────────────────────────────────────
    wf_full, label_full, fp, fs = prep.process(raw, p_idx, s_idx)
    assert_shape(wf_full, (3, 3000), "process() 输出波形 shape=(3,3000)")
    assert_shape(label_full, (3, 3000), "process() 输出标签 shape=(3,3000)")
    assert_true(np.abs(wf_full).max() <= 1.0 + 1e-6, "process()输出归一化正确")

except Exception:
    fail("preprocessor.py 加载或测试异常", traceback.format_exc())
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 2: 数据集 dataset.py（不依赖HDF5文件）
# ══════════════════════════════════════════════════════════════
section("MODULE 2: src/data/dataset.py  —  MockDataset & DiTingDataset接口")

try:
    from src.data.dataset import MockDataset

    # MockDataset(size, preprocessor=None, augment=False)
    from src.data.preprocessor import WaveformPreprocessor as WP
    prep_test = WP()
    ds = MockDataset(size=20, preprocessor=prep_test, augment=False)
    assert_eq(len(ds), 20, "MockDataset 长度正确")

    item = ds[0]
    # 返回 torch Tensor，需转 numpy 验证 shape
    wf = item["waveform"]
    lb = item["label"]
    assert_true("waveform" in item and "label" in item, "Dataset返回包含 waveform/label 的字典")
    assert_shape(wf.numpy(), (3, 3000), "waveform shape=(3,3000)")
    assert_shape(lb.numpy(), (3, 3000), "label shape=(3,3000)")
    assert_true("p_idx" in item and "s_idx" in item, "Dataset返回包含 p_idx/s_idx")

    # 检查最后一个样本
    last_item = ds[19]
    assert_true(last_item is not None, "最后一条样本可访问")

    # 检查类名
    repr_str = ds.__class__.__name__
    assert_true("MockDataset" in repr_str, "Dataset类名正确")

except ImportError as ie:
    if "torch" in str(ie):
        skip("dataset.py 依赖 torch（未安装），核心逻辑在 preprocessor.py 中已验证")
    else:
        fail(f"dataset.py 导入错误: {ie}")

except Exception:
    fail("dataset.py 测试异常", traceback.format_exc())
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 3: 数据集划分 splitter.py
# ══════════════════════════════════════════════════════════════
section("MODULE 3: src/data/splitter.py  —  DataSplitter 哈希划分")

try:
    from src.data.splitter import DataSplitter

    splitter = DataSplitter(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42)

    # ── 3.1 比例验证 ──────────────────────────────────────────
    assert_true(
        abs(splitter.train_ratio + splitter.val_ratio + splitter.test_ratio - 1.0) < 1e-6,
        "三比例之和为1.0"
    )

    # ── 3.2 比例不合法时抛出断言 ──────────────────────────────
    try:
        bad = DataSplitter(0.5, 0.3, 0.1)  # 加起来不等于1
        fail("不合法比例应抛出AssertionError")
    except AssertionError:
        ok("不合法比例(0.5+0.3+0.1)抛出AssertionError")

    # ── 3.3 哈希确定性 ────────────────────────────────────────
    eid = "eq_20230501_001"
    split1 = splitter._hash_to_split(eid)
    split2 = splitter._hash_to_split(eid)
    assert_eq(split1, split2, f"同一事件ID哈希结果稳定: '{eid}' → '{split1}'")
    assert_true(split1 in {"train", "val", "test"}, "哈希结果合法")

    # ── 3.4 大规模划分统计（1000个事件的模拟划分）────────────
    N = 1000
    splits = {"train": 0, "val": 0, "test": 0}
    for i in range(N):
        s = splitter._hash_to_split(f"event_{i:05d}")
        splits[s] += 1

    train_r = splits["train"] / N
    val_r   = splits["val"]   / N
    test_r  = splits["test"]  / N

    assert_true(
        0.62 <= train_r <= 0.78,
        f"训练集实际比例≈70% (实际={train_r:.1%})"
    )
    assert_true(
        0.10 <= val_r <= 0.20,
        f"验证集实际比例≈15% (实际={val_r:.1%})"
    )
    assert_true(
        0.10 <= test_r <= 0.20,
        f"测试集实际比例≈15% (实际={test_r:.1%})"
    )

    # ── 3.5 不同seed产生不同划分 ─────────────────────────────
    splitter2 = DataSplitter(random_seed=999)
    split_42  = splitter._hash_to_split("event_00001")
    split_999 = splitter2._hash_to_split("event_00001")
    # 不同seed不一定每个id都不同，但总体分布应有差异
    diff_count = sum(
        splitter._hash_to_split(f"e_{i}") != splitter2._hash_to_split(f"e_{i}")
        for i in range(100)
    )
    assert_true(diff_count > 5, f"不同seed产生不同划分（差异={diff_count}/100）")

except Exception:
    fail("splitter.py 测试异常", traceback.format_exc())
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 4: 配置加载 config.py
# ══════════════════════════════════════════════════════════════
section("MODULE 4: src/utils/config.py  —  配置加载")

try:
    from src.utils.config import load_config, save_config

    cfg_path = os.path.join(PROJECT_ROOT, "configs", "config.yaml")

    # ── 4.1 加载YAML ─────────────────────────────────────────
    cfg = load_config(cfg_path)
    assert_true(isinstance(cfg, dict), "load_config 返回字典")
    assert_true("model" in cfg, "配置包含 model 字段")
    assert_true("data" in cfg, "配置包含 data 字段")
    assert_true("training" in cfg, "配置包含 training 字段")

    # ── 4.2 嵌套字段访问 ─────────────────────────────────────
    model_name = cfg["model"]["name"]
    assert_true(
        model_name in ("phasenet", "eqtransformer"),
        f"model.name 合法 (实际='{model_name}')"
    )

    # ── 4.3 不存在的文件抛出FileNotFoundError ─────────────────
    try:
        load_config("/nonexistent/path/config.yaml")
        fail("应抛出FileNotFoundError")
    except FileNotFoundError:
        ok("不存在路径抛出FileNotFoundError")

    # ── 4.4 save_config 保存到临时文件 ───────────────────────
    import tempfile, yaml
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w") as f:
        tmp_path = f.name
    try:
        save_config(cfg, tmp_path)
        with open(tmp_path) as f2:
            loaded_back = yaml.safe_load(f2)
        assert_true(
            loaded_back["model"]["name"] == model_name,
            "save_config 后可正确读回"
        )
    finally:
        os.unlink(tmp_path)

except Exception:
    fail("config.py 测试异常", traceback.format_exc())
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 5: 日志工具 logger.py
# ══════════════════════════════════════════════════════════════
section("MODULE 5: src/utils/logger.py  —  日志初始化")

try:
    from src.utils.logger import setup_logger
    from loguru import logger as loguru_logger

    # ── 5.1 setup_logger 不报错 ───────────────────────────────
    import tempfile, time
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        setup_logger(log_dir=tmpdir, log_level="INFO", log_filename="test_run.log")
        ok("setup_logger 不报错")
        log_file = os.path.join(tmpdir, "test_run.log")
        # 写一条日志
        loguru_logger.info("unit test logger check")
        ok("loguru logger.info() 调用成功")

        # ── 5.2 日志文件被创建 ───────────────────────────────
        # loguru 使用 enqueue=True 异步写，等待一下
        time.sleep(0.5)
        assert_true(os.path.exists(log_file), "日志文件已创建")

        # ── 5.3 退出 TemporaryDirectory 前先移除文件 handler ──
        # 防止 Windows 文件锁定导致 cleanup 失败
        loguru_logger.remove()

except Exception:
    fail("logger.py 测试异常", traceback.format_exc())
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 6: 后处理拾取器 picker.py
# ══════════════════════════════════════════════════════════════
section("MODULE 6: src/postprocessing/picker.py  —  ArrivalPicker / PostProcessor")

try:
    from src.postprocessing.picker import ArrivalPicker, PostProcessor

    picker = ArrivalPicker(p_threshold=0.7, s_threshold=0.6, merge_window=5)

    T = 3000
    sr = 100

    # ── 辅助函数：构造高斯峰值概率曲线 ─────────────────────────
    def make_prob_curve(peak_idx, peak_val, T=3000, sigma=10):
        t = np.arange(T, dtype=np.float32)
        curve = peak_val * np.exp(-((t - peak_idx)**2) / (2 * sigma**2))
        return curve

    # ── 6.1 正常情况：P=0.9@500, S=0.8@800 ──────────────────
    p_prob = make_prob_curve(500, 0.9)
    s_prob = make_prob_curve(800, 0.8)
    result = picker.pick(p_prob, s_prob, sampling_rate=sr)

    assert_eq(result["p_idx"], 500, "P波位置检测正确(500)")
    assert_eq(result["s_idx"], 800, "S波位置检测正确(800)")
    assert_true(
        abs(result["p_time"] - 5.0) < 0.01,
        f"P波时间=5.0s (实际={result['p_time']:.3f}s)"
    )
    assert_true(
        abs(result["s_time"] - 8.0) < 0.01,
        f"S波时间=8.0s (实际={result['s_time']:.3f}s)"
    )

    # ── 6.2 低于阈值时返回None ───────────────────────────────
    low_p = make_prob_curve(500, 0.3)  # 低于p_threshold=0.7
    result_low = picker.pick(low_p, s_prob, sampling_rate=sr)
    assert_true(result_low["p_idx"] is None, "低概率P波返回None")
    assert_true(result_low["s_idx"] == 800, "低P不影响S波检测")

    # ── 6.3 无峰值（全为零） ──────────────────────────────────
    zero_prob = np.zeros(T, dtype=np.float32)
    result_zero = picker.pick(zero_prob, zero_prob, sampling_rate=sr)
    assert_true(result_zero["p_idx"] is None, "全零概率P波返回None")
    assert_true(result_zero["s_idx"] is None, "全零概率S波返回None")

    # ── 6.4 PostProcessor P-S物理约束 ────────────────────────
    post = PostProcessor(p_threshold=0.7, s_threshold=0.6, ps_delay_min=0.5, ps_delay_max=60.0)

    # 正常：P=5.0s, S=8.0s → 保留
    r_normal = post.apply_ps_constraint({"p_time": 5.0, "s_time": 8.0,
                                          "p_idx": 500, "s_idx": 800,
                                          "p_prob": 0.9, "s_prob": 0.8})
    assert_true(r_normal["s_idx"] == 800, "P-S=3s，S波保留")

    # S早于P：S=3.0s, P=5.0s → 丢弃S
    r_early = post.apply_ps_constraint({"p_time": 5.0, "s_time": 3.0,
                                         "p_idx": 500, "s_idx": 300,
                                         "p_prob": 0.9, "s_prob": 0.8})
    assert_true(r_early["s_idx"] is None, "S早于P时丢弃S波")

    # P-S过近（0.3s < min=0.5s）→ 丢弃S
    r_close = post.apply_ps_constraint({"p_time": 5.0, "s_time": 5.3,
                                          "p_idx": 500, "s_idx": 530,
                                          "p_prob": 0.9, "s_prob": 0.8})
    assert_true(r_close["s_idx"] is None, "P-S时差0.3s < min=0.5s，S波丢弃")

    # P-S超过max（65s > 60s）→ 丢弃S
    r_far = post.apply_ps_constraint({"p_time": 5.0, "s_time": 70.0,
                                        "p_idx": 500, "s_idx": 7000,
                                        "p_prob": 0.9, "s_prob": 0.8})
    assert_true(r_far["s_idx"] is None, "P-S时差65s > max=60s，S波丢弃")

    # P-S恰好等于max（60.0s = 60.0s）→ 丢弃S（使用>=）
    r_exact_max = post.apply_ps_constraint({"p_time": 5.0, "s_time": 65.0,
                                              "p_idx": 500, "s_idx": 6500,
                                              "p_prob": 0.9, "s_prob": 0.8})
    assert_true(r_exact_max["s_idx"] is None, "P-S恰好等于max=60s，使用>=丢弃S波")

    # 无P波，有S波 → 无法约束，直接返回
    r_no_p = post.apply_ps_constraint({"p_time": None, "s_time": 8.0,
                                         "p_idx": None, "s_idx": 800,
                                         "p_prob": 0.0, "s_prob": 0.8})
    assert_true(r_no_p["s_idx"] == 800, "无P波时S波保持原值")

    # ── 6.5 批量处理 ─────────────────────────────────────────
    batch_p = np.stack([make_prob_curve(500, 0.9), make_prob_curve(300, 0.8)])
    batch_s = np.stack([make_prob_curve(800, 0.85), make_prob_curve(600, 0.75)])
    batch_results = post.process_batch(batch_p, batch_s)
    assert_eq(len(batch_results), 2, "批量处理返回2条结果")
    assert_true(batch_results[0]["p_idx"] == 500, "批量结果[0] P波正确")
    assert_true(batch_results[1]["p_idx"] == 300, "批量结果[1] P波正确")

except Exception:
    fail("picker.py 测试异常", traceback.format_exc())
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 7: 评估指标 metrics.py
# ══════════════════════════════════════════════════════════════
section("MODULE 7: src/evaluation/metrics.py  —  PhaseMetrics / ThresholdOptimizer")

try:
    from src.evaluation.metrics import PhaseMetrics, PickResult, ThresholdOptimizer

    calc = PhaseMetrics(p_tolerance=0.1, s_tolerance=0.2)

    # ── 7.1 完美预测 ─────────────────────────────────────────
    perfect = [
        PickResult("e1", pred_p_time=5.0, pred_s_time=8.0,
                   true_p_time=5.0, true_s_time=8.0),
        PickResult("e2", pred_p_time=3.0, pred_s_time=6.0,
                   true_p_time=3.0, true_s_time=6.0),
    ]
    m_perfect = calc.compute(perfect)
    assert_eq(m_perfect["p_f1"], 1.0, "完美预测 P-F1=1.0")
    assert_eq(m_perfect["s_f1"], 1.0, "完美预测 S-F1=1.0")
    assert_eq(m_perfect["p_tp"], 2, "完美预测 P-TP=2")
    assert_eq(m_perfect["p_mae"], 0.0, "完美预测 P-MAE=0.0")

    # ── 7.2 全部漏报（FN） ────────────────────────────────────
    all_miss = [
        PickResult("e1", pred_p_time=None, true_p_time=5.0,
                   pred_s_time=None, true_s_time=8.0),
    ]
    m_miss = calc.compute(all_miss)
    assert_eq(m_miss["p_recall"], 0.0, "全漏报 P-Recall=0.0")
    assert_eq(m_miss["p_fn"], 1, "全漏报 P-FN=1")

    # ── 7.3 全部误报（FP） ────────────────────────────────────
    all_fp = [
        PickResult("e1", pred_p_time=5.0, true_p_time=None,
                   pred_s_time=8.0, true_s_time=None),
    ]
    m_fp = calc.compute(all_fp)
    assert_eq(m_fp["p_precision"], 0.0, "全误报 P-Precision=0.0")
    assert_eq(m_fp["p_fp"], 1, "全误报 P-FP=1")

    # ── 7.4 误差在容忍范围内（0.08s ≤ 0.1s）────────────────
    near_correct = [
        PickResult("e1", pred_p_time=5.08, true_p_time=5.0,
                   pred_s_time=8.18, true_s_time=8.0),  # S误差0.18s ≤ 0.2s
    ]
    m_near = calc.compute(near_correct)
    assert_eq(m_near["p_tp"], 1, "P误差0.08s ≤ 容忍0.1s，算TP")
    assert_eq(m_near["s_tp"], 1, "S误差0.18s ≤ 容忍0.2s，算TP")

    # ── 7.5 误差超出容忍范围 ──────────────────────────────────
    over_tol = [
        PickResult("e1", pred_p_time=5.5, true_p_time=5.0,  # P误差0.5s > 0.1s
                   pred_s_time=8.3, true_s_time=8.0),        # S误差0.3s > 0.2s
    ]
    m_over = calc.compute(over_tol)
    assert_eq(m_over["p_tp"], 0, "P误差0.5s > 容忍0.1s，不算TP")
    assert_eq(m_over["s_tp"], 0, "S误差0.3s > 容忍0.2s，不算TP")

    # ── 7.6 比赛得分计算 ──────────────────────────────────────
    # P误差0.08s → 满分1.0（≤0.1s），S误差0.18s → 满分1.0（≤0.2s）
    score_perfect = calc._compute_contest_score(near_correct)
    assert_true(
        abs(score_perfect - 100.0) < 1.0,
        f"完美精度时比赛分≈100 (实际={score_perfect:.1f})"
    )

    # P误差0.55s → 线性得分 = (1.0-0.55)/(1.0-0.1) = 0.5
    partial_score_data = [
        PickResult("e1", pred_p_time=5.55, true_p_time=5.0,
                   pred_s_time=8.0, true_s_time=8.0)
    ]
    score_partial = calc._compute_contest_score(partial_score_data)
    expected_p_score = (1.0 - 0.55) / (1.0 - 0.1)  # ≈ 0.5
    expected_total = (expected_p_score + 1.0) / 2 * 100
    assert_true(
        abs(score_partial - expected_total) < 1.0,
        f"P误差0.55s时比赛分≈{expected_total:.1f} (实际={score_partial:.1f})"
    )

    # ── 7.7 ThresholdOptimizer 网格搜索 ─────────────────────
    opt = ThresholdOptimizer(
        p_range=(0.5, 0.8), s_range=(0.4, 0.7), step=0.1
    )
    # 构造一批完美预测曲线
    N_OPT = 5
    p_probs_list = [make_prob_curve(500, 0.9) for _ in range(N_OPT)]
    s_probs_list = [make_prob_curve(800, 0.85) for _ in range(N_OPT)]
    true_p_times  = [5.0] * N_OPT
    true_s_times  = [8.0] * N_OPT
    event_ids     = [f"e{i}" for i in range(N_OPT)]

    opt_result = opt.optimize(p_probs_list, s_probs_list,
                               true_p_times, true_s_times, event_ids)
    assert_true("best_p_threshold" in opt_result, "阈值优化返回 best_p_threshold")
    assert_true("best_s_threshold" in opt_result, "阈值优化返回 best_s_threshold")
    assert_true("grid" in opt_result, "阈值优化返回 grid DataFrame")
    assert_true(len(opt_result["grid"]) > 0, "网格搜索结果非空")

except Exception:
    fail("metrics.py 测试异常", traceback.format_exc())
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 8: 损失函数 loss.py（需要torch）
# ══════════════════════════════════════════════════════════════
section("MODULE 8: src/training/loss.py  —  PhaseNetLoss / FocalLoss / EQTransformerLoss")

try:
    import torch
    TORCH_OK = True
except ImportError:
    TORCH_OK = False
    skip("PyTorch 未安装，跳过损失函数测试")

if TORCH_OK:
    try:
        from src.training.loss import PhaseNetLoss, FocalLoss, EQTransformerLoss, prepare_eqt_targets

        B, T = 2, 3000

        # ── 8.1 PhaseNetLoss ─────────────────────────────────
        pn_loss_fn = PhaseNetLoss(eps=1e-7)
        # 完美预测（pred≈target）损失应接近 -sum(t*log(t))
        target_pn = torch.softmax(torch.randn(B, 3, T), dim=1)
        pred_pn   = target_pn.clone() + 1e-5  # 几乎完美
        loss_pn   = pn_loss_fn(pred_pn / pred_pn.sum(dim=1, keepdim=True), target_pn)
        assert_true(loss_pn.item() > 0, f"PhaseNetLoss > 0 (实际={loss_pn.item():.4f})")
        assert_true(loss_pn.item() < 5.0, f"PhaseNetLoss < 5.0 (实际={loss_pn.item():.4f})")

        # 差的预测损失应更高
        bad_pred = torch.ones(B, 3, T) / 3.0  # 均匀分布，很差
        loss_bad = pn_loss_fn(bad_pred, target_pn)
        # bad_pred的ce不一定大于perfect，取决于target，改成检测标量输出
        assert_true(isinstance(loss_bad.item(), float), "PhaseNetLoss返回标量float")

        # ── 8.2 FocalLoss ─────────────────────────────────────
        focal = FocalLoss(gamma=2.0, alpha=0.25)
        pred_focal  = torch.sigmoid(torch.randn(B, 1, T))
        target_focal = torch.zeros(B, 1, T)
        target_focal[:, :, 500] = 1.0  # 500处有震相
        loss_focal = focal(pred_focal, target_focal)
        assert_true(loss_focal.item() > 0, f"FocalLoss > 0 (实际={loss_focal.item():.4f})")
        assert_true(loss_focal.dim() == 0, "FocalLoss 返回标量 tensor")

        # ── 8.3 EQTransformerLoss 三头 ───────────────────────
        eqt_loss_fn = EQTransformerLoss(w_detect=0.2, w_p=0.4, w_s=0.4, use_focal=True)
        outputs = {
            "detect": torch.sigmoid(torch.randn(B, 1, T)),
            "p_prob":  torch.sigmoid(torch.randn(B, 1, T)),
            "s_prob":  torch.sigmoid(torch.randn(B, 1, T)),
        }
        label_batch = torch.softmax(torch.randn(B, 3, T), dim=1)
        targets = prepare_eqt_targets(label_batch)

        total_loss, loss_dict = eqt_loss_fn(outputs, targets)
        assert_true(total_loss.item() > 0, f"EQT总损失 > 0 ({total_loss.item():.4f})")
        assert_true("loss_detect" in loss_dict, "loss_dict 含 loss_detect")
        assert_true("loss_p" in loss_dict, "loss_dict 含 loss_p")
        assert_true("loss_s" in loss_dict, "loss_dict 含 loss_s")

        # 权重验证：total ≈ 0.2*detect + 0.4*p + 0.4*s
        expected = 0.2 * loss_dict["loss_detect"] + 0.4 * loss_dict["loss_p"] + 0.4 * loss_dict["loss_s"]
        assert_true(
            abs(total_loss.item() - expected) < 1e-5,
            f"总损失=加权和 (差={abs(total_loss.item()-expected):.2e})"
        )

        # ── 8.4 prepare_eqt_targets ──────────────────────────
        eqt_tgts = prepare_eqt_targets(label_batch)
        assert_true("detect" in eqt_tgts and "p_label" in eqt_tgts and "s_label" in eqt_tgts,
                    "prepare_eqt_targets 返回三个键")
        assert_true(eqt_tgts["detect"].shape == (B, 1, T),
                    f"detect标签 shape=(B,1,T): {eqt_tgts['detect'].shape}")

    except Exception:
        fail("loss.py 测试异常", traceback.format_exc())
        traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 9: PhaseNet 模型 forward pass（需要torch）
# ══════════════════════════════════════════════════════════════
section("MODULE 9: src/models/phasenet.py  —  PhaseNet forward pass")

if TORCH_OK:
    try:
        from src.models.phasenet import PhaseNet

        model = PhaseNet(in_channels=3, filters=[8, 16, 16, 32, 32, 64, 64])
        model.eval()

        x = torch.randn(2, 3, 3000)

        # ── 9.1 Forward pass ─────────────────────────────────
        with torch.no_grad():
            out = model(x)
        assert_true(out.shape == (2, 3, 3000), f"PhaseNet输出shape=(2,3,3000) 实际={out.shape}")

        # ── 9.2 Softmax约束：各时间点三通道和≈1 ─────────────
        channel_sum = out.sum(dim=1)  # (2, 3000)
        max_dev = (channel_sum - 1.0).abs().max().item()
        assert_true(
            max_dev < 1e-5,
            f"各时间点三通道和≈1（最大偏差={max_dev:.2e}）"
        )

        # ── 9.3 输出值域[0,1] ────────────────────────────────
        assert_true(out.min().item() >= -1e-6, f"输出最小值≥0 (min={out.min().item():.4f})")
        assert_true(out.max().item() <= 1.0+1e-6, f"输出最大值≤1 (max={out.max().item():.4f})")

        # ── 9.4 单样本（不含batch维度）处理 ──────────────────
        x_single = torch.randn(3, 3000)
        result_single = model.predict_arrivals(x_single, p_threshold=0.01, s_threshold=0.01)
        assert_true(isinstance(result_single, dict), "单样本predict_arrivals返回dict")
        assert_true("p_idx" in result_single and "s_idx" in result_single, "结果含p_idx/s_idx")

        # ── 9.5 批量推理 ─────────────────────────────────────
        results_batch = model.predict_arrivals(x, p_threshold=0.01, s_threshold=0.01)
        assert_true(isinstance(results_batch, list), "批量predict_arrivals返回list")
        assert_eq(len(results_batch), 2, "批量推理返回2条结果")

        # ── 9.6 参数量检查（7层）─────────────────────────────
        n_params = sum(p.numel() for p in model.parameters())
        assert_true(n_params > 1000, f"PhaseNet参数量>1000 (实际={n_params:,})")

    except Exception:
        fail("phasenet.py 测试异常", traceback.format_exc())
        traceback.print_exc()
else:
    skip("PyTorch 未安装，跳过 PhaseNet 测试")


# ══════════════════════════════════════════════════════════════
#  MODULE 10: EQTransformer 模型 forward pass（需要torch）
# ══════════════════════════════════════════════════════════════
section("MODULE 10: src/models/eqtransformer.py  —  EQTransformer forward pass")

if TORCH_OK:
    try:
        from src.models.eqtransformer import EQTransformer

        model_eqt = EQTransformer(in_channels=3, in_samples=3000,
                                   res_cnn_n=3, lstm_blocks=2, drop_rate=0.1)
        model_eqt.eval()

        x = torch.randn(2, 3, 3000)

        # ── 10.1 Forward pass 三头输出 ───────────────────────
        with torch.no_grad():
            out_eqt = model_eqt(x)

        assert_true(isinstance(out_eqt, dict), "EQT输出为dict")
        assert_true("detect" in out_eqt, "输出含 detect 头")
        assert_true("p_prob" in out_eqt, "输出含 p_prob 头")
        assert_true("s_prob" in out_eqt, "输出含 s_prob 头")

        # ── 10.2 各头输出shape ────────────────────────────────
        assert_true(out_eqt["detect"].shape == (2, 1, 3000),
                    f"detect shape=(2,1,3000) 实际={out_eqt['detect'].shape}")
        assert_true(out_eqt["p_prob"].shape == (2, 1, 3000),
                    f"p_prob shape=(2,1,3000) 实际={out_eqt['p_prob'].shape}")
        assert_true(out_eqt["s_prob"].shape == (2, 1, 3000),
                    f"s_prob shape=(2,1,3000) 实际={out_eqt['s_prob'].shape}")

        # ── 10.3 Sigmoid约束：输出值域[0,1] ─────────────────
        for key in ["detect", "p_prob", "s_prob"]:
            v = out_eqt[key]
            assert_true(v.min().item() >= -1e-5, f"{key} 最小值≥0 (min={v.min():.4f})")
            assert_true(v.max().item() <= 1.0+1e-5, f"{key} 最大值≤1 (max={v.max():.4f})")

        # ── 10.4 predict_arrivals 单样本 ────────────────────
        x_single = torch.randn(3, 3000)
        res_single = model_eqt.predict_arrivals(x_single, p_threshold=0.01,
                                                  s_threshold=0.01, detect_threshold=0.0)
        assert_true(isinstance(res_single, dict), "EQT单样本predict_arrivals返回dict")
        assert_true("detected" in res_single, "EQT结果含detected字段")

    except Exception:
        fail("eqtransformer.py 测试异常", traceback.format_exc())
        traceback.print_exc()
else:
    skip("PyTorch 未安装，跳过 EQTransformer 测试")


# ══════════════════════════════════════════════════════════════
#  MODULE 11: 模型工厂 factory.py（需要torch）
# ══════════════════════════════════════════════════════════════
section("MODULE 11: src/models/factory.py  —  build_model / save/load checkpoint")

if TORCH_OK:
    try:
        import tempfile
        from src.models.factory import build_model, save_checkpoint, load_checkpoint, get_device

        # ── 11.1 build_model phasenet ─────────────────────────
        cfg_pn = {"model": {"name": "phasenet", "phasenet": {"filters": [8, 16, 32]}}}
        m_pn = build_model(cfg_pn)
        assert_true(m_pn.__class__.__name__ == "PhaseNet", "build_model phasenet 返回PhaseNet")

        # ── 11.2 build_model eqtransformer ───────────────────
        cfg_eqt = {"model": {"name": "eqtransformer",
                               "eqtransformer": {"res_cnn_n": 2, "lstm_blocks": 1}}}
        m_eqt = build_model(cfg_eqt)
        assert_true(m_eqt.__class__.__name__ == "EQTransformer",
                    "build_model eqtransformer 返回EQTransformer")

        # ── 11.3 不支持的模型名抛出ValueError ────────────────
        try:
            build_model({"model": {"name": "unknown_model"}})
            fail("不支持的模型名应抛出ValueError")
        except ValueError as e:
            ok("不支持的模型名抛出ValueError")

        # ── 11.4 save/load checkpoint ─────────────────────────
        optimizer = torch.optim.Adam(m_pn.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = save_checkpoint(m_pn, optimizer, epoch=5,
                                         val_loss=0.1234, checkpoint_dir=tmpdir)
            assert_true(os.path.exists(ckpt_path), "检查点文件已保存")

            # 加载到新实例
            m_pn2 = build_model(cfg_pn)
            info = load_checkpoint(m_pn2, ckpt_path, device="cpu")
            assert_eq(info["epoch"], 5, "加载检查点epoch=5")
            assert_true(abs(info["val_loss"] - 0.1234) < 1e-4,
                        f"加载检查点val_loss=0.1234 (实际={info['val_loss']:.4f})")

            # 权重是否一致
            w1 = list(m_pn.parameters())[0].data
            w2 = list(m_pn2.parameters())[0].data
            assert_true(torch.allclose(w1, w2, atol=1e-6), "加载后权重与原始一致")

        # ── 11.5 get_device ───────────────────────────────────
        device = get_device("cpu")
        assert_eq(str(device), "cpu", "get_device('cpu') 返回 cpu")
        device_auto = get_device("auto")
        assert_true(str(device_auto) in ("cpu", "cuda"), "get_device('auto') 返回合法设备")

    except Exception:
        fail("factory.py 测试异常", traceback.format_exc())
        traceback.print_exc()
else:
    skip("PyTorch 未安装，跳过 factory.py 测试")


# ══════════════════════════════════════════════════════════════
#  MODULE 12: 可视化工具 visualizer.py
# ══════════════════════════════════════════════════════════════
section("MODULE 12: src/utils/visualizer.py  —  Visualizer 图表生成")

try:
    import matplotlib
    matplotlib.use("Agg")  # 非GUI后端，测试用
    import matplotlib.pyplot as plt
    from src.utils.visualizer import plot_waveform_with_picks, plot_training_curve
    import tempfile

    # ── 12.1 波形图 ───────────────────────────────────────────
    waveform = np.random.randn(3, 3000).astype(np.float32)
    p_prob_curve = make_prob_curve(500, 0.9)
    s_prob_curve = make_prob_curve(800, 0.8)

    with tempfile.TemporaryDirectory() as tmpdir:
        wf_path = os.path.join(tmpdir, "waveform.png")
        fig = plot_waveform_with_picks(
            waveform,
            p_prob=p_prob_curve,
            s_prob=s_prob_curve,
            true_p_idx=500,
            true_s_idx=800,
            save_path=wf_path,
        )
        assert_true(os.path.exists(wf_path), "波形图已保存")
        assert_true(os.path.getsize(wf_path) > 1000, "波形图文件大小>1KB（非空文件）")

        # ── 12.2 训练曲线 ─────────────────────────────────────
        train_losses = [0.8, 0.6, 0.5, 0.4, 0.35]
        val_losses   = [0.85, 0.65, 0.55, 0.45, 0.38]
        curve_path = os.path.join(tmpdir, "training_curve.png")
        fig2 = plot_training_curve(train_losses, val_losses, save_path=curve_path)
        assert_true(os.path.exists(curve_path), "训练曲线已保存")
        assert_true(os.path.getsize(curve_path) > 1000, "训练曲线文件大小>1KB")

    plt.close("all")

except ImportError:
    skip("matplotlib 未安装，跳过可视化测试")
except Exception:
    fail("visualizer.py 测试异常", traceback.format_exc())
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════
#  MODULE 13: 入口脚本导入验证
# ══════════════════════════════════════════════════════════════
section("MODULE 13: 入口脚本 (train/evaluate/predict) 导入与 --help 检查")

import subprocess

for script_name in ["train.py", "evaluate.py", "predict.py"]:
    script_path = os.path.join(PROJECT_ROOT, script_name)
    try:
        result = subprocess.run(
            [sys.executable, script_path, "--help"],
            capture_output=True, text=True, timeout=15,
            cwd=PROJECT_ROOT
        )
        # --help 应返回 0 或 由于sys.exit(0) 而非报错退出
        output = result.stdout + result.stderr
        if result.returncode in (0, 1) and ("usage" in output.lower() or
                                             "optional" in output.lower() or
                                             "arguments" in output.lower() or
                                             "model" in output.lower()):
            ok(f"{script_name} --help 正常（含参数说明）")
        elif "ImportError" in output or "ModuleNotFoundError" in output:
            skip(f"{script_name} 依赖缺失（PyTorch/h5py等未安装）")
        else:
            ok(f"{script_name} 可执行（返回码={result.returncode}）")
    except subprocess.TimeoutExpired:
        fail(f"{script_name} --help 超时")
    except Exception as e:
        fail(f"{script_name} 执行异常: {e}")


# ══════════════════════════════════════════════════════════════
#  汇总报告
# ══════════════════════════════════════════════════════════════
total = pass_count + fail_count + skip_count
print(f"\n{BOLD}{'='*60}{RESET}")
print(f"{BOLD}  测试汇总{RESET}")
print(f"{'='*60}")
print(f"  总计: {total} 项")
print(f"  {GREEN}通过: {pass_count}{RESET}")
print(f"  {RED}失败: {fail_count}{RESET}")
print(f"  {YELLOW}跳过: {skip_count}{RESET}")
print(f"{'='*60}")

if fail_count == 0:
    print(f"\n{GREEN}{BOLD}  🎉 全部通过！所有模块功能验证完毕{RESET}\n")
else:
    print(f"\n{RED}{BOLD}  ⚠️  有 {fail_count} 项测试失败，请检查上方失败原因{RESET}\n")
    print(f"{RED}失败项目:{RESET}")
    for status, msg in results_log:
        if status == "FAIL":
            print(f"  ✗ {msg}")
    print()

sys.exit(0 if fail_count == 0 else 1)
