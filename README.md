# AI-Picker - 地震 AI 震相拾取系统

> 基于深度学习的 P/S 波自动识别与到时判别系统，支持 PhaseNet 和 EQTransformer 模型

---

## 项目结构

```
AI-Picker/
├── configs/              # 配置文件
│   └── config.yaml       # 主配置（超参数、路径等）
├── data/                 # 数据目录（大文件不上传 GitHub）
│   ├── raw/              # 原始数据集
│   │   └── iquique/      # Iquique SeisBench 数据集（需手动下载）
│   │       ├── waveforms.hdf5   ← 5GB，下载后放这里
│   │       └── metadata.csv     ← 下载后放这里
│   ├── processed/        # 预处理中间产物（自动生成）
│   └── splits/           # 数据划分 JSON（运行 prepare_data.py 后生成）
├── src/                  # 核心源代码
│   ├── data/             # 数据加载与预处理
│   ├── models/           # PhaseNet, EQTransformer
│   ├── training/         # 训练器, 损失函数
│   ├── postprocessing/   # 震相拾取后处理
│   ├── evaluation/       # 评估指标
│   └── utils/            # 工具函数
├── scripts/              # 辅助脚本
│   ├── explore_data.py   # 探索数据集格式
│   └── prepare_data.py   # 划分训练/验证/测试集
├── tests/                # 单元测试（131 个测例）
├── logs/                 # 训练日志（自动生成）
├── checkpoints/          # 模型权重（训练后生成，不上传）
├── results/              # 评估图表（自动生成）
├── notebooks/            # 实验 Notebook
├── train.py              # 训练入口
├── evaluate.py           # 评估入口
├── predict.py            # 推理入口
├── requirements.txt      # Python 依赖
└── setup_env.bat         # Windows 一键建环境
```

---

## 快速开始

### 第一步：克隆仓库 + 建环境

```bash
git clone https://github.com/your-username/AI-Picker.git
cd AI-Picker

# Windows 一键建虚拟环境 + 装依赖
setup_env.bat

# 或手动
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
```

### 第二步：初始化目录占位（仅首次）

```bash
# Windows：运行一次，创建各个目录的 .gitkeep 占位
init_gitkeep.bat
```

### 第三步：验证环境（不需要真实数据）

```bash
# 用模拟数据跑完整训练流程，约 1 分钟
python train.py --use-mock --max-samples 500

# 运行全部 131 个单元测试
pytest tests/test_pipeline.py -v
```

---

## 真实数据训练（Iquique 数据集）

### 下载数据

从 [SeisBench Mirror](https://seisbench.gfz-potsdam.de/mirror/datasets/) 下载 Iquique 数据集：

- `iquique.hdf5` → 重命名为 `waveforms.hdf5`，放到 `data/raw/iquique/`
- `iquique.csv`  → 重命名为 `metadata.csv`，放到 `data/raw/iquique/`

### 运行完整流程

```bash
# 1. 探索数据（可选）
python scripts/explore_data.py --hdf5 data/raw/iquique/waveforms.hdf5

# 2. 划分数据集
python scripts/prepare_data.py --source iquique

# 3. 训练（2000 条快速验证）
python train.py --config configs/config.yaml --max-samples 2000

# 4. 全量训练
python train.py --config configs/config.yaml

# 5. 评估 + 阈值优化
python evaluate.py --config configs/config.yaml \
                   --checkpoint checkpoints/best_model.pt \
                   --optimize-threshold

# 6. 单条推理可视化
python predict.py --config configs/config.yaml \
                  --checkpoint checkpoints/best_model.pt \
                  --hdf5 data/raw/iquique/waveforms.hdf5 \
                  --event-id "bucket0$0,:3,:15564" \
                  --visualize
```

---

## 评估指标说明

| 指标 | 含义 | 优秀标准 |
|------|------|----------|
| P/S-precision | 精确率（预测对了多少） | > 0.85 / 0.70 |
| P/S-recall    | 召回率（该找的找到了多少） | > 0.85 / 0.70 |
| P/S-F1        | 综合得分 | > 0.85 / 0.70 |
| P/S-MAE       | 到时时间误差（秒） | < 0.1s / 0.3s |

---

## 注意事项

- `data/raw/` 下的 HDF5 和 CSV 文件 **不提交到 GitHub**（体积 5GB+）
- `checkpoints/` 下的模型权重 **不提交**（可在 Release 里单独发布）
- `venv/` 和 `venv313/` **不提交**（`requirements.txt` 里有完整依赖）
- 首次克隆后运行 `init_gitkeep.bat` 创建必要的空目录

---

## 模型说明

| 模型 | 参数量 | 架构 | 特点 |
|------|--------|------|------|
| **PhaseNet** | ~26 万 | U-Net | 轻量快速，适合实时处理 |
| **EQTransformer** | ~370 万 | Transformer + LSTM | 精度更高，同时输出检测头 |
