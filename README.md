# D:\Github\Mk-project\AI-Picker\README.md
# AI-Picker - 地震AI震相拾取系统

> 基于深度学习的P/S波自动识别与到时判别系统

## 项目结构

```
AI-Picker/
├── configs/            # 配置文件
│   └── config.yaml     # 主配置
├── data/               # 数据目录
│   ├── raw/            # 原始数据（谛听HDF5）
│   ├── processed/      # 预处理后数据
│   └── splits/         # 数据集划分索引
├── src/                # 源代码
│   ├── data/           # 数据加载与预处理
│   ├── models/         # PhaseNet, EQTransformer
│   ├── training/       # 训练器, 损失函数
│   ├── postprocessing/ # 震相拾取后处理
│   ├── evaluation/     # 评估指标
│   └── utils/          # 工具函数
├── scripts/            # 辅助脚本
├── tests/              # 单元测试
├── logs/               # 训练日志
├── checkpoints/        # 模型权重
├── results/            # 评估结果与可视化
├── train.py            # 训练入口
├── evaluate.py         # 评估入口
├── predict.py          # 推理入口
└── requirements.txt    # 依赖列表
```

## 快速开始

### 1. 环境配置
```bash
# Windows
setup_env.bat

# Linux/Mac
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 验证环境（模拟数据）
```bash
python train.py --use-mock --max-samples 500
```

### 3. 运行测试
```bash
pytest tests/test_pipeline.py -v
```

### 4. 真实数据训练
```bash
# 下载谛听数据集后放入 data/raw/
python train.py --config configs/config.yaml
```

### 5. 评估
```bash
python evaluate.py --checkpoint checkpoints/best_model.pt --optimize-threshold
```
