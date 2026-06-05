# D:\Github\Mk-project\AI-Picker\setup.py
# 地震AI震相拾取项目 - 包安装配置

from setuptools import setup, find_packages

setup(
    name="ai-picker",
    version="1.0.0",
    description="基于深度学习的P/S波震相自动拾取系统",
    author="AI-Picker Team",
    python_requires=">=3.9",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "obspy>=1.4.0",
        "h5py>=3.8.0",
        "torch>=2.0.0",
        "loguru>=0.7.0",
        "pyyaml>=6.0",
        "python-dotenv>=1.0.0",
        "tqdm>=4.65.0",
        "click>=8.1.0",
    ],
    entry_points={
        "console_scripts": [
            "aipicker-train=training.train:main",
            "aipicker-predict=predict:main",
            "aipicker-evaluate=evaluate:main",
        ],
    },
)
