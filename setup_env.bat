# D:\Github\Mk-project\AI-Picker\setup_env.bat
@echo off
REM 地震AI震相拾取项目 - 虚拟环境一键配置脚本 (Windows)
REM 使用方法：双击运行 或 在命令行执行 setup_env.bat

echo ============================================
echo   AI-Picker 虚拟环境配置脚本
echo ============================================

REM 检查Python是否安装
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到Python，请先安装Python 3.9+
    pause
    exit /b 1
)

echo [1/5] 检测到Python版本：
python --version

REM 创建虚拟环境
echo.
echo [2/5] 创建虚拟环境 venv ...
if exist venv (
    echo 虚拟环境已存在，跳过创建
) else (
    python -m venv venv
    echo 虚拟环境创建成功
)

REM 激活虚拟环境
echo.
echo [3/5] 激活虚拟环境 ...
call venv\Scripts\activate.bat

REM 升级pip
echo.
echo [4/5] 升级pip ...
python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

REM 安装依赖
echo.
echo [5/5] 安装项目依赖（使用清华镜像加速）...
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

REM 安装项目本身（开发模式）
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

REM 复制.env文件
if not exist .env (
    copy .env.example .env
    echo .env文件已创建，请编辑 .env 配置数据路径
)

echo.
echo ============================================
echo   环境配置完成！
echo   激活命令：venv\Scripts\activate
echo   运行训练：python train.py --config configs/config.yaml
echo ============================================
pause
