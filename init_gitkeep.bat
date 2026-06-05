@echo off
:: ============================================================
:: 为需要保留目录结构但不提交数据的文件夹创建 .gitkeep 占位
:: 只需运行一次
:: ============================================================

for %%d in (
    data
    data\raw
    data\raw\iquique
    data\processed
    data\processed\train
    data\processed\val
    data\processed\test
    data\splits
    checkpoints
    logs
    results
    results\figures
    results\figures\explore
    results\reports
    notebooks
) do (
    if not exist "%%d" mkdir "%%d"
    type nul > "%%d\.gitkeep"
    echo Created: %%d\.gitkeep
)

echo.
echo Done! All .gitkeep files created.
pause
