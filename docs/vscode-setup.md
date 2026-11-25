# VS Code 工作流

用 VS Code 打开项目根目录，并在 `Python: Select Interpreter` 中选择 `core_pipeline/.venv312/Scripts/python.exe`。工作区配置使用 Python 3.12 和 `core_pipeline/` 下的 `unittest` 测试。

通过 `Terminal → Run Task` 可以运行 `core: doctor` 检查 Windows 本地环境，或运行 `core: tests` 执行主线测试。测试也可从左侧测试面板运行。

在运行和调试面板中，选择 `Core Pipeline: doctor` 或 `Core Pipeline: tests` 可带断点运行。照片和视频的重建命令见 [项目 README](../README.md)，Linux 服务器配置见 [核心流水线说明](../core_pipeline/README.md)。
