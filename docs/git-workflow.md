# Git 协作与回滚

仓库成员获得 GitHub 访问权限后，从仓库的 **Code** 菜单复制克隆地址，再用 `git clone` 将项目克隆到本机。

## 配置开发环境

在项目根目录打开 PowerShell，使用 Python 3.12 创建主线环境并运行单元测试。

```powershell
py -3.12 -m venv .\core_pipeline\.venv312
$pipelinePython = '.\core_pipeline\.venv312\Scripts\python.exe'
& $pipelinePython -m pip install -r .\core_pipeline\requirements-lock.windows-py312.txt 'pycolmap==4.2.1'
& $pipelinePython .\core_pipeline\test_pipeline.py
```

运行完整流水线前，首次将 `core_pipeline/config.example.json` 复制为 `core_pipeline/config.local.json`，设置输入、输出和本机的 COLMAP、Blender、PoissonRecon 路径。使用 PyCOLMAP 的泊松实现时，将 `tools.poisson` 设为 `null`。Hero 资产及环境参见 [资产清单](../core_pipeline/runtime/ASSETS.md)。

人体影像、点云和运行输出放在本地的 `data/` 或 `outputs/` 目录。模型权重、依赖、第三方工具及个人配置按 `.gitignore` 中的约定保留在本机。

## 提交改动

每项修复或改进单独开分支，并在 GitHub 发起 Pull Request，由同事审阅后合并至 `main`。

```powershell
git switch main
git pull --ff-only
git switch -c fix/mesh-export
# 修改相关代码并运行单元测试
git status --short
git add -- core_pipeline/run.py
git diff --cached
git commit -m "Fix mesh export"
git push -u origin HEAD
```

## 查看旧版本或撤销改动

- 执行 `git log --oneline` 找到提交，然后用 `git show <提交号>` 查看该次改动。
- 需要在旧版本上运行时，用 `git switch -c inspect/old-version <提交号>` 创建分支。
- 撤销已合并的普通提交时，从最新 `main` 建立修复分支，执行 `git revert <提交号>`，再推送分支并发起 Pull Request。撤销操作会生成一条新提交，团队可以继续追踪原因。
