# 多视图人体重建与网格生成

**项目主方案采用 `reconstruction_pipeline` v1.2.0。** 本地源码位于 [`core_pipeline/`](core_pipeline/)，后续开发以该目录中的代码和配置为基线。方案与运行约定见 [SCHEME.md](SCHEME.md)，接口用法见 [核心流水线说明](core_pipeline/README.md)。

## 主流程

照片或视频 → 图像准备 → 人像掩码 → COLMAP SfM → 去畸变与稠密点云 → Screened Poisson 网格 → 多视角贴图 → 预览与交付 ZIP。

照片和视频入口从输入影像估计相机，输出保留 SfM 尺度。本机的 COLMAP 和 MVSAnywhere Hero 配置分别位于 `core_pipeline/config.local.json` 和 `core_pipeline/config.hero.windows.local.json`。

## 本机运行

在项目根目录打开 PowerShell，将示例路径换成实际照片目录和一个新建或空的输出目录。

```powershell
.\core_pipeline\.venv312\Scripts\python.exe .\core_pipeline\run.py doctor --config .\core_pipeline\config.local.json
.\core_pipeline\.venv312\Scripts\python.exe .\core_pipeline\run.py run --config .\core_pipeline\config.local.json `
  --images 'D:\采集\人物01\照片' --output '.\outputs\core_runs\person01'
```

完整交付位于输出目录的 `07_delivery/model_bundle.zip`。本机已有 20 张合成图配合外部掩码的七阶段运行记录，位于 `outputs/core_runs/smoke_photos01_312_20261123/run_status.json`。真实人体照片验收和 Hero 的 768 px 本机压力测试仍待完成。Hero 的权重与 384 px 测试记录见 [资产清单](core_pipeline/runtime/ASSETS.md)。

## 团队协作

首次克隆后的环境配置、分支开发与回滚命令见 [Git 协作说明](docs/git-workflow.md)。

六个深度后端的点云、网格和贴图实验见 [demo_1 结果](results/demo_1/README.md)。

CasDiffMVS 的 1K 人体微调、441/56/56 数据划分及独立测试结果见 [demo_2_Cas](results/demo_2_Cas/README.md)。

CasDiffMVS 的新版 1K 随机 36 视角训练、COLMAP 伪深度监督及独立测试见 [demo_5_Cas_plus](results/demo_5_Cas_plus/README.md)。

MVSA（MVSAnywhere Hero）按相同划分重新微调的训练代码、权重校验及独立测试结果见 [demo_3_MVSA](results/demo_3_MVSA/README.md)。

PatchmatchNet 按相同划分进行原生 1K 人体域微调，训练代码、最佳权重及独立测试结果见 [demo_4_PatchmatchNet](results/demo_4_PatchmatchNet/README.md)。

MonoMVSNet 按相同划分进行原生 1K 人体域微调，独立测试整体 AbsRel 相对官方权重下降 66.07%，训练代码、权重与实验记录见 [demo_4_MonoMVSNet](results/demo_4_MonoMVSNet/README.md)。

## 目录索引

| 目录 | 内容 |
|---|---|
| [`core_pipeline/`](core_pipeline/) | 主线代码、配置、单测和运行资产说明 |
| `tools/` | 本地 COLMAP、Blender 和 7-Zip，安装包集中在 `installers/` |
| `outputs/core_runs/` | 本地主线运行与交付产物 |
| `data/` | 本地 THuman2.1、Metashape 参考模型和外部模型包 |
| `archive/` | 本地历史交付记录、实验报告、论文和原始源码包 |
| `external/rsr_senior_20261123/` | 原始流水线附带的本地测试样本与验证记录 |
| [`docs/`](docs/) | 主线开发文档 |

根目录的 `.venv` 供 Hero 使用，`core_pipeline/.venv312` 是主线 Python 环境。旧版指标和处理参数见本地 `archive/docs/早期流程.md` 和 `archive/delivery_2026-11-22/README.md`。

CasDiffMVS 方案三的 2K 分块微调、训练复现和独立测试见 [demo_6_Cas_2K](results/demo_6_Cas_2K/README.md)。
