# 重建方案

> **核心方案（2026-11-23 起）**：师兄的 `reconstruction_pipeline` **v1.2.0**，源码位于 [`core_pipeline/`](core_pipeline/)。
> 后续所有改进以该代码为基线；本文第二节的 2026-11-13 方案转为历史基线，不再作为主线。

## 一、核心方案：reconstruction_pipeline v1.2.0

### 1.1 来源与版本

| 项 | 值 |
|---|---|
| 原始包 | [`archive/source/reconstruction_pipeline.rar`](archive/source/reconstruction_pipeline.rar)（635,209,844 B） |
| 版本 | `1.2.0`（2026-11-20） |
| 代码位置 | `core_pipeline/` |
| 代码规模 | 8 个 Python 模块，约 1,700 行；无第三方源码拷贝 |
| 完整性材料 | `SOURCE_MANIFEST.json`、`VALIDATION.md`、`CHANGELOG.md`、`DELIVERY_RECEIPT.json` 原样保留 |
| 分割权重 | `core_pipeline/models/models/u2net_human_seg/u2net_human_seg.onnx` |
| 本地配置 | `core_pipeline/config.local.json` |

原包附带的测试样本和日志位于 `external/rsr_senior_20261123/archive_extras/`。本机的运行环境与资产见第 1.4 节。

### 1.2 流水线

照片/视频 → 人像掩码 → COLMAP SfM → 同步去畸变 → MVS 深度与融合 → 前景/多视图检查 → Screened Poisson → 原图多视角贴图 → 预览与 ZIP。

| 阶段 | 做什么 | 默认关键参数 | 主要产物 |
|---|---|---|---|
| `01_prepare` | EXIF 转正、统一 RGB、缩放或视频抽帧 | 最长边 2000；最多 180 张；视频 1.5 fps | `images/`、`frames.json`、输入缩略图 |
| `02_masks` | CPU 人像分割或读取外部掩码；可选均匀背景细化 | rembg `u2net_human_seg`；阈值 160；前景比例 0.5%–99.5% | `sfm/`、`warp_images/`、`mask_report.json`、检查图 |
| `03_sfm` | 前景 SIFT、穷举匹配、增量重建；保留全部分量 | `SIMPLE_RADIAL`、单相机、最大 8192 特征；最大分量 ≥12 图且 ≥70% | `selected_model/`、`registration_report.json` |
| `04_dense` | RGB 与掩码分别同步去畸变；MVS；融合；逐点支持与颜色复核 | MVS 1280、12 源图、几何一致性、缓存 1 GB；融合 `min_num_pixels=3`；≥3 视图、掩码内缩 3 px、深度 1% 容差 | `points.ply`、`excluded_points.ply`、`color_report.json`、逐点 npz |
| `05_mesh` | 一次 CPU Screened Poisson | depth 10、2 线程、2 GB、超时 10 min | `poisson_raw.ply`、`mesh_report.json` |
| `06_texture` | 逐面选视角、两轮标签平滑、未知面灰色、可选可见性回退 | 7 点掩码采样、法向 cos>0.1、深度 1%、掩码腐蚀 2 px | `model/model.obj`、纹理、`face_provenance.npz`、`validation.json` |
| `07_delivery` | OBJ+MTL+纹理、报告、SHA-256 清单、ZIP | ZIP 回读校验 CRC | `model_bundle.zip`、`manifest.json`、预览图 |

三个入口分支：

- **照片/视频**：上面的 01–07 全流程；相机只来自 SfM，不读 GT 相机或 GT 网格，不做 ICP。
- **已有点云**：`04_existing` 复核输入、支持筛选与颜色；必须显式声明 `same_coordinate_frame=true`、`already_undistorted=true`；无深度时点云字节保持不变。
- **已标定影像**：复用 COLMAP 去畸变工作区与掩码，仅 Hero 后端支持；`--calibrated-workspace`、`--calibrated-masks`。

深度后端二选一：

- `colmap`（默认）：COLMAP PatchMatch + `stereo_fusion`。
- `mvsanywhere_hero`：锁定官方 commit `5bd49bb…`，对源码 ZIP、checkpoint、DINOv2/ResNet 权重做 SHA-256 校验；每张参考图 4 张源图；最长边 768；输出 Hero 原始深度与法向后再复用 COLMAP 融合与后续阶段。

### 1.3 不可妥协的约束

1. **不做 GT/ICP 救援**：照片入口不加载真值网格、GT 相机或数据集坐标；不自动对齐。
2. **失败即停**：注册不足、掩码异常、点数不足、相机尺寸不符都直接报错；没有自动阈值搜索、自动降质量门、自动补洞或自动删点。
3. **可复现**：`run_config.json` 记录配置、输入、源码、工具二进制的 SHA-256；每阶段先写 `.running`，成功后生成全文件哈希清单再原子改名；`--resume` 逐项校验。
4. **逐点/逐面可追溯**：点云保留/排除/改色写 `point_support.npz`、`point_color_provenance.npz`；贴图按面记录证据等级（0=灰色未知，1=缓存深度通过，2=深度缺失时的网格可见性回退）。
5. **不夸大**：尺度是 SfM 任意单位，未做毫米标定；贴图覆盖率不等于几何精度；不声称真人质量或可打印性认证。
6. **颜色修正只修证据冲突**：至少 3 个不同视图一致、通道 MAD≤20 且与原色最大差>30 才改色；不因发白/亮度本身删点。

### 1.4 本机接入

| 项 | 状态 |
|---|---|
| Python | 核心：3.12.10 `core_pipeline/.venv312`，按师兄 `requirements-lock.windows-py312.txt` 安装并补 `pycolmap 4.2.1`；`core_pipeline/.venv`（3.11.9）保留为回退 |
| COLMAP | `tools/colmap/bin/colmap.exe`（4.2.1 CUDA） |
| Blender | `tools/blender-4.5.15-windows-x64/blender.exe`（4.5.15） |
| Poisson | 无独立 `PoissonRecon.exe`；`tools.poisson=null`，走 PyCOLMAP `poisson_meshing` 回退 |
| Hero | 官方源码、Hero checkpoint、DINOv2、ResNet18-LPF4 已下载并 SHA-256 校验；配置 `core_pipeline/config.hero.windows.local.json`；运行环境复用根 `.venv`（torch 2.5.1+cu121、torchvision 0.20.1+cu121）+ `core_pipeline/runtime/deps`（omegaconf、moviepy 1.0.3、pandas、plyfile） |
| Hero 资产 | 来源、哈希与许可见 `core_pipeline/runtime/ASSETS.md` |
| 输出 | 默认 `outputs/core_runs/person01`；运行前必须是新目录或空目录 |
| 旧配置 | `config.windows.json`、`config.hero.*`、`config.0013_cached_fix.json` 保留原始 `G:/E:` 路径作来源记录，不能直接在本机运行 |

**本机补丁（2026-11-23）**：

- `run.py`：`required_tools` 无条件检测 PyCOLMAP，使 `tools.poisson=null` 时走 `colmap_python.py` 的 `poisson_meshing` 回退；Hero 配置新增 `dino_source_archive` 路径解析。
- `hero.py`：源码包哈希改为本机官方 codeload archive `3ec34fbf…`；兼容 GitHub archive 的 `mvsanywhere-<commit>/` 根目录；新增可选 `dino_source_archive` 解压（带路径越界校验）及其哈希。
- 其余源码未改。`SOURCE_MANIFEST.json` 36 项中 34 项仍一致，`run.py`、`hero.py` 因本机补丁变化。
- 验证：3.12 `doctor` 通过；10 项单测通过；PyCOLMAP Poisson 合成点云产出 729 KB 网格；Hero 资产全量 SHA-256 校验通过。

**本机端到端冒烟（2026-11-23）**：

- 3.11 环境：20 视图合成球体，7 阶段完成；20/20 注册，85,448 → 84,943 点，506,786 面，贴图 99.44%，UV 8.3e-8，ZIP 25.3 MB。
- 3.12 锁定环境：同一 fixture 再跑一次，20/20 注册，84,762 → 84,125 点，505,636 面，贴图 99.37%，UV 7.9e-8；产物在 `outputs/core_runs/smoke_photos01_312_20261123/`。
- Hero 后端：20 视图、384 px，20/20 完成；每视图 76,352 个有效融合像素，约 0.8 s/视图，CUDA 峰值约 998 MiB；产物在 `outputs/core_runs/hero_smoke_20261123/`。生产配置仍为 768，4 GB 显存下尚未做全分辨率压力测试。
- 合成数据只验证链路，不代表人体质量。

本机运行（PowerShell，3.12 环境）：

```powershell
cd D:\3D人体重建及点云生成mesh\core_pipeline
.\.venv312\Scripts\python.exe run.py doctor --config .\config.local.json
.\.venv312\Scripts\python.exe run.py run --config .\config.local.json `
  --images 'D:\采集\人物01\照片' --output 'D:\采集\人物01\core01'
```

Hero 后端：

```powershell
.\.venv312\Scripts\python.exe run.py run --config .\config.hero.windows.local.json `
  --images 'D:\采集\人物01\照片' --output 'D:\采集\人物01\hero01'
```

只做到掩码检查：

```powershell
.\.venv312\Scripts\python.exe run.py run --config .\config.local.json --images '...' --output '...' --until masks
# 检查 01_prepare/input_contact_sheet.jpg 与 02_masks/mask_contact_sheet.jpg
.\.venv312\Scripts\python.exe run.py run --config .\config.local.json --output '...' --resume
```

### 1.5 与历史主线的差异

| 维度 | 核心方案（师兄 v1.2.0） | 历史方案（2026-11-13 0018 基线） |
|---|---|---|
| 尺度 | SfM 任意单位，明确不做物理标定 | 按身高 1.80 m 归一化 |
| 网格后处理 | 保留泊松全部面，只标记支撑不足；不补洞、不裁剪 | 5 mm 支撑距离裁剪、耳切补洞、轮廓平滑 |
| 贴图 | 逐面投影、每视角独立材质，无曝光/颜色场校正、无图集 | 接缝上限 ±0.05、高光压缩 0.82 |
| 证据链 | 阶段哈希、逐点/逐面来源、失败即停、ZIP 清单 | 以 0008/0018 的注册率、三角形数、边界环、二面角、支撑距离为基准 |
| 分辨率/资源 | 输入 2000、MVS 1280、2 线程、4 GB 预算 | 2000–3200 px PatchMatch、约 1.6 M 面 |

结论：**后续改进在 `core_pipeline/` 上做**；历史脚本只在需要对照指标或迁移某个后处理算子时参考，不反向修改主流程。

---

## 二、历史方案（2026-11-13 22:13 基线，已归档）

> 以下路径和命令记录了当时的复现方式。旧源码、脚本、实验配置和回滚快照已移入回收站，评测结果和方案文档仍可查阅。

### 为什么是 22:13

2026-11-13 22:13 是 `deliverables/0018/textured` 下 211 张贴图最后落盘的时刻，也就是 0018 基线交付完成的时刻。此后引入的反投影投票、表面先验、Taubin 平滑、同心环补洞、去背景输入等改动，均不进入当前主线。

### 2026-11-16 回滚记录

当时按流水线定义恢复，并记录了对应的源码状态。

- 该路线所用脚本自 2026-11-13 起没有改动（可用文件修改时间核验）
- 唯一例外是 scripts/fill_holes_earcut.py 在 11-15 增加了 `--max-perimeter-mm` 与 `--patch-smooth` 两个开关，默认关闭、行为不变
- 当时的脚本与源码快照路径为 `archive/pipeline_2026-11-16/`。

### 历史流水线

SfM（锁定内参）→ 去畸变 → PatchMatch（2000 px）→ 掩码立体融合（min_num_pixels 2）→ 规范化（按 1.80 m 定尺度）→ 泊松 depth 10 → 支撑距离裁剪 5 mm → 耳切补洞（环平滑 25 次）→ 轮廓平滑 3 次 λ0.15 → 多视图贴图（接缝上限 ±0.05、高光压缩 0.82）

### 历史文件

| 路径 | 说明 |
|---|---|
| configs/scheme_2026-11-13.json | 阶段与参数定义 |
| scripts/run_scheme_1113.sh | 一键复现脚本 |
| archive/pipeline_2026-11-16/ | 回滚前的快照 |
| [`archive/docs/重建方案-回滚至2026-11-13.pdf`](archive/docs/重建方案-回滚至2026-11-13.pdf) | 方案说明（3 页） |

### 该版本的基准指标

| 主体 | 注册 | 三角形 | 边界环 | 二面角 | 支撑距离 | 贴图 |
|---|---:|---:|---:|---:|---:|---:|
| 0008（0000 主体） | 161 / 163 | 1,616,096 | 0 | 3.12° | 0.444 mm | 161 |
| 0018（基线） | 211 / 216 | 1,645,367 | 32 | 5.45° | 0.542 mm | 211 |

### 历史方案登记

| 方案 | 采集 | 重建 | 定义文件 |
|---|---|---|---|
| 方案1 | 6 环 × 36 方位，216 视图 | 融合 + 扇形修复 + UV 迁移 | `configs/scheme_1.json` |
| 方案2 | 6 环 × 18 方位 + 1 环全身螺旋，126 视图 | 与方案1 相同 | `configs/scheme_2.json` |
| 方案3 | 6 环 × 18 方位 + 3 环全身螺旋（±8°），162 视图 | 与方案1 相同 | `configs/scheme_3.json` |
| 方案4 | 与方案3 相同（162 视图） | 取消耳切补洞与扇形修复，保留真实边界 | `configs/scheme_4.json` |
| 方案5 | 6 环 × 24 方位 + 2 环全身螺旋（±8°），192 视图 | 与方案1 相同 | `configs/scheme_5.json` |
| 方案6 | 6 环 × 36 方位 + 2 环全身螺旋（18），252 视图 | 与方案1 相同 | `configs/scheme_6.json` |
