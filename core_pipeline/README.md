# 真人静态环绕重建流程（Windows）

图像／视频 → 人像掩码 → COLMAP 估计相机 → 去畸变 → MVS 深度与融合 → 前景／多视图检查 → Screened Poisson → 原图多视角贴图 → 预览与 ZIP。

这是可换人物、可换输入目录的独立代码包。照片／视频重建路径不加载真值网格、GT 相机或数据集坐标，不做 ICP 对齐；已有点云入口则如实记录相机由调用者提供。配置中的绝对路径仅是本机工具位置和用户输入位置。没有新真人数据随包提供；软件冒烟测试与真实人物质量验收应分开看，实际测试结果见 `VALIDATION.md`。

### 1.2.0 MVSAnywhere Hero 深度后端

Hero 使用 Niantic 作者发布的源码和 Hero 权重。相机由 COLMAP 从照片估计，也可以复用已去畸变的 COLMAP 工作区。每张参考图用 4 张源图。照片入口从共享稀疏轨迹选择源图，已标定入口也支持传入固定源图表。默认最长边为 768，短边按输入中位宽高比取整到 16 的倍数，逐图按实际缩放调整内参。

输出 `04_dense/hero_raw` 保留逐图原始深度、相机、源图列表及权重校验记录。融合使用掩码内的 Hero 深度及由深度计算的相机坐标系法向。输出 `04_dense/points.ply` 是经过原有多视图深度和 RGB 检查的彩色点云，后续沿用泊松与原图贴图。默认配置仍选择 COLMAP PatchMatch。

静态人体的环绕采集可以把 `mvs.hero.depth_range_mode` 设置为 `silhouette_hull`。Hero 用去畸变后的掩码和相机估计每张图的相机 Z 深度范围，并在 `hero_raw/report.json` 记录范围及来源。轮廓无法提供可靠范围的视图使用自动范围。`mvs.hero.refinement_steps` 可设为 `0` 或 `1`，用于自动范围推理和回退，默认 `1`。

本机照片入口，视频可把 `--images` 改成 `--video`。

```powershell
.\Run.ps1 run --config .\config.hero.local.json --images 'D:\采集\人物01\照片' --output 'D:\采集\人物01\Hero01' --until dense
```

服务器照片入口使用随照片对应的前景掩码。PyCOLMAP 在 CPU 上估计相机并融合，Hero 在配置绑定的 GPU 上推理。

```bash
cd /root/shared-nvme/VideoHuman_20261008/reconstruction_pipeline
bash run_server.sh run --config config.hero.server.json --images /path/photos --masks /path/masks --output /path/hero01 --until dense
```

已有去畸变影像时，两个平台都可以对同一入口传入 `--calibrated-workspace` 和 `--calibrated-masks`。工作区包含 `images/` 与 `sparse/`，后者保存 COLMAP 二进制模型。掩码名为原工作区图像名追加 `.png`，尺寸与去畸变图像一致。需要复现固定对照时，可用 `--calibrated-sources` 指定一个 JSON 对象，每个参考图名对应 4 个不同的源图名。

`--until dense` 输出点云，`--until mesh` 继续输出泊松网格。服务器配置可继续到 `delivery`，使用通过深度检查的原图贴图，未知面保留灰色。需要 Blender 预览或网格可见性回退时，在配置中填写 `tools.blender`，并按需求设置 `texture.visibility_fallback`。升级后使用新输出目录。跨机器使用时按配置设置 Hero 的 Python、权重、源码 ZIP、Torch Hub 缓存和实际 GPU。

Hero 按原作者非商业许可用于研究。详见 [Niantic MVSAnywhere](https://github.com/nianticlabs/mvsanywhere/tree/5bd49bba0992aa56060e1aa3bb40b2150b04726f)。

### 1.1.0 白点修复更新

默认增加融合点云的多视图颜色复核：至少3张满足前景和深度条件的图像参与，优先使用朝向合适的图像；仅当 RGB 中位绝对偏差不超过20、原颜色与中位数的最大通道差超过30时修正 RGB。保留点的坐标与法向不改变，几何筛选后的点云才送入泊松。颜色偏白本身不是删除条件。点云支持检查增加默认3像素的掩码内侧距离。

均匀背景细化为**显式开启**选项，默认关闭。它检查每张图的边缘是否均匀，再从预测掩码中排除与边缘背景颜色接近的像素。在准备掩码和去畸变掩码时都执行检查，修正后的掩码同时用于 SfM、点云筛选和贴图。非均匀背景或边缘被人物占据时停止，不自动搜索阈值；同色白衣与白背景不可仅凭颜色区分，不应使用此模式。

复制 `config.uniform_background.example.json`，修改输入和输出目录后运行：

```powershell
.\Run.ps1 run --config '.\config.uniform_background.example.json'
```

配置中对应设置为：

```json
"masks": {"uniform_background": {"enabled": true, "border_pixels": 8, "color_tolerance": 12, "max_border_deviation": 3}}
```

0013的本机缓存复现配置为 `config.0013_cached_fix.json`，复用旧点云、88张去畸变RGB、预测掩码、估计相机和深度，不重新执行 SfM/MVS。它使用独立新输出目录：

```powershell
.\Run.ps1 run --config '.\config.0013_cached_fix.json'
```

源码升级后不要对旧1.0.0输出直接 `--resume`；旧源码哈希与配置不一致会被拒绝。旧源码快照在本机 `G:\VideoHuman_Local\reconstruction_pipeline_backups\v1_before_whitepoint_fix_20261112`，旧发布ZIP仍保留。

## 1. 本机快速开始

本机工具位置已写入 `config.windows.json`。代码复用现有 COLMAP、PoissonRecon、Blender，不复制大型二进制，不修改旧 VideoHuman 产物。

在 PowerShell 中执行：

```powershell
Set-Location 'G:\VideoHuman_Local\reconstruction_pipeline'
.\Install.ps1
.\Run.ps1 doctor
.\Run.ps1 run --images 'D:\采集\人物01\照片' --output 'D:\采集\人物01\重建01'
```

如果不使用 PowerShell 启动脚本，可直接运行 Python：

```powershell
& '..\runtime_windows\python.exe' -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements-lock.windows-py312.txt
& '.\.venv\Scripts\python.exe' run.py doctor
& '.\.venv\Scripts\python.exe' run.py run --images 'D:\采集\人物01\照片' --output 'D:\采集\人物01\重建01'
```

视频入口：

```powershell
.\Run.ps1 run --video 'D:\采集\人物01\环绕.mp4' --output 'D:\采集\人物01\视频重建01'
```

首次使用默认的人像分割模型会下载 rembg 的公开权重到本代码目录 `models/`，分割在本机 CPU 执行；照片不会发送给云分割 API。后续可以复用缓存。`doctor` 不下载权重。

换电脑时：安装 Python 3.12；按 `config.example.json` 修改三个工具路径，然后用 `--config` 指定配置文件。Blender 需 4.x 且有 `wm.obj_import`，COLMAP 需 CUDA 版，PoissonRecon 需支持 `--maxMemory`。脚本在调用 SIFT 时探测 COLMAP 的新旧参数名，不能据此保证所有未来版本兼容。

## 2. 怎么采集

- 人物基本静止，相机绕人物移动。避免转头、说话、手部动作和明显衣物摆动。当前流程按同一个静态表面求解，不是动态人体重建。
- 固定镜头、焦段、画幅，尽量锁定曝光／白平衡／对焦；避免超广角、数字变焦切换和美颜。
- 环绕视角需有连续重叠，覆盖前后、两侧、头顶和较低视角；让脸、手、鞋在相应照片中足够清晰。
- 使用柔和稳定的光线；避免运动模糊、镜面高光和大面积纯色无纹理表面。不要只拍一圈水平正脸高度后假定上下区域已覆盖。
- 首次可用约 60–120 张清晰照片做试验。默认输入最多 180 张；视频默认目标 1.5 帧／秒，长视频会增大间隔覆盖整个片段。上限和帧率均可配置。
- 照片递归读取 JPG/JPEG/PNG/TIF/BMP/WebP；HEIC 等格式请先转换。EXIF 方向在准备阶段落实到像素，不修改原图。

自动掩码不能保证发丝、手指、黑衣和阴影处正确。建议先生成检查图：

```powershell
.\Run.ps1 run --images 'D:\采集\人物01\照片' --output 'D:\采集\人物01\试验01' --until masks
# 检查 01_prepare/input_contact_sheet.jpg 和 02_masks/mask_contact_sheet.jpg
.\Run.ps1 run --images 'D:\采集\人物01\照片' --output 'D:\采集\人物01\试验01' --resume
```

需要手动修掩码时：把生成的 `02_masks/sfm/` 复制到独立目录后编辑，把新配置 `masks.mode` 改为 `provided`、`masks.directory` 指向该目录，并指定一个新输出目录。外部掩码也可按原照片名加 `.png` 提供，例如 `IMG_001.jpg.png`；白色是人物，黑色是背景。尺寸和显示方向需与原照片一致。提供 `frame_00000.png.png` 这类准备阶段命名时，也支持准备后的尺寸。`mode=none` 仅适合明确不需要人物前景分离的试验，会在报告中注明。

## 3. 每一步做什么

| 阶段 | 产物与检查 |
|---|---|
| `01_prepare` | 统一 RGB、EXIF 方向、缩放或视频抽帧，保存原文件／时间戳对应与输入缩略图 |
| `02_masks` | CPU 人像分割或读取外部掩码；可选均匀背景细化；保存面积统计、前景检查图和权重哈希 |
| `03_sfm` | 前景 SIFT、匹配、增量相机估计；保留所有模型分量，默认最大分量需注册至少 12 图且占输入 70% |
| `04_dense` | 同步去畸变；可选背景细化；MVS 与融合；逐点前景／深度支持和稳健RGB复核；保留原点云及排除点 |
| `04_existing` | 已有点云模式的输入复核；可选背景细化；有深度时复核点支持及RGB，无深度时保留点云并明确记录未校色 |
| `05_mesh` | 一次 CPU Screened Poisson；保留原始输出、来源点云哈希和点到源点距离统计 |
| `06_texture` | 逐面图像选择、两轮标签平滑、灰色未知面、缺深度时的网格可见性回退；独立验证输出坐标／三角面／UV |
| `07_delivery` | 可直接打开的 OBJ＋MTL＋纹理、逐面来源、预览、质量报告、SHA-256 清单和 `model_bundle.zip` |

RGB 和掩码必须同步去畸变。不能把带镜头畸变的原手机照片直接与去畸变相机／深度图混用。纹理来自去畸变 RGB，深度图可能尺寸较小；代码按实际深度网格映射采样，不假设两者分辨率相等。

点云筛选默认要求至少 **3 个不同图像**满足前景和相对深度一致性。这是内部一致性检查，不是独立真值精度。光度／几何 MVS 图会随配置选择一致后缀。融合原点云、被拒绝点和支持计数都保留，失败后不自动降低门槛。

## 4. 参数与本机资源

默认针对本机 4 GB RTX 3050：原图最长边 2000，MVS 最长边 1280，每图自动选择 12 个源视角，几何一致性开启，缓存 1 GB；泊松 depth=10、2 CPU 线程、native 内存预算 2 GB。外层进程总 RSS 上限 4 GB，并保留系统空闲内存。默认单个阶段命令 5 小时、泊松 10 分钟上限；这些是停止预算，不是完成时长承诺。

真实数据的显存峰值没有被合成小场景认证。若失败，先看日志、覆盖和失败原因，再另存配置／新目录做有边界的调整。输出点数、面数或程序返回 0 不代表人物质量通过。

`single_camera=true` 要求输入照片尺寸一致并符合固定镜头假设。尺寸不同会明确报错；不能为了继续执行自动把不同焦距当成同一相机。确有不同相机时可设置 `false`，这会增加估计自由度，需要另行复核。

## 5. 已有点云入口

复制并修改 `config.existing.example.json`：提供带法向 PLY、OpenCV 针孔相机 JSON、对应的去畸变 RGB 和前景掩码。深度目录可选；无深度时只可能得到网格可见性级别的颜色来源。必须由你确认 `same_coordinate_frame=true` 和 `already_undistorted=true`，代码不自动猜坐标、不用真值模型配准。已有相机的来源由调用者负责，报告会注明“用户提供、未审计来源”，不会把任意导入相机自动认证为 RGB 估计相机。

有深度时，已有点云与新照片入口共用 `point_colors.py` 的支持筛选与颜色复核，避免只在一次性脚本中修复。`04_existing/points.ply` 为后续泊松的实际输入，原输入不变。无深度时该文件保持源点云字节一致，`color_report.json` 记录未执行颜色修正。`point_colors.enabled=false` 只关闭RGB修正，不关闭有深度时的前景／支持检查。

`point_support.npz` 保存原输入顺序的支持计数与保留标记，`point_color_provenance.npz` 保存原索引、原RGB、中位颜色、MAD、颜色修改标记与参与视图，`excluded_points.ply` 单独保留排除点。阶段内 `color_report.json`、`background_refinement.json` 与逐点记录也会进入最终交付包。

```powershell
.\Run.ps1 run --config '.\my_existing.json'
```

相机 JSON 是一个列表。每条需有：

```json
{
  "image_id": 1,
  "name": "frame_00000.png",
  "WH": [2000, 1125],
  "K": [[1800, 0, 1000], [0, 1800, 562.5], [0, 0, 1]],
  "cam_from_world": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 3]]
}
```

这是字段示意，不是你数据的标定值。约定 `X_camera = R X_world + t`，相机 x 向右、y 向下、z 向前。掩码文件名为图像名再加 `.png`；深度文件是 COLMAP 格式 `<name>.geometric.bin`（或配置为 photometric），与该相机同一个空间尺度。

## 6. 如何解释结果

- `model/model.obj` 是主模型，MTL 和 textures 必须一起保留。
- `face_provenance.npz` 按**交付 OBJ 的面顺序**保存原泊松面编号、源点距离支持标记、贴图视角和颜色证据等级。
- 等级 1：有效缓存深度、正面方向、图像范围和七个前景采样点检查通过。
- 等级 2：所选视角缓存深度缺失；重建网格第一条射线命中与该面吻合，且七点掩码通过。仅为外观回退，不算独立观测深度。
- 等级 0：没有可靠颜色来源，灰色显示。已有有效深度但明显冲突的视角，不会被“最近深度填洞”放行。
- 默认保留泊松所有面，距离支持不足者单独标记，不通过删面／补色让统计假装通过。该距离支持只比较候选源点，不是 GT。
- 采用逐面投影纹理，没有加入曝光增益／颜色场优化或纹理图集打包。真实照片曝光差、遮挡和相机误差仍可能形成接缝；灰模与彩模分别预览。
- 默认单位仍是 SfM 任意尺度；没有物理毫米标定、独立几何／身份验收、壁厚或可打印性认证。闭合性与局部颜色清晰都不能代替这些检查。

## 7. 续跑和失败

每个阶段先写 `.running` 目录，成功后保存完整文件哈希并变为正式阶段目录。`--resume` 会验证配置、源数据、源码、工具和已完成阶段哈希，只复用一致的完成阶段。

失败会保存 `run_status.json`、日志、资源记录与阶段内 `FAILED.json`，当前执行立即停止。用户再次显式 `--resume` 时，会把中断目录改名为同一输出目录内的 `.failed_时间戳` 再重试该阶段，不覆盖失败产物。修改配置或输入后请使用新输出目录；没有自动参数搜索、自动降低质量门或自动删除数据。

输出目录不能放进输入照片目录中。不能把旧项目目录、原图目录或其他非空目录当作输出目录。

## 8. 软件检查

```powershell
& '.\.venv\Scripts\python.exe' test_pipeline.py
& '.\.venv\Scripts\python.exe' test_pipeline.py --native-smoke existing --output '.\test_runs\existing01'
& '.\.venv\Scripts\python.exe' test_pipeline.py --native-smoke photos --output '.\test_runs\photos01'
```

最后一项使用 20 张解析生成的带纹理球体图片和前景掩码测试 SfM/MVS；测试照片模式不把生成时的相机／几何传入生产流程。已有点云模式则使用已知合成相机检查投影与遮挡接口。两者都不是新真人数据验收。

## 9. 依赖与官方依据

- [COLMAP 官方教程](https://colmap.github.io/tutorial.html)、[掩码和相机说明](https://colmap.github.io/faq.html)、[文件格式](https://colmap.github.io/format.html)
- [PoissonRecon 官方实现](https://github.com/mkazhdan/PoissonRecon)
- [rembg 官方实现与本地 CPU 模型接口](https://github.com/danielgatis/rembg)
- [Blender BVHTree 射线接口](https://docs.blender.org/api/current/mathutils.bvhtree.html)

本包不附带这些软件的二进制或模型权重；它们有各自的许可和环境要求。安装脚本使用实测的 `requirements-lock.windows-py312.txt`，安装到独立 `.venv`，不会要求改动已有 VideoHuman 环境。`requirements.txt` 另保留直接依赖的版本范围，供以后单独评估升级。
