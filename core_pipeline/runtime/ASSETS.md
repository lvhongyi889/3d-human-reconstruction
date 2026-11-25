# Hero 资产与运行环境（2026-11-23）

所有文件均由官方地址下载，SHA-256 与 `hero.py` 的 `ASSETS` 一致。

| 资产 | 官方来源 | 本地文件 | SHA-256 |
|---|---|---|---|
| MVSAnywhere 源码 | https://codeload.github.com/nianticlabs/mvsanywhere/zip/5bd49bba0992aa56060e1aa3bb40b2150b04726f | `runtime/assets/official_source_5bd49bb.zip`（146 MB） | `3ec34fbf0e1ae34a1d48cc705073615ef49b3e2ff22f75a8ffd46dac638e8d5f` |
| Hero 权重 | https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/mvsanywhere_hero.ckpt | `runtime/assets/mvsanywhere_hero.ckpt`（2.42 GB） | `00878bab903b1d384cd6bb9ea092e247a9036d429cb8bcc3d6dcbb81f67e556d` |
| DINOv2 ViT-B/14 权重 | https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth | `runtime/hub/checkpoints/dinov2_vitb14_pretrain.pth`（346 MB） | `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73` |
| ResNet18-LPF4 微调权重 | https://antialiased-cnns.s3.us-east-2.amazonaws.com/weights_v0.1/resnet18_lpf4_finetune-8cc58f59.pth | `runtime/hub/checkpoints/resnet18_lpf4_finetune-8cc58f59.pth`（47 MB） | `8cc58f59a3015f2a102d5c06dcdcfc7699af6df198fae8ea8bc2a2226a699ec7` |
| DINOv2 源码缓存 | https://codeload.github.com/facebookresearch/dinov2/zip/2302b6bf46953431b969155307b9bed152754069 | `runtime/assets/dinov2_2302b6bf.zip`（1.1 MB） | `5aad62793ea99f187f1b7377d7bf388ae5e517fe00949705e5e4b72223f62d56` |

## 两个本地适配

1. **源码包哈希**：GitHub 生成的 archive 带一层 `mvsanywhere-<commit>/` 根目录，字节与师兄 2026-11-20 的快照不同（师兄记录为 `07a8d9c5…`）。`hero.py` 已改为识别这层根目录，并把 `ASSETS['source_archive']` 固定为本机下载的 `3ec34fbf…`；提交号仍由目录名核对。
2. **DINOv2 源码版本**：使用 2023-12-01 的提交 `2302b6bf…`，其 `hubconf.py` 只依赖 torch；DINOv2 `main` 分支新增了 Cell-DINO / XRay-DINO / DinoTXT 入口，会引入额外依赖。`hero.py` 新增可选的 `dino_source_archive`，首次运行时解压到 `runtime/hub/facebookresearch_dinov2_main/`，并带路径越界校验。

## 运行环境

- **核心流水线**：`core_pipeline/.venv312`，Python 3.12.10，按 `requirements-lock.windows-py312.txt` 安装，另装 `pycolmap 4.2.1`。`doctor`、10 项单测、7 阶段端到端冒烟均通过。
- **Hero 后端**：直接复用本机 `.venv`（Python 3.11.9，torch 2.5.1+cu121、torchvision 0.20.1+cu121、lightning、timm、kornia、antialiased-cnns），额外依赖放在 `core_pipeline/runtime/deps`（omegaconf、moviepy 1.0.3、pandas、plyfile 等）。配置见 `core_pipeline/config.hero.windows.local.json`。
- **Hero 冒烟**：20 视图合成球体，384 px，20/20 视图完成；每视图 76,352 个有效融合像素，约 0.8 s/视图，CUDA 峰值保留约 998 MiB。产物在 `outputs/core_runs/hero_smoke_20261123/`。生产配置仍为 `max_image_size=768`，4 GB 显存下尚未做全分辨率压力测试。

## 许可

MVSAnywhere 代码与 Hero 权重按 Niantic 的非商业研究许可使用；DINOv2 为 Apache-2.0；antialiased-cnns 见其上游 LICENSE。不要把该权重或产物用于商业用途。
