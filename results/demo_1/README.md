# demo_1 · 人体重建实验

使用 THuman2.1 合成图评估多视图人体重建。六后端实验使用 `0013` 的 36 张三层环绕图像，每个参考视角配 4 张源图。三条基线沿用原实验产物，CasDiffMVS、MonoMVSNet 和 DA3 Base 采用 32 GB NVIDIA vGPU 服务器复跑产物。

![0013 六后端点云正背面对比](0013/point_cloud_comparison.png)

| 后端 | 网格 F@0.5% |
| --- | ---: |
| COLMAP PatchMatch | 94.10% |
| MVSAnywhere Hero（轮廓深度范围） | 85.96% |
| PatchmatchNet | 95.69% |
| CasDiffMVS | 97.88% |
| MonoMVSNet | 96.21% |
| Depth Anything 3 Base | 24.74% |

F@0.5% 使用人物扫描高度的 0.5% 作为距离阈值。逐视角深度、网格和耗时见 [服务器与基线汇总](0013/server_summary.json)。本地跑分和网格预览见 [本地汇总](0013/local_summary.json) 与 [本地网格对照](0013/local_mesh_comparison.png)。

## 交付文件

三个 ZIP 可从 [demo_1 Release](https://github.com/lvhongyi889/3d-human-reconstruction/releases/tag/demo_1) 下载，文件大小和 SHA-256 见 [校验清单](release_assets.json)。

| 文件 | 内容 |
| --- | --- |
| `0013_six_backend_geometry.zip` | 六个后端各一套融合点云和 Poisson 网格，共 12 个 PLY。附点云对照图和完整指标。 |
| `1k_dual_textured_meshes.zip` | 双层环绕的 9 套贴图模型。[预览](textures/dual_preview.png) |
| `1k_three_level_textured_meshes.zip` | 三层环绕的 9 套贴图模型。[预览](textures/three_level_preview.png) |

贴图实验覆盖 `0000`、`0013`、`0018` 和三条基线。[贴图交付记录](textures/summary.json)

## 训练与消融记录

- [Hero 轮廓深度范围实验](hero/silhouette_range_summary.json)和 [Hero A/B/C 网格指标](hero/abc_mesh_summary.json)。
- [CasDiffMVS 训练脚本](../../core_pipeline/experiments/train_casdiffmvs_thuman.py)及按人物划分的 [训练](casdiffmvs_split/train.json)、[验证](casdiffmvs_split/validation.json)和 [测试](casdiffmvs_split/test.json)清单。

原始数据集、模型权重、运行环境和逐帧中间产物由实验环境保存。
