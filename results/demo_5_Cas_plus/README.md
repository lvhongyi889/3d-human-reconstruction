# demo_5_Cas_plus

CasDiffMVS 在 THuman2.1 随机 36 视角原生 1K 合成图像上的人体域微调。从官方 BlendedMVG 权重初始化，使用 COLMAP 生成的相机 Z 伪深度监督。发布权重选自主训练第 **11,000** 次更新。

## 独立测试结果

| 指标 | 官方权重 | 微调权重 | 误差相对下降 |
| --- | ---: | ---: | ---: |
| 整体 AbsRel | 0.052986 | 0.008068 | 84.77% |
| 轮廓 AbsRel | 0.057571 | 0.010184 | 82.31% |
| 内部 AbsRel | 0.052821 | 0.007974 | 84.90% |

计划测试 89 个独立扫描、3,204 个视角。完成 88 个扫描、3,168 个视角的两权重对比，其中 3,162 个视角有通过筛选的伪深度可评分。扫描 `0078` 因伪深度标签生成失败未评分。两份权重使用同一套输入与伪标签，88 个已评分扫描的三项 AbsRel 均下降。

AbsRel 衡量与冻结 COLMAP 相机 Z 伪深度的一致性，覆盖通过筛选的像素。整体数值按视角、扫描、人物组分层聚合，再对人物组等权平均。两份权重的整体伪深度覆盖率为 55.66%，轮廓覆盖率为 23.14%。这些测试数据衡量对伪标签的拟合，真值深度及网格精度需要独立测量。

- [独立测试原始报告（含逐人物组与逐扫描指标）](test/report.json)
- [最佳权重内嵌验证结果](training/best_validation.json)
- [检查点及来源校验](checkpoint.json)

最佳权重的验证整体、轮廓、内部 AbsRel 分别为 0.001323、0.003371、0.001231，共 2,914 个可评估参考视角。

## 划分与训练输入

| 集合 | 人物组 | 扫描数 | 计划视角 | 清单 |
| --- | ---: | ---: | ---: | --- |
| 训练 | 82 | 630 | 22,680 | [train.json](workflow/splits/train.json) |
| 验证 | 10 | 81 | 2,916 | [validation.json](workflow/splits/validation.json) |
| 测试 | 11 | 89 | 3,204 | [test.json](workflow/splits/test.json) |

初始范围为 103 个人物组、811 个扫描。训练前因 SfM 质量门槛排除 11 个训练扫描，验证和测试保持原划分。保留了全部 811 份原始渲染视角计划和最终训练清单。数据范围排除 part3 和历史 PoinTr-PM 产物。

每个扫描渲染宽 768 × 高 1024 的 36 张 RGB。俯仰角以 +25°、0°、−25° 为基线逐视角浮动 ±10°，三层视角数和方位间隔随机。渲染只提供 RGB。U²-Net 以阈值 160 生成人像掩码，COLMAP SfM 估计相机内外参。原生 1K 的离线 PatchMatch 产生相机 Z 伪深度，结合前景、重投影和多视角深度一致性筛选，合格像素冻结后用于监督。网格真值掩码及深度未参与训练。

## 代码与复现

- [原生 1K RGB 渲染](workflow/render_rgb.py)和[固定视角计划](workflow/render_schedules/)
- [掩码、SfM 和伪深度准备](workflow/prepare_pseudo.py)及[数据修复流程](workflow/rescue_20261205_final/rescue_labels.py)
- [训练入口](workflow/train_pseudo.py)、[服务器训练编排](workflow/run_training_server.py)和[独立测试入口](workflow/evaluate_independent.py)

训练先冻结编码器更新 100 步，再解冻进行正式训练。有效 batch 为 8，优化器为 AdamW，编码器和其他参数的基准学习率分别为 2e-6 和 1e-5，采用 100 步预热与余弦衰减。全量验证以人物组为单位聚合，整体 AbsRel 用于选权重，轮廓与内部指标设有保护条件。实际训练和数据门槛以归档源码为准。冻结的 [training_plan.json](workflow/training_plan.json) 保留了当时的计划字段和校验字节，状态字段反映准备阶段。

依赖包括 Python、CUDA 版 PyTorch、CUDA 版 PyCOLMAP、NumPy、Pillow、OpenCV、einops 和 rembg 的 CPU 推理环境。渲染另需 Numba。CasDiffMVS 上游模型源码和 Apache 2.0 许可随归档提供。官方初始权重和分割权重可从上游取得并核对哈希。分割模型 `u2net_human_seg.onnx` 的 SHA-256 为 `01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c`。[CasDiffMVS 上游项目](https://github.com/cvg/diffmvs/tree/cd10d5c282a9cabd45a2f64598cd2b990b408d35)

重新运行时，在仓库根目录按需渲染 RGB。人物包应按原命名存于 `data/thuman21_model/person_packages/`。

```bash
archive="$PWD/results/demo_5_Cas_plus"
python "$archive/workflow/render_rgb.py" --output /path/to/rendered_rgb
```

把 `workflow/` 内容复制到新的工作目录，将官方初始权重保存为 `official.ckpt`、分割权重保存为 `mask_models/u2net_human_seg.onnx`。为各扫描把 36 张 PNG 和 `render_receipt.json` 放在同一个 ZIP 的根目录，文件命名为 `rgb_inbox/<scan>.zip`。单机可直接运行服务器编排入口。该入口完成准备、训练试跑和正式训练后，可在独立目录启动评估。

```bash
work=/path/to/casdiffmvs_run
python "$work/run_training_server.py"
python "$work/evaluate_independent.py" --root "$work" --work /path/to/test_89
```

独立测试会查验本次训练产生的 `runs/training_complete.json` 与 `runs/dataset_manifest.json`。本次发布从本地资料恢复代码和已保存结果，训练服务器当前无法访问，原始完整训练日志、运行清单和伪标签缓存无法随包归档。最佳验证结果从同一个已校验的发布检查点提取，独立测试结果保留原始 JSON。

## 发布附件

[demo_5_Cas_plus Release](https://github.com/lvhongyi889/3d-human-reconstruction/releases/tag/demo_5_Cas_plus) 提供 `demo_5_Cas_plus_best.ckpt`、`demo_5_Cas_plus_results.zip` 和 `SHA256SUMS.txt`。Git 标签包含训练、数据准备和评估源码。