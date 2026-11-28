# demo_2_Cas

CasDiffMVS 在 THuman2.1 原生 1K 合成视图上的人体域微调与独立测试。固定 441 个扫描训练、56 个扫描验证、56 个扫描测试；测试集整体深度 AbsRel 相对官方预训练权重下降 **18.37%**，全部 56 个测试扫描的整体、轮廓和内部 AbsRel 均改善。

![56 个测试扫描的官方与微调权重对比](figures/test_comparison.png)

## 结果

主要指标先按扫描统计，再对扫描等权平均。轮廓为前景内侧 5 像素欧氏距离带，内部为其余有效前景。

| 独立测试指标 | 官方权重 | 微调权重 | 误差相对下降 |
| --- | ---: | ---: | ---: |
| 整体 AbsRel | 0.001634805 | 0.001334554 | 18.37% |
| 轮廓 AbsRel | 0.004077204 | 0.003538053 | 13.22% |
| 内部 AbsRel | 0.001299888 | 0.001032933 | 20.54% |

前景相对深度误差不超过 1% 的比例由 97.43% 提升至 98.07%；两组前景深度有效率均为 100%。验证集整体、轮廓、内部 AbsRel 分别相对下降 16.60%、13.44%、18.10%。

- [完整测试结果与逐视角指标](test/result.json)、[逐扫描报告](test/report.txt)、[测试摘要](test/summary.json)。
- [验证结果](training/result.json)、[全量训练验证历史](training/full_history.json)、[A/B 实验选择](training/pilot_selection.json)。
- [训练清单](training/manifest.json)、[测试协议](test/manifest.json)、[实测环境](environment.json)。

本结果衡量已标定合成视图的相机 Z 深度，未进行本测试集的网格或真实照片评估。隔离单位是扫描编号；原始包未提供真实人物身份映射。额外的 MAE、RMSE、P95 是逐视角统计量的扫描均值，其中平均 P95 不等于全部像素的合并分位数。

## 数据与输入

| 集合 | 扫描数 | 参考视角数 | 清单 |
| --- | ---: | ---: | --- |
| 训练 | 441 | 15,876 | [train.json](splits/train.json) |
| 验证 | 56 | 2,016 | [validation.json](splits/validation.json) |
| 测试 | 56 | 2,016 | [test.json](splits/test.json) |

仅使用 `0000–0552` 的完整扫描。`0553` 及之后的扫描、part3 和所有 PoinTr-PM 权重、补全结果、伪标签均排除。原历史留出 `0000、0013、0018` 归入验证集。

输入宽高为 **768×1024**，每个扫描 36 个视角，俯仰角 `−25°、0°、25°`，每层 12 个方位，每个参考视角固定 4 张源图。同一扫描的全部视角、掩码、深度和派生数据属于同一集合。深度与相机平移采用身高归一化单位；网络使用相机 Z 深度，逐尺度内参及半像素转换沿用原适配。

测试仅在选定权重后执行，两份权重使用相同的逐视角扩散噪声种子，没有使用测试集选权重或调参。图像、纹理和 GT 深度来自原始扫描的确定性渲染。[输入元数据校验](input_capture_checksums.json)包含 553 个扫描的原实验 capture 哈希。

## 训练设置

上游固定为 [cvg/diffmvs 的 cd10d5c 提交](https://github.com/cvg/diffmvs/tree/cd10d5c282a9cabd45a2f64598cd2b990b408d35)，从官方 BlendedMVG 预训练权重开始。初始权重 SHA-256 为 `ffb694f960ebf05d221adb7cfee6b483bdb322bcd6b9598ad48c6776d1243fdf`。

单次 batch 为 2，梯度累积 4 次，有效 batch 为 8；epoch 尾批保留全部样本。使用 FP32 与 TF32、AdamW、weight decay `1e-4`、梯度范数裁剪 2，固定 BatchNorm 预训练统计量。

1. A/B 两组各更新 200 次，冻结特征编码器，其余模块学习率 `1e-5`。A 保留官方多阶段逆深度与置信度损失；B 仅将最终输出的轮廓带损失权重设为 2。
2. 先使用固定验证子集监控候选，再在全部 56 个验证扫描上筛选。选中 A。
3. 解冻编码器并训练 2 个完整 epoch，共 3,970 次更新。编码器学习率 `2e-6`，其余模块 `1e-5`，预热 100 次更新后余弦衰减到初始值的 10%。每 250 次更新及末次更新做全量验证，连续 4 次无改善触发早停。
4. 以轮廓误差改善、内部及整体 AbsRel 恶化不超过官方基线 2% 为保护条件，比较扩展训练与合格 pilot。最终导出全量阶段最佳权重，并严格回读。

[训练配置](training/configuration.json)、[控制台记录](training/console.txt)和[1K 反向试跑](training/probe.json)保留实际执行记录。官方损失中的对数不确定性项可能使总损失为负，因此同时记录最终逆深度 L1 和验证指标。

## 代码与复现

代码位于仓库 `core_pipeline/experiments/`：

- `train_casdiffmvs_thuman.py`：数据校验、1K 试跑、A/B 微调、断点恢复和权重导出。
- `evaluate_casdiffmvs_test.py`：冻结权重后的独立测试，保存原始预测及逐扫描、逐视角指标。
- `create_casdiffmvs_split.py`：逐字节重建本实验数据划分。
- `summarize_casdiffmvs_test.py`：验证归档数据并生成报告、PNG 和 SVG。
- `render_thuman_raster.py` 与 `render_thuman.py`：原始扫描的 RGB、掩码、相机和相机 Z 深度渲染。

训练与评估在 Python 3.12.3、PyTorch 2.8.0+cu128 环境执行，依赖见 [requirements-tested.txt](requirements-tested.txt)。渲染另需 Numba，图表另需 Matplotlib。源码与原始分割文件的字节哈希由执行记录锁定；分割 JSON 在 Git 中禁用换行转换。

先准备一个新的实验工作目录，放入上游源码、官方初始权重、原实验输入及以下文件布局。原始数据需按已有授权自行准备。

```text
work/
  train_casdiffmvs_thuman.py
  evaluate_casdiffmvs_test.py
  upstream/models/                    # 固定上游提交的 models
  assets/casdiffmvs_blendmvg.ckpt       # 官方初始权重
  splits/{train,validation,test}.json
  capture_receipt.json                # input_capture_checksums.json 的副本
  captures/<train-or-val-scan>/       # capture.json, images, masks, gt_depth
  runs/
  test_56/captures/<test-scan>/        # 测试输入单独存放
  test_56/frozen_manifest.json         # test/frozen_manifest.json 的副本
```

在仓库根目录可核对划分并重绘报告：

```bash
python core_pipeline/experiments/create_casdiffmvs_split.py --output /tmp/casdiffmvs_splits
python core_pipeline/experiments/summarize_casdiffmvs_test.py \
  --release results/demo_2_Cas --output outputs/demo_2_Cas_report
```

在 `work` 内执行训练：

```bash
python train_casdiffmvs_thuman.py --captures captures --splits splits \
  --capture-receipt capture_receipt.json --upstream upstream \
  --checkpoint assets/casdiffmvs_blendmvg.ckpt --output runs --probe
python train_casdiffmvs_thuman.py --captures captures --splits splits \
  --capture-receipt capture_receipt.json --upstream upstream \
  --checkpoint assets/casdiffmvs_blendmvg.ckpt --output runs
```

独立测试使用固定的发布权重。将 `demo_2_Cas_best.ckpt` 复制为 `runs/casdiffmvs_thuman_1k_best.ckpt`，保留上面的文件布局，然后执行：

```bash
python evaluate_casdiffmvs_test.py --root "$PWD"
```

测试脚本锁定发布权重、原训练实现和 split 的 SHA-256。更换数据、重新渲染或换行差异造成 capture 哈希变化时，应建立新实验及输入清单，不能直接覆盖这份原实验记录。

## 发布附件

[demo_2_Cas Release](https://github.com/lvhongyi889/3d-human-reconstruction/releases/tag/demo_2_Cas)提供：

- `demo_2_Cas_best.ckpt`：最佳权重，SHA-256 为 `b0f25ecfe1334d7876c280af9086ee2b9b08ae739f88e83e7a9e58f0fe2a0c12`。
- `demo_2_Cas_results.zip`：本目录的指标、日志、划分、报告和图表快照。
- `SHA256SUMS.txt`：发布附件校验。

GitHub 自动生成的 Source code 压缩包包含该标签的完整源码。权重格式及校验见 [checkpoint.json](checkpoint.json)。约 12 GiB 的原始预测深度保留在实验服务器，未放入 Git；训练所用原始数据、依赖环境和登录信息也不包含在发布包中。
