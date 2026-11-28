# demo_3_MVSA

MVSA（MVSAnywhere Hero）在 THuman2.1 原生 1K 合成视图上的人体域微调。严格复用 [demo_2_Cas](../demo_2_Cas/README.md) 的 441／56／56 扫描划分，从官方 Hero 权重重新训练。独立测试集整体深度 AbsRel 降低 **76.22%**，全部 56 个测试扫描的整体、轮廓及内部 AbsRel 均改善。

![官方 Hero 与微调 MVSA 的独立测试对比](figures/test_comparison.png)

## 独立测试结果

先在每个扫描内汇总全部视角的有效前景像素，再对 56 个扫描等权平均。轮廓为前景内侧 5 像素欧氏距离带，内部为其余有效前景。

| 指标 | 官方 Hero | 微调 MVSA | 误差相对下降 |
| --- | ---: | ---: | ---: |
| 整体 AbsRel | 0.013081380 | 0.003111185 | 76.22% |
| 轮廓 AbsRel | 0.014303252 | 0.004828441 | 66.24% |
| 内部 AbsRel | 0.012926966 | 0.002874775 | 77.76% |

前景相对误差不超过 1% 的比例由 **52.04%** 提升至 **96.08%**；两组前景深度有效率均为 100%。这些结果衡量已标定合成视图的相机 Z 深度，本次没有执行测试集网格或真实照片质量评估。

- [完整测试结果](test/result.json)、[测试摘要](test/summary.json)、[逐扫描 CSV](test/by_scan.csv)、[文本报告](test/report.txt)。
- [验证结果](training/result.json)、[正式训练验证历史](training/full_history.json)、[A/B 候选选择](training/pilot_selection.json)。
- [训练清单](training/manifest.json)、[冻结测试协议](test/frozen_manifest.json)、[实际训练配置](training/configuration.json)。

验证集的整体、轮廓和内部 AbsRel 分别为 0.002911302、0.004628596、0.002671700。A/B 预实验选择 B；正式阶段完成 2 个 epoch、3,970 次更新，未触发早停，最终选中第 3,970 次更新的检查点。另有 A/B 各 200 次预实验更新。

## 数据与输入

| 集合 | 扫描数 | 参考视角数 | 清单 |
| --- | ---: | ---: | --- |
| 训练 | 441 | 15,876 | [train.json](splits/train.json) |
| 验证 | 56 | 2,016 | [validation.json](splits/validation.json) |
| 测试 | 56 | 2,016 | [test.json](splits/test.json) |

仅使用 `0000–0552`。同一扫描的全部图像、掩码、深度和派生数据属于同一集合；历史留出 `0000、0013、0018` 归入验证集。`0553` 及之后的扫描、part3、PoinTr-PM 权重及补全产物均未使用。隔离单位是扫描编号，原始包没有提供真实人物身份映射。

输入为宽 768 × 高 1024，每个扫描 36 个视角，俯仰角 `−25°、0°、25°`，每层 12 个方位；每个参考视角采用 `capture.json` 中相同的 4 张固定源图。RGB 使用 Hero 的 ImageNet 归一化。监督为人物掩码内、有限且为正的相机 Z 深度，单位沿用人物扫描高度。

训练、验证和测试均使用各 capture 声明的固定深度范围，当前渲染范围为 `[1.20, 2.50]`；不使用自动范围细化或轮廓范围推理。深度假设保留 Hero 的 64 个对数采样深度平面，matching scale 为 0.25。Hero 使用半像素中心，内参不做 CasDiffMVS 的主点减 0.5 转换。

[输入校验清单](input_capture_checksums.json)包含原实验 553 个扫描的 capture 元数据哈希。测试仅在权重导出及验证完成后执行，未用于训练、选择权重或调参。已有 550 个扫描上微调过的 Hero 权重没有用于本实验。

## 训练设置

上游固定为 [nianticlabs/mvsanywhere 的 5bd49bb 提交](https://github.com/nianticlabs/mvsanywhere/tree/5bd49bba0992aa56060e1aa3bb40b2150b04726f)。官方初始权重 SHA-256 为 `00878bab903b1d384cd6bb9ea092e247a9036d429cb8bcc3d6dcbb81f67e556d`。

仅微调深度解码器，共 11,167,172 个参数；参考图编码器、匹配编码器、代价体及天空分支冻结，BatchNorm 运行统计量固定。实际 batch 为 2，梯度累积 4 次，有效 batch 为 8；保留 epoch 尾批。AdamW 学习率 `5e-6`、weight decay `1e-4`、梯度范数裁剪 1.0，使用 FP32＋TF32，随机种子为 `20261128`。

基础损失为四尺度 log 深度 L1（权重 `1、1/2、1/4、1/8`）＋多尺度梯度 L1／6＋法向余弦误差 × 0.1。B 将四尺度深度项的前景内侧 5 像素轮廓带权重设为 2，并按权重总和归一化。为固定特征路径，训练和评估均使用上游 `phase='test'`、关闭特征翻转，训练时仍正常启用 autograd。B 的梯度和法向项沿用 A。

1. 在原生 1K 上进行前向、反向和实际参数更新探测。batch 2 通过，峰值预留显存 4,572 MiB；探测后的权重丢弃。
2. 完整评估官方权重。A/B 各从官方初始化训练 200 次更新，每 50 次更新在固定的 36 个验证参考视角上监控；候选再接受全部 56 个验证扫描的完整检查。
3. 从较优的合格候选继续正式训练，最多 2 个 epoch。前 100 次更新 warm-up，再余弦衰减至初始学习率的 10%。每 250 次及最后一次更新做完整验证；连续 4 次不改善触发早停。
4. 仅在轮廓 AbsRel 改善、整体和内部 AbsRel 相对官方基线恶化不超过 2% 时保存合格最佳权重。比较 pilot 与正式阶段候选，导出完整推理状态，并验证严格回读后的预测一致性。

[控制台记录](training/console.txt)、[1K 探测](training/probe.json)和[正式阶段完成记录](training/completed.json)保留原始执行结果。训练结果文件中的 `test_evaluated=false` 是训练导出当时的状态；其后完成的独立测试记录在 `test/result.json`。

## 代码与复现

- [`train_mvsa_thuman.py`](../../core_pipeline/experiments/train_mvsa_thuman.py)：数据校验、原生 1K 探测、A/B 训练、断点恢复、权重选择和导出。
- [`evaluate_mvsa_thuman.py`](../../core_pipeline/experiments/evaluate_mvsa_thuman.py)：冻结后的官方／微调权重独立测试与原始深度预测保存。
- [`summarize_mvsa_test.py`](../../core_pipeline/experiments/summarize_mvsa_test.py)：核对冻结源码、划分及指标，重建摘要、逐扫描 CSV 和 PNG／SVG。
- `train_hero_thuman.py`、`train_casdiffmvs_thuman.py`、`hero.py`：共用的模型加载、损失、数据协议和采样实现；原始字节哈希锁定在训练清单中。
- `create_casdiffmvs_split.py`、`render_thuman.py`、`render_thuman_raster.py`：共用划分重建与确定性输入渲染。

实际运行环境为 Python 3.12.3、PyTorch 2.8.0+cu128，GPU 报告为 RTX 4080 SUPER、32 GB。[环境说明](environment.json)与 [pip freeze 快照](requirements-tested.txt)保留实测依赖。freeze 包含继承的 Conda 本地构建路径，用于审计；它不是可直接跨机安装的依赖锁。训练关键依赖版本还包括 lightning 2.5.6、timm 1.0.22、antialiased-cnns 0.3、kornia 0.6.7、moviepy 1.0.3、loguru 0.7.2、OpenCV headless 4.11.0.86、einops 0.8.1。

克隆仓库并准备匹配环境后，在仓库根目录验证归档与重绘图表：

```bash
python core_pipeline/experiments/summarize_mvsa_test.py \
  --release results/demo_3_MVSA --output outputs/demo_3_MVSA_report
```

新训练使用独立工作目录，保留原始数据授权并自行准备官方模型资产。目录结构如下；`capture_receipt.json` 是本目录 `input_capture_checksums.json` 的副本，`splits/` 复制本目录三份划分，`experiment.json` 复制 [config.example.json](config.example.json)。

```text
work/
  assets/{official_source_5bd49bb.zip,mvsanywhere_hero.ckpt,dinov2_2302b6bf.zip}
  experiment.json
  capture_receipt.json
  splits/{train,validation,test}.json
  captures/<train-or-val-scan>/{capture.json,images/,masks/,gt_depth/}
  test_56/captures/<test-scan>/{capture.json,images/,masks/,gt_depth/}
  runs/
```

在 `work/` 内执行，`REPO` 改为本仓库的绝对路径：

```bash
python "$REPO/core_pipeline/experiments/train_mvsa_thuman.py" \
  --captures captures --splits splits --capture-receipt capture_receipt.json \
  --config experiment.json --output runs --probe
python "$REPO/core_pipeline/experiments/train_mvsa_thuman.py" \
  --captures captures --splits splits --capture-receipt capture_receipt.json \
  --config experiment.json --output runs
python "$REPO/core_pipeline/experiments/evaluate_mvsa_thuman.py" \
  --captures test_56/captures --splits splits --capture-receipt capture_receipt.json \
  --config experiment.json --run runs --output test_56/results
```

同一目录续训会检查 probe、实验清单和源码哈希。更换源码、输入、划分或配置应建立新实验。独立测试还会锁定最终权重、训练清单和评估实现；发布权重单独使用时，需同时保留匹配的 `training/result.json` 与 `training/manifest.json` 等记录，并保持实验的相对路径。

## 发布附件

[demo_3_MVSA Release](https://github.com/lvhongyi889/3d-human-reconstruction/releases/tag/demo_3_MVSA)提供：

- `demo_3_MVSA_results.zip`：本目录的实验记录、划分、指标、图表及报告快照。
- `SHA256SUMS.txt`：发布附件校验。

完整权重 `mvsa_thuman_1k_best.ckpt` 保留在实验环境，812,858,056 字节；SHA-256 为 `380af2002da227e52496a00b2f0690d3560cc95d3bc2315d9c3440cbfe9d11f6`，格式见 [checkpoint.json](checkpoint.json)。[锁定版本上游许可证](https://github.com/nianticlabs/mvsanywhere/blob/5bd49bba0992aa56060e1aa3bb40b2150b04726f/LICENSE)第 3.1 条将软件再分发限定为源码形式且仅限原仓库，因此本次不公开再分发官方源码或完整派生权重；本仓库保留本项目编写的适配／训练／评估脚本及实验结果。

附件清单见 [release_assets.json](release_assets.json)，归档文件校验见 [artifact_checksums.json](artifact_checksums.json)。GitHub 自动生成的 Source code 压缩包包含标签对应的本仓库源码。原始扫描、输入图像、GT、依赖环境、登录信息及两组原始逐视角深度预测不放入 Git；原始预测以无损压缩的 float32 相机 Z 深度保存在实验服务器。

本实验使用 Sergio Izquierdo 等人的 *MVSAnywhere: Zero Shot Multi-View Stereo*（CVPR 2025），作者及论文链接见[官方项目](https://nianticlabs.github.io/mvsanywhere/)。官方代码和模型的非商业研究许可继续适用。
