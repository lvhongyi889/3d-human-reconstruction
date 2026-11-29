# demo_4_MonoMVSNet

MonoMVSNet 在 THuman2.1 原生 1K 合成视图上的人体域微调，复用 CasDiffMVS 的 441／56／56 扫描划分。独立测试集整体深度 AbsRel 相对官方预训练权重下降 **66.07%**，56 个测试扫描的整体、轮廓和内部 AbsRel 均改善。

![独立测试与正式训练验证曲线](figures/training_results.png)

## 独立测试结果

| 指标 | 官方权重 | 微调权重 | 误差相对下降 |
| --- | ---: | ---: | ---: |
| 整体 AbsRel | 0.005981013 | 0.002029330 | 66.07% |
| 轮廓 AbsRel | 0.013926227 | 0.004376739 | 68.57% |
| 内部 AbsRel | 0.004848889 | 0.001709866 | 64.74% |

相对深度误差 ≤1% 的前景像素比例由 89.89% 提升至 96.69%，两份权重的前景深度有效率均为 100%。每份权重评估 56 个扫描、2,016 个参考视角。指标先在每个扫描的全部有效前景像素上汇总，再对扫描等权平均。轮廓取有效前景内侧 5 px 欧氏距离带。评估对象为已标定合成视图的相机 Z 深度，网格和真实照片的质量尚待单独评估。

- [测试汇总](test/result.json)、[逐扫描 CSV](test/by_scan.csv)、[官方逐视角指标](test/official_metrics.json)、[微调逐视角指标](test/fine_tuned_metrics.json)。
- [验证结果](training/result.json)、[完整验证历史](training/full_history.json)、[A/B 筛选](training/pilot_selection.json)。
- [训练清单](training/manifest.json)、[冻结测试协议](test/frozen_manifest.json)、[最佳权重说明](checkpoint.json)。

## 数据与输入

| 集合 | 扫描数 | 参考视角数 | 清单 |
| --- | ---: | ---: | --- |
| 训练 | 441 | 15,876 | [train.json](splits/train.json) |
| 验证 | 56 | 2,016 | [validation.json](splits/validation.json) |
| 测试 | 56 | 2,016 | [test.json](splits/test.json) |

扫描编号为 `0000–0552`，同一扫描的全部视角、掩码、深度和派生数据属于同一集合。历史留出 `0000、0013、0018` 归入验证集。隔离单位为扫描编号，原始包没有提供真实人物身份映射。数据范围沿用 CasDiffMVS 的完整扫描子集，part3 和 PoinTr-PM 产物均排除。

输入为宽 768 × 高 1024，每个扫描有 36 个视角，俯仰角为 −25°、0°、25°，每层 12 个方位。每个参考视角读取 `capture.json` 指定的 4 张固定源图。RGB 分为 `[0,1]` 浮点输入和 `[0,255]` 原始输入。相机与深度使用扫描身高归一化单位，深度范围固定为 `[1.20,2.50]`。保留现有适配的主点减 0.5 转换以及 1/8、1/4、1/2、1 四级投影和最近邻 GT 金字塔。首轮关闭图像增强。

[输入校验清单](input_capture_checksums.json)保留服务器实际使用的原始字节，其 `capture_metadata_sha256` 覆盖全部 553 个扫描，并与 CasDiffMVS 的逐扫描哈希一致。该文件的 `training_scans=550` 和 `held_out` 字段记录早期渲染批次，当前实验划分以本目录三份 `splits/*.json` 及训练清单为准。

## 训练过程

上游固定为 [MonoMVSNet 的 0485818 提交](https://github.com/JianfeiJ/MonoMVSNet/tree/04858189f0f69b9299750a7c5d2fd168c64086e7)，从官方 `bld_best.ckpt` 初始化。单目先验采用 Depth Anything V2 ViT-S，边缘先验采用 TEED。三份资产的 SHA-256 见 [asset_checksums.json](asset_checksums.json)。模型保留四级逆深度采样，候选数为 `8,8,4,4`。

1. 原生 1K 的 batch 2 前向、反向和实际参数更新试跑通过，解冻配置峰值预留显存为 17,008 MiB。试跑核对了交叉熵与官方 `bld_loss` 的数值一致性、冻结和解冻两种配置的反向传播，以及检查点严格回读。试跑权重丢弃。[试跑记录](training/probe.json)
2. 在全部验证扫描上建立官方基线。A/B 各从同一官方权重更新 200 步，冻结多视图特征、单目特征投影和跨视图注意力，其余模块学习率为 `1e-5`。A 使用官方 BlendedMVS 配方的四级交叉熵。B 将最终一级的 5 px 轮廓带权重设为 2，逐样本按权重总和归一化。每 50 步以固定的 36 个验证视角监控，候选再接受全量验证。
3. 两组均通过门槛，B 的轮廓 AbsRel 较低，进入正式微调。正式阶段解冻上述特征和注意力模块，学习率为 `2e-6`，其余可训练模块为 `1e-5`。前 100 步预热，然后余弦衰减到各自初始学习率的 10%。完成 2 个 epoch、3,970 次更新，保留每个 epoch 的尾批。
4. 每 250 步及末步执行全量验证，连续 4 次没有改善触发早停。本次完成全部更新，末步权重为最佳。候选要求轮廓 AbsRel 优于官方基线，整体和内部 AbsRel 各不超过官方基线的 102%。导出后严格加载完整状态，再冻结协议并运行独立测试。

全程冻结 Depth Anything V2 和 TEED，固定 BatchNorm 运行统计量。优化器为 AdamW，weight decay 为 `1e-4`，梯度范数裁剪为 2。单批 2，累积 4 次，有效 batch 为 8，使用 FP32＋TF32，随机种子为 `20261128`。单目相对一致性损失属于上游 DTU 配方，本实验采用官方 BlendedMVS 微调入口对应的损失。

最终验证集的整体、轮廓和内部 AbsRel 分别为 0.001833501、0.004110844 和 0.001517586。[实际配置](training/configuration.json)和[控制台记录](training/console.txt)保留执行细节。控制台起始的一次源文件检查失败来自 Windows 换行设置，修正上游 Git 的换行配置后重新试跑通过。

训练使用 Python 3.12、PyTorch 2.8.0+cu128，GPU 报告为 RTX 4080 SUPER。环境沿用 CasDiffMVS 的服务器 venv，xFormers 未安装。已记录的环境字段见 [environment.json](environment.json)。

## 复现与结果核验

训练、试跑与独立测试入口为 [`train_monomvsnet_thuman.py`](../../core_pipeline/experiments/train_monomvsnet_thuman.py)，数据校验、采样、轮廓带和质量门槛复用 [`train_casdiffmvs_thuman.py`](../../core_pipeline/experiments/train_casdiffmvs_thuman.py)。冻结源码的哈希由训练清单和测试协议记录。

准备 Python 3.12、PyTorch 2.8.0+cu128、torchvision、OpenCV、NumPy、Pillow、einops 和 Matplotlib。在仓库根目录执行以下核验与报告生成命令。

```bash
python core_pipeline/experiments/summarize_monomvsnet_test.py \
  --release results/demo_4_MonoMVSNet --output outputs/demo_4_MonoMVSNet_report
```

新训练在独立工作目录准备 `captures/`、`test_captures/` 和 `upstream/`。每个扫描目录包含 `capture.json`、`images/`、`masks/`、`gt_depth/`，训练与验证扫描放入 `captures/`，测试扫描放入 `test_captures/`。原始数据由使用者按已有授权准备。将官方 `bld_best.ckpt` 放在 `upstream/`，将官方 ViT-S 和 TEED 权重放在 `upstream/pre_trained_weights/`。

```bash
repo="$PWD"
work=/path/to/monomvsnet_experiment
git clone https://github.com/JianfeiJ/MonoMVSNet.git "$work/upstream"
git -C "$work/upstream" checkout 04858189f0f69b9299750a7c5d2fd168c64086e7
archive="$repo/results/demo_4_MonoMVSNet"
entry="$repo/core_pipeline/experiments/train_monomvsnet_thuman.py"
common=(--captures "$work/captures" --splits "$archive/splits"
        --capture-receipt "$archive/input_capture_checksums.json"
        --upstream "$work/upstream" --checkpoint "$work/upstream/bld_best.ckpt"
        --output "$work/runs")
python "$entry" probe "${common[@]}"
python "$entry" train "${common[@]}"
python "$entry" test "${common[@]}" --test-captures "$work/test_captures"
```

同一运行目录续训会核对训练清单，断点包含模型、优化器、更新位置、验证历史和 Torch 随机状态。评估官方权重和微调权重时使用同一输入与逐参考视角种子。发布检查点含完整 `model` 状态、验证指标、训练元数据和选择来源。复用发布权重测试时，保留匹配的 `training/result.json` 与 `training/manifest.json`，按新机器的实际工作目录配置路径。

## 发布附件与来源

[demo_4_MonoMVSNet Release](https://github.com/lvhongyi889/3d-human-reconstruction/releases/tag/demo_4_MonoMVSNet)提供最佳权重、实验记录 ZIP 和 `SHA256SUMS.txt`。权重为 111,069,995 字节，SHA-256 为 `3df3d85e010d042084ba1b7be290c74838b617f179ef81fe09a5f3c8ff576264`。附件信息见 [release_assets.json](release_assets.json)，归档文件校验见 [artifact_checksums.json](artifact_checksums.json)。

Git 保存训练与评估代码、划分、指标、日志、图表和校验记录。原始扫描、纹理、GT、训练依赖环境和登录信息保留在实验环境。4,032 份原始测试预测保留在服务器系统盘，权重、指标和日志在关机前已下载并逐文件校验。[原始交付清单](delivery_manifest.json)

本实验使用 Jianfei Jiang 等人的 *MonoMVSNet*（ICCV 2025）。MonoMVSNet 和 TEED 采用 MIT 许可，Depth Anything V2 Small 采用 Apache-2.0 许可。完整许可与署名随发布包保存在 [licenses/](licenses/)。[MonoMVSNet 官方项目](https://github.com/JianfeiJ/MonoMVSNet) · [Depth Anything V2 模型许可](https://github.com/DepthAnything/Depth-Anything-V2#license) · [TEED 许可](https://github.com/xavysp/TEED/blob/main/LICENSE)
