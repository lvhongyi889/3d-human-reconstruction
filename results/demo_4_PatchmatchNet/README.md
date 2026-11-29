# demo_4_PatchmatchNet

PatchmatchNet 在 THuman2.1 原生 1K 合成视图上的人体域微调。沿用 [demo_2_Cas](../demo_2_Cas/README.md) 的扫描划分、相机、源视角和深度评估协议。独立测试集整体 AbsRel 相对 PatchmatchNet 官方发布的预训练权重下降 **35.92%**，56 个扫描的整体、轮廓和内部 AbsRel 均有改善。

## 独立测试

| 指标 | 官方权重 | 微调权重 | 变化 |
| --- | ---: | ---: | ---: |
| 整体 AbsRel ↓ | 0.4546% | 0.2913% | 下降 35.92% |
| 轮廓 AbsRel ↓ | 0.9651% | 0.5864% | 下降 39.24% |
| 内部 AbsRel ↓ | 0.3842% | 0.2504% | 下降 34.82% |
| 相对误差 ≤1% 的像素比例 ↑ | 92.55% | 95.19% | 增加 2.64 个百分点 |

两份权重各评估 56 个扫描、2,016 个参考视角。每个扫描先在有效像素上计算指标，再对扫描等权平均。轮廓取有效深度前景内侧 5 px。比较使用全分辨率细化深度和相同的逐参考视角随机种子。

- [独立测试汇总](test/result.json)、[逐扫描对比](test/by_scan.csv)、[官方逐视角指标](test/official_metrics.json)、[微调逐视角指标](test/fine_tuned_metrics.json)。
- [冻结测试协议](test/frozen_manifest.json)、[最终训练结果](training/result.json)、[训练日志](training/console.txt)。

## 数据与训练

| 集合 | 扫描数 | 参考视角数 | 清单 |
| --- | ---: | ---: | --- |
| 训练 | 441 | 15,876 | [train.json](splits/train.json) |
| 验证 | 56 | 2,016 | [validation.json](splits/validation.json) |
| 测试 | 56 | 2,016 | [test.json](splits/test.json) |

输入尺寸为 768×1024（宽×高），每个扫描有 36 个视角，每个参考视角使用固定 4 张源图。训练、验证和测试均读取 capture 声明的深度范围 `[1.20, 2.50]`。深度和相机平移采用身高归一化单位，预测为相机 Z。扫描来源为 `0000–0552`，三份划分和 553 份 capture 元数据由 SHA-256 锁定。 [输入校验清单](input_capture_checksums.json)

上游固定为 `8dc6cb40bdb7053e856598b378425c76a9dcf5e0`，初始化使用同一版本发布的 `params_000007.ckpt`。模型结构和迭代参数沿用该版本的默认配置。训练以原生分辨率和三个降采样尺度上的有效前景深度作监督，记录使用 FP32 与 TF32。全模型原生 1K 试跑峰值预留显存为 16,344 MiB。 [上游模型](https://github.com/FangjinhuaWang/PatchmatchNet/tree/8dc6cb40bdb7053e856598b378425c76a9dcf5e0) · [试跑记录](training/probe.json)

1. A/B 均从初始权重出发，冻结特征编码器，其余模块以 `1e-5` 各更新 200 步。A 使用多阶段 Smooth L1，`beta=0.01`。B 仅将最终全分辨率输出的 5 px 轮廓带损失权重设为 2。
2. 两组通过全量验证门槛。B 的轮廓 AbsRel 较低，进入正式训练。整体和内部 AbsRel 的门槛均为官方基线的 102%，候选还须改善轮廓 AbsRel。
3. 解冻编码器并训练 2 个 epoch，共 3,970 次优化器更新。编码器学习率为 `2e-6`，其余模块为 `1e-5`，预热 100 步后按余弦衰减至初始值的 10%。AdamW 权重衰减为 `1e-4`，梯度范数裁剪为 2，固定 BatchNorm 运行统计量。单批 2，累积 4 次，保留 epoch 尾批。
4. 每 250 步与末步做全量验证，末步取得最佳轮廓 AbsRel。导出权重后冻结测试协议，再运行两份权重的独立测试。训练导出状态记录在 `training/result.json`，独立测试完成状态记录在 `test/result.json`。

从进程启动到独立测试完成用时 4 小时 20 分 11 秒。实验环境为 Python 3.12.3、PyTorch 2.8.0+cu128 和 RTX 4080 SUPER。 [A/B 选择记录](training/pilot_selection.json) · [正式训练验证历史](training/full_history.json) · [训练清单](training/manifest.json) · [实测环境](environment.json)

## 复现

训练、试跑和独立测试使用同一个入口。数据检查和加载复用 CasDiffMVS 的实现。按已有数据授权准备与 [输入校验清单](input_capture_checksums.json) 对应的渲染目录，单独提供测试 capture 路径。每个扫描目录包含 `capture.json`、`images/`、`masks/` 和 `gt_depth/`。 [训练与测试代码](../../core_pipeline/experiments/train_patchmatchnet_thuman.py) · [原始数据加载代码](../../core_pipeline/experiments/train_casdiffmvs_thuman.py)

在 CUDA 环境中安装与 [实测环境](environment.json) 对应的 PyTorch、OpenCV、NumPy 和 Pillow。以下命令在项目根目录执行，将 `work` 设为实验工作目录。其下 `captures/` 存放训练和验证扫描，`test_captures/` 存放测试扫描。

```bash
repo="$(pwd)"
archive="$repo/results/demo_4_PatchmatchNet"
work=/path/to/experiment
git clone https://github.com/FangjinhuaWang/PatchmatchNet.git "$work/upstream"
git -C "$work/upstream" checkout 8dc6cb40bdb7053e856598b378425c76a9dcf5e0

entry="$repo/core_pipeline/experiments/train_patchmatchnet_thuman.py"
common=(--captures "$work/captures"
        --splits "$archive/splits"
        --capture-receipt "$archive/input_capture_checksums.json"
        --upstream "$work/upstream"
        --checkpoint "$work/upstream/checkpoints/params_000007.ckpt"
        --output "$work/runs")
python "$entry" probe "${common[@]}"
python "$entry" train "${common[@]}"
python "$entry" test "${common[@]}" --test-captures "$work/test_captures"
```

## 发布资产

[demo_4_PatchmatchNet Release](https://github.com/lvhongyi889/3d-human-reconstruction/releases/tag/demo_4_PatchmatchNet) 提供最佳权重 `demo_4_PatchmatchNet_best.ckpt` 和实验记录 `demo_4_PatchmatchNet_results.zip`。权重为 PyTorch checkpoint，对应 B 组第 3,970 步。两组共 4,032 张原始 float32 相机 Z 深度保存在实验服务器，约 11.81 GiB。 [权重说明](checkpoint.json) · [附件校验](release_assets.json) · [归档校验](artifact_checksums.json) · [上游 MIT 许可证](UPSTREAM_LICENSE.txt)
