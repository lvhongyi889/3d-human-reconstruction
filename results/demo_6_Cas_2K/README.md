# CasDiffMVS 方案三 · 2K 分块微调

本次实验使用 THuman2.1 的 103 个人物、811 个扫描。每个扫描使用 36 张 RGB，在宽 1536 × 高 2048 的图像上重新估计相机参数并生成 COLMAP 相机 Z 伪深度。以 [demo_5_Cas_plus 的最佳权重](https://github.com/lvhongyi889/3d-human-reconstruction/releases/tag/demo_5_Cas_plus)初始化，完成 12,000 步微调。第 **9,600 步**权重的验证指标最低，随后用于独立测试。

## 数据方案

| 集合 | 人物 | 通过验收的扫描 | RGB 视角 |
|---|---:|---:|---:|
| 训练 | 82 | 641 | 23,076 |
| 验证 | 10 | 81 | 2,916 |
| 测试 | 11 | 89 | 3,204 |
| 合计 | 103 | 811 | 29,196 |

按人物划分，三个集合没有共享人物。四台 GPU 节点的制标任务分别为 203、205、204、199 个扫描，主机也参与制标。全部通过验收，失败 0 个。原始人物网格和纹理只参与 RGB 渲染。渲染相机参数、渲染掩码与渲染深度均未输入 SfM、PatchMatch 或训练。

- [人物和扫描划分](workflow/casdiffmvs_plan3_2k/splits/person_split_manifest.json)
- [已执行方案](workflow/casdiffmvs_plan3_2k/run_manifest.json)、[扫描队列](workflow/casdiffmvs_plan3_2k/server_code/render_queue.json)、[四机分配](workflow/casdiffmvs_plan3_2k/cluster_routes.json)
- [实际验收清单（含 811 个数据包的校验值）](dataset.json)

## 流程与训练参数

1. 以扫描编号作为随机种子的一部分，每个扫描沿三条轻度不规则的环绕轨迹渲染 36 张 4K RGB。三圈的俯仰基线为随机 +10°～+25°、0°、随机 −10°～−5°，逐视角浮动 ±3°。每圈随机分配 9～15 张，方位间隔随机。4K RGB 经 Lanczos 缩至 2K。
2. U²-Net 人像分割生成前景掩码。COLMAP 用掩码内特征重建相机内外参和稀疏点。扫描通过 SfM 筛选须注册全部 36 个视角，重投影误差中位数不超过 2 像素。
3. COLMAP 在 2K 上对 36 个参考视角运行 CUDA PatchMatch。伪标签使用相机 Z 深度，经前景、2 像素重投影、1% 相对深度差及多视角支持筛选。至少需要参考视角与两个源视角支持。冻结 RGB、相机、裁剪计划和通过筛选的监督深度。
4. 在全尺寸 2K 图像上选取宽 384 × 高 512 的对应裁块，每组使用 1 个参考视角和 4 个源视角。每次更新累积 8 个裁块，采样配额为头部 3、手部 2、连接处 2、一般区域 1。训练采用人物均衡采样、4 轮遍历、AdamW、FP32 与 TF32。特征网络和其余参数的基准学习率为 2e-6 与 1e-5，300 步预热后余弦衰减。训练种子为 20261209。
5. 先评估初始权重，每 600 步跑一次完整验证。按人物等权汇总，各区域的权重为头部 45%、手部 25%、连接处 20%、一般区域 10%。以验证加权 AbsRel 最小值选权，再对同一套独立测试裁块比较初始与最佳权重。

## 独立测试结果

89 个独立扫描、11 个人物，共 356 个测试裁块。AbsRel 相对于冻结的 COLMAP 相机 Z 伪深度计算，数值越低越好。此评估衡量合成样本上与伪标签的一致性。真实拍摄泛化和真实几何误差需要另行评估。

| 区域 | 初始权重 | 第 9,600 步 |
|---|---:|---:|
| 加权总体 | 0.001172447 | **0.000830308** |
| 头部 | 0.000872874 | 0.000657828 |
| 手部 | 0.001755968 | 0.001250944 |
| 连接处 | 0.001085289 | 0.000749964 |
| 一般区域 | 0.001236041 | 0.000715572 |

总体误差相对下降 **29.18%**。原始记录包括[独立测试](test.json)、[完整验证](validation.json)、[验证基线](baseline.json)、[逐步训练日志](steps.jsonl)和[完成状态](status.json)。

[下载最佳权重和评估 ZIP](https://github.com/lvhongyi889/3d-human-reconstruction/releases/tag/demo_6_Cas_2K)。权重 SHA-256 为 `5ffbcbf8d90867288337fa6a8f340596d7e920a0e55eeaff2ce3cd8b744e981a`。

## 复现步骤

### 环境和模型

制标主机使用 Linux、Python 3.12.3、PyTorch 2.8.0+cu128、带 CUDA 的 PyCOLMAP 3.13.0 开发版（wheel `pycolmap_cuda-3.13.0.dev2`）、Pillow 13.0.0、rembg 2.0.90、ONNX Runtime 1.32.0、MediaPipe 1.3.0、OpenCV 5.1.0、NumPy 和 einops。分机传输用 Paramiko。渲染另外依赖 Numba。确保 `pycolmap.has_cuda` 为真，且 PyTorch 能访问 GPU。

从仓库根目录设置临时工作区，保持两个 Python 项目为相邻目录。将环境建在 `cas_plan3_pilot/.venv`，该路径供服务器编排调用。将下列文件放到 `cas_plan3_pilot` 对应位置并核对 SHA-256。CasDiffMVS 模型定义及上游许可随代码归档。

| 相对路径 | SHA-256 |
|---|---|
| `checkpoints/demo_5_Cas_plus_best.ckpt` | `49893746843d0150593cd652ebf0e1b1b1ce4621b5a2bdee29e892056326dcda` |
| `mask_models/u2net_human_seg.onnx` | `01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c` |
| `pose_landmarker.task` | `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1` |

```bash
export DEMO="$PWD/results/demo_6_Cas_2K"
export RUN=/path/to/writable/plan3
mkdir -p "$RUN"
cp -R "$DEMO/workflow/casdiffmvs_plan3_2k" "$DEMO/workflow/cas_plan3_pilot" "$RUN/"
python3.12 -m venv --system-site-packages "$RUN/cas_plan3_pilot/.venv"
```

### 路径 A · 用已归档数据复跑训练和评估

从已有的本地数据备份将 `server_data/`、`monitors/` 和 `dataset_close.json` 复制到 `$RUN/casdiffmvs_plan3_2k/`。将 `server_data/receipts/` 的内容复制到同目录下的 `index/`。进入目录运行如下命令，训练和最终独立测试会自动顺序执行。训练结果写入该工作目录的 `results/`。

```bash
cd "$RUN/casdiffmvs_plan3_2k"
mkdir -p index
cp server_data/receipts/*.json index/
PLAN3_SERVER_ARCHIVE="$PWD/server_data" ../cas_plan3_pilot/.venv/bin/python train_full.py
```

### 路径 B · 从 RGB 重新生成伪深度

如已有 2K RGB，直接使用按扫描分目录、命名为 `view_000.png` 至 `view_035.png` 的目录。也可先渲染 4K 再用下方工具缩图。发布版渲染脚本仅调整了仓库相对路径及输入、输出目录的配置。发布时补充的 `stage_rgb.py` 可在 Linux 单机上生成与原制标程序兼容的 RGB 工单。

```bash
export PLAN3_PERSON_PACKAGES=/path/to/person_packages
export PLAN3_RENDER_OUTPUT=/path/to/rendered_4k
python "$DEMO/workflow/rendering/render_full.py" --workers 4
```

单机重制时，仅在新工作目录内把所有扫描分配给主机。这一步只调整执行节点，人物划分与制标参数取自发布清单。

```bash
cd "$RUN/casdiffmvs_plan3_2k"
python - <<'PY'
import json
from pathlib import Path

routes = Path("cluster_routes.json")
data = json.loads(routes.read_bytes())
routes.write_text(json.dumps(dict.fromkeys(data, "primary")) + "\n", encoding="utf-8")
PY
../cas_plan3_pilot/.venv/bin/python stage_rgb.py /path/to/rgb "$PWD" --worker all
PLAN3_WORKER_NAME=primary ../cas_plan3_pilot/.venv/bin/python server_flow.py
```

`server_flow.py` 运行制标与归档，全部扫描有归档记录后启动训练。并行重制可沿用原始 `cluster_routes.json`，在每台节点指定对应的 `PLAN3_WORKER_NAME` 并只生成该节点的 RGB 工单。主机用 `worker_bridge.py` 汇总副机，按该脚本定义为每台副机配置本次部署自己的地址、已知主机密钥与本地凭据文件。源码保留[原始训练入口](workflow/casdiffmvs_plan3_2k/train_full.py)、[制标程序](workflow/casdiffmvs_plan3_2k/prepare_native.py)和[归档编排](workflow/casdiffmvs_plan3_2k/server_flow.py)。

原始 THuman2.1 人物数据、渲染图像、训练数据包及外部依赖权重通过各自的来源或已有备份取得。Git 发布包含代码、划分、验收清单和评估记录。


发布版桥接程序要求通过 endpoint.json 指定各副机地址。发布清单保留四机分工和扫描数。
