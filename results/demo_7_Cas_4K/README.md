# CasDiffMVS 第四次训练 · 原生 4K 人体局部深度

以第三次训练第 9,600 步的权重为起点，在 641 个训练扫描的 21,923 个五视图裁剪上训练 12,000 步。仅使用原生 4K 伪深度中 C=1 的像素，区域权重为 1。每 40 个样本按面部、手部、身体连接处、衣物和一般区域分别抽取 12、10、8、6、4 个。微批量 1，累积 8 次，AdamW 两组学习率为 1e-6 和 5e-6，预热 300 步后余弦衰减，每 200 步保存权重。

[正式配置](train/formal_A.json) · [训练扫描](train/train_A_scans.txt) · [数据与代码校验清单](expected68.json) · [实际训练入口](train/train_fast69.py) · [数据准备](preparation)

在 Linux/CUDA 环境中，将逐扫描目录放在 train/ 同级，每个扫描包含 chosen.json、images/ 和样本的 .sample.npz。将第三次训练的初始权重按配置中的 SHA-256 校验后放入 train/best.ckpt，从 train/ 执行 `python train_fast69.py`。入口使用 PyTorch、NumPy、Pillow、einops 和 zstandard。冻结预测脚本 infer73.py 在原训练目录 train/ 中运行，评分及报告脚本使用原评估目录布局。

## 验证与权重

在 5 位验证人物各 36 个参考视角上，对第三次最佳和第四次全部 60 个检查点冻结预测，再按人物与四类区域等权 MAE 选优。误差单位为身高千分之一。C5 为误差在身高 5‰ 内的可见表面比例。评分包含相机标定误差，此验证集也用于选权重。

| 模型 | MAE ‰ | P90 ‰ | C5 |
| --- | ---: | ---: | ---: |
| 第三次最佳 | 283.729 | 307.807 | 63.19% |
| 第四次第 11,800 步 | 279.613 | 296.771 | 76.55% |

[最佳权重](step11800.ckpt) SHA-256 为 `e093eec0aa90e92fdfc67a1e8eb013033d9abba5604a446e46e71c9d6dad385b`。[完整排名](blind73_report/ranking.csv) · [逐人物结果](blind73_report/persons.csv) · [图文报告](blind73_report/index.html) · [原始评分](scores.json) · [冻结记录](blind73/frozen.json)

[服务器训练前验收](gate.json) · [逐步训练记录](train/formal_A/history.jsonl) · [训练完成状态](train/formal_A/status.json)
