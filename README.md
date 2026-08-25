# HEA-predict

面向 FCC(111) 高熵合金表面 N 吸附能预测的统一建模代码。项目同时支持 Hamiltonian 特征模型和元素—距离 coordinate 基线，并共享消息传递、预测头、训练与评估基础设施。

设计说明见 [MODEL_DESIGN.md](MODEL_DESIGN.md)、[COORD_MODEL_DESIGN.md](COORD_MODEL_DESIGN.md) 和 [HAMILTONIAN_PREPROCESSING.md](HAMILTONIAN_PREPROCESSING.md)。

## 环境

推荐使用 Linux 下的 Miniconda 环境：

```bash
conda activate hea-predict
python -m pytest tests -q
```

依赖列表见 `requirements.txt`。

## 目录结构

```text
heaPredict/
  data/
    factory.py             模型变体的数据组件工厂
    splits.py              公共 slab 划分
    hamiltonian/           Hamiltonian 读取、Dataset、标准化
    coordinate/            CIF/坐标读取、Dataset、标准化
  graph/
    hamiltonian.py         Hamiltonian cutoff 与图构建
    coordinate.py          周期距离图与 RBF 特征
  models/
    encoders.py            公共特征编码器
    heads.py               公共 anchor pooling 与能量 head
    backbone.py            公共 backbone 与 EnergyModel
    mpnn/                   可注册消息传递实现
  ssl/                      Hamiltonian 自监督预训练
  train/                    公共监督训练、CV、holdout、指标和 scheduler
  utils/                    配置、随机种子和 W&B
configs/
  hamiltonian/
  coordinate/
scripts/                    统一训练和预训练入口
tests/
  common/
  hamiltonian/
  coordinate/
```

旧版的 `hamModel` 和 `coordModel` 独立包及命令入口已移除，不提供旧配置或旧 checkpoint 兼容。

### Hamiltonian 配置继承

Hamiltonian 配置使用递归单父级继承。公共模型与数据默认值、训练阶段参数、数据划分和模型变体分别放在不同层级：

```text
base.yaml
├─ pretrain_base.yaml
│  ├─ pretrain_cv.yaml
│  │  └─ pretrain_cv_edge.yaml
│  └─ pretrain_holdout.yaml
│     └─ pretrain_holdout_edge.yaml
└─ supervised_base.yaml
   ├─ train_cv.yaml
   │  └─ train_cv_edge.yaml
   └─ train_holdout.yaml
      └─ train_holdout_edge.yaml
```

- `base.yaml`：Hamiltonian 数据、图、标准化、backbone、optimizer 和 runtime 通用默认值，不定义 split。
- `pretrain_base.yaml`：MHM/spin、预训练 scheduler、epoch 和 batch size，不定义 split。
- `supervised_base.yaml`：回归 head 学习率、Huber loss、early stopping、epoch 和重复实验 seeds，不定义 split。
- `*_cv.yaml`、`*_holdout.yaml`：定义对应的数据划分和准确的 `stage`。
- `*_edge.yaml`：只覆盖 contextual edge-update MPNN、Hermitian 约束或双数据源等变体参数。

可运行入口应使用 CV/holdout 叶子配置，不直接使用 `base.yaml`、`pretrain_base.yaml` 或 `supervised_base.yaml`。

## 模型变体

Hamiltonian 配置使用：

```yaml
variant: hamiltonian
```

Coordinate 配置使用：

```yaml
variant: coordinate

graph:
  topology_source: distance
```

`topology_source: hamiltonian` 表示在 Hamiltonian 筛选后的相同拓扑上使用元素和距离特征，对应 `coordinate_ham_graph` 消融实验。

## 可插拔 MPNN

当前注册了原有的 residual edge-aware MPNN：

```yaml
model:
  hidden_dim: 64
  activation: silu
  dropout: 0.1
  pool: sum_max
  mpnn:
    type: residual
    num_layers: 3
    aggregation: sum
    dropout: 0.1
    norm: layernorm
```

新增实现时，在 `heaPredict/models/mpnn/` 中实现统一的节点级输入输出接口，并使用 `register_mpnn` 注册。Hamiltonian 与 coordinate backbone 无需修改。

## 监督训练

统一入口通过配置选择模型：

```bash
# Hamiltonian 5-fold CV / holdout
python -m scripts.train_cv --config configs/hamiltonian/train_cv.yaml
python -m scripts.train_holdout --config configs/hamiltonian/train_holdout.yaml

# Coordinate 距离图 5-fold CV / holdout
python -m scripts.train_cv --config configs/coordinate/train_cv.yaml
python -m scripts.train_holdout --config configs/coordinate/train_holdout.yaml

# Coordinate 特征 + Hamiltonian topology 消融
python -m scripts.train_cv --config configs/coordinate/train_cv_ham_graph.yaml
python -m scripts.train_holdout --config configs/coordinate/train_holdout_ham_graph.yaml
```

Holdout 使用确定性的 slab 级 8:1:1 划分。划分由监督数据中排序后的 slab ID、比例和 `split.seed` 唯一决定，每次运行都在内存中重新生成，不读取或写入 split cache。运行目录中的 `split.json` 仅用于记录本次实验的数据划分。

使用 edge-update Hamiltonian 模型时：

```bash
python -m scripts.train_holdout \
  --config configs/hamiltonian/train_holdout_edge.yaml \
  --pretrained_ckpt runs/hamiltonian/pretrain_p1.pt
```

## Hamiltonian SSL 预训练

```bash
# 连续预训练全部 5 个 fold。每次只使用对应 fold 的训练集，避免验证集泄漏
for fold in {0..4}; do
  python -m scripts.pretrain_cv \
    --config configs/hamiltonian/pretrain_cv.yaml \
    --fold "${fold}" \
    --out "runs/hamiltonian/pretrain_fold${fold}.pt"
done

# 如需只训练部分 fold，可显式指定，例如连续训练 fold 1、2、3
for fold in 1 2 3; do
  python -m scripts.pretrain_cv \
    --config configs/hamiltonian/pretrain_cv.yaml \
    --fold "${fold}" \
    --out "runs/hamiltonian/pretrain_fold${fold}.pt"
done

# 使用各 fold 对应的预训练 backbone 运行完整 CV
python -m scripts.train_cv \
  --config configs/hamiltonian/train_cv.yaml \
  --pretrained_ckpt 'runs/hamiltonian/pretrain_fold{fold}.pt'

# 固定 holdout 划分
python -m scripts.pretrain_holdout \
  --config configs/hamiltonian/pretrain_holdout.yaml \
  --out runs/hamiltonian/pretrain_holdout_backbone.pt

# 双数据源 + edge-update backbone 的 holdout 预训练
python -m scripts.pretrain_holdout \
  --config configs/hamiltonian/pretrain_holdout_edge.yaml \
  --out runs/hamiltonian/pretrain_p1.pt
```

监督配置中的 `supervised.pretrained_ckpt` 可指定预训练 backbone。CV 推荐使用包含 `{fold}` 的路径模板。

### Holdout 双数据源划分

`pretrain_holdout_edge.yaml` 同时接收纯自监督数据和带下游标签的监督数据：

```yaml
data:
  # SSL-only Hamiltonian slab；允许缺少 fcc_sites.jsonl 和吸附能标签
  ssl_root: datasets/Ham_p1
  ssl_require_site_metadata: false

  # 下游监督数据；用于确定严格的 train/val/test 边界
  supervised_root: datasets/HamN_p1
  supervised_require_site_metadata: true

  # 合并后的预训练 Dataset 必须接受没有站点元数据的 slab
  require_site_metadata: false

split:
  scheme: slab_grouped_holdout
  train_ratio: 0.8
  val_ratio: 0.1
  test_ratio: 0.1
  seed: 42
```

程序首先按 slab ID 对两个数据源去重。若 ID 重合，该 slab 归入监督数据，由监督 holdout 边界决定是否允许进入预训练。实际预训练集合为：

```text
全部 external SSL slab
+ supervised train slab
```

`supervised val` 和 `supervised test` 被严格排除。当前 holdout SSL 不划分自身的 validation/test，也不使用吸附能标签；缺少 `metadata/fcc_sites.jsonl` 的 slab 保留完整 Hamiltonian 节点和边，并携带空的 site/energy 数组参与 MHM、spin consistency 和 Hermitian loss。

预训练与下游配置必须使用相同的监督数据和 split seed：

```yaml
# configs/hamiltonian/pretrain_holdout_edge.yaml
data:
  supervised_root: datasets/HamN_p1
split:
  seed: 42

# configs/hamiltonian/train_holdout_edge.yaml
data:
  root: datasets/HamN_p1
split:
  seed: 42
```

不需要也不支持 `--split_cache`。只要监督 slab ID 集合、8:1:1 比例、划分算法和 `split.seed` 相同，两阶段就会重建完全相同的监督划分。

W&B 中的 `pretrain_mhm_edge`、`pretrain_mhm_node`、`pretrain_spin`、`pretrain_hermitian` 和 `pretrain_total` 是最后一个预训练 epoch 在训练集上的平均损失，不是监督 validation/test 指标。`supervised_*_slabs` 和 `external_ssl_slabs` 只记录各数据子集数量。

## 输出目录

新训练产物按模型变体隔离：

```text
runs/hamiltonian/
runs/coordinate/
runs/coordinate_ham_graph/
```

checkpoint 保存完整配置、`variant`、`mpnn_type`、标准化统计、数据划分 provenance 和图阈值。双数据源 holdout 预训练 checkpoint 还保存 `external_ssl_ids`、`supervised_train_ids`、`supervised_val_ids`、`supervised_test_ids` 和 `split_seed`。已有的 `runs/`、`coord_runs/` 历史产物不会自动迁移或删除。

## 防泄漏约定

- 数据始终按完整 slab 划分。
- 图阈值和标准化统计只使用当前训练 split。
- CV 预训练 backbone 必须与 fold 对应。
- Holdout 预训练可以使用全部 external SSL slab，但监督数据只能使用 supervised train slab。
- 预训练与下游 holdout 必须使用相同的监督数据、划分比例和 `split.seed`。
- Holdout 划分不使用 cache；checkpoint 和每次运行的 `split.json` 保存划分 provenance。
- 加载预训练 checkpoint 时必须存在 `train_ids` provenance，否则拒绝加载。
- 新版双数据源 checkpoint 加载时会验证监督 train/val/test、split seed 和 external SSL 分类，发现监督 val/test 泄漏时拒绝加载。
