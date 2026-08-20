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
```

监督配置中的 `supervised.pretrained_ckpt` 可指定预训练 backbone。CV 推荐使用包含 `{fold}` 的路径模板。

## 输出目录

新训练产物按模型变体隔离：

```text
runs/hamiltonian/
runs/coordinate/
runs/coordinate_ham_graph/
```

checkpoint 保存完整配置、`variant`、`mpnn_type`、标准化统计、数据划分 provenance 和图阈值。已有的 `runs/`、`coord_runs/` 历史产物不会自动迁移或删除。

## 防泄漏约定

- 数据始终按完整 slab 划分。
- 图阈值和标准化统计只使用当前训练 split。
- CV 预训练 backbone 必须与 fold 对应。
- Holdout 预训练只能使用训练集 slab。
- 加载预训练 checkpoint 时必须存在 `train_ids` provenance，否则拒绝加载。
