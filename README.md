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

所有实现共享同一组核心超参数，因此一次对比实验只需改 `model.mpnn.type`：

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
    norm_position: post   # [post | pre]
```

已注册的架构（`#params` 为 `hidden_dim=64`、3 层的实测值）：

| `type` | 机制 | 边更新 | #params | 额外输入 |
|---|---|---|---:|---|
| `no_mp` | 恒等透传，控制组 | 否 | 0 | — |
| `gatedgcn` | GatedGCN / ALIGNN 的 edge-gated 卷积，门控按节点归一化 | 必须 | 67,584 | `edge_shift` |
| `residual` | concat-MLP + sum | 否 | 87,168 | — |
| `egnn` | E(n) 等变，阴性对照 | 否 | 87,747 | `edge_vec` |
| `cgcnn` | `sigmoid(W_g z) ⊙ softplus(W_f z)` 乘性门控 | 可选 | 141,120 | `edge_shift` |
| `residual_edge` | concat-MLP + 边更新 | 是 | 153,792 | `edge_shift` |
| `megnet` | 边 → 点 → 全局 u 三级更新，最终全局融合 | 必须 | 203,904 | `edge_shift`（按开关）、`batch`（多图必需） |
| `pna` | 多聚合器 `(mean,max,min,std)` × degree scaler | 可选 | 301,440 | `edge_shift` |

- **`edge_update`**：`cgcnn` / `pna` 用它在 node-only 与 edge-updating 两种形态间切换。这个开关同时决定 `model.site_edge_readout: sym_sum`、SSL 的 `ssl.edge_decoder_input: edge/edge_nodes` 和 `ssl.lambda_spin_edge > 0` 是否可用，因此**两种形态的 MAE 不可直接互比**。`gatedgcn` / `megnet` 的边状态是机制本体，不支持关闭；`egnn` 的边通道是等变向量，不支持开启。
- **`norm_position`**：`post`（默认，与历史行为逐位一致）或 `pre`。`pre` 会在最后一层后追加一个 final norm。
- **`num_layers`**：本数据集 cutoff 后的图直径恒为 2，第 2 层消息传递已覆盖全图，第 3 层不增加感受野。

新增实现时，在 `heaPredict/models/mpnn/` 中继承 `BaseMPNN`，复用 `layers.py` 的 `ResidualShell` / `EdgeUpdateBlock` 等公共组件以保证对比公平，用 `register_mpnn` 注册。`required_data_fields` 声明当前实例必须提供的字段，`optional_data_fields` 声明有明确缺省行为的字段；`GraphBackbone` 会据此校验和传递输入。

`edge_shift` 仅在 MPNN 实际使用 shift 编码时必需：residual_edge/gatedgcn/megnet 取决于 `use_edge_shift`，cgcnn/pna 还要求开启 `edge_update`。关闭该编码不会关闭 RBF 几何，也不取消图构建、周期边配对或 SSL 对 `edge_shift` 的需求。MEGNet 不带 `batch` 的普通输入按单图处理；已知多图输入缺少 `batch`、图归属长度/类型错误或边跨越图边界时会报错。

MEGNet 在全部消息传递层之后，将最终全局状态按图归属融合回节点和边，两个分支均使用残差、dropout 与所选 pre/post-norm 外壳。这样 L=1 时图级信息也能进入位点预测和 SSL 边解码器。该融合是额外的读出更新，不计为邻边消息传递层；H=64、post-norm 时增加 25,088 个参数，上表已包含。修复前的 MEGNet checkpoint 缺少融合分支权重，需要重新训练；参数改名迁移不会补齐这些新权重。

### 几何边特征（可选）

Hamiltonian 读取支持含 2 或 3 个不同 `top_atom_ids` 的位点。索引仍保持 `[M, 3]`，
双 anchor 位点通过 `site_anchor_mask` 排除补齐槽位，并通过 `site_pair_mask` 仅保留一条
真实 anchor 键。节点 sum/mean/max 和边 sum/max 都排除补齐值；不重复计权、不伪造第三个
anchor，模型输出维度保持不变。

Hamiltonian 变体默认只用电子特征。`graph.edge_geometry: rbf` 会在同一拓扑上追加高斯距离特征（`edge_geom`）和位移向量（`edge_vec`）：

```yaml
graph:
  edge_geometry: rbf       # [none | rbf]
  geometry_rbf_cutoff: 7.5 # A
  geometry_n_rbf: 50
```

距离与 H 互补而非冗余：最近邻壳内 `corr(d, s_ij)` 仅 −0.27，同一距离下 `s_ij` 变化约 20 倍。几何对**每个** slab 都会构建，包括没有 `metadata/fcc_sites.jsonl` 的纯 SSL slab，因此该特征在预训练阶段同样有效。RBF 特征有界，不参与标准化。

开启 `rbf` 时，backbone 使用独立的 `GeometryEncoder` 将 RBF 映射到 `hidden_dim`，与 Hamiltonian 边编码相加后送入 MPNN。监督预测、MHM 重建和 spin consistency 共用该编码路径；MHM 只扰动/掩码 Hamiltonian，几何保持可见，重建目标仍是原 Hamiltonian 块。EGNN 还会读取 `edge_vec`。`none` 不创建几何编码器，保留原计算路径；coordinate 变体沿用其已有的距离编码。

`hidden_dim=64`、`geometry_n_rbf=50` 时，几何分支增加 7,424 个参数（不包含在上方 MPNN 参数表内）。预训练与微调应使用相同的几何设置。几何接入修复前生成的 `rbf` checkpoint 没有几何编码器权重，不能作为有效的几何实验结果，需要重新预训练。

当前 backbone 支持迁移本轮共享层重构前的 residual/residual_edge 参数名称，包括独立 backbone 和完整 EnergyModel/SSLModel 的递归加载；保持严格的缺失键、未知键与形状校验。该迁移仅处理名称变化，不补齐新增几何分支或 pre-norm 的参数，也不覆盖旧版 `hamModel`/`coordModel` 包的格式。

### 命令行覆盖

四个入口脚本都支持可重复的 `--set key.path=value`，用于扫描层数、几何等实验轴而不必新增配置文件。值按 YAML 解析（`2` → int，`rbf` → str），且路径必须在配置中已存在，打错直接报错：

```bash
python -m scripts.train_holdout \
  --config configs/hamiltonian/train_holdout_gatedgcn.yaml \
  --set model.mpnn.num_layers=2 --set graph.edge_geometry=rbf
```

覆盖后的值会写入 run 目录的 `config.json`，provenance 完整。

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

# 双数据源 + edge-update backbone 的 holdout 预训练（Ham_p123 语料）
python -m scripts.pretrain_holdout \
  --config configs/hamiltonian/pretrain_holdout_edge_p123.yaml \
  --out runs/hamiltonian/p123/pretrain_edge.pt
```

> `pretrain_holdout.yaml` 与 `pretrain_holdout_edge.yaml` 指向已不存在的
> `datasets/Ham_p13`，目前无法运行。两个文件仅为历史 checkpoint 的 provenance
> 保留，新实验请使用 `_p123` 版本（`datasets/Ham_p123`，590 个 slab）。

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
