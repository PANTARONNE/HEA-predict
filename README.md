# HEA-predict 模型代码

面向 FCC(111) 高熵合金表面 N 吸附能预测，包含 Hamiltonian 模型及其
“原子类型 + 原子间距离”坐标对比基线。

- Hamiltonian 模型设计见 [MODEL_DESIGN.md](MODEL_DESIGN.md)；
- 坐标基线设计见 [COORD_MODEL_DESIGN.md](COORD_MODEL_DESIGN.md)。

## 环境

WSL + miniconda,环境名 `hea-predict`(Python 3.11, PyTorch 2.3.1+cu121, PyG 2.5.3)。

```bash
conda activate hea-predict
# 依赖见根目录 requirements.txt
```

## 目录结构

```
hamModel/
  configs/        base / CV pretrain+finetune / holdout pretrain+finetune
  hea/
    data/         slab_reader(读npz+标签), dataset(PyG Data), normalize, splits
    graph/        build(spin变换, τ_H cutoff, Hermitian成对保留)
    models/       encoders, mpnn, heads, backbone(可迁移主干+能量回归)
    ssl/          masking(MHM掩码), pretrain_model(重建解码器+spin一致性)
    train/        pretrain, finetune, cv, holdout, metrics
    utils/        config, seed, wandb_utils
  scripts/        run_pretrain_cv.py, run_finetune_cv.py, *_holdout.py
  tests/          test_data.py, test_model.py, test_splits.py
coordModel/
  configs/        坐标基线 CV / holdout 配置
  coordhea/
    data/         CIF、元素、位点和标签读取，PyG Dataset，标准化
    graph/        二维周期最小镜像、距离图和 Gaussian RBF
    models/       与 Hamiltonian 模型同构的 encoders / MPNN / head
    train/        纯监督 CV / holdout 训练
  scripts/        run_train_cv.py, run_train_holdout.py
  tests/          坐标数据、构图、模型和过拟合测试
```

## 数据约定(已审计)

- 44 slab 有完整数据;`Co11Fe14Ni16Sn6Zn17` 缺 `fcc_sites.jsonl`,自动剔除 → 43 可用。
- npz 已含对齐图张量(`node_h_aligned`, `edge_index`, `edge_shift`, `edge_h_aligned`),单位 eV。
- 标签:671 finite + 15 `+INF`(adsorbate_moved_too_far) + 2 null,后两类**剔除**,只回归有限标签。
- 位点 anchor:`fcc_sites.top_atom_ids` → `surface_atom_ids` → 0-15 节点索引。

## 运行

关键流程:先跑测试确认正确性,再选择 5-fold CV 或固定 8:1:1 holdout 流程。

```bash
# 1. 正确性测试(含小子集过拟合门槛)
python -m pytest hamModel/tests -q

# 2. (可选)SSL 预训练。严格无泄漏协议:每折在各自训练 slab 上单独预训练。
for k in 0 1 2 3 4; do
  python -m hamModel.scripts.run_pretrain_cv --config hamModel/configs/pretrain.yaml \
      --fold $k --out runs/pretrain_fold$k.pt
done

# 3a. 5-fold CV 微调,从零训练(纯监督基线)
python -m hamModel.scripts.run_finetune_cv --config hamModel/configs/finetune.yaml

# 3b. 载入每折对应的预训练主干(防泄漏)。用 '{fold}' 占位符按折匹配:
python -m hamModel.scripts.run_finetune_cv --config hamModel/configs/finetune.yaml \
    --pretrained_ckpt 'runs/pretrain_fold{fold}.pt'

# 4a. 固定 8:1:1 划分:仅在训练集上预训练,并缓存共享的 slab 划分
python -m hamModel.scripts.run_pretrain_holdout \
    --config hamModel/configs/pretrain_holdout.yaml \
    --out runs/pretrain_holdout_backbone.pt

# 4b. 复用同一划分微调:验证集早停,测试集只做最终评估
python -m hamModel.scripts.run_finetune_holdout \
    --config hamModel/configs/finetune_holdout.yaml \
    --pretrained_ckpt runs/pretrain_holdout_backbone.pt
```

> 载入预训练主干时,CV 会读取 checkpoint 里的 `train_ids` provenance,校验该主干**未见过当前折的验证 slab**;若重叠则直接报错。共用单个 checkpoint(不带 `{fold}`)只有在它排除了所有折验证 slab 时才安全,否则会触发泄漏报错。

## 坐标对比基线

`coordModel/` 实现只使用**原子类型和原子间距离**的吸附能基线，用于与
Hamiltonian MPNN 做受控比较。

### 输入约定

- 从洁净表面的 `structures/01_relaxed_slab.cif` 读取晶胞、元素和松弛后坐标；
- 从 `metadata/top_atoms.jsonl` 确定最表层 16 个原子及原子 ID；
- 从 `metadata/fcc_sites.jsonl` 读取每个 FCC 位点的三个 anchor 原子；
- 不读取 `openmx_slab/hamiltonian_d_surface.npz`；
- 不使用任何吸附后结构，避免标签泄漏。

节点特征是九种数据集元素的 one-hot，并补零至 50 维。边由二维周期最小
镜像距离构建，距离使用 50 个 Gaussian RBF 展开。节点/边编码器输入宽度、
网络拓扑和参数量均与 Hamiltonian 模型一致。

默认只取最表层 16 个原子：

```yaml
data:
  n_surface_layers: 1
```

该值可改为 2、3 或 4；三个位点 anchor 始终指向最表层节点。完整方案和公式见
[COORD_MODEL_DESIGN.md](COORD_MODEL_DESIGN.md)。

### 运行坐标基线

```bash
# 坐标专项测试
python -m pytest coordModel/tests -q

# 5-fold 纯监督主对比
python -m coordModel.scripts.run_train_cv \
    --config coordModel/configs/train_cv.yaml

# 固定 80/10/10 holdout
python -m coordModel.scripts.run_train_holdout \
    --config coordModel/configs/train_holdout.yaml
```

For a controlled feature ablation on the exact post-cutoff Hamiltonian graph
(`tau_H_quantile: 0.0`), use the dedicated configs below. These runs reuse
Hamiltonian-selected `edge_index`/`edge_shift`, but replace all Hamiltonian
node/edge values with element one-hot and periodic-distance RBF features.
They should therefore be reported as `Coord-HamGraph`, not as a strictly
Hamiltonian-free coordinate baseline.

```bash
python -m coordModel.scripts.run_train_cv \
    --config coordModel/configs/train_cv_ham_graph.yaml

python -m coordModel.scripts.run_train_holdout \
    --config coordModel/configs/train_holdout_ham_graph.yaml
```

CV 使用与 Hamiltonian 模型相同的 slab 排序、5-fold 划分、划分种子 42 和
训练种子 `[0, 1, 2]`。主对比为两种输入均从头监督训练；坐标 SSL 留作后续
独立扩展，不与主结果混合。


## 训练输出

所有训练产物写到项目根目录的 `runs/`(与模型代码分离),不进版本库:

- CV 微调:`runs/cv_<时间戳>/`,含 `config.json`、每折每 seed 的 `foldK_seedS.pt`(模型+standardizer+τ_H+划分)、`foldK_metrics.json`、`cv_summary.json`。
- Holdout 微调:`runs/holdout_<时间戳>/`,含共享划分副本、每 seed checkpoint 与 `holdout_summary.json`。
- CV SSL 预训练:默认 `runs/pretrain_backbone.pt`(通常用 `--out runs/pretrain_foldK.pt` 按折保存)。
- Holdout SSL 预训练:默认 `runs/pretrain_holdout_backbone.pt`;共享划分缓存位于 `runs/splits/holdout_80_10_10_seed42.json`。
- wandb 本地文件也落在 `runs/` 下。

坐标基线产物与 Hamiltonian 产物分离：

- 坐标 CV：`coord_runs/coord_cv_<时间戳>/`；
- 坐标 holdout：`coord_runs/coord_holdout_<时间戳>/`；
- 坐标 holdout 划分缓存：`coord_runs/splits/holdout_80_10_10_seed42.json`；
- 坐标模型的 wandb 本地文件也落在 `coord_runs/`。

## wandb

配置 `wandb.mode`(online/offline/disabled)与 `wandb.entity`。首次 online 需 `wandb login`。

## 防泄漏要点

- 划分按整 slab(5-fold),绝不按位点。
- `τ_H`、标准化统计、SSL 预训练都**只用当前折训练 slab**。
- 反向边 `(i,j,R)/(j,i,-R)` 在 cutoff 时成对保留。
- SSL 掩码位不泄漏自身输入([MASK] 真替换),onsite 重建强制对称。
