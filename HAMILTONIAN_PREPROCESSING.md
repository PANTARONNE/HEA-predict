# OpenMX 自旋分辨 d 轨道 Hamiltonian 上游预处理与保存规范

## 1. 目的与适用范围

本文档规定如何把 OpenMX `scfout` 中的共线自旋 Hamiltonian 和 overlap 数据处理为模型可直接读取的：

```text
node_h_aligned  [N, 2, 5, 5]
edge_h_aligned  [E, 2, 5, 5]
```

两个张量仍保留独立的 spin-up 和 spin-down 通道。模型训练阶段再按需要转换为 `H_avg` 和 `H_spin`。

当前数据范围为：

- OpenMX SCF；
- PAO 非正交基组；
- 共线、自旋极化、无 SOC；
- FCC(111) 周期表面；
- 只保留最表层原子；
- 每个原子只保留五个 d 轨道；
- 轨道顺序固定为 `dxy, dyz, dz2, dxz, dx2-y2`；
- 原子间 block 带整数晶胞平移索引；
- 输出统一采用 eV。

上游预处理只负责物理一致的数据提取、能量零点对齐、单位转换和质量检查，不负责训练集标准化、Hamiltonian cutoff 或图模型超参数选择。

## 2. 数据流总览

```text
OpenMX *.scfout
    |
    |-- 提取 H_up(i,j,R)、H_down(i,j,R)、S(i,j,R)
    |-- 提取 chemical potential E_F
    |-- 提取原子坐标、晶胞和邻接/周期索引
    v
按统一轨道顺序截取 d-d 5 x 5 block
    v
逐 block、逐自旋计算 H_aligned = H - E_F * S
    v
Hartree -> eV
    v
区分 onsite 与周期/原子间 block
    |-- (i,i,R=0)  -> node_h_aligned
    `-- 其余记录     -> edge_h_aligned
                         + edge_index
                         + edge_shift
    v
周期 Hermitian、单位、自旋差和索引检查
    v
写入 HDF5 + 元数据 + 质量检查报告
    v
模型加载器：up/down -> avg/spin
```

## 3. OpenMX 原始输入

### 3.1 每个 slab 必须提取的内容

每个 slab 至少需要：

| 数据 | 建议形状 | 含义 |
|---|---|---|
| `fermi_energy` | scalar | OpenMX chemical potential，即该 slab 的 `E_F` |
| `h_up_raw` | `[B, 5, 5]` | d-d spin-up Hamiltonian block |
| `h_down_raw` | `[B, 5, 5]` | d-d spin-down Hamiltonian block |
| `overlap_raw` | `[B, 5, 5]` | 与 Hamiltonian 完全同索引的 d-d overlap block |
| `block_src` | `[B]` | block 源原子索引 `i` |
| `block_dst` | `[B]` | block 目标原子索引 `j` |
| `block_shift` | `[B, 3]` | 目标原子镜像的整数晶胞平移 `R` |
| `cell` | `[3, 3]` | 晶胞矩阵 |
| `positions` | `[N_all, 3]` | 原胞原子坐标 |
| `surface_atom_index` | `[N]` | 被选为最表层的原始原子索引 |

这里 `B` 是提取出的 block 数量，包含 onsite、原胞内原子间 block 和跨周期边界 block。

### 3.2 block 的统一键

每个 block 使用四元组标识：

```text
(i, j, R)
```

其中：

- `i` 是源原子，位于参考原胞；
- `j` 是目标原子的原胞索引；
- `R = [n1, n2, n3]` 是目标原子相对参考原胞的整数晶格平移；
- 对应物理矩阵为 `H_ij(R)` 和 `S_ij(R)`。

目标原子镜像的笛卡尔坐标为：

\[
\mathbf r_j^{image}=\mathbf r_j+\mathbf R\,\mathbf A,
\]

其中晶格矢量按 `cell = A` 的行存储。相应边位移为：

\[
\mathbf r_{ij}=\mathbf r_j+\mathbf R\,\mathbf A-\mathbf r_i.
\]

`R` 是周期拓扑索引，不是模型的距离输入。

### 3.3 自旋和 overlap 约定

共线、无 SOC 时：

\[
H=\begin{pmatrix}H^\uparrow&0\\0&H^\downarrow\end{pmatrix}.
\]

因此每个 `(i,j,R)` 需要两份 Hamiltonian block。PAO overlap 在当前情形下不区分自旋，同一个 `S_ij(R)` 同时用于 up 和 down 对齐。

每个 slab 使用 OpenMX 给出的一个公共 chemical potential `E_F`，不能分别为 up/down 人为指定两个费米能级。

## 4. d 轨道 block 提取

### 4.1 固定轨道顺序

输出矩阵的行列必须固定为：

```text
0: dxy
1: dyz
2: dz2
3: dxz
4: dx2-y2
```

对 Hamiltonian 和 overlap 必须使用完全相同的下标映射：

\[
H_{dd}=H[d\_idx,d\_idx],\qquad
S_{dd}=S[d\_idx,d\_idx].
\]

不允许根据数值大小重新排序轨道，也不允许对每个样本独立对角化 onsite block。

### 4.2 只保留最表层原子

首先建立原始 OpenMX 原子索引到表层图节点索引的映射：

```text
global_to_surface[openmx_atom_id] -> graph_node_id
```

仅保留满足下列条件的 block：

```text
i in surface_atom_index
j in surface_atom_index
```

筛选表层原子后再把 `i,j` 重编号为连续范围 `[0,N-1]`。原始 OpenMX 原子索引建议另外保存，便于追踪。

## 5. 费米能级对齐

### 5.1 正确公式

OpenMX PAO 是非正交基，Kohn-Sham 方程为：

\[
Hc=\varepsilon Sc.
\]

因此相对费米能级对齐必须写成：

\[
\widetilde H_{ij}^{\uparrow}(\mathbf R)
=H_{ij}^{\uparrow}(\mathbf R)-E_FS_{ij}(\mathbf R),
\]

\[
\widetilde H_{ij}^{\downarrow}(\mathbf R)
=H_{ij}^{\downarrow}(\mathbf R)-E_FS_{ij}(\mathbf R).
\]

这里 `E_F * S` 是标量与整个 `5 x 5` overlap block 的乘积。

### 5.2 必须遵守的规则

- 对每一个 onsite 和 offsite/周期 block 都执行变换；
- 对整个 `5 x 5` block 逐元素相减，包括非对角元素；
- up/down 使用同一个 `E_F` 和同一个 `S`；
- 不得用 `H - E_F I` 替代；
- 不得只对 onsite 对角元素减去 `E_F`；
- 不得遗漏 `i=j, R!=0` 的跨晶胞 block；
- 不得在本项目的模型加载阶段再次执行能量对齐。

### 5.3 运算顺序和单位

若 OpenMX 导出的 `H` 和 `E_F` 均为 Hartree，推荐先在 Hartree 下完成减法，再转换成 eV：

\[
\widetilde H_{eV}
=\left(H_{Ha}-E_{F,Ha}S\right)C_{Ha\rightarrow eV},
\]

其中建议把转换常数作为预处理版本的一部分显式记录，例如：

```text
C_Ha_to_eV = 27.211386245988
```

禁止混用以 Hartree 表示的 `H` 和以 eV 表示的 `E_F`。`S` 无量纲。

### 5.4 与自旋平均/自旋分裂的关系

对齐后：

\[
H^{avg}=\frac{\widetilde H^\uparrow+\widetilde H^\downarrow}{2},
\qquad
H^{spin}=\frac{\widetilde H^\uparrow-\widetilde H^\downarrow}{2}.
\]

由于 `E_F S` 对两自旋完全相同：

\[
H^{spin}=\frac{H^\uparrow-H^\downarrow}{2}.
\]

即费米能级对齐只改变 `H_avg`，不改变 `H_spin`。尽管如此，上游仍保存 up/down，而不是只保存 avg/spin，以保留原始自旋通道的可追溯性。

## 6. onsite 与 edge 的划分

### 6.1 节点 onsite block

只有下列记录属于节点 onsite：

```text
i == j and R == [0, 0, 0]
```

将其写入：

```text
node_h_aligned[i, 0, :, :] = H_tilde_up(i, i, 0)
node_h_aligned[i, 1, :, :] = H_tilde_down(i, i, 0)
```

最终形状为：

```text
node_h_aligned: [N, 2, 5, 5]
spin axis:       0=up, 1=down
```

每个表层节点必须恰好有一份 `(i,i,0)` block。若缺失或重复，样本不得直接进入训练。

### 6.2 原子间与周期 edge block

除 `(i,i,0)` 之外的所有保留 block 都作为候选边，包括：

- `i != j, R = 0`：原胞内不同原子间相互作用；
- `i != j, R != 0`：不同原子的跨晶胞相互作用；
- `i == j, R != 0`：一个原子与其周期镜像之间的相互作用。

每条边保存：

```text
edge_index[:, e]       = [i, j]
edge_shift[e, :]       = [n1, n2, n3]
edge_h_aligned[e, 0]   = H_tilde_up(i, j, R)
edge_h_aligned[e, 1]   = H_tilde_down(i, j, R)
```

最终形状为：

```text
edge_index:       [2, E]       integer
edge_shift:       [E, 3]       integer
edge_h_aligned:   [E, 2, 5, 5]
spin axis:         0=up, 1=down
```

`edge_shift` 只用于区分周期 block、构造反向边和检查索引。当前普通 MPNN 不把它作为数值特征输入边 MLP。

### 6.3 周期反向边

若存在 `(i,j,R)`，应存在反向记录 `(j,i,-R)`，并满足：

\[
\widetilde H_{ji}^{\sigma}(-\mathbf R)
=\widetilde H_{ij}^{\sigma}(\mathbf R)^\dagger.
\]

相应关系为：

```text
edge_index_reverse = [j, i]
edge_shift_reverse = -edge_shift
```

优先使用 OpenMX 中实际导出的反向 block。若数据格式只给出一个方向，允许在预处理阶段由共轭转置补出反向边，但必须在元数据中记录 `reverse_edge_generated=true`，且不能同时保留重复记录。

### 6.4 去重规则

一条边的唯一键为：

```text
(i, j, n1, n2, n3)
```

相同 `edge_index=[i,j]` 但 `edge_shift` 不同的记录不是重复边。只有完整键相同才视为重复；重复键对应的矩阵不一致时应报错，而不是静默平均。

## 7. 推荐保存格式

### 7.1 两层保存策略

推荐保留两类文件：

1. **审计层**：原始 `scfout`，以及可选的原始 d-block、`S` 和 `E_F`；
2. **模型就绪层**：已完成对齐和单位转换的 `node_h_aligned`、`edge_h_aligned` 及索引。

模型就绪文件不需要把 `S` 作为模型输入，但不能删除原始 `scfout`，否则难以复核对齐过程。

### 7.2 HDF5 目录建议

当前约 50 个 slab，推荐使用一个 HDF5 文件，每个 slab 一个 group：

```text
hea_fcc111_n.h5
├── slab_0001
│   ├── attrs
│   │   ├── source_code = "OpenMX"
│   │   ├── openmx_version
│   │   ├── spin_mode = "collinear"
│   │   ├── soc = false
│   │   ├── input_energy_unit = "Hartree"
│   │   ├── output_energy_unit = "eV"
│   │   ├── energy_reference = "fermi_level"
│   │   ├── alignment = "H_aligned = H_raw - E_F * S"
│   │   ├── fermi_energy_raw
│   │   ├── hartree_to_ev
│   │   ├── orbital_order = ["dxy","dyz","dz2","dxz","dx2-y2"]
│   │   └── preprocessing_version
│   ├── cell                         [3, 3]
│   ├── pbc                          [3]
│   ├── positions                    [N, 3]
│   ├── openmx_atom_index            [N]
│   ├── node_h_aligned               [N, 2, 5, 5]
│   ├── edge_index                   [2, E]
│   ├── edge_shift                   [E, 3]
│   ├── edge_h_aligned               [E, 2, 5, 5]
│   ├── site_positions               [M, 3]
│   └── adsorption_energy_raw        [M]
├── slab_0002
└── ...
```

若 FCC hollow 的三个 anchor 已在上游确定，还应保存：

```text
site_anchor_index    [M, 3]
site_anchor_shift    [M, 3, 3]
```

### 7.3 dtype 建议

```text
node_h_aligned     float64  # 上游保存，便于审计
edge_h_aligned     float64
cell/positions     float64
edge_index         int64
edge_shift         int32 或 int64
```

模型加载后可以转换为 `float32` 训练。若存储空间压力明显，也可以额外生成 float32 的训练缓存，但 float64 审计文件应保留。

### 7.4 不建议使用的形式

不建议把每个矩阵展平成无索引 CSV 行，原因包括：

- 难以可靠表示 `R` 和多重周期边；
- 容易丢失轨道顺序、spin 轴和矩阵形状；
- 元数据和版本难以绑定；
- 大量文本解析慢且浮点精度不稳定。

如需人工检查，可以另行导出少量 TSV/JSON 摘要，但不作为训练主数据源。

## 8. 上游处理伪代码

下面的伪代码只表达数据逻辑，不绑定具体 OpenMX 解析器：

```python
HA_TO_EV = 27.211386245988
D_ORDER = ["dxy", "dyz", "dz2", "dxz", "dx2-y2"]

raw = read_openmx_scfout(path)
ef = raw.chemical_potential_hartree
surface_map = build_surface_atom_map(raw, surface_atom_ids)

node_h = full((num_surface_atoms, 2, 5, 5), nan, dtype=float64)
edges = {}

for block in raw.blocks:
    if block.i not in surface_map or block.j not in surface_map:
        continue

    i = surface_map[block.i]
    j = surface_map[block.j]
    R = tuple(block.cell_shift)

    h_up = select_d_block(block.h_up, D_ORDER)
    h_dn = select_d_block(block.h_down, D_ORDER)
    s_dd = select_d_block(block.overlap, D_ORDER)

    h_up_aligned = (h_up - ef * s_dd) * HA_TO_EV
    h_dn_aligned = (h_dn - ef * s_dd) * HA_TO_EV
    h_pair = stack([h_up_aligned, h_dn_aligned], axis=0)

    if i == j and R == (0, 0, 0):
        require_node_slot_empty(node_h, i)
        node_h[i] = h_pair
    else:
        key = (i, j, *R)
        require_key_absent_or_identical(edges, key, h_pair)
        edges[key] = h_pair

require_all_finite(node_h)
require_all_node_slots_present(node_h)
validate_or_generate_reverse_edges(edges)

edge_keys = sorted(edges)
edge_index = array([[k[0], k[1]] for k in edge_keys]).T
edge_shift = array([k[2:5] for k in edge_keys])
edge_h = stack([edges[k] for k in edge_keys], axis=0)

write_hdf5(
    node_h_aligned=node_h,
    edge_index=edge_index,
    edge_shift=edge_shift,
    edge_h_aligned=edge_h,
    metadata=metadata,
)
```

不要把上述 `sorted(edges)` 的次序当作跨文件永久语义；永久对应关系由同一文件内相同位置的 `edge_index[:,e]`、`edge_shift[e]` 和 `edge_h_aligned[e]` 共同定义。

## 9. 上游质量检查

### 9.1 形状与有限性

每个 slab 必须满足：

```text
node_h_aligned.shape == (N, 2, 5, 5)
edge_index.shape      == (2, E)
edge_shift.shape      == (E, 3)
edge_h_aligned.shape  == (E, 2, 5, 5)
```

所有 Hamiltonian、坐标和晶胞数值必须为有限值。`+INF` 只允许出现在原始吸附标签中，不能出现在 `node_h_aligned` 或 `edge_h_aligned`。

### 9.2 onsite Hermitian 检查

对每个节点和自旋检查：

\[
\delta_{onsite}=
\frac{\|H_{ii}(0)-H_{ii}(0)^\dagger\|_F}
{\|H_{ii}(0)\|_F+\epsilon}.
\]

只允许修正浮点舍入量级的小误差。若误差明显，优先检查轨道索引和数据解析，不应直接强制对称化掩盖问题。

### 9.3 周期 Hermitian 检查

对每条 `(i,j,R)` 及两个自旋检查：

\[
\delta_{edge}=
\frac{\|H_{ji}(-R)-H_{ij}(R)^\dagger\|_F}
{\max(\|H_{ij}(R)\|_F,\|H_{ji}(-R)\|_F)+\epsilon}.
\]

报告最大值、均值、分位数和失败边的完整键。

### 9.4 对齐前后自旋差检查

应满足：

\[
(\widetilde H^\uparrow-\widetilde H^\downarrow)_{eV}
=(H^\uparrow-H^\downarrow)_{Ha}C_{Ha\rightarrow eV}.
\]

该检查可以快速发现 up/down 使用了不同 `S`、单位或 `E_F` 的错误。

### 9.5 广义本征值抽查

建议选取至少一个代表性 slab，用所有轨道的完整 `H(k)` 和 `S(k)` 做严格抽查，而不是只用 d-only 子块：

\[
H(\mathbf k)c_n=\varepsilon_n(\mathbf k)S(\mathbf k)c_n,
\]

\[
\widetilde H(\mathbf k)c_n
=(\varepsilon_n(\mathbf k)-E_F)S(\mathbf k)c_n.
\]

对齐后本征值应等于原本征值减去 `E_F`。该检查用于验证整个提取和周期重构过程；d-only 截断子空间的本征值不要求复现完整 OpenMX 能带。

### 9.6 图索引检查

- 每个节点恰好一份 `(i,i,0)`；
- `i=j,R!=0` 被保留为 edge；
- 每条 edge 有唯一完整键；
- `edge_index` 范围在 `[0,N-1]`；
- slab 面内周期时通常 `edge_shift[:,2]=0`，异常值需要核查；
- 反向边使用 `-R`；
- `edge_h_aligned[e]` 与同位置的 `edge_index/edge_shift` 始终同步排序。

### 9.7 建议质量报告

每个 slab 输出一条摘要：

```text
slab_id
N_surface_atoms
N_edges
fermi_energy_raw
input/output_unit
max_onsite_hermitian_error
max_edge_hermitian_error
missing_reverse_edges
duplicate_edge_keys
nonfinite_count
preprocessing_version
status: pass/fail
```

失败样本进入隔离清单，不得静默进入训练集。

## 10. 模型加载阶段

### 10.1 up/down 转换

模型加载器读取：

```text
node_h_aligned  [N, 2, 5, 5]
edge_h_aligned  [E, 2, 5, 5]
```

并计算：

```python
node_h_avg  = 0.5 * (node_h_aligned[:, 0] + node_h_aligned[:, 1])
node_h_spin = 0.5 * (node_h_aligned[:, 0] - node_h_aligned[:, 1])
edge_h_avg  = 0.5 * (edge_h_aligned[:, 0] + edge_h_aligned[:, 1])
edge_h_spin = 0.5 * (edge_h_aligned[:, 0] - edge_h_aligned[:, 1])

node_h_features = stack([node_h_avg, node_h_spin], dim=1)
edge_h_features = stack([edge_h_avg, edge_h_spin], dim=1)
```

模型输入形状仍为：

```text
node_h_features [N, 2, 5, 5]  # channel: avg, spin
edge_h_features [E, 2, 5, 5]  # channel: avg, spin
```

### 10.2 全局自旋交换增强

训练时对一个完整 slab 同时交换：

```text
up <-> down
```

等价于：

```text
H_avg  -> H_avg
H_spin -> -H_spin
```

不能逐节点或逐边独立交换自旋通道。

### 10.3 训练折标准化

矩阵元标准化必须在模型训练阶段，且只使用当前训练折统计量：

\[
H^{std}_{mn,c}=
\frac{H_{mn,c}-\mu_{mn,c}^{train}}
{\sigma_{mn,c}^{train}+\epsilon}.
\]

节点和边分别统计，`avg` 和 `spin` 分通道统计。验证集和测试集只能使用训练折得到的统计量。

## 11. 上游禁止执行的操作

上游预处理不得：

- 按单个 block 除以自身 Frobenius norm；
- 使用全数据集均值/标准差标准化矩阵元；
- 根据全部数据确定 Hamiltonian cutoff；
- 删除弱耦合边或执行 top-k；
- 丢弃 up/down 中任一通道；
- 只保存 `H_avg` 而无法恢复 up/down；
- 对 onsite block 做样本依赖的对角化或轨道重排；
- 把 `edge_shift` 当作笛卡尔坐标或距离；
- 将原始 `+INF` 标签用于任何数值标准化。

Hamiltonian cutoff、top-k、训练折标准化和 `+INF` mask 均由模型项目处理。

## 12. 版本与复现要求

预处理输出必须能追溯到：

- 原始 `scfout` 文件及其校验和；
- OpenMX 版本；
- PAO 基组/物种定义；
- d 轨道下标映射；
- 表层原子选择规则；
- 费米能级来源；
- Hartree-to-eV 常数；
- 反向边是否由程序生成；
- 预处理代码的 Git commit 或版本号；
- 质量检查报告。

建议每次预处理生成不可变的 `preprocessing_manifest.json`，不要用同一版本号覆盖已有数据。

## 13. 最终接口摘要

模型就绪的核心输入为：

```text
node_h_aligned[i, spin, m, n]
    i:     表层原子节点
    spin:  0=up, 1=down
    m,n:   dxy, dyz, dz2, dxz, dx2-y2

edge_index[:, e] = [i, j]
edge_shift[e]    = R
edge_h_aligned[e, spin, m, n]
    e:     对应唯一键 (i,j,R)
    spin:  0=up, 1=down
    m,n:   dxy, dyz, dz2, dxz, dx2-y2
```

其中：

\[
H_{aligned}^{\sigma}(i,j,R)
=\left[H_{raw}^{\sigma}(i,j,R)-E_FS(i,j,R)\right]_{eV}.
\]

上游保存 up/down，模型侧转换 avg/spin；上游不做训练统计标准化，不做 cutoff，不删除弱边。

## 14. OpenMX 参考

- [OpenMX Interface for developers](https://www.openmx-square.org/openmx_man3.9/node213.html)：`scfout` 中 Hamiltonian、overlap 和 density matrix 的读取接口。
- [OpenMX 非正交基中的 Hamiltonian 与 overlap](https://www.openmx-square.org/tech_notes/tech20-1_0/tech20-1_0.html)：广义本征值问题 `Hc = epsilon S c` 的定义。
