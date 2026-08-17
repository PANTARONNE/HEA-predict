# 基于自旋分辨 d 轨道 Hamiltonian 的 FCC(111) 高熵合金表面 N 吸附预测方案

## 1. 项目目标

构建一个面向周期性 FCC(111) 高熵合金表面的图神经网络，在不显式输入原子类型和原子间距离数值的条件下，利用最表层原子的坐标以及原子内、原子间的自旋分辨 d 轨道 Hamiltonian，预测所有已给定 FCC hollow 位点对 N 原子的吸附稳定性与吸附能。

当前任务限定为：

- 所有样本均为 FCC(111) 表面；
- 使用 OpenMX 完成 SCF 计算，并采用完全一致的 PAO 基组、轨道顺序和 Hamiltonian 生成流程；
- 采用共线自旋极化计算，不包含 SOC；
- 每个原子只保留五个 d 轨道，顺序固定为 `dxy, dyz, dz2, dxz, dx2-y2`；
- 图节点和 Hamiltonian 数据均只包含最表层原子；
- 原子间 Hamiltonian 带有晶胞平移索引；
- FCC hollow 位点坐标已经提供，不在本项目中重新生成；
- 输入模型前已经在上游预处理中完成 `H <- H - E_F S`；
- 不显式使用元素类型或原子序数；
- 不把原子间距离作为模型的连续输入特征；
- 坐标允许用于周期边界处理、hollow 位点检查、anchor 近邻归属以及必要的几何索引。

稳定吸附位点的输出为标量吸附能；无法稳定吸附、原始标签为 `+INF` 的位点作为“不稳定”类别处理，不能直接参与回归损失。

## 2. 当前模型选择

第一版采用普通的 Hamiltonian-aware message-passing neural network（MPNN），不采用 EquiformerV2。

主要依据如下：

1. 吸附能是旋转不变的标量；
2. 研究对象为同一种表面，并采用统一的晶胞和轨道坐标约定；
3. 所有样本使用相同基组、轨道顺序和 Hamiltonian 生成方式；
4. 普通 MPNN 的实现和训练成本明显低于 SO(3) 等变模型；
5. 可以先验证原始 Hamiltonian 矩阵是否已经包含足够的化学环境与成键信息。

这一选择依赖于所有样本的全局坐标轴、轨道顺序、轨道相位和能量参考确实一致。若后续发现模型对晶胞取向敏感，或需要泛化到不同晶面和旋转后的结构，再考虑 Hamiltonian-Equiformer 或显式旋转不变量方案。

## 3. 输入数据定义

### 3.1 结构信息

每个 slab 样本至少包含：

- 晶胞矩阵 `cell`，形状为 `[3, 3]`；
- 周期边界标记 `pbc`；
- 最表层原子坐标 `positions`，形状为 `[N, 3]`；
- 原子在原胞中的索引；
- 已提供的 FCC hollow 位点坐标 `site_positions`，形状为 `[N_site, 3]`，当前每个 slab 约有 16 个位点。

坐标不经过距离 RBF 或其他距离 embedding 输入 MPNN。坐标主要用于：

- 最小镜像和周期平移处理；
- 检查 FCC hollow 位点坐标；
- 确定构成 hollow 位点的三个表面原子；
- 识别重复的周期位点；
- 可选的数据质量检查。

### 3.2 自旋分辨 Hamiltonian

对于共线、自旋极化且无 SOC 的计算，每个 block 包含两个独立自旋通道：

\[
H^{\uparrow},\qquad H^{\downarrow}.
\]

每个原子内 d 轨道 block 为：

\[
H_{ii}^{\uparrow,dd},H_{ii}^{\downarrow,dd}\in\mathbb{R}^{5\times5},
\]

每个原子间 d 轨道 block 为：

\[
H_{ij}^{\uparrow,dd},H_{ij}^{\downarrow,dd}\in\mathbb{R}^{5\times5}.
\]

如果实际导出的矩阵为复数，则分别保留实部和虚部，不允许直接丢弃虚部。

五个 d 轨道的顺序固定为：

```text
(dxy, dyz, dz2, dxz, dx2-y2)
```

该顺序必须写入数据集元数据，并由数据加载测试验证矩阵下标映射。

### 3.3 建议的数据张量接口

每个 slab 建议整理为一个独立图样本：

| 字段 | 形状 | 含义 |
|---|---|---|
| `slab_id` | scalar/string | slab 唯一标识，用于分组划分 |
| `cell` | `[3, 3]` | 晶胞矩阵 |
| `positions` | `[N, 3]` | 最表层原子坐标 |
| `node_h` | `[N, 2, 5, 5]` | 已完成能量对齐的 onsite block；spin 维依次为 up/down |
| `edge_index` | `[2, E]` | 有向边的原胞节点索引 |
| `edge_shift` | `[E, 3]` | 每条边的整数晶胞平移向量 `R` |
| `edge_h` | `[E, 2, 5, 5]` | 已完成能量对齐的 `H_ij(R)`；spin 维依次为 up/down |
| `site_positions` | `[M, 3]` | 已提供的 FCC hollow 坐标 |
| `site_anchor_index` | `[M, 3]` | 每个位点的三个原胞 anchor 索引 |
| `site_anchor_shift` | `[M, 3, 3]` | 三个 anchor 的周期平移向量 |
| `adsorption_energy_raw` | `[M]` | 有限吸附能或原始 `+INF` 标签 |

建议在完成数据校验后缓存 `H_avg`、`H_spin`、`stable_mask` 和有限的 `energy_target`，避免训练时重复进行不可审计的转换。

## 4. Hamiltonian 预处理

### 4.1 能量参考

OpenMX PAO 为非正交基。所有结构在进入本项目之前，已在上游数据预处理中使用对应的 overlap block 完成：

\[
\widetilde H_{ij}^{\sigma}
=H_{ij}^{\sigma}-E_FS_{ij},
\qquad \sigma\in\{\uparrow,\downarrow\}.
\]

本项目的数据接口接收已经对齐的 `H_tilde`，不负责读取或处理 overlap matrix，也不把 `S` 作为模型输入。禁止在项目内部再次减去费米能级。建议上游统一转换为 eV；数据元数据中仍须记录 OpenMX 版本、`E_F`、对齐方法、原始单位和输出单位，以便审计和复现。

### 4.2 Hermitian 一致性

原子内 block 可进行数值对称化：

\[
H_{ii}\leftarrow\frac{H_{ii}+H_{ii}^{\dagger}}{2}.
\]

原子间 block 不应单独对称化。带周期平移索引时应检查：

\[
H_{ji}(-\mathbf R)=H_{ij}(\mathbf R)^{\dagger}.
\]

对于有向图，分别建立 `(i,j,R)` 和 `(j,i,-R)` 两条边，两个方向共享同一个边编码器。只有 `(i,i,R=0)` 是 onsite block；`i=j` 但 `R!=0` 表示同一原胞索引之间的跨晶胞相互作用，必须作为普通边保留。

### 4.3 自旋表示

推荐将 up/down 转换为自旋平均与自旋分裂：

\[
H^{\mathrm{avg}}=\frac{H^{\uparrow}+H^{\downarrow}}{2},
\qquad
H^{\mathrm{spin}}=\frac{H^{\uparrow}-H^{\downarrow}}{2}.
\]

二者与直接拼接 up/down 在信息量上等价，但更便于解释：

- `H_avg` 表示自旋平均的能级与轨道耦合；
- `H_spin` 表示交换分裂与磁性信息。

对于实数 Hamiltonian，每个节点或边的原始输入维度为：

```text
2 spin-derived channels x 5 x 5 = 50
```

不建议只保留 `H_avg`，因为这会丢失可能影响吸附能的磁性信息。

### 4.4 标准化

每个矩阵元通道使用训练集统计量进行标准化：

\[
H^{std}_{mn,c}=\frac{H_{mn,c}-\mu_{mn,c}}{\sigma_{mn,c}+\epsilon},
\]

其中 `c` 表示 `avg/spin` 通道。节点 block 和边 block 分别统计均值与标准差。

禁止对每个 block 单独除以其自身 Frobenius norm，因为这会删除 Hamiltonian 耦合的绝对强度。

标准化统计量只能从训练集计算，并随模型 checkpoint 一同保存。

有限的吸附能标签也建议使用当前训练折的均值和标准差进行标准化；验证和测试预测反变换回 eV 后再计算指标。分类标签不做数值标准化。

## 5. 基于 Hamiltonian 的图构建

### 5.1 节点

每个最表层原子对应一个节点。节点不包含元素类型 embedding，且节点 onsite 特征严格取 `(i,i,R=0)`。

节点初始特征由原子内 Hamiltonian 直接编码：

\[
x_i^{(0)}=
\mathrm{NodeEncoder}\left(
\operatorname{vec}(H_{ii}^{\mathrm{avg}}),
\operatorname{vec}(H_{ii}^{\mathrm{spin}})
\right).
\]

推荐的第一版节点编码器：

```text
Flatten(2 x 5 x 5)
-> Linear(50, hidden_dim)
-> LayerNorm
-> SiLU
-> Linear(hidden_dim, hidden_dim)
```

直接输入完整矩阵，而不是只输入 block 特征值。这样可以保留晶场分裂、非对角轨道混合以及不同 d 轨道之间的耦合信息。

### 5.2 边及 Hamiltonian cutoff

原子间相互作用强度定义为两个自旋通道的综合 Frobenius norm，例如：

\[
s_{ij}=\sqrt{
\frac{
\|H_{ij}^{\uparrow}\|_F^2+
\|H_{ij}^{\downarrow}\|_F^2
}{2\times25}
}.
\]

这里的 `H` 均指上游已经完成 `H - E_F S` 对齐的矩阵。当 `s_ij > tau_H` 时建立边。`tau_H` 只负责过滤较弱相互作用，不将原子间距离作为构图阈值。

为避免孤立节点和显存失控，推荐同时设置：

- 最小邻居数 `k_min=3`：低于该值时补充 Hamiltonian 强度最大的边；
- 最大邻居数 `k_max=12`：超过时只保留 Hamiltonian 强度最大的边；
- 周期镜像标识：保留边所对应的晶胞平移向量；
- 边强度连续门控（可选），减少硬 cutoff 附近的不连续性。

硬 cutoff 或 top-k 筛选时，`(i,j,R)` 与 `(j,i,-R)` 必须成对保留或成对删除，避免筛选过程破坏周期 Hermitian 对称关系。

`tau_H` 不预设脱离数据单位的固定数值。首轮实验根据每个训练折的非零 `s_ij` 分布选择若干分位点，并以验证性能、图连通性和平均节点度共同确定；验证和测试图只能使用该训练折确定的阈值。

边特征直接由原子间 Hamiltonian 编码：

\[
e_{ij}=
\mathrm{EdgeEncoder}\left(
\operatorname{vec}(H_{ij}^{\mathrm{avg}}),
\operatorname{vec}(H_{ij}^{\mathrm{spin}})
\right).
\]

推荐使用 MLP，而不是二维 CNN。矩阵行列表示特定轨道，不具备图像像素的平移局域性。

## 6. Message passing 主干网络

第一版采用带边特征和残差连接的普通 MPNN。第 `l` 层可写为：

\[
m_{ij}^{(l)}=
\phi_m^{(l)}
\left(
x_i^{(l)},x_j^{(l)},e_{ij}
\right),
\]

\[
m_i^{(l)}=\sum_{j\in\mathcal N(i)}m_{ij}^{(l)},
\]

\[
x_i^{(l+1)}=x_i^{(l)}+
\phi_u^{(l)}\left(x_i^{(l)},m_i^{(l)}\right).
\]

推荐首版超参数：

| 参数 | 推荐初值 | 后续搜索范围 |
|---|---:|---:|
| `hidden_dim` | 64 | 64, 128 |
| message-passing 层数 | 3 | 2, 3, 4, 6 |
| 激活函数 | SiLU | SiLU/GELU |
| 聚合方式 | sum | sum/mean |
| dropout | 0.1 | 0, 0.1, 0.2 |
| normalization | LayerNorm | LayerNorm/GraphNorm |
| optimizer | AdamW | AdamW |
| learning rate | `1e-3` | `3e-4`, `1e-3` |
| weight decay | `1e-5` | `1e-6`–`1e-4` |
| batch size | 4 slabs | 2–8 slabs |
| gradient clipping | 5.0 | 1.0–10.0 |
| early-stopping patience | 50 epochs | 30–100 epochs |

首版不输入距离 RBF、原子类型或元素 embedding。每个交叉验证折至少运行 3 个随机种子并报告均值与标准差，避免用单次随机初始化判断模型优劣。

## 7. FCC hollow 位点关联与读取

### 7.1 位点—原子关联

FCC hollow 位点坐标由数据集直接提供，本项目不负责枚举位点，也不输入显式的 FCC/HCP 类型标签。对每个位点，在二维周期边界下选择最近的三个最表层原子作为 anchor，并记录每个 anchor 对应的原胞索引和周期平移向量。

数据加载阶段必须检查：

- 每个位点恰好对应三个不同的 anchor；
- 三个 anchor 在周期展开后构成合理的 FCC(111) 表面三角形；
- 位点坐标位于该三角形内部并接近其中心；
- 原胞内不存在周期重复位点；
- 每个 slab 的位点数量符合数据记录，当前预期约为 16。

### 7.2 位点表示

对每个 hollow 位点 `s`，取构成该位点的三个表面原子最终表示：

\[
\{x_{s,1}^{(L)},x_{s,2}^{(L)},x_{s,3}^{(L)}\}.
\]

第一版采用对 anchor 排列不敏感的 pooling：

\[
z_s=\operatorname{concat}\left(
\sum_{a=1}^3x_{s,a}^{(L)},
\max_{a=1,2,3}x_{s,a}^{(L)}
\right).
\]

共享表示后接两个预测头：

\[
a_s=\mathrm{MLP}_{stable}(z_s),\qquad p_s=\sigma(a_s),
\qquad
\widehat E_{\mathrm{ads},s}=\mathrm{MLP}_{energy}(z_s),
\]

其中 `p_s` 表示能够稳定吸附的概率，能量头只对有限吸附能标签计算回归损失。当前 FCC hollow 不需要显式区分位点类型，因此首版只使用 `sum + max pooling`，不引入 site-query 节点。

## 8. 自旋交换对称性

在无外磁场的共线计算中，对整个结构同时交换 spin-up 和 spin-down 标签，吸附能应保持不变：

\[
H^{\uparrow}\leftrightarrow H^{\downarrow}.
\]

这等价于：

\[
H^{\mathrm{avg}}\rightarrow H^{\mathrm{avg}},
\qquad
H^{\mathrm{spin}}\rightarrow-H^{\mathrm{spin}}.
\]

首版通过全局自旋交换数据增强近似实现该对称性：

- 以一定概率对一个完整 slab 的所有节点和边同时交换 up/down；
- 标签保持不变；
- 绝不能对单个原子或单条边独立交换，否则会破坏相对磁序信息。

验证阶段应计算原样本与全局交换样本的预测差：

\[
\Delta_{spin}=|f(H^\uparrow,H^\downarrow)-f(H^\downarrow,H^\uparrow)|.
\]

若该误差明显，应考虑显式满足自旋交换不变性的编码器。

## 9. 训练目标和数据划分

### 9.1 吸附能定义

吸附物为 N 原子，标签来自吸附体系充分弛豫后的总能，定义为：

\[
E_{ads}=E_{slab+N}-E_{slab}-\frac{1}{2}E_{N_2}.
\]

模型输入来自对应清洁表面的最表层 Hamiltonian。所有标签必须使用相同的 N 覆盖度、超胞尺寸、N2 参考能、自旋设置和结构弛豫标准。

无法稳定吸附的位点在原始数据中记为 `+INF`。读取数据时必须立即转换为：

```text
stable_mask = isfinite(E_ads)
energy_target = E_ads if stable_mask else NaN/null
```

禁止把 IEEE `+INF` 直接送入标准化、MSE、MAE 或 Huber loss。模型采用共享主干、稳定性分类头和条件能量回归头：

\[
\mathcal L=
\lambda_{cls}\,\mathrm{BCEWithLogits}(a_s,y_s^{stable})+
\lambda_{reg}\,
\frac{\sum_s y_s^{stable}\,
\mathrm{Huber}(\widehat E_s,E_s)}
{\sum_s y_s^{stable}+\epsilon}.
\]

首版使用 `lambda_cls = lambda_reg = 1`，再根据两个任务的验证集损失尺度调整。若稳定/不稳定类别明显失衡，分类损失使用 class weight 或 focal loss。每个 slab 在总损失中等权，避免有效位点数量差异主导训练。

推理接口应优先返回：

```text
stable_probability, predicted_energy_if_stable
```

分类阈值由验证集选择。如果下游格式必须使用 `+INF`，只在输出后处理阶段将判为不稳定的位点映射为 `+INF`，模型内部始终使用有限数值。

### 9.2 数据划分

禁止随机按位点划分训练集与测试集，因为同一 slab 上的位点共享大量节点和 Hamiltonian 信息，会产生数据泄漏。

当前数据约有 50 个 slab、每个 slab 约 16 个 FCC hollow 位点，总标签约 800 个。禁止随机按位点划分；至少应按完整 slab 分组：

```text
train slabs / validation slabs / test slabs
```

由于 slab 数量较少，推荐采用按 slab 分组的 5-fold cross-validation，并尽量平衡每折中的稳定/不稳定位点比例。如果需要独立最终测试集，应先锁定约 10 个完整 slab，剩余约 40 个 slab 用于分组交叉验证和超参数选择。测试集在所有超参数确定前不得参与标准化统计、阈值选择或 early stopping。

## 10. 评估指标

稳定性分类指标：

- ROC-AUC；
- PR-AUC；
- balanced accuracy；
- F1、precision 和 recall；
- confusion matrix。

有限能量标签上的回归指标：

- MAE，单位 eV；
- RMSE，单位 eV；
- `R^2`；
- 最大绝对误差；
- 按 slab 统计的 MAE；
- 按局部环境或吸附能区间分组的 MAE。

建议同时评估：

- 同一 slab 内位点能量排序的 Spearman 相关系数；
- 最稳定吸附位点 top-k 命中率；
- 同一 slab 中最优稳定位点的识别准确率；
- 全局 spin-up/down 交换前后的预测差；
- 不同 Hamiltonian cutoff 下的稳定性；
- 图中孤立节点比例和平均节点度。

## 11. 必要消融实验

至少进行以下对比：

1. `H_avg` only 与 `H_avg + H_spin`；
2. onsite `H_ii` only、edge `H_ij` only、二者同时使用；
3. 完整矩阵元与仅使用特征值/矩阵范数；
4. 不同 Hamiltonian cutoff `tau_H`；
5. mean、sum、sum+max hollow pooling；
6. 2、3、4、6 层 message passing；
7. 是否进行全局自旋交换增强；
8. 普通 MPNN 与不使用 message passing 的局部三原子基线；
9. 单纯删除 `+INF` 样本与“分类 + 条件回归”多任务方案。

这些实验用于回答三个核心问题：

- 原始矩阵的非对角信息是否有贡献；
- 磁性信息是否能改善吸附能预测；
- 长程 Hamiltonian message passing 是否优于只读取三个表面原子。

## 12. 数据质量检查

在训练前必须自动检查：

- 所有 block 是否均为 `5 x 5`；
- up/down 通道是否均存在；
- 输入矩阵和坐标是否出现 NaN 或 Inf；
- `H_ii` 的 Hermitian 误差；
- `H_ji - H_ij^dagger` 的误差；
- 轨道顺序和单位是否一致；
- 能量参考是否一致；
- 周期边的平移向量是否正确；
- 每个 hollow 是否恰好关联三个 anchor；
- 是否存在重复 hollow 位点；
- 每个 slab 的图是否存在异常孤立节点；
- 自旋分裂是否与体系磁性预期一致；
- `+INF` 是否只出现在目标标签中，并在读取后正确转换成 `stable_mask`；
- 每折训练、验证和测试 slab 是否完全不重叠。

建议把数据检查结果保存为独立报告，任何违反硬性条件的样本都不进入训练。

## 13. 推荐实施顺序

### 阶段 A：数据审计

1. 明确 Hamiltonian 文件格式和轨道顺序；
2. 检查上游是否正确执行 `H - E_F S`，本项目不重复处理 overlap；
3. 检查 up/down、Hermitian 关系及能量单位；
4. 实现已提供 FCC hollow 坐标与三个 anchor 的周期关联检查；
5. 确定按 slab 划分的数据清单。

### 阶段 B：最小基线

1. 实现节点和边 Hamiltonian flatten + MLP encoder；
2. 实现 Hamiltonian cutoff 图；
3. 实现 3 层 residual MPNN；
4. 实现三 anchor 的 sum+max pooling；
5. 实现稳定性分类头和带 mask 的 Huber 回归头；
6. 使用分组 5-fold CV 评估分类、回归和按 slab 指标。

### 阶段 C：磁性与结构优化

1. 加入 `H_spin`；
2. 加入全局 up/down 交换增强；
3. 搜索 `tau_H`、层数和 hidden dimension；
4. 比较硬 cutoff 与连续 Hamiltonian gate；
5. 根据消融结果决定是否引入显式自旋交换不变编码。

### 阶段 D：模型升级判据

只有出现下列情况时再考虑 Equiformer 或更复杂的矩阵等变模型：

- 需要泛化到不同晶面或晶胞取向；
- 旋转/轨道坐标变化造成明显预测漂移；
- 普通 MPNN 无法充分利用 d 轨道方向信息；
- 后续任务需要预测力或方向相关性质。

## 14. 已确认约定与实施前检查

已确认约定：

1. OpenMX SCF、PAO 基组、共线自旋极化且无 SOC；
2. 上游数据预处理负责提取 overlap 并执行 `H - E_F S`；本项目只读取对齐后的 Hamiltonian；
3. d-only `5 x 5` block，顺序为 `dxy, dyz, dz2, dxz, dx2-y2`；
4. FCC(111) 表面，图和 Hamiltonian 均只包含最表层原子；
5. 周期 Hamiltonian 已带晶胞平移索引；
6. 只预测数据集中已提供坐标的 FCC hollow，不提供额外位点类型标签；
7. 吸附物为 N，输入为清洁表面 Hamiltonian，目标为弛豫后的吸附能；
8. 原始 `+INF` 表示无法稳定吸附，使用稳定性分类和有限标签条件回归；
9. 当前约 50 个 slab、每个 slab 约 16 个位点；
10. 位点采用三个 anchor 的简单 `sum + max pooling`。

实施前仍需通过数据审计而非人工假设确认：

- OpenMX 导出矩阵的数值类型、能量单位及上游对齐结果；
- 所有 slab 的表面法向、面内晶胞方向和轨道坐标系一致；
- `H_ji(R) = H_ij(-R)^dagger` 的周期 Hermitian 关系；
- N 覆盖度、超胞尺寸、N2 参考能和弛豫收敛标准一致；
- “无法稳定吸附”的物理判据一致，例如弛豫后迁移到其他位点或脱附可记为不稳定；单纯电子/离子步未收敛属于无效或缺失数据，默认应排除，不能直接作为不稳定标签；
- 不同 slab 的初始磁矩设置和最终磁态经过一致性检查。

## 15. 当前方案摘要

当前推荐方案为：

```text
周期性 FCC(111) 高熵合金表面
+ 原子坐标（仅用于周期和位点索引）
+ 自旋分辨 d-only onsite/inter-site Hamiltonian
        |
        v
统一能量参考、Hermitian 检查、训练集通道标准化
        |
        v
H_ii(avg, spin) -> Node MLP
H_ij(avg, spin) -> Hamiltonian cutoff + Edge MLP
        |
        v
3-layer residual edge-aware MPNN
        |
        v
每个 hollow 的三个 anchor 原子 sum+max pooling
        |
        v
stable head -> stable probability
+ masked energy head -> adsorption energy if stable
```

该方案不显式输入元素类型和距离特征，保留完整 d 轨道矩阵元及其自旋信息，并通过按 slab 分组交叉验证、全局自旋交换增强、`+INF` 掩码多任务学习和必要消融实验控制数据泄漏与模型偏差。

## 16. 实施交付物

后续实现至少应包含：

1. OpenMX 预处理结果的数据读取器和 schema 校验；
2. 周期 Hamiltonian 边、反向边及 Hermitian 一致性测试；
3. FCC hollow 与三个周期 anchor 的关联模块；
4. 仅使用训练折统计量的特征与目标标准化模块；
5. Hamiltonian cutoff 构图和图统计报告；
6. 节点/边 MLP、残差 MPNN、`sum + max` pooling；
7. 稳定性分类与 masked energy regression 双头模型；
8. slab-grouped 数据划分和 5-fold CV 训练脚本；
9. 分类、回归、位点排序和自旋交换一致性评估脚本；
10. 配置文件、随机种子、checkpoint、训练日志及消融实验记录。

## 17. 首版验收标准

在讨论模型精度之前，首版实现必须满足以下正确性条件：

- 数据加载后没有输入 NaN/Inf，原始 `+INF` 已全部转换为分类标签和回归 mask；
- 训练、验证和测试之间没有 slab 重叠；
- 所有 onsite、周期边、反向边和轨道下标通过单元测试；
- 对每个 slab，全局交换 up/down 后标签不变，模型预测差被记录；
- 每个 FCC hollow 恰好关联三个正确的周期 anchor；
- 标准化与 `tau_H` 只使用当前训练折数据确定；
- 回归指标只在有限标签上计算，分类指标在全部位点上计算；
- 模型能够在一个小数据子集上过拟合，证明数据流、mask 和梯度链路正确；
- 至少完成局部三原子基线和完整 MPNN 的对照。

具体 MAE 或分类阈值不在没有基线结果时预先设定。首轮目标是获得无泄漏、可复现的 5-fold CV 基线，再据此设定工程验收阈值。

## 18. OpenMX 参考

- [OpenMX Interface for developers](https://www.openmx-square.org/openmx_man3.9/node213.html)：`scfout` 中 Hamiltonian、overlap 和 density matrix 的读取接口。
- [OpenMX 非正交基中的 Hamiltonian 与 overlap](https://www.openmx-square.org/tech_notes/tech20-1_0/tech20-1_0.html)：广义本征值问题 `Hc = epsilon S c` 的定义。
