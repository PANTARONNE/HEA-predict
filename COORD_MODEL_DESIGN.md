# 基于原子类型与原子间距离的 FCC(111) 高熵合金表面 N 吸附预测方案

## 1. 实验目标

本方案构建一个只显式使用**原子类型和原子间距离**的坐标图神经网络，预测
FCC(111) 高熵合金表面给定 FCC hollow 位点的 N 吸附能。它是
[MODEL_DESIGN.md](MODEL_DESIGN.md) 中 `hamModel/` Hamiltonian MPNN 的受控
对比基线。

核心问题是：在网络主干、位点读出、标签、数据划分和训练协议尽量一致时，
Hamiltonian 表示相对于常规元素—几何表示能够提供多少额外预测能力。

第一版实验限定为：

- 使用洁净、松弛后的 slab 结构，不使用任何吸附后结构；
- 默认只使用最表层 16 个原子；
- 节点显式输入元素类别；
- 边显式输入周期性原子间距离的径向基展开；
- 不读取或派生任何 Hamiltonian、overlap、自旋或轨道特征；
- 使用已有 FCC 位点的三个表面 anchor，不重新搜索或分类位点；
- 只回归有限吸附能，不建立稳定性分类头；
- 主实验采用纯监督、从头训练，不使用 SSL 预训练。

## 2. 受控比较原则

坐标基线与 Hamiltonian 模型保持以下部分一致：

- 每个 slab 作为一个图样本，划分严格按完整 slab 进行；
- 默认图节点均为最表层 16 个原子；
- 隐藏维度为 64，使用 3 层残差 edge-aware MPNN；
- 消息聚合为 sum，激活为 SiLU，归一化为 LayerNorm；
- dropout 为 0.1；
- 每个位点使用三个 anchor 节点的 `sum + max` 池化；
- 使用相同结构的标量能量回归头；
- 使用相同的目标标准化、slab 加权 Huber 损失和回归指标；
- 5-fold 划分种子为 42，每折训练种子为 `[0, 1, 2]`。

两种模型不可避免的差别仅位于输入表示与构图依据：Hamiltonian 模型根据
原子内/原子间 Hamiltonian 编码节点和边；坐标模型根据元素类别和几何距离
编码节点和边。

## 3. 数据来源与防泄漏约束

### 3.1 输入文件

每个 slab 的坐标模型输入来自：

- `structures/01_relaxed_slab.cif`：洁净 slab 的晶胞、元素和松弛后坐标；
- `metadata/top_atoms.jsonl`：最表层原子的原子 ID、元素和 CIF 索引；
- `metadata/fcc_sites.jsonl`：每个位点的三个 `top_atom_ids`；
- `adsorbates/N/site_XXXX/adsorption_energy.json`：监督标签。

数据读取模块不会打开 `openmx_slab/hamiltonian_d_surface.npz`。测试会把
`numpy.load` 替换为直接报错的函数，并验证坐标数据仍可完整读取，以防止后续
修改无意间引入 Hamiltonian 依赖。

### 3.2 禁止使用的数据

坐标基线不读取：

- Hamiltonian 或 overlap block；
- 费米能级、自旋通道、轨道标签或 OpenMX 基组信息；
- `adsorbates/.../01_relaxed_adsorbate.cif` 等吸附后结构；
- 吸附位点的能量状态或由目标值派生的特征。

吸附后几何已经受到目标吸附过程影响，若作为输入会造成标签泄漏，因此只使用
未放置吸附物的洁净松弛表面。

## 4. 节点选择与层数扩展

### 4.1 默认最表层

`top_atoms.jsonl` 明确定义 16 个最表层原子。默认配置为：

```yaml
data:
  n_surface_layers: 1
```

这 16 个原子按照 metadata 中的顺序放在节点索引 `0-15`，使
`fcc_sites.top_atom_ids` 可以稳定映射为 `[M, 3]` 的
`site_anchor_index`。

### 4.2 增加下层原子

`n_surface_layers` 可设置为 2、3 或 4。扩展时：

1. 最表层 16 个 metadata 节点始终排在最前；
2. 其余 CIF 原子按笛卡尔 `z` 从高到低选择；
3. 每增加一层增加 16 个节点；
4. 位点 anchor 仍只指向最表层节点；
5. 下层原子通过 MPNN 向表层传播局部化学与结构信息。

当前 43 个有效 slab 已验证在 1、2、3、4 层设置下均可成功构图。主实验固定
为一层；层数扩展应作为单独变量报告，不能与主结果混合。

## 5. 元素节点特征

数据集包含九种元素：

```text
Co, Cu, Fe, Ga, Mo, Ni, Sn, W, Zn
```

每个节点使用九维元素 one-hot。为了使输入编码器宽度和参数量与 Hamiltonian
模型保持一致，one-hot 后补零至 50 维：

\[
x_i^{\mathrm{raw}}\in\mathbb{R}^{50}.
\]

这里不把原子序数作为单个连续数值输入，因为连续原子序数会人为引入元素之间
的线性顺序关系。模型可通过第一层线性映射学习每种元素的隐表示。

节点编码器与 Hamiltonian 模型相同：

```text
Linear(50, 64)
-> LayerNorm
-> SiLU
-> Linear(64, 64)
```

编码器保留一个 50 维 mask token，以保持与 Hamiltonian 编码器的参数量完全
一致，并为未来的 masked-element SSL 扩展保留接口；纯监督训练不会使用它。

## 6. 周期距离构图

### 6.1 周期边界

FCC(111) slab 只在表面平面内周期重复，因此配置为：

```yaml
graph:
  pbc: [true, true, false]
```

设原子分数坐标为 `f_i` 和 `f_j`，晶胞矩阵为 `C`。对周期轴使用最小镜像：

\[
\Delta f_{ij}=f_j-f_i,
\qquad
R_{ij,k}=-\operatorname{round}(\Delta f_{ij,k}),\ k\in\{x,y\},
\]

\[
\Delta r_{ij}=(\Delta f_{ij}+R_{ij})C,
\qquad
d_{ij}=\|\Delta r_{ij}\|_2.
\]

`z` 方向不做周期回绕，避免跨真空层连接 slab 的上下表面。

模型不直接输入绝对坐标或笛卡尔方向向量，只输入标量距离。因此输入对整体平移
和旋转天然不变，也不会依赖 CIF 原点的选择。

### 6.2 邻接选择

默认参数为：

```yaml
graph:
  distance_cutoff: 5.0
  k_min: 3
  k_max: 12
```

构图流程如下：

1. 计算所有无序原子对的二维周期最小镜像距离；
2. 初始保留 `d_ij <= 5 Å` 的原子对；
3. 若某节点少于 3 个邻居，按距离从近到远补边；
4. 若某节点超过 12 个邻居，在不破坏 `k_min` 的前提下优先删除最长边；
5. 每个无序原子对生成 `(i,j,R)` 与 `(j,i,-R)` 两条有向边。

边的选择始终以无向原子对为单位，因此不会出现只保留一个方向的非对称情况。
一层主实验的全量审计结果为节点度数 8–12。

## 7. 距离边特征

标量距离使用 50 个 Gaussian radial basis functions 展开。中心
`c_k` 均匀覆盖 `[0,r_c]`：

\[
\phi_k(d)=\exp\left[-\frac{1}{2}
\left(\frac{d-c_k}{\Delta c}\right)^2\right].
\]

为减小硬截断处的不连续性，再乘余弦包络：

\[
g(d)=\frac{1}{2}\left[\cos\left(\frac{\pi d}{r_c}\right)+1\right],
\qquad 0\le d\le r_c.
\]

最终边输入为：

\[
e_{ij}^{\mathrm{raw}}=
g(d_{ij})[\phi_1(d_{ij}),\ldots,\phi_{50}(d_{ij})]
\in\mathbb{R}^{50}.
\]

边编码器与节点编码器采用相同的两层 MLP 结构。节点和边输入均为有界特征，
默认不额外标准化；吸附能标签仍只使用训练折统计量进行标准化。

## 8. Message-passing 主干

节点和边编码后均为 64 维。第 `l` 层消息传递为：

\[
m_{ij}^{(l)}=\phi_m^{(l)}
\left(x_i^{(l)},x_j^{(l)},e_{ij}\right),
\]

\[
m_i^{(l)}=\sum_{j\in\mathcal N(i)}m_{ij}^{(l)},
\]

\[
x_i^{(l+1)}=\operatorname{LayerNorm}\left[
x_i^{(l)}+\operatorname{Dropout}
\left(\phi_u^{(l)}(x_i^{(l)},m_i^{(l)})\right)
\right].
\]

模型使用三层 MPNN。消息 MLP 接收 `[x_i,x_j,e_ij]`，更新 MLP 接收
`[x_i,m_i]`；其维度、激活、残差、归一化和 dropout 均与 Hamiltonian 模型
一致。

## 9. FCC 位点读出

对位点 `s` 的三个最表层 anchor 节点，取最终节点表示
`x_{s,1},x_{s,2},x_{s,3}`。使用对 anchor 排列不敏感的池化：

\[
z_s=\operatorname{concat}\left(
\sum_{a=1}^{3}x_{s,a},
\max_{a=1}^{3}x_{s,a}
\right).
\]

`z_s` 为 128 维，随后经过：

```text
Linear(128, 64)
-> SiLU
-> Dropout(0.1)
-> Linear(64, 1)
```

得到该 FCC hollow 位点的标量吸附能预测。模型不显式输入 FCC/HCP 位点类别或
位点绝对坐标。

## 10. 标签、损失与指标

标签处理与 Hamiltonian 模型相同：

- 保留 671 个有限吸附能；
- 剔除 15 个 `+INF` 和 2 个 null 标签；
- 每个训练折单独计算吸附能均值和标准差；
- 验证和测试预测反标准化回 eV 后再计算指标。

训练使用逐位点 Huber loss。为避免具有更多有效位点的 slab 获得更大权重，
先在每个 slab 内对位点损失求平均，再在 batch 内对 slab 求平均。

报告指标包括 MAE、RMSE、最大绝对误差、R²、slab 平均 MAE、slab 内
Spearman 相关和最佳位点 top-1 命中率。主模型选择指标为验证集 MAE。

## 11. 训练与评估协议

### 11.1 5-fold 主实验

主实验采用 slab-grouped 5-fold CV：

- 43 个有效 slab；
- 划分种子 42；
- 每折三个模型初始化种子 `[0,1,2]`；
- batch size 2；
- AdamW；
- backbone learning rate `1e-4`；
- head learning rate `1e-3`；
- weight decay `1e-5`；
- 最多 500 epochs；
- 10 epochs warmup 后 cosine decay；
- gradient clipping 5.0；
- 验证 MAE 连续 50 epochs 不改善时早停。

这些参数匹配已有 Hamiltonian 从头监督训练实验。CV 的 slab 排序和折成员已经
通过测试确认与 Hamiltonian 流程完全一致。

### 11.2 Holdout 实验

另提供固定 80/10/10 slab-grouped holdout：

- 训练集用于拟合模型和目标标准化；
- 验证集仅用于早停和模型选择；
- 测试集只在恢复最佳验证 checkpoint 后评估；
- 划分成员缓存到 `coord_runs/splits/`。

## 12. 训练产物

坐标模型所有产物独立写入项目根目录的 `coord_runs/`：

```text
coord_runs/
  coord_cv_<timestamp>/
    config.json
    foldK_seedS.pt
    foldK_metrics.json
    cv_summary.json
  coord_holdout_<timestamp>/
    config.json
    split.json
    seedS.pt
    holdout_summary.json
  splits/
    holdout_80_10_10_seed42.json
```

checkpoint 保存模型权重、训练折标准化统计、完整配置、slab 成员和最终指标。
`coord_runs/` 已加入 `.gitignore`。

## 13. SSL 的实验定位

第一版不使用 SSL，因为主问题是比较两种输入表示本身。若 Hamiltonian 与坐标
模型分别使用不同的自监督目标，性能差异会同时混入预训练任务差异。

未来可增加独立的坐标 SSL 扩展：

- masked element classification；
- 成对遮蔽反向边后的 masked distance/RBF reconstruction；
- 仅使用当前 CV 折的训练 slab；
- 预训练解码器在监督训练前丢弃；
- 与纯监督结果分开报告。

当前编码器保留 mask token，但没有任何训练入口会自动启用 SSL。

## 14. 正确性检查与当前审计结果

坐标基线测试覆盖：

- 坐标与 Hamiltonian 流程发现完全相同的 43 个 slab；
- 5-fold 成员完全一致；
- 不读取 Hamiltonian NPZ；
- CIF 元素与 `top_atoms.jsonl` 映射一致；
- anchor batch 索引正确；
- 二维周期最小镜像和 `z` 非周期行为正确；
- 反向边和晶胞平移成对存在；
- 图在整体平移后距离和 RBF 不变；
- 坐标模型与 Hamiltonian 模型参数量一致；
- 前向输出有限且形状正确；
- 两个 slab 的小样本可以过拟合；
- 1–4 层设置均可在全量数据上构图。

当前一层全量审计：43 个 slab、671 个有限标签、节点度数 8–12、边距离约
2.33–5.00 Å。坐标与原模型联合测试共 29 项通过。

## 15. 局限与后续扩展

当前模型只使用元素类别和两体标量距离，没有显式角度、键方向、局部晶格应变
张量或长程全局组成信息。普通标量 MPNN 也不直接预测等变向量。

建议后续按单变量方式依次评估：

1. `n_surface_layers = 1,2,3,4`；
2. 距离截断和最大邻居数；
3. 角度或三体几何特征；
4. 坐标 SSL；
5. 等变坐标模型。

每项扩展都应保持 slab 划分、训练种子和评价指标不变，并同时保留一层纯监督
坐标基线作为固定参照。
