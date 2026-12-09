# 给定 q 的 LCAO DFPT

从一次收敛的 ABACUS 原胞 SCF 出发，计算一个声子波矢上的笛卡尔电子–声子顶角、谐振动力学矩阵和按模归一化的耦合。电子响应使用原胞复 Bloch 轨道，力常数使用同一份一阶电子响应。入口为 `python -m dfpt.run`。[驱动](src/run.py)

## 输入与运行

在 pyabacus-call 根目录运行。基态使用标量、闭壳层、绝缘、总电荷为零的 Slater/PZ LDA，以及无 NLCC 的数值型模守恒 UPF2。设置 `out_wfc_lcao 1`、`nbands = nao`，使用默认的输出布局。STRU 提供质量、晶格及原子位置，INPUT.info 指定轨道和赝势目录。使用完整 k 网格，每个 k 都要有同权的 k+q 伙伴。多 k 点基态设 `symmetry -1`。q 的三个分量是倒格矢分数坐标。需要包含 ModuleNAO、ModuleGint 和局域离子势的 pyabacus、NumPy、SciPy 和 Libxc；可用 `--libxc` 指定动态库。[基态读取与一致性检查](src/ground.py)

对已有基态目录 `scf` 执行

```bash
.venv/bin/python -m dfpt.run scf --q 1/3 0 0 --output h2-q3.npz
```

仓库中的周期 H₂ 算例使用 2 个 1s 轨道、3 个 k 点和 $36^3$ 网格。H–H 键长已在该固定晶胞和基组内按原生力优化。下面的命令在新目录中运行原胞 SCF、DFPT 以及独立的超胞有限位移验收，生成 `q-third.npz`。将两个路径换成本机的 ABACUS 可执行文件和源码数据目录。[算例输入](examples/h2/INPUT) · [参考计算](test/verify_h2.py)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m dfpt.test.verify_h2 \
    --abacus /path/to/abacus --pp-orb /path/to/abacus-develop/tests/PP_ORB \
    --work build/dfpt-h2
.venv/bin/python -m unittest dfpt.test.test_response
```

## 计算与输出

| 步骤 | 实现 |
| --- | --- |
| 原胞基态 | Gint 对原始轨道做格点插值。双中心表使用单独的径向函数副本构造 $S,T$ 和轨道–KB 重叠。重建密度、局域势和 $H$，检查 $C^\dagger S C$ 和 $HC-SC\varepsilon$。[基态](src/ground.py) · [双中心 Bloch 和](../ao/two_center.py) |
| 每个原子、每个笛卡尔方向 | 移动轨道和投影子导数给出 $H^{(1)},S^{(1)}$ 中的显式项。在完整广义本征基的空带空间分别解正向和伴随 Sternheimer 方程，由两端投影及占据子空间度量项重建 $\delta P,\delta W$。GMRES 求解线性化屏蔽自洽方程。[一阶方程](src/response.py) |
| 固定平衡轨道顶角 | `WaveVector.response_potential` 在自洽及最终投影中共用。对 $e^{-i\mathbf q\cdot\mathbf r}\delta n$ 做 FFT，以 $8\pi/\lvert\mathbf G+\mathbf q\rvert^2$ 求解 Ry 单位的 Hartree 响应；拼合 XC、局域和非局域赝势后计算 $D=C_{k+q}^\dagger B C_k$。[复格点场](src/fields.py) · [Bloch 轨道投影](../ao/grid.py) · [算符组装](src/response.py) |
| 力响应与声子 | 在相容超胞内，沿一阶解给定的 $(u,\delta P,\delta W)$ 评估两次 KS 力，中心差分得到每一列力常数。每次评估包括重叠 Pulay、动能、非局域、局域势、轨道梯度、Hartree、XC 和 Ewald 贡献。质量加权后对角化，使用相同的声子本征矢收缩 $D$。[力常数与按模投影](src/phonons.py) |

NPZ 采用零基索引，位移相位为 $e^{2\pi i\mathbf q\cdot\mathbf R}$，$\mathbf R$ 是整数晶胞平移。波函数规范沿用 ABACUS 保存的 $C$。

| 字段 | 解释 |
| --- | --- |
| `k`、`q`、`k_plus_q[k]` | 分数倒空间坐标、折回的 q 和末态 k 点索引。 |
| `D_Ry_per_bohr[atom,axis,k,m,n]` | 固定平衡基上的屏蔽顶角，末态 $m,k+q$，初态 $n,k$。保留全部能带和笛卡尔分量。 |
| `phi_raw_Ry_per_bohr2[I,J]`、`phi_used_Ry_per_bohr2` | $I=3\kappa+\alpha$ 为受力自由度，$J$ 为位移自由度。保留原始力常数和用于质量加权的矩阵。在 Γ 默认投影掉三维刚性平移，可通过 `--no-gamma-asr` 关闭。 |
| `dynamical_au`、`omega2_au`、`signed_frequency_THz` | 电子质量原子单位的动力学矩阵、角频率平方、带符号的普通频率。负号表示虚频。 |
| `eigenvectors[I,nu]`、`valid_mode[nu]`、`g_Ry[nu,k,m,n]` | 每列是归一化的质量加权本征向量。角频率高于 `--frequency-floor` 的模式输出复数 $g$，其余写入 NaN。简并模按子空间比较。 |
| `iterations`、`sternheimer_residual`、`dm_residual`、`density_residual` | 每个 $J$ 的 GMRES 次数、投影的原始 AO 方程最大残差、密度矩阵与网格密度的自洽残差。 |

首版面向单进程 CPU 的小体系。电子部分按 k 缓存原胞 Bloch AO 及梯度；力部分显式构造相容对角超胞的 AO 密度矩阵，矩阵大小随超胞 AO 数的平方增长。力的数值微分步长由 `--force-step` 控制，默认 $10^{-3}$ Bohr，`--max-cells` 默认 64。移位倒空间壳层的局域赝势形状因子通过当前 pyabacus 的内部函数 `ModuleGint._local_ionic._species_shells` 取得。只取 $D$ 时可直接调用 `WaveVector(GroundState(case), q).solve(atom, axis).D`，这个入口仅用原胞。当前使用绝热、零宏观电场约定，极性材料 Γ 点的方向依赖 LO–TO 极限需要另行处理。

## H₂ 验收

在 $\mathbf q=(1/3,0,0)$，用 $3\times1\times1$ 超胞中的余弦位移作 12 个独立的正负 SCF。对原生势和密度的 cube 做晶胞 Fourier 投影，固定电子 AO 后对移动 KB 投影子用双中心积分值做差分；从原生力得出力常数，用 SI 单位独立归一化 $g$。以下是所有六个扰动、三个 k 点及全部带对的最大绝对误差。简并声子比较 $\sqrt{\sum_{\nu\in d}|g_\nu|^2}$。[可复算的验收脚本](test/verify_h2.py)

| 量 | $h=10^{-3}$ Bohr | $h=5\times10^{-4}$ Bohr |
| --- | ---: | ---: |
| 屏蔽局域势，Ry/Bohr | $4.66\times10^{-5}$ | $1.18\times10^{-5}$ |
| $D$，Ry/Bohr | $3.56\times10^{-7}$ | $9.20\times10^{-8}$ |
| 力常数，Ry/Bohr² | $1.61\times10^{-8}$ | $1.26\times10^{-8}$ |
| 带符号频率，THz | $7.53\times10^{-5}$ | $3.47\times10^{-5}$ |
| 模子空间耦合幅度，Ry | $5.92\times10^{-8}$ | $1.47\times10^{-8}$ |

该固定晶胞 H₂ 模型在此 q 有三个虚频。$h=10^{-3}$ Bohr 时，伸缩模为 $128.90808$ THz，三个 k 点和全部带对上的最大 $|g|$ 为 $0.0544688$ Ry。
