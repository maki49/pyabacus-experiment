# 从 Python 调用 ABACUS 积分

LR 和 DFPT 共用 `xc`。它返回 Hartree 单位的非自旋极化 Libxc 导数，并在 Γ 点和有限动量使用同一个 GGA 核收缩。调用方提供对应波矢的梯度、散度，另行处理自旋因子和 Ry 单位换算。[Libxc 导数](xc/libxc.py) · [格点响应](xc/response.py)

DFPT 和 LR 的求解代码分别在 `dfpt/src/` 和 `lr/src/`，Python 接口沿用 `dfpt.run`、`lr.finite_q` 等模块名。单元测试、原生对照脚本和 Si 的 C++ probe 在各自的 `test/` 目录。从仓库根目录运行 `.venv/bin/python -m unittest discover` 可收集两套单元测试。独立数值验收按模块运行，例如 `python -m dfpt.test.verify_h2 --help` 和 `python -m lr.test.verify_finite_q --help`。

## 共用 AO 积分

LR 和 DFPT 从 `ao` 导入积分函数。调用方给出几何、$k$ 点、格点场或密度矩阵，并负责占据数、$k$ 点权重和响应方程。双中心表会重采样传入的径向轨道。若同时做格点积分，应先用原始径向轨道初始化 Gint，或给双中心表单独加载一份轨道。[双中心积分](ao/two_center.py) · [格点积分](ao/grid.py)

| 入口 | 输入与返回值 |
|---|---|
| `position_blocks(tables, lattice, sites, species, projectors=False)` | 以 $(i,j,R)$ 为键返回形状为 `(3,ni,nj)` 的 $\langle\phi_{i0}\vert\mathbf r\vert\phi_{jR}\rangle$，单位为 Bohr。设置 `projectors=True` 将 ket 换成 $\beta_{jR}$。 |
| `overlap_matrices(..., ket_center_derivative=True)` | 返回 $S(k)$ 和固定 bra 的 $\langle\chi_{\mu k}\vert\partial_{\tau_{\nu\alpha}}\chi_{\nu k}\rangle$，后者形状为 `(nk,3,nao,nao)`。省略开关时只算 $S(k)$。 |
| `nonlocal_matrices(tables, lattice, sites, species, kpoints)` | 用 `TwoCenter(basis, upf)` 的 AO–投影子表逐中心累加 $V_{\rm nl}(k)=\sum_I B_I(k)D_I B_I(k)^\dagger$。需要多次求导时可构建 `BlochIntegrals`，用 `nonlocal_matrix(k)` 复用投影子重叠，用 `derivative(k,K,atom,axis)` 取移动 AO 的 $\delta S,\delta(T+V_{\rm nl})$ 及固定 AO 的 $\delta V_{\rm nl}$。实 $\Gamma$ 的 `two_center_derivatives` 可只计算指定的 AO 行、列。 |
| `vlocal(grid, field)`、`dvlocal(grid, field)` | 实 $\Gamma$ 点分别返回 $\langle\mu\vert v\vert\nu\rangle$ 和 $\langle\mu\vert v\vert\nabla_{\!r}\nu\rangle$。后者求右轨道的空间导数，右轨道中心导数带负号。场本身的导数通过 `vlocal(grid, dfield)` 投影。`gamma_local_derivatives` 将这项与两侧轨道中心导数组合成完整的局域离子势 AO 导数。 |
| `fvl(grid, field, dm)`、`density(grid, dm)` | `fvl` 直接返回各原子的 AO 基组力，单位为 Ry/Bohr（场以 Ry 计）。对有向密度矩阵，它返回两倍的右端收缩。两者都可复用 `pack_density` 得到的原生实空间块，传 `packed=True` 即可。 |
| `project_field(bra, field, ket, weight)` | 有限 $q$ 时，传入含完整 Bloch 相位的 bra、格点场和 ket，计算 $\langle\chi_{\mu,K}\vert v_q\vert\chi_{\nu,k}\rangle$，其中 $K=[k+q]$。把 ket 换成其空间梯度即可求对应的单侧导数。`bloch_tiles` 可按当前 rank 的网格分块提供轨道值和梯度。 |

在 `DistributedGridIntegrator` 上，`vlocal` 返回本 rank 的二维 AO 块，`density` 和 `fvl` 接受同一分布的密度矩阵，`fvl` 在积分器内部归约原子力。显式 `dvlocal` 矩阵目前使用 `GridIntegrator` 的 CPU 接口，对给定网格切片只累加该切片。下列对照用 H 和 Si 的真实轨道检查右导数、非局域离子势、有限位移、有向力收缩和多 $k$ 密度的 Fourier 相位。[数值对照](ao/test/verify_integrals.py)

```bash
.venv/bin/python -m ao.test.verify_integrals /path/to/abacus-develop/tests/PP_ORB
.venv/bin/python -m ao.test.verify_position /path/to/abacus-develop/tests
```

[位置积分](ao/position.py)沿用 pyabacus 的双中心重叠表。把以 bra 为原点的 $r_\alpha\phi_{lm}$ 分到 $l\pm1$ 两组径向通道，方向余弦系数按角动量缓存，最后加上 $\tau_{i\alpha}S_{ij}(R)$。若 bra 也平移到 $L$ 胞，需在相对平移 $R-L$ 的结果上再加 $L_\alpha S_{ij}(R-L)$，其中 $L_\alpha$ 取笛卡尔分量。普通 `TwoCenter` 可直接使用。对照 `out_mat_r` 时，用独立的一份径向轨道建立 `TwoCenter.for_position(basis, upf, lcao_ecut=...)`，复现原生位置表的加密动量网格。[H₂O 与碳的逐块对照](ao/test/verify_position.py)

## 速度矩阵

从已收敛的标量 LCAO 基态生成 LibRPA 格式的 `velocity_matrix.txt`。使用 `nspin 1`、`out_wfc_lcao 1` 和 `symmetry -1`，单个 Γ 点也可用 `gamma_only 1`。保留输入结构、轨道、UPF 和 SCF 目录。运行不需要 `out_hsr`、`out_mat_r`、`out_ri_cv` 或原生 RPA 输出。位置积分使用 SciPy 的 `sph_harm_y`。含 EXX 的计算需要重新编译安装带周期接口的 [pylri](pylri/README.md)。

```bash
.venv/bin/python -m lr.velocity /path/to/scf --output velocity_matrix.txt
```

[外层选择和 KS 投影](lr/src/velocity.py)提供 `ao_velocity(g)` 和 `ks_velocity(g)`，其中 `g = ScalarOrbitals(case)`，也可直接传入 LR 的 `PeriodicOrbitals`。Python 数组按 $k$、方向、bra、ket 排列，单位为 Hartree·Bohr。文本输出按 ABACUS 的列优先顺序写出全部已保存能带，单位为 eV·Å。

| `--method` | [AO 计算](ao/velocity.py) |
|---|---|
| `auto` | 默认读取 SCF 的实际交换比例。没有 EXX 时优先选 `semilocal`，减少有限 AO 空间投影的误差。有 EXX 时选 `full`。 |
| `semilocal` | `semilocal_velocity` 直接算动量和非局域赝势对易子。对每个投影子镜像，先把位置积分的原点移到该投影子中心，再做 Bloch 求和。此路径对应原生 `rpa_out_vel`，强制使用它会省略 EXX 对易子。 |
| `full` | `full_velocity` 使用 $H,S,\partial_k H,\partial_k S,r$。外层从波函数重建密度，计算局域离子势、Hartree 势、局域 XC 和可选的 RI 交换。支持 LDA、PBE、HF、PBE0 和 HSE，局域 XC 目前要求无 NLCC。可用 `--libxc` 指定动态库。 |

[基态交换](lr/src/periodic_exchange.py)要求完整、等权、以 Γ 为中心的规则 $k$ 网格，以及满足时间反演对称的密度。每个 rank 只提供自己负责的原子行，原生 LibRI 保留平移指标。格点积分与交换都在折叠后归约，最终 AO 和 KS 矩阵在各 rank 上完整保存。偶数网格上等距的两个边界镜像可产生相同的 $H(k)$ 和不同的导数。`hamiltonian` 保留 ABACUS 的最近镜像选择，`full_velocity` 默认对两个方向取厄米平均。比对原始公式可传 `hermitian=False`。

[原生验收](lr/test/verify_velocity.py)在三点 H₂ 上逐项比较含 p 轨道的 `rpa_out_vel` 文件，最大差为 $1.20\times10^{-6}$ eV·Å 以内。对 HF、HSE、PBE0，独立折叠原生 $H(R),S(R),r(R)$ 并用本征值计算 KS 对易子。三点算例和额外的两点 HSE 算例中，速度最大差为 $3.31\times10^{-7}$ Hartree·Bohr 以内。测试使用 ABACUS 的 FFT 双中心表。

```bash
.venv/bin/python -m lr.test.verify_velocity --abacus /path/to/abacus --pp-orb /path/to/abacus-develop/tests/PP_ORB
OMP_NUM_THREADS=2 mpiexec -n 2 .venv/bin/python -m lr.test.verify_velocity --reuse
```

## 独立 LR-TDDFT 算例

| 入口 | 用途 |
|---|---|
| [有限 $q$ 的 LR-TDA 与激子特征标](lr/FINITE_Q_TDA.md) | 从一份基态计算 $k\to[k+q]$ 单重态，直接将复振幅和轨道交给 stateid 分析 $q$ 小群。含 LiF 算例与原生超胞对照。 |
| [pylri](pylri/README.md) | 原生 LibRI 的实数 $\Gamma$ 点交换收缩。固定几何保存 $C,V$，每次传入有向 AO 跃迁密度，返回带符号的交换响应。 |
| [Si 原胞多 $k$ 点 LR-TDA](lr/SI_MULTIK_TDA.md) | 逐 rank 与原生 $h(R)$ 的二维块循环分布和矩阵值对照，独立复算 24 个单重态 RPA 激发能。 |
| [HF 与 HSE06 TDA](lr/HYBRID_TDA.md) | 用同一 H₂O 基态对照原生激发能和完整 TDA 矩阵，可读取 ABACUS 导出的积分，也可用 pyabacus 在内存生成。 |
| [RI 积分与导数对照](lr/test/check_ri_integrals.py) | 逐块比较 ABACUS 与 pyabacus 的 $C,V$，对三个方向的 $dC,dV$ 做原子位移差分。 |
| [局域赝势的 AO 位移导数](ao/grid.py) | 在实 $\Gamma$ 点逐个原子和方向构造 $\partial H_\mathrm{ion,loc}/\partial R$，激发态力可直接收缩两项。 |
| [LDA 激发态解析力](lr/LDA_FORCE.md) | 用 Z-vector 计算激发能和总激发态能量的解析力，并和原生实现及 18 个位移单点对照。 |
| [HSE06 激发态解析力](lr/HSE_FORCE.md) | 从纯 KS 基态重建两个单重态的 Z-vector 力，局域赝势在倒空间求导，短程交换使用 LibRI 的解析导数。 |


以下单进程 wheel 回归对应本地分支 `feat/pyabacus-integrals` 的 `35beb0fbe`。oneMKL 和 GNU/OpenBLAS 两种 CPU wheel 的全套测试均为 83 项通过、7 项按配置跳过。Fisherd 作业 2348 在 RTX 3090 上运行启用 CUDA Gint 和 CPU RI 的同一个 wheel，两个模块的 14 项专项测试全部通过，全套为 85 项通过、5 项因 driver 或 ATen 配置跳过。独立 pylri 的三项回归通过。远端 wheel 及日志保存在 Fisherd 的 `~/work/pyabacus-ri-gpu-20261201-xshAMV`。

此目录是积分库的外部调用端。`.venv` 安装了本地分支构建的 pyabacus wheel。算例从命令行指定的 ABACUS 源码目录读取轨道、赝势和数值参考文件。

```bash
cd ~/work/codelab/pyabacus-call
repo=~/abacus/pyabacus-integrals
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python two_center.py "$repo"
.venv/bin/python grid_integrals.py "$repo"
.venv/bin/python grid_integrals.py "$repo" --mesh 24
.venv/bin/python benchmark_gint.py "$repo" --mesh 48 --loops 40
.venv/bin/python benchmark_gint.py "$repo" --mesh 64 --repeat-cell 2 --loops 40
.venv/bin/python benchmark_gint.py "$repo" --mesh 64 --repeat-cell 2 --loops 40 --derivatives
```

本机的 wheel 使用 oneMKL。新 shell 若找不到 MKL 动态库，可先执行 `source /opt/intel/oneapi/setvars.sh`。分支代码修改后，可在已配置构建依赖的环境中执行 `.venv/bin/python -m pip install --no-deps --force-reinstall "$repo/python/pyabacus"` 重新安装。

## 响应方程的求解器与初猜

`linalg.hermitian_eigenpairs(A, nroots, method=..., preconditioner=..., initial_guess=...)` 返回最低本征值、列本征向量和逐根的 $\|Ax-\omega x\|_2$。`linalg.solve_linear(A, b, ...)` 接受相同的三个关键字。`A` 可以是矩阵或 SciPy `LinearOperator`。`preconditioner` 作用在残差上，`initial_guess` 由调用方构造。LOBPCG 接收一组列向量，线性方程接收一个与解同形的向量。通用接口也保留了单向量 `eigsh` 和稠密直接解。[线性代数接口](linalg/solvers.py)

| 方程 | 求解与初始化 |
|---|---|
| $\Gamma$ 及有限 $q$ 单重态 Casida/TDA | 部分谱用 LOBPCG，传入 $M_{kia}=1/\Delta_{kia}$，其中 $\Delta_{kia}=\epsilon_{a,k+q}-\epsilon_{i,k}$。每个请求的根对应一个原生初猜。按列分工的 MPI 模式可沿同一顺序补足工作列，使多个 rank 能并行求单根。跃迁数 $N<5n_\mathrm{roots}$ 时用 `eigh` 直接求解，包含全谱情形。[LR 求解入口](lr/src/solvers.py) |
| LDA、HSE 解析力的 Z-vector | 对完整占据–空带窗口使用 MINRES，$Z^{(0)}=0$，$M_{ia}=1/(\epsilon_a-\epsilon_i)$。TDA 截短空带窗口时，Z 方程继续使用全部保存的空带。[LDA 力](lr/src/lda_force.py) · [HSE 力](lr/src/hse_force.py) · [ABACUS 的 Z 初值](https://github.com/deepmodeling/abacus-develop/blob/f32ef1eae24992ae56d8776d1d25e50f6bdae044/source/source_lcao/module_lr/zeq_solver.h#L274) |
| DFPT | 屏蔽自洽方程以零密度矩阵变化量开始，用 GMRES 求解。Sternheimer 的电子能量分母已在 KS 本征基中逐项处理。声子动力学矩阵用 `eigh` 求全谱。[电子响应](dfpt/src/response.py) · [声子](dfpt/src/phonons.py) |

Casida 的冷启动沿用 ABACUS 闭壳层规则。每列选一个跃迁，振幅为 $1/N_k$。从第一个 $k$ 的 HOMO→LUMO 开始，沿占据–空带对的斜对角线遍历，填完该 $k$ 再进入下一个。第一条含两个带对的斜线默认先取 HOMO−1→LUMO，若其能隙比 HOMO→LUMO+1 高出 $10^{-5}$ Ry 以上，则翻转各条斜线的方向。有限 $q$ 沿用这一排序，比较时空带取在 $k+q$。若根簇使返回的残差超限，空间允许时按同一原生顺序增加试探列再求一次。若仍未收敛，已组装的矩阵或至多 64 维的算子可以直接对角化，较大的无矩阵计算报告残差。若初始块只能访问部分跃迁坐标，求解器还会检查其余坐标，防止漏掉更低的根。[原生能隙判断](https://github.com/deepmodeling/abacus-develop/blob/f32ef1eae24992ae56d8776d1d25e50f6bdae044/source/source_lcao/module_lr/lr_gs.cpp#L77) · [带对顺序](https://github.com/deepmodeling/abacus-develop/blob/f32ef1eae24992ae56d8776d1d25e50f6bdae044/source/source_lcao/module_lr/utils/lr_util.cpp#L177) · [初始振幅](https://github.com/deepmodeling/abacus-develop/blob/f32ef1eae24992ae56d8776d1d25e50f6bdae044/source/source_lcao/module_lr/utils/lr_initial_guess.h#L39)

## LR 的 MPI 与 OpenMP 混合运行

实 $\Gamma$ 点闭壳层的 RPA、LDA、HF 和 HSE TDA，以及 LDA、HSE 的 Z-vector 解析力，可以用同一份基态目录启动多个进程。安装与启动器使用同一 MPI 实现的 mpi4py 和 pylri。每个 rank 分配足够的 CPU 核，例如 Slurm 申请 `--ntasks=2 --cpus-per-task=2`。下面从已有的 HSE 纯 KS 基态计算前两个单重态的总力，要求基态保存了全部 KS 轨道。

```bash
cd ~/work/codelab/pyabacus-call
repo=~/abacus/pyabacus-integrals
ks=/path/to/hse-ks
xc=~/soft/libxc-5.2.3-kxc/lib/libxc.so.9
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 2 .venv/bin/python -m lr.hse_force "$repo" "$ks" --nvirt 2 --nroots 2 --libxc "$xc"
```

默认模式的外层 MPI 分配矩阵列、迭代中的试探向量和各激发态的 Z-vector 与力。rank 0 生成一次几何 RI 张量并广播，在每个 rank 中 Gint 和 LibRI 使用原生线程并行。上述 BLAS 线程设置用于把 OpenMP 内核与 BLAS 各自的线程数区分开。所有 rank 均得到完整的根和力。每个 rank 保存一份 RI 几何、AO 网格及力计算所需的响应矩阵，Hartree 卷积仍使用本地 NumPy FFT。单次交换收缩需要跨 rank 分布时，pylri 另外接受显式的 MPI 通信器。[任务分配](lr/src/parallel.py) · [LibRI 通信器接口](pylri/README.md)

在装有 CUDA 版 pyabacus 和 pylri 的节点上，给 HSE 命令加 `--device cuda`。Fisherd 作业 2418 使用两个 rank 共用一张 RTX 3090，每个 rank 均运行了 Gint 与 DDLA 的 CUDA kernel。使用多张卡时，可以由启动器对每个进程设置单卡可见；当多卡同时可见时，Gint 与 LibDDLA 0.0.7 使用相同的节点内进程序号选卡。真实设备验收覆盖同节点单卡。[GPU 验收](lr/HSE_FORCE.md)

要复查串并行一致性，先保存单进程、单线程基准，再逐项比较能量、Z 残差、基态力、六项激发能导数及总力。下例在所有 rank 上检查结果。

```bash
checks=$(mktemp -d)
OMP_NUM_THREADS=1 .venv/bin/python -m lr.test.verify_mpi hse-force "$repo" "$ks" \
    --nvirt 2 --libxc "$xc" --write-reference "$checks/hse.npz"
mpiexec -n 2 .venv/bin/python -m lr.test.verify_mpi hse-force "$repo" "$ks" \
    --nvirt 2 --libxc "$xc" --reference "$checks/hse.npz"
```

`verify_mpi` 也支持 HF/HSE 的 `tda` 和按原生输入选取跃迁窗口与根数的 `lda-force`。需要核对物理参考时，使用带原生分项和 18 个位移的验证程序。[HF/HSE TDA](lr/HYBRID_TDA.md) · [LDA 解析力](lr/LDA_FORCE.md) · [HSE 解析力](lr/HSE_FORCE.md)

### 分布式网格、RI 和 AO 矩阵

在上述命令后加 `--distributed`，同一通信器的 rank 合作完成一个试探向量的运算。RPA、LDA、HF、HSE TDA 及 LDA、HSE 解析力均支持该选项。实空间沿 x 分片，局部二维 FFT 后用 MPI Alltoallv 转置到 y 分片，完成第三维 FFT。Libxc 使用本地场；电荷归一化和力使用全局归约。Z 方程使用矩阵自由的 MINRES，TDA 迭代也通过集体算子乘法完成；请求全部根或显式核对完整矩阵时仍有稠密分配。

```bash
mpiexec -n 4 .venv/bin/python -m lr.hse_force "$repo" "$ks" --distributed \
  --nvirt 2 --nroots 2 --libxc "$xc"
```

`generate_ri_integrals(..., partition=(rank, size))` 按第一原子划分 $C,V,dC,dV$，每个 rank 将自己的块交给 `RIExchange(..., comm=comm, partitioned=True)`。使用旧的 Cs/Vs 文本输入时仍由根进程读完整文件。内存路径保留每进程的径向表，LibRI 在收缩前会再按数据依赖通信。CUDA Gint 与 LibRI 的设备可分别指定。一张 GPU 同时供多个分片使用时可运行 `--distributed --device cuda --exchange-device cpu`；LibRI 的多 rank CUDA 交换要求节点上有足够可见设备。

调用 Gint 的程序可以直接使用 `DistributedGridIntegrator`。构造时给 MPI 通信器、二维进程网格及 AO 块宽；此后 `density(dm_local)` 和 `local_matrix(v_local)` 直接接受或返回当前进程的 Γ 点 AO 子矩阵，`density_from_blocks` 与 `local_blocks` 对应带平移的 $D(\mathbf R),h(\mathbf R)$。只有直接访问网格数组时才需用 `grid_slice` 定位。原生 Gint 负责积分，pyabacus 缓存重分布索引，数据通过 mpi4py 的数值缓冲区搬运。分布式 LR 在 Gint 和 pylri 上选择相同的 AO 进程网格及块宽。本地构造有向密度，直接投影两个积分器返回的 AO 片段，归约 MO 结果。LDA/HSE 力按同一组行列计算 $dS,dT,dV_\mathrm{NL}$，与本地密度收缩后归约原子力。当前 KS 系数、试探向量和力工作流中的 MO 矩阵仍在每个 rank 保存。[分块交换接口](pylri/README.md#二维块循环-ao-输入输出) · [双中心导数](lr/src/lda_force.py)

H₂O 的 $80^3$ 网格在四个 rank 上的实空间数组各为 $20\times80\times80$，倒空间为 $80\times20\times80$。23 个 AO 取块宽 8，二维进程网格中四块的形状为 $(15,15),(15,8),(8,15),(8,8)$。四个 rank 分别生成 3、3、3、0 个 $C$ 块。空分片也参加随后的集体收缩。[各 rank 实测布局](/tmp/lr-domain-3LFxLJ/layout.log)

H₂O 的四进程、每进程两线程 CPU 回归中，分布式 LDA 与 HSE 总力对单进程基准的最大绝对差分别为 $1.18\times10^{-12}$ 与 $3.52\times10^{-8}$ eV/Å。Fisherd 作业 2420 的四进程 CUDA Gint 回归核对了有向密度、Γ 折叠矩阵以及保留平移的块；两进程的完整 HSE 力使用 CUDA Gint、CPU 分布式 LibRI，共用一张 RTX 3090，对单进程 CUDA 基准总力最大差为 $1.96\times10^{-8}$ eV/Å。[CPU HSE](/tmp/lr-domain-3LFxLJ/confirmed-hse.log) · [CPU LDA](/tmp/lr-domain-3LFxLJ/final-lda.log) · [Fisherd 2420](/tmp/lr-domain-3LFxLJ/fisherd-final.log)

分块交换和 AO 导数接通后，CPU 四进程、每进程两线程的 H₂O 测试逐项比较了 LDA、HSE 的两个激发态及其力。HF（读文件）和 HSE（内存拟合）的双进程 TDA 矩阵对原生八维矩阵的最大误差分别为 $6.91\times10^{-9}$、$6.09\times10^{-9}$ Ry。pylri 测试覆盖非对称 AO 密度、空 AO 分片、反序子通信器、局部异常和两种交换力密度。[交换回归](pylri/tests/test_exchange.py) · [力分项对照](lr/test/verify_mpi.py)

## 双中心和非局域赝势

`two_center.py` 从 H 的 `.orb` 和标量模守恒 UPF 2 文件建立 AO–AO 动能与 AO–β 重叠表。位移参数是 ket 中心减 bra 中心，以 Bohr 为单位。对投影子中心 $I$，令 $X_{\mu a}=\langle\phi_\mu|\beta_{Ia}\rangle$，则 $V^I_{\mathrm{NL}}=Xh^I X^\mathsf{T}$。`info.coupling` 给出与 `snap` 列顺序一致的 $h^I$。脚本移动第二个氢原子，对相关 AO 中心和投影子中心分别求导，然后逐元素对照 ABACUS 的 $10\times10$ 导数矩阵，单位为 Ry/Bohr。

## 格点积分

`grid_integrals.py` 用金刚石 Si 的双原子原胞读取 `Si_dojo_6au_sz.orb`。格矢为行向量，格矢与原子笛卡尔坐标均以 Bohr 计。网格为原胞内均匀无偏移网格，数组形状为 `(nx, ny, nz)`，最后一维变化最快。

- `local_blocks(V)` 投影实周期势，返回 `(i, j, R)` 到实 AO 矩阵块的映射。$\mathbf R$ 是 ket 相对于 bra 的晶格平移。取 $V=1$ 后可逐块与 ABACUS 的 $S(\mathbf R)$ 文件对照。
- `density_from_blocks(dm_blocks)` 从相同有向索引的实密度矩阵块得到原胞网格密度。密度矩阵应已包含占据数和适用的权重。缺省块贡献零。
- `local_matrix(V)` 和 `density(dm)` 接受 Γ 点表示。脚本用参考重叠矩阵归一化四个双占据测试态，积分电子数应趋近 8；并对一个空间变化的势检验密度收缩与势投影的伴随关系。
- `tiles(gradients=True)` 从同一原生 Gint 上下文取得周期像与 AO 插值表，按连续格点段返回各像的 AO 值和三个空间梯度分量。`block_size` 控制 Python 采样段的长度。平移标签 $\mathbf T$ 对应的物理中心是 $\boldsymbol\tau_i+\mathbf T A$，其中 $A$ 是格矢矩阵。

自洽循环推荐复用一个 `GridIntegrator`。每轮只传入实数格点势或一维密度矩阵数据。令 `v = grid.cal_gint_vl(V)`、`rho = grid.cal_gint_rho(p)`，同一个布局下应有 `p @ v == grid.grid_weight * (rho * V).sum()`，允许浮点舍入误差。`grid.block_layout` 的每一项是 `(i, j, R, offset, rows, cols)`；该块在 `p`、`v` 中占同一段连续空间。只要几何和网格固定，晶格平移、块大小和偏移都可复用。`symmetric=True` 适用于满足 $P_{ij}(\mathbf R)=P_{ji}(-\mathbf R)^\mathsf{T}$ 的实密度矩阵。

### 与原生 C++ 的单次积分耗时

`benchmark_gint.py` 把同目录的 C++ 驱动编译为临时动态库，链接已安装 wheel 的 `libgintpack` 和 `libnaopack`。在同一进程中，两侧分别持有相同几何的上下文，使用同一势场和有向密度矩阵。C++ 直接把预分配的 `HContainer` 和网格数组传给两个 ABACUS 积分入口。Python 的耗时包含参数检查、结果数组分配和边界复制。两侧各预热两次，随后逐轮交换调用顺序，每次测量排除几何初始化。最后对所有势矩阵元及所有密度网格点作逐元素比较，容差为 `rtol=1e-11, atol=1e-13`。

本机 Intel Core Ultra 9 285H、oneMKL、连续 float64 数组，40 对计时。前两个时间列是各自的墙钟时间中位数。配对比值是逐轮计算 Python/C++ 后取中位数和四分位区间。

| 算例 | OpenMP 线程 | 接口 | C++ (ms) | Python (ms) | 配对比值 [Q1, Q3] |
|---|---:|---|---:|---:|---|
| Si₂，48³ | 1 | vl | 6.820 | 7.543 | 1.062 [0.981, 1.207] |
| Si₂，48³ | 1 | rho | 8.243 | 8.355 | 0.993 [0.892, 1.140] |
| Si₁₆，64³ | 1 | vl | 18.182 | 19.046 | 1.007 [0.953, 1.111] |
| Si₁₆，64³ | 1 | rho | 23.308 | 22.889 | 0.988 [0.926, 1.108] |
| Si₁₆，64³ | 4 | vl | 6.929 | 7.222 | 1.049 [0.944, 1.159] |
| Si₁₆，64³ | 4 | rho | 8.335 | 8.539 | 1.022 [0.918, 1.130] |

测量时用 `taskset -c 5` 或 `taskset -c 4-7` 限制 CPU 范围，设 `OMP_PROC_BIND=false`，BLAS 固定单线程。编译需要与 wheel 匹配的源码和 FFTW 头文件，oneMKL 环境下使用 `MKLROOT`。CUDA wheel 在有可用 GPU 时可加 `--device cuda` 做相同的对照，通过 `CUDAToolkit_ROOT` 指定工具链位置。

提交 `d3d4cbd95` 的回归使用同一 Si₁₆、64³ 算例、一个线程及默认 CPU 亲和性。40 对测量的 Python/C++ 耗时比中位数为 `vl` 1.016、`rho` 1.017、`dvlocal` 1.001、`fvl` 1.014，四项均通过逐元素检查。前两项测量的是 packed 接口。Γ 点稠密接口另有回归，覆盖输入原子顺序交错及有向密度矩阵，稠密势矩阵与密度现在直接复用积分器的 `HContainer`。

## 指定 q 的 DFPT、声子与电声耦合

从平衡 LCAO 基态可计算屏蔽顶角、力常数和按声子模归一化的耦合。周期 H₂ 算例含独立的超胞有限位移验收。[运行、输出与误差](dfpt/README.md)

## DFPT 用到的轨道梯度

标量局域势力 `Gint_fvl` 接受调用方的密度矩阵 $P$，依次计算 $V\phi\,\Delta v$、$(V\phi\,\Delta v)P$，再与 $\nabla\phi$ 点乘并累加到各原子的三个力分量。密度矩阵的数值可以更换，但这一步已经消去了两个 AO 指标。需要一阶 Hamiltonian 的 AO 移动项时，现有 `Gint_dvlocal(full_triangle=true)` 更合适：它保留两个 AO 指标，对三个方向分别给出 $\langle\phi_{i0}|V|\nabla_\alpha\phi_{j\mathbf R}\rangle$。轨道中心移动导数有 $\partial_{\tau_\alpha}\phi=-\nabla_\alpha\phi$；原子位移引起的势自身变化 $\langle\phi_{i0}|\delta V|\phi_{j\mathbf R}\rangle$ 是另一项。上游已有 `Veff::cal_dH` 的全三角用法。现在可以在同一个 `grid` 上调用 `J = grid.cal_gint_dvlocal(V)` 和 `F = grid.cal_gint_fvl(V, P)`。`J` 的三行各自沿用 `block_layout`，`F` 的行按输入原子排序。两个自旋通道时给 `V` 和 `P` 各增加长度为 2 的首轴，返回两通道之和。一般有向 $P$ 给出两倍 ket 侧收缩，对称 $P$ 给出完整的固定势 AO 力。示例在同一体系逐原子对照这两种收缩。CUDA 积分器的 `fvl` 在设备上执行，`dvlocal` 使用原生 CPU 内核。[force 收缩](https://github.com/deepmodeling/abacus-develop/blob/5064965fa8c9fc13b05ef9a2215337672d5ac277/source/source_hamilt/module_gint/gint_fvl.cpp#L65-L79) · [单侧 AO 梯度积分](https://github.com/deepmodeling/abacus-develop/blob/5064965fa8c9fc13b05ef9a2215337672d5ac277/source/source_hamilt/module_gint/gint_dvlocal.cpp#L46-L54) · [按移动原子组装](https://github.com/deepmodeling/abacus-develop/blob/5064965fa8c9fc13b05ef9a2215337672d5ac277/source/source_lcao/module_operator_lcao/veff_dh.cpp#L70-L87)

## 分支验证

### AO 梯度、局域势力与 LR-TDDFT（`cb4e02b75`）

Fisherd 的 Slurm 作业 2313 使用 CUDA 12.4 为 RTX 3090 构建的 wheel。格点专项 10/10 通过，全包为 79 项通过、5 项因可选 driver/ATen 条件跳过。`grid_integrals.py --mesh 48 --device cuda` 的 GPU 力与 CPU 梯度积逐原子收缩最大差为 $3.053\times10^{-15}$ Ry/Bohr。Fisherd 使用系统 libstdc++ 和构建时的 oneMKL 2025.2 运行库，以避免 Anaconda 加载同名的其他版本。

Si₁₆、$64^3$ 网格、一个 OpenMP 线程。下表使用 `--derivatives`，每项 40 对。C++ 的 `dvlocal` 保留三个原生输出矩阵，Python 包含了将三个矩阵复制到返回数组的耗时。两侧均逐元素核对。

| 平台与实际执行设备 | 接口 | 直接 C++ (ms) | Python (ms) | 配对比值中位数 [Q1, Q3] |
|---|---|---:|---:|---|
| 本机 CPU | dvlocal | 47.453 | 47.972 | 0.990 [0.945, 1.058] |
| 本机 CPU | fvl | 38.370 | 39.275 | 0.981 [0.939, 1.068] |
| Fisherd 作业 2314，CPU | dvlocal | 115.635 | 115.815 | 1.002 [0.999, 1.006] |
| Fisherd 作业 2314，RTX 3090 | fvl | 21.075 | 21.125 | 1.017 [0.984, 1.041] |

远端 wheel、作业脚本和日志位于 Fisherd 的 `~/work/pyabacus-gint-20261201-ji3gz3`。本地三种 wheel 全套各 77 项通过、7 项按条件跳过。原生 ABACUS 的 Γ 点闭壳层、开壳层 LDA 激发态力 Autotest 共通过 10 项能量和力对照。

`python -m lr.test.lr_tda_hartree` 在独立 Python 进程读取 H₂O 的基态，使用 pyabacus、NumPy FFT、SciPy 和可选的 Libxc 复算实 Γ 点 RPA/LDA 的单重态 TDA 激发能。原生参考的生成命令、电子密度归一化和独立解析力的后续工作见[路线文档](/home/fortneu/abacus/abacus-develop/ref/e-ph/lr-tddft-library-roadmap.md)。

### 势投影与密度收缩（`7ea79edbc`）

本地 `feat/pyabacus-integrals` 的 `7ea79edbc` 对应以下结果。

- oneMKL、GNU/OpenBLAS、CUDA 三种 wheel 的 `python -m pytest -q` 均为 75 项通过、6 项按条件跳过。OpenMP 四线程的 `test_gint.py` 为 6 项通过、1 项 CUDA 跳过。本机驱动无法运行 CUDA 设备计算。
- `two_center.py` 对 H 双原子 $10\times10$ 导数矩阵的最大绝对误差分别为动能 $3.452\times10^{-9}$、非局域赝势 $2.501\times10^{-10}$ Ry/Bohr。
- `grid_integrals.py --mesh 48` 对 Si 原胞 13 个平移的重叠矩阵最大误差为 $8.866\times10^{-7}$，积分电子数为 7.999994519，势与密度的伴随残差为 $3.553\times10^{-15}$。
- 原生 ABACUS v3.11.0-beta14 的四项 Gint CTest 和一项邻居表 CTest 均通过。标准 Autotest 运行 `scf_out_dh`、`scf_force_stress` 和 `scf_out_hsr` 使用 2 个 MPI 进程，`01_LJ_Anderson` 按仓库配置使用 4 个 MPI 进程，各进程 1 个 OpenMP 线程，均匹配仓库参考。额外配置中，关闭 FFT 双中心积分后的 LCAO 数值以及 2 进程的 Anderson 轨迹与相应标准参考有差别。
