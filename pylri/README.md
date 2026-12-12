# 用 LibRI 计算 Γ 点和周期 AO 交换矩阵

`RIExchange` 计算闭壳层 singlet TDA 的实数 Γ 点交换项。每个固定几何和 Coulomb 核建立一个原生 `RI::Exx<int,int,3,double>`。计算不同向量时复用已经传入 LibRI 的 $C,V$，每次只更新 AO 跃迁密度并计算一次交换收缩。Python 不储存四指标双电子积分。

从 pyabacus 传入 $C,V,dC,dV$ 时，pylri 可复用整个只读、C 连续的双精度块。两个扩展通过带版本和 ABI 标识的 NumPy base capsule 共享 LibRI 的底层存储；设置完成后可以释放 Python 字典和数组。普通 NumPy 数据、局部切片和旧版 pyabacus 的结果会复制到 LibRI 自有存储。MPI 重分布和设备上传仍由 LibRI 管理。

## 周期基态交换

`PeriodicRIExchange` 将三个方向的 BvK 周期交给 LibRI 的 `set_parallel`。输入的 $C,V$ 和单自旋密度、返回的交换矩阵都使用 `(i, j, (Rx, Ry, Rz))` 键。密度在每个周期剩余类中只传一个实数 AO 块。收缩调用 `cal_Hs`，结果使用与 ABACUS 相同的 `Cell_Nearest`，保留原子对和晶格平移，单位为 Ry，已含交换负号和单位换算。调用方再乘一次泛函中的交换比例。

```python
from pylri import PeriodicRIExchange

ri = PeriodicRIExchange(lattice, sites, nao_per_atom, Cs, Vs, period=(3, 1, 1))
exchange_blocks = ri.apply_exchange(density_blocks)
```

传入 `comm` 和 `partitioned=True` 时，$C,V$、密度和返回结果都按第一个原子指标连续分区，分区规则与 pyabacus 的 `partition=(rank, size)` 相同。默认由 rank 0 提供输入，各 rank 收到完整结果。此接口只处理实数周期密度。有限 $q$ 的复跃迁密度沿用显式超胞的 `RIExchange` 路径。[调用示例](../lr/src/periodic_exchange.py) · [独立三胞收缩对照](tests/test_exchange.py)

## 编译和验证

需要 LibRI、LibComm、cereal 头文件、带头文件的 MPI、BLAS、LAPACK、OpenMP 和 C++17 编译器。mpi4py 与扩展应链接同一个 MPI 实现。本地测试用 LibRI `da2758c`、LibComm `965bf90`、Intel MPI 与 OpenBLAS。从 `pyabacus-call` 目录执行

```sh
LIBRI_DIR="$HOME/LibRI" LIBCOMM_DIR="$HOME/LibComm" \
  .venv/bin/python -m pip install -Ccmake.define.BLA_VENDOR=OpenBLAS ./pylri
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest discover -v -s pylri/tests
```

两个环境变量指向含 `include/` 的根目录。cereal 在非标准位置时，可通过 `-Ccmake.define.CEREAL_INCLUDE_DIR=/path/to/include` 指定。LibRI 的交换实现是 C++ 模板，直接编译进扩展。[LibRI 源码](https://github.com/abacusmodeling/LibRI)

### MPI 和 OpenMP

LibComm 会从多个工作线程同时调用 MPI，单 rank 的交换力也会走这条通信路径。pylri 在进入原生收缩前检查 MPI 实际提供的线程级别。mpi4py 默认在初始化时请求 `MPI_THREAD_MULTIPLE`。由宿主程序初始化 MPI 时，应由宿主通过 `MPI_Init_thread` 请求这个级别。[绑定层检查](src/pylri/__init__.py)

`RIExchange(..., comm=None)` 的缺省通信域是 `MPI.COMM_SELF`。在 `mpiexec` 下，各 rank 可以独立求不同的试探向量、响应列或激发态。每个参与任务的进程应持有该几何的完整 RI 数据。独立 LR 的默认模式采用这种分工。

给 `RIExchange` 或 `from_files` 显式传入 `comm=MPI.COMM_WORLD` 或 `comm.Split(...)` 时，LibRI 将**同一个密度矩阵**的交换收缩分配给该通信域的进程。所有成员按相同顺序构造对象和调用方法，通信域在对象使用期间保持有效。使用默认稠密 AO 布局时，通信域的 rank 0 提供输入，其他进程可以给几何、张量及密度传 `None`，也可以传全量副本。绑定层仅提交一次 $C,V,dC,dV$ 和每次的密度，LibRI 负责周期折叠、分配与通信。每个 rank 都收到求和后的完整 AO 交换矩阵和所有原子的力，交换力由 LibRI 内部归约。`from_files` 由 rank 0 读取 ABACUS 单 rank 格式的 `Cs`、`Vs`。

```python
from mpi4py import MPI
from pylri import RIExchange

comm = MPI.COMM_WORLD
root = comm.rank == 0
exchange = RIExchange(lattice, positions, counts, Cs if root else None,
                      Vs if root else None, comm=comm)
H = exchange.apply_exchange(P if root else None)
exchange.set_derivatives(dCs if root else None, dVs if root else None)
F = exchange.exchange_force(L if root else None, P if root else None)
```

OpenMP 线程数按 MPI 进程设置。下面的测试覆盖独立通信域、反序子通信域、文件及内存输入，并把非对称密度的交换势和两种密度组合的交换力逐分量与串行结果比较。

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  mpiexec -n 2 .venv/bin/python -m unittest discover -v -s pylri/tests
```

本机使用 Intel MPI 2021.18、GNU OpenMP 和单线程 OpenBLAS，验证了 $2\times2$、$2\times4$ 和 $4\times1$（rank 数乘每 rank 的 OpenMP 线程数）。H₂O HSE 的 23 AO 定向密度测试中，$2\times2$ 和 $2\times4$ 的交换势对 $1\times1$ 最大绝对差为 $8.89\times10^{-16}$ Ry，交换力最大绝对差为 $9.78\times10^{-15}$ Ry/Bohr。

几何拟合已按原子分布时，给构造函数传 `partitioned=True` 和同一个 `comm`。所有 rank 提供按第一原子索引平分的本地 $C,V$，随后以相同划分提供 $dC,dV$，无任务的 rank 传空字典。在默认稠密 AO 布局中，密度由 rank 0 提交，结果归约到各 rank。该接口可直接接收 pyabacus 的 `partition=(comm.rank, comm.size)` 拟合结果。

### 二维块循环 AO 输入输出

给 `RIExchange` 或 `from_files` 设置 `process_grid=(Pr, Pc)` 和 `block_size=b`，所有 rank 使用相同参数。通信域内按行优先编号，首个 AO 块属于进程坐标 $(0,0)$。`rows`、`cols` 给出本 rank 的全局 AO 下标，与相同描述符下的 pyabacus Gint 顺序相同。`apply_exchange` 接受并返回形状为 `(len(rows), len(cols))` 的矩形数组。有空轴的 rank 同样参与调用。下面的 $X$ 表示有向跃迁振幅。

```python
ex = RIExchange(lattice, positions, counts, Cs_local, Vs_local, comm=comm,
                partitioned=True, process_grid=(2, 2), block_size=8)
left = C_occ[ex.rows]
right = C_virt[ex.cols]
P_local = left @ X @ right.T
H_local = ex.apply_exchange(P_local)
K_mo = comm.allreduce(left.T @ H_local @ right)
ex.set_derivatives(dCs_local, dVs_local)
force = ex.exchange_force(P_local, P_local)
```

`partitioned` 指定几何积分的归属，AO 布局可与根进程读文件或分区生成的几何积分搭配。绑定层缓存 AO 片段与完整原子对之间的索引，内部重排数值缓冲区。LibRI 合并指向同一原子对的交换贡献，绑定层再返回本地 AO 片段。力接口的两个密度都遵从所选布局，各 rank 收到相同的原子力。LibRI 的工作内存还取决于单个原子块和收缩所需的数据。[数值重分布](src/pylri/_layout.py) · [LibRI 收缩](src/exchange.cpp)

### CUDA 版

CUDA 构建需要带 GPU 支持的 LibDDLA 0.0.7 以上版本，并使用支持 DDLA 后端的 LibRI。CMake 将 DDLA 的导出目标链接进扩展。构建时所选 MPI 实现需要与 mpi4py、LibDDLA 一致。

```sh
LIBRI_DIR="$HOME/LibRI" LIBCOMM_DIR="$HOME/LibComm" \
  .venv/bin/python -m pip install -Ccmake.define.PYLRI_CUDA=ON \
  -Ccmake.define.DDLA_ROOT=/path/to/ddla-install ./pylri
# 在有可用 CUDA 设备的计算节点运行
PYLRI_TEST_DEVICE=cuda OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest discover -v -s pylri/tests
```

若 LibDDLA 安装在非标准目录，运行时需通过系统动态库搜索路径加载同一版本的 `libddla.so`。从 Python 调用时，`RIExchange(..., device="cuda")` 和 `RIExchange.from_files(..., device="cuda")` 将该上下文的 `cal_loop3` 设为 LibRI GPU 模式。交换矩阵与解析力共用这一选择。RI 拟合积分和导数生成、NumPy 数据复制、原子分块与最终 AO 点乘/力的归并在 CPU 完成。默认 `device="cpu"`，普通 CPU wheel 不需要 LibDDLA。`pylri.cuda_compiled` 表示安装的扩展是否编入这个后端，运行 CUDA 测试还需要可见的 NVIDIA 设备。

独立 LR 流程每个 rank 建立自己的 GPU 交换上下文，Fisherd 的两进程可以共用一张卡。直接以多 rank 通信器构造单个 CUDA `RIExchange` 时，LibRI 会检查该通信器在节点上的进程数是否超过进程可见的 GPU 数。这两种调用使用不同的 GPU 资源配置。[LibRI 设备检查](/home/fortneu/LibRI/include/RI/global/gpu/GPU_Backend.h:90) · [HSE 混合并行验收](../lr/HSE_FORCE.md)

Fisherd 的 RTX 3090 上，使用 CUDA 12.4、LibDDLA 0.0.7 和 Intel MPI 构建了可切换的 wheel。Slurm 作业 `2381` 构建并通过 GPU 设备上的五项测试。作业 `2382` 以同一 HSE 水分子的 23 个 AO、相同的 $C,V,\partial C,\partial V$ 直接对照 CPU 和 GPU。矩阵元最大差为 $3.11\times10^{-15}$ Ry，独立双密度的交换力最大差为 $2.40\times10^{-14}$ Ry/Bohr，相同密度的结果差为 $4.62\times10^{-14}$ Ry/Bohr。几何位移差分在 GPU 上的绝对偏差分别为 $2.35\times10^{-6}$ 和 $1.40\times10^{-5}$ Ry/Bohr。可用 `python -m lr.test.check_ri_integrals /path/to/hse --digits 17 --device cuda` 重复。

## 传入积分

```python
from pylri import RIExchange

# 单 rank ABACUS 计算启用 out_ri_cv 1，产生 OUT.*/Cs、Vs 两个文本文件
exx = RIExchange.from_files(out_directory, lattice, positions, nao_per_atom,
                            c_threshold=1e-4, v_threshold=0.1)

# 同一个接口也可以直接接收 pyabacus 生成的 NumPy 数组字典
exx = RIExchange(lattice, positions, nao_per_atom, Cs, Vs,
                 c_threshold=1e-4, v_threshold=0.1)
```

`lattice` 的三行是以 Bohr 为单位的晶格矢量，`positions` 按 ABACUS 原子顺序给出笛卡尔坐标，`nao_per_atom` 给出每个原子的 AO 数。字典键为 `(i, j, (Rx, Ry, Rz))`，原子从零编号，晶格指标对应第二个中心。系数块排列为 `(naux_i, nao_i, nao_j)`，Coulomb 块排列为 `(naux_i, naux_j)`。`read_ri_blocks(out_directory, nat)` 把原生文本文件转为同一字典格式。LibRI 在 Γ 点把各晶格平移折回原胞。创建上下文时会将传入的数据复制到 LibRI 的原生存储，上下文存续期间可以释放原始字典。

`c_threshold` 与 `v_threshold` 传给原生几何块筛选，可从基准计算的 `INPUT.info` 读取。接口默认均为零。每次更新的密度块采用零阈值，保持试探向量的线性缩放。

## 符号、单位和指标

```python
P = C_occ @ X @ C_virt.T
H_exx = exx.apply_exchange(P)
AX_exchange = alpha * (C_occ.T @ H_exx @ C_virt)
```

$P_{\nu\lambda}$ 可以非对称，其行、列分别承载占据、空轨道。投影前返回的 AO 矩阵单位为 Ry，

$$
H_{\mu\kappa}=-2\sum_{\nu\lambda}
  (\mu\nu|\kappa\lambda)_{\rm RI}P_{\nu\lambda}.
$$

对闭壳层，原生 `split_m2D_ktoR` 使用自旋分配系数 $1/2$，`post_process_Hexx` 使用交换负号与 Hartree 转 Ry 的 $-2$，`OperatorLREXX::project_k` 使用 $2\alpha$。以上接口已合并 $1/2\times(-2)\times2=-2$，调用方在投影时乘一次 $\alpha$。HF 使用全程库仑核与 $\alpha=1$，HSE06 使用短程 $\operatorname{erfc}(\omega r)/r$ 核与 $\alpha=0.25$。原生 `Vs` 中的纯 HSE 核权重已归一为一。[密度分配](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_lcao/module_ri/ri_2d_comm.hpp) · [交换后处理](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_lcao/module_ri/exx_lri.hpp) · [LR 投影](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_lcao/module_lr/operator_casida/operator_lr_exx.cpp)

测试用带非零晶格平移的双原子张量，显式重建 $BVB^T$ 并用非对称 $P$ 对照 LibRI 输出。水分子的 HF/HSE 基准、ABACUS 输入生成脚本及完整的 TDA 求解脚本在相邻的 `lr` 目录。

## 原生解析交换力

```python
cs, vs, dcs, dvs = generate_ri_integrals(lattice, positions, species, orbital_files,
                                         kernel="hse", lcao_ecut=10., derivatives=True)
exx = RIExchange(lattice, positions, nao_per_atom, cs, vs)
exx.set_derivatives(dcs, dvs)
f_trans = alpha * exx.exchange_force(P, P)
f_relaxed = alpha / 2 * exx.exchange_force(T_rel, O)
f_gs = alpha / 4 * exx.exchange_force(O, O)
```

$O=2 C_{\rm occ}C_{\rm occ}^T$ 是闭壳层自旋求和基态密度，$P=C_{\rm occ}XC_{\rm virt}^T$ 是有向跃迁密度，$T_{\rm rel}$ 是松弛差密度。接口在**固定这两个 AO 矩阵**的条件下，只对拟合积分求几何导数。用 $B^u_{\mu\nu}$ 表示将原子对两个中心的拟合系数放到同一辅助基底后的矩阵，则

$$
\begin{aligned}
\mathcal E(L,D)
 &= L : H_{\rm exx}[D]
 =-2\sum_{\mu\kappa\nu\lambda uv}
 L_{\mu\kappa}D_{\nu\lambda}
 B^u_{\mu\nu} V_{uv} B^v_{\kappa\lambda},\\
F_{Is}(L,D)
 &= -\partial_{Is}\mathcal E(L,D)\\
 &=2\sum L_{\mu\kappa}D_{\nu\lambda}
 \left[
 (\partial_{Is} B^u_{\mu\nu})V_{uv}B^v_{\kappa\lambda}
 +B^u_{\mu\nu}(\partial_{Is} V_{uv})B^v_{\kappa\lambda}
 +B^u_{\mu\nu}V_{uv}(\partial_{Is} B^v_{\kappa\lambda})
 \right].
\end{aligned}
$$

对键 $(i,j,\mathbf R)$ 的系数或度量块，$\partial_{Is}=(\delta_{Ij}-\delta_{Ii})\partial_{R_s}$。LibRI 的 `set_dCs` 和 `set_dVs` 缓存三个方向的相对位移导数。其 `cal_force` 对外侧 AO 指标所在原子累积力，内侧两个指标由交换 $L,D$ 后的第二次调用覆盖。若传入同一个密度对象，两项相等，只调用一次并乘二。每个原生贡献乘 $-2$ 得到上式的 Ry/Bohr 结果，调用端补齐各物理项的自旋和混合系数。这里 `:` 是逐元素乘积之和，两个密度都可非对称。[LibRI 原生力收缩](https://github.com/abacusmodeling/LibRI/blob/da2758cdb61fff9a6eb462d089fdfb9776038567/include/RI/physics/Exx.hpp) · [ABACUS 闭壳层梯度](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_lcao/module_lr/lr_grad_cs.cpp)

几何与导数的块筛选阈值独立。要数值验证力与交换矩阵元严格互为导数，使用默认零阈值可避免筛选差异。复现采用原生阈值的结果时，创建交换算子用 `exx_c_threshold` 和 `exx_v_threshold`，调用 `set_derivatives` 用 `exx_c_grad_threshold` 和 `exx_v_grad_threshold`。

## 水分子积分验收

用含 `ModuleRI` 的 pyabacus 安装环境，在 `pyabacus-call` 中执行

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m lr.test.check_ri_integrals /path/to/native/water/hf
```

将目录换成 HSE 参考即可验证短程核。如果 ABACUS 在写出 `Cs` 和 `Vs` 时使用 17 位精度，可附加 `--digits 17` 采用更严格的对照。脚本逐块检查积分，再将相同的非对称随机 $P$ 输入由文件和内存数据生成的两个交换算子。最后沿随机原子位移 $u$ 做中心差分，每个块比较 $\sum_s (u_{j,s}-u_{i,s})\,\partial T_{ij}/\partial R_s$，方向规定为第二个中心相对第一个中心移动。

28 Bohr 水分子盒、23 个 AO、单 MPI 进程下，对 17 位原生输出测得

| 核 | 最大 $\lvert\Delta C\rvert$ | 最大 $\lvert\Delta V\rvert$ | max AO 交换差（Ry） | $dC$ 方向差分最大误差（每 Bohr） | $dV$ 方向差分最大误差（每 Bohr） |
| --- | ---: | ---: | ---: | ---: | ---: |
| HF | $9.78\times 10^{-12}$ | $1.77\times 10^{-10}$ | $2.24\times 10^{-10}$ | $1.83\times 10^{-4}$ | $1.82\times 10^{-6}$ |
| HSE | $9.61\times 10^{-12}$ | $1.66\times 10^{-10}$ | $1.84\times 10^{-10}$ | $1.88\times 10^{-4}$ | $1.82\times 10^{-6}$ |

差分的最大笛卡尔位移为 $3\times10^{-4}$ Bohr，HF/HSE 的 $dC$ 信号峰值约为 0.39，$dV$ 约为 7.5/7.0。原生双中心算法分别插值积分径向表和导数径向表。这个算例 O–H 拟合度量的条件数分别约为 $1.8\times10^5$ 和 $1.1\times10^5$，其逆出现在 $dC$ 中。将位移缩至 $5\times10^{-5}$ Bohr 时，$dC$ 的误差仍约为 $1.9\times10^{-4}$。[径向插值](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_lcao/center2orb_orb11.cpp) · [两中心拟合导数](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_lcao/module_ri/lri_cv.cpp)

同一方向、固定两组独立非对称 AO 密度，HF/HSE 交换力对完整 $L:H_{\rm exx}[D]$ 中心差分的绝对偏差为 $2.01\times10^{-6}$ / $2.38\times10^{-6}$ Ry/Bohr。取两个密度相同时，偏差为 $1.33\times10^{-5}$ / $1.39\times10^{-5}$ Ry/Bohr，对应力投影分别为 $-40.6704$ 和 $-27.9042$ Ry/Bohr。独立的双原子小体系测试在三个笛卡尔方向逐原子与显式 $BVB^T$ 的几何差分对照。
另在 20 Ry 水分子 HSE06 测试中，用独立求解的前两根振幅分别构造跃迁密度和未松弛差密度。两个激发态的跃迁交换力与 ABACUS 原生打印值最大分量差为 $3.21\times10^{-8}$ / $2.47\times10^{-8}$ eV/Å，基态密度与未松弛差密度的交叉项差为 $3.51\times10^{-8}$ / $2.77\times10^{-8}$ eV/Å。
