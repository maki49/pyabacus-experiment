# H₂O 的独立 HF 与 HSE06 TDA 复算

`src/hybrid_tda.py` 用 ABACUS 的基态轨道、轨道能量和同一套数值原子轨道，在 Python 中构造闭壳层实 $\Gamma$ 点的单重态 TDA 算子。每个试探振幅只需调用一次原生格点密度、一次原生局域势积分和一次 LibRI 交换收缩。测试先独立求最低两根，再逐列构造完整的 $8\times8$ 矩阵，和 ABACUS 原生 LAPACK 的全部八个本征对比较。原生激发能和激发振幅只在算完独立结果后用于验收。

## 复跑

本例取自 ABACUS 的 `tests/08_RI/lr_tddft_lda_s1_gamma`，保留 28 bohr 立方盒与 H、O 赝势和轨道。三个原子对应 5、5、13 个 AO，活性空间为 4 个占据和 2 个空轨道。两个赝势的 `core_correction` 均关闭。电荷网格为 $60^3$，密度截断为 40 Ry。为了快速核对实现，两条路线都固定 `exx_ccp_rmesh_times 1`。该算例只用于相同离散参数的数值对照。

下列命令在本机运行。ABACUS 需启用 LCAO、LibRI/EXX 和 Libxc。Python 环境需安装此工作区的 pyabacus、pylri、NumPy 和 SciPy。所用原生二进制为 `v3.11.0-beta14`，对应工作树提交 `426a5ac0497880399ecda15dc12609fc76b2a43d`，LibRI 提交为 `da2758c`，HSE 在两端均调用 Libxc 5.2.3。下列两个输出目录由脚本新建。

```bash
cd ~/work/codelab/pyabacus-call
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
abacus_repo=~/abacus/abacus-develop
abacus_bin=/tmp/abacus-pr8368-follow8439-build/abacus_std_para
xc_lib=~/soft/libxc-5.2.3-kxc/lib/libxc.so.9
run_dir=$(mktemp -d)

(
set -e
for kernel in hf hse; do
    .venv/bin/python -m lr.test.prepare_hybrid_water "$abacus_repo" "$run_dir/$kernel" "$kernel"
    (cd "$run_dir/$kernel" && "$abacus_bin" > case.log 2>&1)
    .venv/bin/python -m lr.hybrid_tda "$abacus_repo" "$run_dir/$kernel" --libxc "$xc_lib" --integrals files
    .venv/bin/python -m lr.hybrid_tda "$abacus_repo" "$run_dir/$kernel" --libxc "$xc_lib" --integrals memory
done
)
```

`files` 是默认选项，读取单进程 ABACUS 写出的 `OUT.autotest/Cs` 和 `Vs`。每个泛函必须读取自己那次运行的积分，HF 使用全程裸库仑相互作用，HSE 使用 $\operatorname{erfc}(\omega r)/r$。`memory` 直接调用 `pyabacus.ModuleRI.generate_ri_integrals(..., derivatives=False)`，传同一结构、AO 文件、径向和拟合参数，得到的块字典直接交给 `RIExchange`。生成参考时可以给 `prepare_hybrid_water` 加 `--no-ri-output`，它会设置 `out_ri_cv 0`。此时直接运行 `--integrals memory` 即可。pybind11 模块的构建和块布局见 [pylri](../pylri/)。

### 只用 HF 或 HSE 基态求激发

纯基态可直接用 `esolver_type ksdft`、`out_wfc_lcao 1`、`out_ri_cv 0`。留出足够的 KS 空轨道，例如本例 `nbands 6`。独立求解默认在内存生成 RI 积分，从 `dft_functional` 选择匹配的核，使用 WFC 中全部导出的空轨道。可用 `--nvirt` 缩小窗口，`--nroots` 选择最低几根。下例沿用上文定义的环境变量。

```bash
(
set -e
for kernel in hf hse; do
    gs="$run_dir/${kernel}_ks"
    .venv/bin/python -m lr.test.prepare_hybrid_water "$abacus_repo" "$gs" "$kernel" --ground-state-only
    (cd "$gs" && "$abacus_bin" > case.log 2>&1)
    .venv/bin/python -m lr.hybrid_tda "$abacus_repo" "$gs" --solve-only --nroots 2 --libxc "$xc_lib"
done
)
```

Python 调用可直接取到各根的能量、振幅与残差范数。部分谱用带逆能隙预条件的 LOBPCG，初猜由占据–空带对给出。全谱及相对于根数很小的跃迁空间用 `eigh`。[初猜及求解器选择](../README.md#响应方程的求解器与初猜)

```python
from pathlib import Path
from lr.hybrid_tda import WaterTDA

system = WaterTDA(Path.home() / "abacus/abacus-develop", Path("/tmp/pyabacus-native-hybrid-1201/hf_ks"))
energy_ry, amplitudes, residual_ry = system.solve(nroots=2)
# amplitudes[root, i_occ, a_virt], normalized in the transition basis
```

实际运行的两套 `ksdft` 输出目录均无 `Cs`、`Vs` 或 `Excitation*`。对照另一目录中独立运行的原生 `ks-lr`，HF 最低两根为 $0.747290085734$ 和 $0.917584156784$ Ry，最大差 $2.93\times10^{-10}$ Ry。HSE06 为 $0.630899326010$ 和 $0.782733246598$ Ry，最大差 $6.28\times10^{-10}$ Ry。分别请求 1、2、8 根均已验证，全部八根最大误差与下表的内存路线一致。本机基态保存在 `/tmp/pyabacus-native-hybrid-1201/{hf_ks,hse_ks}`。

若 STRU 给出 `ABFS_ORBITAL`，两个校验脚本都会把各物种的外部辅助轨道交给原生拟合器，与同原子 PCA 基合并。ABACUS 从**算例工作目录**解析该段的相对路径，绝对路径原样使用。实测在 HF 水算例追加 H 的 `H_gga_6au_60Ry_1s.orb`（相对路径）与 O 的 `O_gga_6au_60Ry_1s1p.orb`（绝对路径），H 的辅助维数从 15 增至 16。内存计算对原生 8 根最大误差 $2.203\times10^{-9}$ Ry，对 64 个矩阵元最大误差 $2.432\times10^{-9}$ Ry。独立的积分和方向导数检查可用 `python -m lr.test.check_ri_integrals "$run_dir/hf"` 复跑，17 位导出加 `--digits 17`。 该检查用同一个 `pyabacus.ModuleRI.RIIntegrator` 拟合中心构型和正负位移，只在中心构型请求解析导数。固定晶胞的多个离子步可按同一方式复用径向表。

HSE 的半局域核当前由价电子密度构造。脚本在读取 UPF 头时检查每种元素的 `core_correction`，遇到 NLCC 或无法确认该标志时终止，并给出相关赝势路径。仅比较 $C,V$ 及其导数的 `test/check_ri_integrals.py` 可用于带 NLCC 的算例，这些拟合积分只依赖轨道与几何。

### MPI 与 OpenMP

MPI 需要与 pylri 使用相同 MPI 实现的 `mpi4py` 与启动器。下例在同一组基态轨道上使用两个 rank，每个 rank 给原生格点积分和 LibRI 交换留两个 OpenMP 线程。提交系统需为每个 rank 分配相应数量的 CPU 核。设为 `1` 的两个 BLAS 变量限制嵌套线性代数线程。

```bash
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 2 .venv/bin/python -m lr.hybrid_tda "$abacus_repo" "$run_dir/hse_ks" \
  --solve-only --nvirt 2 --nroots 2 --libxc "$xc_lib"
```

默认任务并行模式下，`WaterTDA(..., comm=...)` 接受 `mpi4py` 通信器，MPI 启动时默认使用 `COMM_WORLD`。通信器内所有 rank 使用相同输入调用 `solve()`，每个 rank 都得到按能量排序的根、振幅与残差，CLI 在 rank 0 打印结果。rank 0 只拟合或读取一次 $C,V$，再广播给各 rank。各 rank 保留完整格点、FFT 和自己的 `COMM_SELF` 交换上下文，可同时处理不同试探振幅。当跃迁数 $N<5n_\mathrm{roots}$ 时，各 rank 分担矩阵列，再由 rank 0 稠密对角化。更大的窗口由 rank 0 驱动预条件 LOBPCG，各 rank 分担试探列，返回前逐根检查真实残差。算子调用分摊到多个 rank，每个 rank 的内存仍须容纳完整 RI 积分和格点。[MPI 调度](src/parallel.py) · [交换接口](../pylri/README.md)

使用 `--distributed` 时，同一通信器的 rank 合作计算一个试探振幅。Gint 和 LibRI 收发同一布局的局部 AO 子矩阵，内存路径按第一原子分区生成 RI 几何。[两种 MPI 模式](../README.md#分布式网格ri-和-ao-矩阵)

在上述两套纯 KS 基态上，以单 rank、单线程为参考，两个 rank 各用 2 和 4 个 OpenMP 线程分别求前两根。两次运行中，HF 根的最大绝对差为 $2.11\times10^{-12}$ Ry，HSE06 为 $7.26\times10^{-13}$ Ry。将各态归一化振幅展平为向量 $x_s$，使用投影 $x_s x_s^T$ 消去整体符号差异，两种泛函的最大元素差为 $2.56\times10^{-11}$。在两个 rank 的原生 Gint 和 LibRI OpenMP 并行区内都实测到 2 或 4 个线程，每个 rank 处理 4 个矩阵列。在 23 带 HSE 基态上用 4 个空轨道求最低一根时，默认模式分配试探列，`--distributed` 模式将单列的格点和交换计算分给所有 rank。双 rank 单线程还复验了 HF 与 HSE 的 `files`、`memory` 两种积分来源，64 个矩阵元相对原生结果的最大误差均与下表相符。[串并行对照脚本](test/verify_mpi.py)

## 交换与半局域核的约定

以 $U_o,U_v$ 表示占据和空轨道的 AO 系数，以免和 RI 拟合系数 $C$ 混淆。给定形状为 $(n_o,n_v)$ 的试探矩阵 $X$，取有方向的 $P=U_o X U_v^T$，其中未乘占据数。Pyabacus 用 $P$ 计算 $t(\mathbf r)=\sum_{\mu\nu}\phi_\mu(\mathbf r)P_{\mu\nu}\phi_\nu(\mathbf r)$，LibRI 则需保留 $P$ 的两个 AO 指标方向。算子的单位为 Ry，

$$
(AX)_{ia}=(\epsilon_a-\epsilon_i)X_{ia}
+\big[U_o^T(V_{\rm H}[t]+V_{\rm xc}^{\rm sl}[t]+\alpha V_x[P])U_v\big]_{ia}.
$$

这里 $V_x[P]_{\mu\nu}=-2\sum_{\gamma\delta}(\mu\gamma|\nu\delta)_{\rm RI}P_{\gamma\delta}$，负号和 Hartree→Ry 的 $2$ 均由 `pylri.apply_exchange` 处理。Python 只乘一次 $\alpha$。HF 取 $\alpha=1$ 并省去半局域项。HSE06 取 $\alpha=0.25$、$\omega=0.11\ a_0^{-1}$，拟合张量对应单位权重的短程相互作用。局域 Hartree 响应取 $16\pi t(\mathbf G)/G^2$，其中已包含单重态自旋因子 $2$ 和 Ha→Ry 的 $2$，去掉 $G=0$ 并应用与 ABACUS 相同的电荷平面波截断。

HSE06 的基态密度取 $2U_oU_o^T$ 的格点收缩，按 ABACUS 网格积分归一到 8 个电子。记 $g=\nabla\rho_0$、$h=\nabla t$、$s=g\cdot h$。设 $e(\rho,\sigma)$ 是每单位体积的半局域 XC 能量密度，$\sigma=|g|^2$。利用 Libxc 的 HSE06 组合泛函读取 $e_\sigma,e_{\rho\rho},e_{\rho\sigma},e_{\sigma\sigma}$，标量网格势为

$$
v_{\rm xc}^{\rm sl}[t]=4\left[e_{\rho\rho}t+2 e_{\rho\sigma}s-
\nabla\!\cdot\!\left(2e_\sigma h+
(2 e_{\rho\sigma}t+4e_{\sigma\sigma}s)g\right)\right].
$$

格点积分把这个势投影为 AO 矩阵 $V_{\rm xc}^{\rm sl}$。梯度与散度使用相同的 FFT 截断。本次复算复现上述原生提交的 HSE 线性响应规则，在 Libxc 调用点以 $\max(\sigma,10^{-6})$ 计算系数，显式梯度仍取原值。这个数值约定随对照版本一起固定。[原生核系数计算](/tmp/abacus-pr8368-follow8439/source/source_lcao/module_lr/potentials/xc_kernel.cpp:405) · [原生单重态格点势](/tmp/abacus-pr8368-follow8439/source/source_lcao/module_lr/potentials/pot_hxc_lrtd.cpp:275)

## 数值结果

表中能量单位均为 Ry。Python 每列对应一次单位试探振幅，原生矩阵使用输出的完整本征基重建为 $Q^T\operatorname{diag}(\Omega)Q$，每一行 $Q$ 是一个原生振幅。振幅和基态 WFC 的文本精度也进入最终比较。

| 泛函 | 积分来源 | Python 最低两根 | 八根最大绝对差 | 64 个矩阵元最大绝对差 |
|---|---|---|---:|---:|
| HF | ABACUS 常规 Cs/Vs 文本 | 0.74727901，0.91757192 | $1.509\times10^{-5}$ | $1.508\times10^{-5}$ |
| HF | 原生 Cs/Vs 的 17 位文本 | 0.74729009，0.91758416 | $4.256\times10^{-9}$ | $6.904\times10^{-9}$ |
| HF | pyabacus 内存生成 | 0.74729009，0.91758416 | $4.264\times10^{-9}$ | $6.913\times10^{-9}$ |
| HSE06 | ABACUS 常规 Cs/Vs 文本 | 0.63089876，0.78273255 | $1.474\times10^{-6}$ | $1.487\times10^{-6}$ |
| HSE06 | 原生 Cs/Vs 的 17 位文本 | 0.63089933，0.78273325 | $5.243\times10^{-9}$ | $6.082\times10^{-9}$ |
| HSE06 | pyabacus 内存生成 | 0.63089933，0.78273325 | $5.243\times10^{-9}$ | $6.082\times10^{-9}$ |

内存路线的两个迭代本征向量残差在 HF、HSE 分别小于 $1.7\times10^{-15}$、$8\times10^{-16}$ Ry。ABACUS 常规 `write_Cs_ao`、`write_Vs_abf` 以 C++ 流默认的 6 位有效数字写出。为单独验证舍入误差，在同一二进制的独立进程中把默认浮点输出临时切为 17 位。保持同一输入和全部物理参数后，两种泛函的原生激发能文件均与常规运行逐字节相同。用这组高精度文本复算即可重现内存路线的误差水平。脚本逐根打印差值，内存路线的验收阈值为 $2\times10^{-8}$ Ry。原生常规文本分别使用 $2\times10^{-5}$ 和 $2\times10^{-6}$ Ry。

本机普通、17 位和完全关闭 RI 文本输出的原生运行分别保存在 `/tmp/pyabacus-native-hybrid-1201/{hf,hse}`、`{hf17,hse17}` 和 `{hf_memory,hse_memory}`。原生波函数、能量、完整激发振幅和输入快照在各自的 `OUT.autotest` 内。
