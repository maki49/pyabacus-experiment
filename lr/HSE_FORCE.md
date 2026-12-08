# H₂O 的独立 HSE06/TDA 解析激发态力

`lr.hse_force.force_components(repo, work, libxc, nvirt=2, nroots=2)` 从一次 HSE06 基态计算返回激发能、Z 方程残差、各根的六项解析力、基态力和总激发态力。生产计算需要原子坐标、数值轨道、UPF、基态波函数及轨道能。局域离子势从 UPF 重建，短程 RI 的 $C,V,\partial C,\partial V$ 在内存生成。已用关闭 `out_mat_dh_vl` 和 `out_ri_cv` 的纯 `ksdft` 计算验证。[解析实现](src/hse_force.py) · [水分子验收](test/verify_hse_force.py)

## 运行

基态选择 `dft_functional hse`、`nspin 1`、`gamma_only 1`、`out_wfc_lcao 1`、`nbands 23`、`cal_force 0`、`out_mat_dh_vl 0`、`out_ri_cv 0`。局域离子势使用直接求和的结构因子，对应 ABACUS 默认的 `nbspline -1`。入口对正的 B-spline 阶数给出诊断。23 个基态轨道覆盖完整 $4\times19$ 的轨道响应空间。Python 参数 `nvirt=2` 将 TDA 截断为原水算例的 $4\times2$ 活性窗口。已验证算例使用无 NLCC 的 UPF2 模守恒赝势、HSE06 的 $\alpha=0.25$、$\omega=0.11$ Bohr$^{-1}$、`exx_ccp_rmesh_times 1`、28 Bohr 立方盒、`ecutwfc 20` Ry、`ecutrho 80` Ry、$80^3$ 电荷网格和 `scf_thr 1e-12`。

```bash
cd ~/work/codelab/pyabacus-call
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
abacus_repo=~/abacus/pyabacus-integrals
abacus_bin=/tmp/abacus-pr8368-follow8439-build/abacus_std_para
xc_lib=~/soft/libxc-5.2.3-kxc/lib/libxc.so.9
run_dir=$(mktemp -d)
.venv/bin/python -m lr.test.prepare_hybrid_water "$abacus_repo" "$run_dir/ks" hse --force-input
(cd "$run_dir/ks" && "$abacus_bin" > case.log)
.venv/bin/python -m lr.hse_force "$abacus_repo" "$run_dir/ks" \
  --libxc "$xc_lib" --nvirt 2 --nroots 2
```

返回的 `excitation_force` 是 $-\partial\Omega_s/\partial R$，`total_force` 是 $-\partial(E_0+\Omega_s)/\partial R$，两者单位 eV/Å。`--device cuda` 传给 pyabacus 的格点积分器和 pylri 的交换上下文，要求二者均已启用 GPU。FFT 当前使用 NumPy，TDA 对角化与 Z 线性方程使用 SciPy，半局域泛函调用启用 KXC 的 Libxc。显式构建两粒子矩阵的内存随 $(n_on_v)^2$ 增长。当前实现限实 $\Gamma$、闭壳层单重态、完整占据窗口及固定晶胞。

### MPI 与 OpenMP

`force_components(..., comm=...)` 接受 `mpi4py` 通信器，默认使用 `COMM_WORLD`。同一通信器内所有 rank 都从相同的基态目录调用该函数，均得到完整的 `ForceResult`。使用与 pylri 一致的 MPI 启动器，每个 rank 分配与 `OMP_NUM_THREADS` 相同数量的 CPU 核。

```bash
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 2 .venv/bin/python -m lr.hse_force "$abacus_repo" "$run_dir/ks" \
  --libxc "$xc_lib" --nvirt 2 --nroots 2
```

默认任务并行模式下，rank 0 计算一次双中心导数并拟合一次短程 $C,V,\partial C,\partial V$，将数组广播到各 rank。随后按占据—空轨道对分配 Z 方程 Hessian 的列，活性窗口对应列复用同一次定向交换收缩构造 TDA 矩阵。rank 0 对角化 TDA 后按根分发 Z 方程和六项力的收缩，基态力只计算一次。每个 rank 上的 Gint 与 LibRI 收缩可以用 OpenMP，FFT 网格、RI 积分和 Hessian 在各 rank 内完整存放。[解析力实现](src/hse_force.py) · [MPI 调度](src/parallel.py)

两种模式的 Z 方程都采用 MINRES，从 $Z=0$ 开始，以完整轨道窗口的逆能隙作预条件。使用 `--distributed` 时，双中心导数、传给 LibRI 的两组密度和返回的交换势均按 AO 行列分块，局部力收缩后按原子归约。[两种 MPI 模式](../README.md#分布式网格ri-和-ao-矩阵)

在 23 带纯 KS 基态、2 个活性空轨道及 2 个根上，双 rank 各处理 $4\times19$ 个 Hessian 列中的 38 列及 1 个激发根。实际记录到每个 rank 各调用 42 次 `apply_exchange`，分别调用 3、2 次 `exchange_force`，其中 rank 0 多计算一次基态交换力。下表为两根所有原子和 Cartesian 分量的最大绝对差，单位 eV/Å。两种 BLAS 均设为单线程。在两个 rank 的 Gint 和 LibRI 原生并行区内，`omp_get_num_threads()` 均测得与指定 OpenMP 线程数相符的工作组。[串并行对照脚本](test/verify_mpi.py)

| MPI rank × 每 rank OpenMP 线程 | 六个分项对 Python 1×1 | 总力对 Python 1×1 | 总力对 ABACUS 解析力 | 总力对 18 个位移有限差分 |
| --- | ---: | ---: | ---: | ---: |
| 2 × 1 | 0 | 0 | $4.60\times10^{-7}$ | $1.76\times10^{-5}$ |
| 2 × 2 | $9.15\times10^{-9}$ | $7.01\times10^{-9}$ | $4.59\times10^{-7}$ | $1.76\times10^{-5}$ |
| 2 × 4 | $3.78\times10^{-8}$ | $3.52\times10^{-8}$ | $4.67\times10^{-7}$ | $1.75\times10^{-5}$ |

另外用 ABACUS v3.11.0-beta14 的 `genelpa` 在两个 MPI rank、每 rank 两个 OpenMP 线程上重新生成 H₂O 纯 KS 基态，保存 `wf_nao.txt`，设置 `out_ri_cv 0` 和 `out_mat_dh_vl 0`。随后以相同并行度运行 Python，和从单进程基态开始的 $1\times1$ 独立计算相比，前两根的最大差为 $6.92\times10^{-13}$ Ry，总力为 $6.87\times10^{-9}$ eV/Å。

## HSE06 增加的响应项

沿用 LDA 的 $T,D,G$、重叠导数及基组力定义，令 $O=\mathrm{diag}(2,\ldots,2,0,\ldots)$。对 $X_{ia}$ 定义**有方向**的 AO 跃迁密度 $P=C_o X C_v^T$。PyLRI 的 $H_x[P]$ 使用单位权重的短程 $\operatorname{erfc}(\omega r)/r$ 核，包含交换负号以及 Ha 转 Ry 的系数 2。$P$ 直接进入交换，只在对称局域势的 AO 梯度收缩中使用 $(P+P^T)/2$。[LDA 的 Z、Pulay 和截断窗口公式](LDA_FORCE.md) · [交换算子的归一化](../pylri/README.md)

记 $p_{ia}=C_iC_a^T$。TDA 算子的非局域部分为 $\alpha[C^TH_x[p_{jb}]C]_{ia}$。基态 Fock 矩阵对自旋求和密度的响应为 $\alpha H_x[\delta D_0]/2$。因此在求 Z 的占据—空轨道 Hessian 中，交换贡献为

$$
H^Z_{ia,jb}\big|_x=\alpha\left[C^T\big(H_x[p_{jb}]+H_x[p_{jb}]^T\big)C\right]_{ia}.
$$

以 $p$ 表示只有 $ov$ 块为 $X$ 的 MO 矩阵，$P=CpC^T$。对 $C\to C(I+U)$，$\alpha P:H_x[P]$ 的轨道梯度为 $2\alpha(Qp^T+Q^Tp)$，其中 $Q=C^TH_x[P]C$。计算 $G(T)$ 时还需加上 $\alpha C^TH_x[CTC^T]CO$。然后求活性空轨道同排除空轨道之间的乘子、在所有占据—空轨道上解 Z、以 $T_\mathrm{rel}$ 更新梯度并构造能量加权密度。所有六项共用同一个 $T_\mathrm{rel}$ 和重叠约束乘子。[原生闭壳层力的交换项](/home/fortneu/abacus/pyabacus-integrals/source/source_lcao/module_lr/lr_grad_cs.cpp:220)

固定 AO 密度时，定义 $\mathcal F_x(L,M)=-\nabla_{\boldsymbol\tau}\langle L,H_x[M]\rangle$，其中导数作用于短程 RI 积分，代码中对应 `exchange_force(left,right)`。以 $D_0=COC^T$、$D_\mathrm{rel}=CT_\mathrm{rel}C^T$ 表示基态与弛豫密度，可得到下表中的交换力。

| 输出分项 | 含混合比的力 |
| --- | --- |
| `exchange_transition` | $\alpha\mathcal F_x(P,P)$ |
| `exchange_relaxed` | $(\alpha/2)\mathcal F_x(D_\mathrm{rel},D_0)$ |
| 基态精确交换 | $(\alpha/4)\mathcal F_x(D_0,D_0)$ |

其余四项对应 `HXC DMTRANS`、`GXC DMTRANS`、`H_GS-(T+Z)` 的局域部分及 `OVERLAP-EDM`。`LocalIonicPotential.field` 供 `cal_gint_fvl` 对两个 AO 的移动求导，`LocalIonicPotential.force(grid.density(dm))` 处理离子势本身的移动，使用未经事后归一化的 AO 密度。两部分分别与 $D_0$、$D_\mathrm{rel}$ 收缩。

## 半局域三阶导数与数值约定

设 $e(\rho,\sigma)$ 为 HSE06 半局域每体积 XC 能量，$g=\nabla\rho_0$，$s=\rho_P$，$h=\nabla s$，$t=g\cdot h$，$q=h\cdot h$。Libxc 返回 Hartree 单位的导数，记 $r$ 和 $u$ 下标分别表示对 $\rho$ 和 $\sigma=|g|^2$ 求导。TDA 使用 $\bar\sigma=\max(\sigma,10^{-6})$ 的 Libxc 系数，显式梯度保留实际值。对跃迁能量二次型再求基态密度导数得到作用于 $D_0$ 的势

$$
B_3=4\left[A-\nabla\cdot\left(j E g + (4 e_{ru}s+8 e_{uu}t)h\right)\right],\quad j=\mathbf1_{\sigma>10^{-6}},
$$

$$
A=e_{rrr}s^2+4e_{rru}st+4e_{ruu}t^2+2e_{ru}q,\qquad
E=2e_{rru}s^2+8e_{ruu}st+8e_{uuu}t^2+4e_{uu}q.
$$

$j$ 来源于 Libxc 求值点 $\bar\sigma$ 的导数。基态轨道 Hessian 按 ABACUS 约定先用原始 $\sigma$，仅在响应系数出现非有限值时启用同一截断。基态 $v_{\rm xc}$ 另按 SCF 的密度与梯度阈值求值。三个算子均使用相同倒空间截断的 FFT 梯度与散度。[原生三阶系数](/home/fortneu/abacus/pyabacus-integrals/source/source_lcao/module_lr/potentials/xc_kernel.cpp:732) · [原生三阶格点势](/home/fortneu/abacus/pyabacus-integrals/source/source_lcao/module_lr/potentials/pot_grad_xc.cpp:111)

## CPU 验收

原生参考用本机 ABACUS `v3.11.0-beta14`（`426a5ac04`）、LibRI `da2758c`、Libxc 5.2.3 KXC 和单 MPI rank。脚本生成一个中心几何及 18 个位移几何。$\pm h$ 的轨道、SCF 能和 TDA 本征对均独立求解。验证器同时核对实际位移、各态主跃迁、两条激发能、六个解析分项和全部力分量。根跟踪要求主跃迁权重超过 90%，水分子两根分别为 $4\to5$ 和 $3\to5$。

```bash
cd ~/work/codelab/pyabacus-call
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
abacus_repo=~/abacus/pyabacus-integrals
abacus_bin=/tmp/abacus-pr8368-follow8439-build/abacus_std_para
xc_lib=~/soft/libxc-5.2.3-kxc/lib/libxc.so.9
run_dir=$(mktemp -d)
.venv/bin/python -m lr.test.verify_hse_force "$abacus_repo" "$run_dir/water" \
  --abacus "$abacus_bin" --libxc "$xc_lib" --jobs 3
```

默认 $h=10^{-5}$ Bohr。位移计算写出高精度原生根能量 `Excitation_Energy_singlet.dat`，总能读取 `E_KohnSham` 行的 eV 列。`--reuse` 用现成的 19 个几何重跑独立的 Python 解析力及比较。`--native-device gpu` 请求 ABACUS 对所有几何启用 GPU 和 cuSOLVER，`--device cuda` 选择 Python 格点及 RI 积分收缩的 CUDA 路径。

| 中心几何和 18 个力分量的检查 | CPU 最大绝对差 |
| --- | ---: |
| 前两根（数值） | $\Omega_1=0.6444820489$ Ry，$\Omega_2=0.7913626568$ Ry |
| 激发能对原生 | $6.46\times10^{-10}$ Ry |
| Z 驻值残差 | $1.4\times10^{-14}$ Ry |
| 局域跃迁密度及三阶 XC 两项对原生 | $2.35\times10^{-8}$、$7.99\times10^{-9}$ eV/Å |
| 局域弛豫及重叠项对原生 | $5.23\times10^{-7}$、$5.46\times10^{-7}$ eV/Å |
| 交换跃迁及交换弛豫项对原生 | $3.21\times10^{-8}$、$2.24\times10^{-7}$ eV/Å |
| $F_0$、$F_\Omega$、$F_0+F_\Omega$ 对原生 | $5.81\times10^{-7}$、$3.22\times10^{-7}$、$4.60\times10^{-7}$ eV/Å |
| $F_\Omega$ 对同根激发能差分 | $1.38\times10^{-5}$ eV/Å |
| $F_0+F_\Omega$ 对同根总能差分 | $1.76\times10^{-5}$ eV/Å |

对本例，$h=10^{-3}$ Bohr 会给出约 $3.36\times10^{-2}$ eV/Å 的最大激发力差。专门扫描 O 的三个方向后，$h=3\times10^{-4}$、$10^{-4}$、$3\times10^{-5}$ Bohr 的最大激发力差依次为 $1.72\times10^{-2}$、$6.32\times10^{-3}$、$4.61\times10^{-3}$ eV/Å。继续减小到默认步长时，全部原子和两根均通过上表的导数检验。再取 $h=3\times10^{-6}$ Bohr 并重算全部 18 个位移，$F_\Omega$ 的最大误差 $1.76\times10^{-5}$ eV/Å，总力差 $4.38\times10^{-5}$ eV/Å。离散网格上势和响应系数的分段阈值可能影响步长依赖，各项贡献尚未单独测量。

## RTX 3090 上的原生与独立解析力

Fisherd 的单 GPU、单 MPI 进程参考使用 ABACUS `426a5ac04`（v3.11.0-beta14）、GCC 13、CUDA 12.4、LibRI `da2758c`、LibDDLA 0.0.7 和启用 KXC 的 Libxc 5.2.3。原生中心及全部 18 个位移均使用 `device gpu`、`device_exx gpu`、`ks_solver cusolver`、`out_mat_dh_vl 0` 和 `out_ri_cv 0`，位移半步为 $10^{-5}$ Bohr。水分子仍取 4 个占据和 2 个活性空轨道，Z 方程使用全部 23 个 KS 轨道，电荷格点为 $80^3$。原生 GPU 两根分别为 0.644482049157 和 0.791362657468 Ry。

在有 CUDA Gint 和 CUDA pylri 的 Python 环境中，将 `abacus_gpu` 设为原生 GPU 可执行文件，并沿用上文的 `abacus_repo` 和 `xc_lib`。从目录 `pyabacus-call` 执行下面的命令可生成同一组原生参考，再用同一份 KS 波函数逐项比较两种 Python 后端。验收器还检查 19 个几何各自的 `INPUT.info`，确认原生设备、EXX 设备与对角化器。它会比较每项力、跟踪激发根的跃迁特征，并核对中心有限差分。[GPU 验收入口](test/verify_hse_force_cuda.py)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work="$(mktemp -d)/water"
python -m lr.test.verify_hse_force "$abacus_repo" "$work" --abacus "$abacus_gpu" \
  --native-device gpu --references-only --step 1e-5
python -m lr.test.verify_hse_force_cuda "$abacus_repo" "$work" --libxc "$xc_lib"
```

可给第二条命令增加 `--ground-state "$ks_work"`，向解析力算法单独提供相同结构的纯 `ksdft` 基态。该路径使用基态结构、赝势与轨道、`INPUT.info`、`running_scf.log` 和 `wf_nao.txt`。独立校验器才读取 `$work` 中的原生激发能、力和位移结果。

Python 的 `device="cuda"` 同时选择原生 Gint 的密度、局域势和 AO 梯度收缩，以及 pylri 对交换势和交换力的 DDLA 收缩。CUPTI 记录到了 `ModuleGint::set_phi_dphi_kernel`、`ModuleGint::phi_dot_dphi_kernel` 和 DDLA 的 `gemm_template_vbatched_{nt,tn,tt}_kernel`。双中心表、RI 的 $C,V,dC,dV$ 拟合、Libxc 的各阶导数、NumPy FFT 与 SciPy 的 TDA 和 Z 求解仍在 CPU 执行。[pylri 设备选取](../pylri/src/exchange.cpp) · [独立 HSE 力](src/hse_force.py)

原生可执行的 `device` 与 `device_exx` 各自配置。首次对照（Fisherd 作业 2386）使用 GPU 格点和 cuSOLVER，`device_exx` 取默认的 `cpu`。显式指定 `device_exx gpu` 后，KS 的 EXX 工作区选择 GPU。该提交的 LR 计算另建交换工作区，在其中共享已拟合的几何张量，但 `make_lr_workspace` 未传递 LibRI 的 `cal_mode`，新工作区沿用 CPU 默认值。此处适用于原生参考的 LR 交换，独立 Python 直接给其 LR 交换工作区设置设备。[原生 KS 的设备设置](/home/fortneu/abacus/pyabacus-integrals/source/source_lcao/setup_exx.cpp:54) · [原生 LR 工作区](/home/fortneu/abacus/pyabacus-integrals/source/source_lcao/module_ri/exx_workspace.cpp:66)

Fisherd 作业 2399 生成上述原生参考，2403 用同一结构单独运行 GPU `ksdft` 基态，写出 23 个 KS 轨道。2407 以这份纯基态、pyabacus `d3d4cbd95` 及作业 2381 编译的 CUDA pylri 计算下表。2406 针对 Gint、RI、局域离子势、UPF、STRU 和公共几何的 30 项测试全部通过。力的单位为 eV/Å，表中取两根、三个原子及三个 Cartesian 方向上的最大绝对差。基态力取自原生 LR 日志的 `Ground State FORCE` 表，保留网格离散产生的净力。

| 检查 | 最大绝对差 |
| --- | ---: |
| 相同 KS 轨道的 Python CUDA 对 CPU，激发能 / 激发能解析力 / 总力 | $3.29\times10^{-14}$ Ry / $5.73\times10^{-9}$ / $5.73\times10^{-9}$ |
| Python CUDA 对原生激发能 / Z 驻值残差 | $6.45\times10^{-10}$ Ry / $1.14\times10^{-14}$ Ry |
| 局域跃迁密度 / 三阶 XC 对原生 | $2.34\times10^{-8}$ / $9.96\times10^{-9}$ |
| 局域弛豫 / 重叠对原生 | $5.24\times10^{-7}$ / $5.24\times10^{-7}$ |
| 交换跃迁 / 交换弛豫对原生 | $3.21\times10^{-8}$ / $2.28\times10^{-7}$ |
| Python CUDA $F_0$ / $F_\Omega$ / $F_0+F_\Omega$ 对原生解析力 | $5.81\times10^{-7}$ / $3.21\times10^{-7}$ / $4.60\times10^{-7}$ |
| Python CUDA $F_\Omega$ / $F_0+F_\Omega$ 对原生能量有限差分 | $1.07\times10^{-5}$ / $1.45\times10^{-5}$ |
| 原生 $F_\Omega$ / $F_0+F_\Omega$ 对其自身能量有限差分 | $1.08\times10^{-5}$ / $1.46\times10^{-5}$ |

Fisherd 保留了此次运行的目录 `~/work/pyabacus-hse-force-1201-2wtnah`。其中 `reference-exx/{INPUT,STRU,KPT}` 是中心输入，`assets/` 包含 `H_ONCV_PBE-1.0.upf`、`O_ONCV_PBE-1.0.upf`、`H_gga_8au_60Ry_2s1p.orb`、`O_gga_7au_60Ry_2s2p1d.orb`，`reference-exx/fd*` 包含全部位移。每个原生参考中的 `Excitation_Energy_singlet.dat` 提供高精度激发能，`running_scf.log` 提供基态总能。中心日志还列出六项解析力。纯基态的 `ks-gpu-only/OUT.autotest` 只包含基态日志与数据，23 个 KS 轨道与作业 2399 的中心轨道在对齐列相位后逐元素相同。

CUPTI 符号记录在 `native-exx-kernels.txt` 与 `python-exx-release-kernels.txt`，逐项比较在 `hse-python-2407.log`。此前 pyabacus `686506874` 读原生 LR 中心的基态波函数，作业 2402 的总力对原生解析力及有限差分的误差，在所列精度上均与作业 2407 一致。本机也保存了参考输入、日志，以及 Fisherd 的 CPython 3.13、CUDA 12.4、sm_86 构建产物。[纯 GPU KS 基态](/tmp/pyabacus-hse-gpu-1201/ks-gpu-only) · [原生参考与 18 个位移](/tmp/pyabacus-hse-gpu-1201/reference-exx) · [最终 wheel 验证日志](/tmp/pyabacus-hse-gpu-1201/python-2406.log) · [逐项力比较](/tmp/pyabacus-hse-gpu-1201/hse-python-2407.log) · [CUDA wheels](/tmp/pyabacus-hse-gpu-1201/wheels-d3d4cbd95)

### 同一张 RTX 3090 上的 MPI × OpenMP 验收

Fisherd 作业 2418 使用一张 24 GiB RTX 3090、pyabacus `7f9cb248e`、CUDA 版 pylri 和上述纯 GPU KS 基态。先以一个 MPI 进程、一个 OpenMP 线程生成 CUDA 参考，再以两个进程、每个进程两个 OpenMP 线程运行相同输入。两进程均提供 `MPI_THREAD_MULTIPLE`，`libgomp.omp_get_max_threads()` 均返回 2。MKL 与 OpenBLAS 各使用一个线程。CUPTI 在两个进程都记录到了 Gint 的 `phi_dot_dphi_kernel` 和 DDLA 的 `gemm_template_vbatched_{nt,tn,tt}_kernel`。[作业与构建摘要](/tmp/lr-hybrid-mpi-s6xDfC/fisherd/mixed-2418.log) · [rank 0 核函数](/tmp/lr-hybrid-mpi-s6xDfC/fisherd/results-2418/kernels-rank-0.txt) · [rank 1 核函数](/tmp/lr-hybrid-mpi-s6xDfC/fisherd/results-2418/kernels-rank-1.txt)

| 两个 HSE06 根的检查 | 最大绝对差 |
| --- | ---: |
| CUDA $2\times2$ 对 CUDA $1\times1$，TDA 激发能 / 振幅（对齐每个根的符号） | $6.826\times10^{-13}$ Ry / $2.337\times10^{-12}$ |
| CUDA $2\times2$ 对 CUDA $1\times1$，基态力 / 激发力 / 总力 | $1.295\times10^{-8}$ / $1.873\times10^{-8}$ / $1.061\times10^{-8}$ eV/Å |
| CUDA $2\times2$ 对 CPU $2\times2$，激发能 / 总力 | $3.131\times10^{-14}$ Ry / $5.731\times10^{-9}$ eV/Å |
| CUDA $2\times2$ 对 ABACUS 原生解析，激发能 / 激发力 / 总力 | $6.457\times10^{-10}$ Ry / $3.211\times10^{-7}$ / $4.498\times10^{-7}$ eV/Å |
| CUDA $2\times2$ 对 18 个原生位移的中心差分，激发力 / 总力 | $1.068\times10^{-5}$ / $1.447\times10^{-5}$ eV/Å |

两个 rank 均将各自收到的能量、Z 残差、全部六个力分项及总力与串行参考逐项比较。CUDA 的 $2\times2$ 对 $1\times1$ 六个力分项最大差为 $1.505\times10^{-8}$ eV/Å，出现在跃迁密度交换项。作业另用 CPU 后端显式传入多进程通信器验证 LibRI 的分布式交换与交换力，两个 rank 分别通过 pylri 的 7 项测试。远端输入、串行参考、wheel 和日志保存在 Fisherd 的 `~/work/pyabacus-mpi-omp-Qdoe0u`。[TDA 对照](/tmp/lr-hybrid-mpi-s6xDfC/fisherd/results-2418/tda-2x2.log) · [六个力分项](/tmp/lr-hybrid-mpi-s6xDfC/fisherd/results-2418/hse-force-2x2.log) · [CPU、原生与有限差分对照](/tmp/lr-hybrid-mpi-s6xDfC/fisherd/results-2418/native-vs-python-2x2.log)

独立 LR 工作流给每个进程的 LibRI 算子传入 `COMM_SELF`，两个进程可以在一张卡上处理不同轨道响应或激发根。若应用显式以多进程通信器调用 `RIExchange(..., device="cuda", comm=group)` 分布单次收缩，当前 LibRI 会检查该通信器内每节点进程数是否超过各进程可见的 GPU 数量。Fisherd 的单卡覆盖的是前一种用法，多卡 collective 和多节点 GPU 尚待有相应资源时验证。[GPU 上下文检查](/home/fortneu/LibRI/include/RI/global/gpu/GPU_Backend.h:90)

复现 CUDA 串并对照时，在 `pyabacus-call` 目录用新的参考路径执行下列命令。将 `hse-force` 换成 `tda` 并另取一个参考文件，可单独检验激发能和振幅。

```bash
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(hse-force "$abacus_repo" "$ks_work" --device cuda --nvirt 2 --nroots 2 --libxc "$xc_lib")
ref="$(mktemp -d)/hse-force.npz"
OMP_NUM_THREADS=1 python -m lr.test.verify_mpi "${args[@]}" --write-reference "$ref"
OMP_NUM_THREADS=2 mpiexec -n 2 python -m lr.test.verify_mpi "${args[@]}" --reference "$ref"
```
