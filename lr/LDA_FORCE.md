# H₂O 的独立 LDA/TDA 解析激发态力

`lr.lda_force.force_components()` 从一次 LCAO 基态计算出发，在 Python 中解 TDA 和静态 Z 方程。它返回各根的激发能、激发能解析力 $-\partial\Omega/\partial R$ 的四项分解、基态力及总激发态力 $-\partial(E_0+\Omega)/\partial R$。基态力也在 Python 中计算，包含周期离子 Ewald 力。适用范围为实 $\Gamma$ 点、闭壳层整数占据、单重态 TDA、Slater 交换加 PZ81 相关、无 NLCC 的模守恒 UPF2 赝势和固定晶胞。默认显式构造 $N_{ov}\times N_{ov}$ 轨道响应矩阵。`--distributed` 使用矩阵向量乘。两条路径都用零初猜和完整占据–空带窗口的逆能隙预条件求解 Z 方程。[解析实现](src/lda_force.py) · [独立验收](test/verify_lda_force.py)

## 一次基态计算需要输出什么

H₂O 有 23 个 AO，4 个占据轨道。`nbands 23` 保留全部 KS 本征矢以计算轨道弛豫。`nvirt` 单独控制 TDA 活性空间。结构和基组来自 `tests/08_RI/lr_tddft_lda_s1_gamma`。单独生成 Python 输入的那次计算用了下列设置，`lr_*` 参数在这里给 Python 指定要求解的通道和根数。

```text
esolver_type    ksdft
calculation     scf
basis_type      lcao
gamma_only      1
nspin           1
dft_functional  lda
nbands          23
nvirt           19
lr_nstates      2
lr_target_spin  singlet
xc_kernel       lda
cal_force       0
out_wfc_lcao    1
out_mat_dh_vl   0
```

| 数据 | 获取方式及用途 |
| --- | --- |
| $C,\epsilon,f$、晶格、AO、UPF、FFT 网格和密度截断 | 读取 `wf_nao.txt`、`STRU`、`.orb`、`.upf`、`running_scf.log` 的网格行和 `INPUT.info`，在 Python 中重建基态密度 |
| $S,\partial S,\partial T$ | `TwoCenterIntegrator.calculate(..., True)` 给出 AO 对的值和位置梯度，分别归入 bra、ket 原子 |
| $\partial V_\mathrm{NL}$ | `build_projectors` 和 `TwoCenterIntegrator.snap(..., True)` 给出 $B_{\mu m}=\langle\mu|\beta_m\rangle$、$\partial B$ 和 UPF 的通道耦合 $D$，按投影子中心累加 $(\partial B)DB^T+BD(\partial B)^T$ |
| $\partial V_\mathrm{ion,loc}$ | AO 运动由 `cal_gint_fvl` 收缩；赝势中心运动由 `LocalIonicPotential.force` 在倒空间与密度收缩 |
| $\rho_P$、局域势投影及 AO 的力 | `GridIntegrator.density`、`local_matrix` 和 `cal_gint_fvl` 负责原生格点积分及收缩。Python 按 `block_layout` 打包每个 $\Gamma$ 密度矩阵 |
| Hartree、LDA 和离子贡献 | NumPy FFT 按 `ecutrho` 截断，Libxc C ABI 返回 $v_\mathrm{xc},f_\mathrm{xc},g_\mathrm{xc}$，离子 Ewald 力由晶格、坐标和 UPF 价电荷算出 |

在 `pyabacus-call` 根目录调用模块，入口返回能量单位 Ry、力单位 eV/Å。Libxc 必须启用三阶导数 KXC。示例使用 Libxc 5.2.3 和 ABACUS `v3.11.0-beta14`，本机原生程序路径见验收命令。[原生可选的 AO 导数输出](/home/fortneu/abacus/pyabacus-integrals/source/source_io/module_dhs/write_dh_terms.cpp:260)

```bash
cd ~/work/codelab/pyabacus-call
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
abacus_repo=~/abacus/pyabacus-integrals
xc_lib=~/soft/libxc-5.2.3-kxc/lib/libxc.so.9
.venv/bin/python -m lr.lda_force "$abacus_repo" /path/to/ks-case --libxc "$xc_lib"
```

同一基态可以由多个 MPI 进程共同计算。安装与启动器匹配的 `mpi4py` 后，在上述环境中运行

```bash
mpiexec -n 2 .venv/bin/python -m lr.lda_force "$abacus_repo" /path/to/ks-case --libxc "$xc_lib"
```

默认任务并行模式下，各 rank 分担完整占据–空轨道空间的响应矩阵列，再按激发根分担 Z 方程与力。根进程计算两中心导数、Ewald 力和基态总力，并对 TDA 矩阵对角化。库接口 `force_components(..., comm=comm)` 要求所选通信器中的所有 rank 共同调用，返回顺序一致的全部根；命令行只由根进程打印最终结果。每个 rank 保存完整的 FFT 网格、AO 导数与稠密响应矩阵，后者每进程的内存仍随 $N_{ov}^2$ 增长。

使用 `--distributed` 时，双中心导数按 AO 行列分块计算。TDA 和 Z 使用集体算子乘法，局部导数与本地密度收缩后归约原子力。[两种 MPI 模式](../README.md#分布式网格ri-和-ao-矩阵)

在 H₂O 的 $4\times19$ 跃迁、两个激发根算例中，2 个 rank 实际分别处理 38、38 个响应列和各一个根；3 个 rank 分别处理 26、25、25 列和 1、1、0 个根。两种进程数的激发能和激发态总力与原串行结果逐元素相同。另在由 3 个进程中的后 2 个创建的子通信器上复算，得到相同总力。

CPU 上可以同时使用 MPI 与 OpenMP。下面的两个 rank 每个占两核，原生 Gint 在 rank 内并行，BLAS 固定为单线程。调度器分配的 CPU 数应覆盖 rank 数乘每个 rank 的线程数。

```bash
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -n 2 .venv/bin/python -m lr.lda_force "$abacus_repo" /path/to/ks-case --libxc "$xc_lib"
```

在本机 Intel MPI 和启用 OpenMP 的 oneMKL wheel 上，另设 `I_MPI_PIN_DOMAIN=omp` 为各 rank 分配线程所需的核。对相同水分子，$1\times2$、$2\times2$、$2\times4$（rank × 线程）的总力与 $1\times1$ 的最大绝对差分别为 $1.87\times10^{-13}$、$1.51\times10^{-13}$、$1.07\times10^{-13}$ eV/Å。对每个 rank 的原生 `vl`、`rho`、`fvl` 并行区作运行时追踪，均观察到指定数量的线程。独立 RPA 和 LDA TDA 两根的能量在这些配置中与 $1\times1$ 的最大差为 $7.78\times10^{-16}$ Ry。

## 局域赝势为何不需要导出矩阵

令 $v_s(G)$ 为元素 $s$ 的原子局域赝势形状因子，含晶胞体积归一化，单位 Ry。固定晶胞时
$$
V_I(\mathbf G)=v_{s_I}(|\mathbf G|)e^{-i\mathbf G\cdot\mathbf R_I},
\qquad
F^{\rm explicit}_{I\alpha}
=-\Omega\sum_{\mathbf G}G_\alpha\,\operatorname{Im}\big[\rho_P(\mathbf G)^*V_I(\mathbf G)\big].
$$
这里 $\rho_P(\mathbf G)$ 是 `fftn(grid.density(P))/Ngrid`。传入实际 AO 密度矩阵的格点密度即可，响应密度可以取负；$\mathbf G=0$ 只贡献格点势。`LocalIonicPotential` 调用原生 `vloc_of_g` 生成每种元素的径向表，用 NumPy 完成相位和 FFT。固定 $P$ 时，完整局域力还包含 $\mathcal F(V_\mathrm{ion},P)$，它由原生 `fvl` 计算两个 AO 中心的运动。对有向跃迁矩阵，局域算符使用对称部分。此处两次收缩均已消去 AO 指标；要保留 DFPT 的 AO 矩阵指标，则可以用 `dvlocal` 组装基函数项，用 `vl` 积分单原子的导数势场。[格点和 Fourier 接口](/home/fortneu/abacus/pyabacus-integrals/python/pyabacus/README.md#local-ionic-pseudopotential) · [ABACUS 局域赝势径向变换](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_pw/module_pwdft/vl_pw.cpp) · [倒空间显式力](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_pw/module_pwdft/force_pw.cpp) · [保留 AO 指标的组装](https://github.com/deepmodeling/abacus-develop/blob/develop/source/source_lcao/module_operator_lcao/veff_dh.cpp)

用 H₂O 的一个带正负元素的稠密对称密度矩阵，逐原子对照旧的 `dvlk1*_ia*_nao.txt` 收缩结果。力的最大分量为 54.91 Ry/bohr，直接算法的最大偏差为 $6.85\times10^{-8}$ Ry/bohr。逐一用 `ions.derivative_field(I, axis)` 配合 `local_matrix` 和 `dvlocal` 重建 9 个 $23\times23$ 的 AO 导数矩阵，最大逐元差为 $5.09\times10^{-9}$ Ry/Bohr。常规运行和新的 19 点验收均关闭该输出。[完整 AO 矩阵示例](../dfpt/src/local_ionic_dh.py)

## 单重态的因子与 Z 方程

以下均为实轨道，轨道能和势采用 Ry。用 $O=\operatorname{diag}(2,\ldots,2,0,\ldots,0)$ 表示占据数矩阵。对于任意 MO 矩阵 $P$，$D_P=CPC^T$ 为 AO 密度矩阵，$\rho_P(\mathbf r)=\sum_{\mu\nu}(D_P)_{\mu\nu}\phi_\mu(\mathbf r)\phi_\nu(\mathbf r)$。$M[v]=C^T\langle\phi|v|\phi\rangle C$ 表示将格点势投影到 MO。Libxc 返回的导数以 Hartree 为单位。记

$$
K[\rho]=V_H[\rho]+2 f_\mathrm{xc}\rho,\qquad
V_H(\mathbf G)=\frac{8\pi}{G^2}\rho(\mathbf G)\quad (0<G^2\le E_\mathrm{cut,\rho}).
$$

$G=0$ 分量取零。设 $J_{ia,jb}=M[K[\psi_j\psi_b]]_{ia}$，$\Delta_{ia}=\epsilon_a-\epsilon_i$。TDA 在选定窗口内对角化 $A=\mathrm{diag}(\Delta)+2J$。对归一化本征矢 $X$，先将活性空间外的 $X_{ia}$ 填零，再构造

$$
T=\begin{pmatrix}-XX^T&0\\0&X^TX\end{pmatrix},\qquad
D=\frac12\begin{pmatrix}0&X\\X^T&0\end{pmatrix},\qquad
B_X=4K[\rho_D],\quad B_3=4g_\mathrm{xc}\rho_D^2 .
$$

$T$ 记录激发态与基态的未弛豫密度差。$D$ 的两个等价非对角块各取一半，使 $\rho_D=\sum X_{ia}\psi_i\psi_a$。$B_X$ 中的 4 来自单重态因子 2 以及二次跃迁密度项的变分因子 2。$B_3$ 来自 $f_\mathrm{xc}$ 对基态密度的变分，并已从 Hartree 转为 Ry。

对轨道变分 $C\to C(I+U)$，用如下矩阵计算拉格朗日量对 $U$ 的梯度

$$
G(P) = 2\left[\epsilon P + M[K[\rho_P]+B_3]O + M[B_X]D\right].
$$

在基态 $F_{ia}=0$ 的约束下，以 $U_{ia}=-U_{ai}$ 为独立旋转参数。全虚轨道窗口中取 $P=T$，解

$$
\left[\mathrm{diag}(\Delta)+4J\right]z = [G(P)-G(P)^T]_{ov},\qquad
P_\mathrm{rel}=P+\frac12\begin{pmatrix}0&z\\z^T&0\end{pmatrix}.
$$

这里的系数 4 源于闭壳层基态密度对占据—空轨道旋转的响应。截断 TDA 窗口时，保留的空轨道 $a$ 与排除的空轨道 $r$ 之间的旋转也会改变该根。先令 $P_{ar}=P_{ra}=[G(T)-G(T)^T]_{ar}/[2(\epsilon_r-\epsilon_a)]$，再以更新后的 $P$ 计算 Z 方程右端。Z 始终在全部已保存的占据—空轨道对上求解。截断窗口切开简并态时，当前入口报错。验收检查全部 MO 旋转的驻值残差 $\max|G(P_\mathrm{rel})-G(P_\mathrm{rel})^T|$。[原生 Z 左端](/home/fortneu/abacus/pyabacus-integrals/source/source_lcao/module_lr/hamilt_zeq_l.h:52) · [原生截断窗口响应](/home/fortneu/abacus/pyabacus-integrals/source/source_lcao/module_lr/window_response.cpp:75)

## 由弛豫密度得到力

记 $\mathcal F(v,D_P)$ 为 `cal_gint_fvl` 给出的固定势 $v$ 和固定 AO 密度矩阵 $D_P$ 时，两个 AO 随中心移动产生的力。令 $V_0=V_H[\rho_O]+2v_\mathrm{xc}$，$h=T_\mathrm{kin}+V_\mathrm{ion,loc}+V_\mathrm{NL}$，$G=G(P_\mathrm{rel})$，$W=C(G+G^T)C^T/4$。单个原子坐标对激发能的力分解如下。冒号表示 AO 双指标收缩。[原生闭壳力的四项组装](/home/fortneu/abacus/pyabacus-integrals/source/source_lcao/module_lr/lr_grad_cs.cpp:177)

| 原生分项 | Python 表达式 |
| --- | --- |
| `HXC DMTRANS` | $\mathcal F(B_X,D_D)$ |
| `GXC DMTRANS` | $\mathcal F(B_3,D_O)$ |
| `H_GS-(T+Z)` | $-D_{P_\mathrm{rel}}:\partial h+\mathcal F(V_0,D_{P_\mathrm{rel}})+\mathcal F(K[\rho_{P_\mathrm{rel}}],D_O)$ |
| `OVERLAP-EDM` | $W:\partial S$，来自 $C^TSC=I$ 对原子坐标的导数 |

四项之和是 $F_\Omega$。基态力为 $F_0=F_\mathrm{Ewald}-D_O:\partial h+\mathcal F(V_0,D_O)+(C\epsilon OC^T):\partial S$。程序返回 $F_\mathrm{excited}=F_0+F_\Omega$，保留离散格点产生的净力，以便与固定 FFT 网格的总能中心差分直接比较。ABACUS 日志中 `Ground State FORCE` 给出对应的原始基态力。`GROUND-STATE FORCE` 已扣除净漂移。

## 验收与复跑

算例采用 28 Bohr 立方盒、`ecutwfc 20` Ry、`ecutrho 80` Ry、$80^3$ 电荷网格和 `scf_thr 1e-12`。两根的主跃迁分别为 $4\to5$、$3\to5$。验证器对中心几何求原生解析力。另外在三个原子、三个方向上各做 $\pm0.001$ Bohr 的独立 SCF+TDA，只取能量。逐点验证位移大小和方向，并用占比超过 90% 的主跃迁标记跟踪根。总力差分直接采用两端独立得到的 $E_0(R\pm h)+\Omega_s(R\pm h)$。

```bash
cd ~/work/codelab/pyabacus-call
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
abacus_repo=~/abacus/pyabacus-integrals
abacus_bin=/tmp/pyabacus-eph-integrals/main-native/abacus_basic_para
xc_lib=~/soft/libxc-5.2.3-kxc/lib/libxc.so.9
work=$(mktemp -d)
.venv/bin/python -m lr.test.verify_lda_force "$abacus_repo" "$work/water" \
  --abacus "$abacus_bin" --libxc "$xc_lib" --jobs 3
```

`--reuse` 可以重新检查现成的 19 个计算。中心参考计算额外启用 `esolver_type ks-lr`、`cal_force 1`、`test_force 1` 以输出两根的力分项，`out_mat_dh_t 1 15`、`out_mat_dh_vnl 1 15` 用于逐矩阵交叉验证双中心导数。`--nvirt 2` 用同一套基态轨道验证截断至原 $4\times2$ 活性空间的响应。

以 $4\times19$ 全窗口、前两根及它们的全部 18 个笛卡尔分量为样本，结果如下。

| 检查 | 最大绝对误差 |
| --- | ---: |
| TDA 根 $0.606135618,0.740430277$ Ry 对原生能量 | $3.45\times10^{-9}$ Ry |
| Z 轨道驻值残差 | $6.67\times10^{-15}$ Ry |
| `HXC DMTRANS` / `GXC DMTRANS` | $2.47\times10^{-8}$ / $4.27\times10^{-9}$ eV/Å |
| `H_GS-(T+Z)` / `OVERLAP-EDM` | $1.53\times10^{-6}$ / $1.68\times10^{-6}$ eV/Å |
| $F_\Omega$ / $F_0+F_\Omega$ 对原生解析力 | $5.18\times10^{-7}$ / $6.00\times10^{-7}$ eV/Å |
| $F_\Omega$ / $F_0+F_\Omega$ 对同根中心差分 | $1.16\times10^{-4}$ / $1.13\times10^{-4}$ eV/Å |

另用 $4\times2$ 截断窗口重新生成全部 19 个计算。前两根为 0.61096134、0.74777141 Ry，最大 Z 驻值残差为 $7.67\times10^{-15}$ Ry。$F_\Omega$ 和 $F_0+F_\Omega$ 对原生解析力的最大误差分别为 $4.77\times10^{-7}$、$6.02\times10^{-7}$ eV/Å，对同根能量差分分别为 $9.40\times10^{-5}$、$1.01\times10^{-4}$ eV/Å。
