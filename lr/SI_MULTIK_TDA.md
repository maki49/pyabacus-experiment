# Si 原胞多 $k$ 点 LR-TDA 与分布式 Gint

在 CPU 上用同一个 Si 原胞分别跑了原生 ABACUS 和外部 Python LR-TDA。使用 LDA 基态、单重态 RPA 响应核、$q=0$。三个等权电子波矢是 $\Gamma$ 和 $\pm(0.19,0.08,0.12)$，坐标以倒格矢为单位。每个 $k$ 有 4 条占据带和 2 条空带，共 24 个跃迁。两个 Si 各有 13 个 AO，电荷格点为 $24^3$，AO 分布块宽为 2。关闭对称性和力计算。这个小窗口用于验证实现。

## rank 实际持有的矩阵

原生对照在复数 LR 算子的两次 `cal_gint_vl` 返回时读取每个 rank 的 `HContainer`。选取 $+(0.19,0.08,0.12)$ 上第一条占据带到第一条空带的单位试探向量，同时记录实部和虚部的格点势。把同一份势交给 pyabacus 的 `local_blocks`，在每个 rank 上按原子对、平移 $R$、原子内 AO 行列逐元素核对。这个比较在任何跨 rank 的矩阵求和之前进行。[原生取样代码](test/si_multik_probe.h) · [比较脚本](test/si_multik_tda.py)

| MPI × OpenMP | 原生 AO 进程网格 | 每个 rank 的实部元素数（虚部相同） | $h(R)$ 实部最大误差（Ry） | $h(R)$ 虚部最大误差（Ry） |
|---|---|---|---:|---:|
| 1 × 1 | 1 × 1 | 41,574 | $6.94\times10^{-18}$ | $1.39\times10^{-17}$ |
| 2 × 2 | 1 × 2 | 22,386 / 19,188 | $3.47\times10^{-17}$ | $6.25\times10^{-17}$ |
| 4 × 2 | 2 × 2 | 12,054 / 10,332 / 10,332 / 8,856 | $2.09\times10^{-17}$ | $5.56\times10^{-17}$ |

三组测试逐 rank 的缺失项、多余项均为零，包含结构中的零元素。全体系共有 246 个 $(I,J,R)$ 块，涉及 93 个不同的 $R$。四进程测试中，原生 $h(R)$ 虚部的最大绝对值为 $0.03582$ Ry。

**AO 元素按二维块循环分配。** 若全局 AO 下标从零开始，元素 $(\mu,\nu)$ 的进程坐标为 $(\lfloor\mu/b\rfloor\bmod P_r,\lfloor\nu/b\rfloor\bmod P_c)$，$b$ 是块宽。rank 按行优先编号，同一 AO 对在各个 $R$ 的元素归同一个 rank。外部 LR 的 `GridDomain.integrator` 现在按原生未交换行列的规则选最近的因子对，$P_r\le P_c$。与某个原生描述符互操作时，还须传相同的 `block_size`。直接使用 `DistributedGridIntegrator` 可显式指定 `process_grid` 和块宽。[外部调用端](src/domain.py) · [原生进程网格选择](/home/fortneu/abacus/pyabacus-integrals/source/source_base/parallel_blkcyc.cpp:114)

**格点分布可独立选择。** 本测试中 Python FFT 的实空间沿 $x$ 分片，原生参考沿 $z$ 分片，两者给出相同的 AO 所有权和矩阵值。传入 `density_from_blocks` 与取回 `local_blocks` 的都是当前 rank 的 AO 片段，AO 与格点之间的通信封装在积分器内。调用者仍需按本 rank 的格点范围提供势或使用返回的密度。[分布式积分接口](/home/fortneu/abacus/pyabacus-integrals/python/pyabacus/src/pyabacus/ModuleGint/_distributed.py)

## 从 KS 轨道独立复算

Python 读取原生基态的轨道系数和能量，自行构造 24 个试探列。对跃迁 $(k,i\to a)$ 构造 $D_{\mu\nu}(R)=w_k e^{2\pi i k\cdot R} C_{\mu i}(k)^* C_{\nu a}(k)$，分别对实部、虚部调用 `density_from_blocks`。在分布式 FFT 上施加单重态 Hartree 核 $16\pi/G^2$（Ry，$G=0$ 分量取零，截断为 80 Ry）。所得势的两个分量分别经 `local_blocks` 返回，再按 $H(k')=\sum_R e^{2\pi i k'\cdot R}h(R)$ 在本地 AO 片段上折叠。投影 $C_{a'}^\dagger H(k')C_{i'}$ 后只对 MO 结果求和，加上 KS 能隙得到完整复数 TDA 矩阵。原生的密度、势、$h(R)$ 和 TDA 矩阵只作比较参考。

- 三种并行配置中，完整 $24\times24$ 矩阵的最大逐元误差小于 $8.09\times10^{-10}$ Ry。Python 矩阵的虚部最大为 $0.04862$ Ry，厄米性误差小于 $9\times10^{-17}$ Ry。
- 对原生双精度矩阵对角化所得的全部 24 个根，Python 最大偏差小于 $7.20\times10^{-10}$ Ry。三个并行配置之间最大谱差为 $1.34\times10^{-15}$ Ry 以内。前三根为 0.1698520062、0.1750433266、0.1880670454 Ry。
- 从原生基态输出的 $S(R)$ 独立折叠，和原生 $S(k)$ 的最大误差为 $7.33\times10^{-15}$。把 Bloch 相位符号反过来，误差增至 2.086。$H(R)$ 折叠到 $H(k)$ 的最大误差为 $2.63\times10^{-9}$ Ry。
- 原生标准光谱文件按有限位数打印。四进程诊断版和未插桩原版的 24 个打印激发能完全一致。上述亚纳 Ry 对照使用相同运行的高精度原生矩阵，Python 端读取标准文本 KS 波函数和能量。

验证范围是 CPU、单个 $k$ 点池、实 AO 及 $q=0$ 的多 $k$ 单重态 RPA。测试对完整小矩阵做对角化，仅 AO 的 $h(R)$ 和 FFT 工作数据按 rank 分布。有限扰动波矢、不同权重、杂化核及 GPU 多 $k$ 响应需要单独验证。

## 复现

使用构建时开启 MPI、LCAO、LR、ScaLAPACK 且具有 `compile_commands.json` 的 Ninja 构建目录，以及匹配的 MPI 启动器和安装了 pyabacus 的 Python 环境。本次原生可执行文件版本为 `v3.11.0-beta14`，报告的构建提交为 `d3d4cbd95`，pyabacus 的分布接口对应 `feat/pyabacus-integrals` 的 `0e4cec644`。以下命令重新使用构建目录中已有的目标与编译链接参数，将两处原生输出加到临时可执行文件中。[参考程序生成脚本](test/si_multik_reference.py)

```bash
cd ~/work/codelab/pyabacus-call
repo=~/abacus/pyabacus-integrals
build=/tmp/pyabacus-eph-integrals/main-native
work=$(mktemp -d)
.venv/bin/python -m lr.test.si_multik_reference "$repo" "$build" "$work"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 1 2 4; do
    case_dir="$work/mpi$n"
    mkdir "$case_dir"
    cp "$work/case/"{INPUT,KPT,STRU} "$case_dir/"
    if [ "$n" -eq 1 ]; then export OMP_NUM_THREADS=1; else export OMP_NUM_THREADS=2; fi
    (cd "$case_dir" && mpiexec -n "$n" "$work/probe/abacus-si-probe" > native.log) || exit 1
    mpiexec -n "$n" .venv/bin/python -m mpi4py -m lr.test.si_multik_tda "$repo" "$case_dir" > "$work/result-$n.json" || exit 1
done
```
