# 有限 $q$ 的单重态 LR-TDA 与激子特征标

用一次 ABACUS LCAO 基态计算不同总动量 $q$ 的电子–空穴激发。输入是闭壳层、整数占据、有带隙的标量基态。当前实现共振 TDA 块，提供 RPA（Hartree）、LDA（Slater/PZ）、PBE、HF 和 HSE 核。输出为激发能、复振幅和本征对残差。stateid 可以直接读取同次求解的数组，分析 $q$ 的小群和指定根子空间的特征标。[求解器](src/finite_q.py) · [内存适配](src/stateid_adapter.py)

## 运行

基态用 `basis_type lcao`、`nspin 1`、`symmetry -1`、`out_wfc_lcao 1`，并用 `nbands` 留出空带。算例目录包含 `INPUT`、`STRU`、`KPT`、`OUT.<suffix>`，以及输入中指向的轨道和赝势。$q$ 用原胞倒格分数坐标，每个 $k$ 必须能在已有全网格中找到等权重的 $[k+q]$。同一份基态可以重复用于满足这个条件的多个 $q$。LDA、PBE 和 HSE 的局域 XC 核使用价电子密度，目前要求 UPF2 的 `core_correction` 为假。[基态读取与原胞轨道](src/periodic_orbitals.py)

下面以岩盐 LiF 的 $4\times4\times4$ 网格为例。轨道和赝势目录采用 SG15 和 Orb-v2 的布局，可以把前两条路径改为本机的位置。只运行谱时，Python 环境需要本项目所用的 pyabacus、NumPy、SciPy，以及对应核使用的 Libxc 或 pylri。计算特征标时再安装带有限 $q$ 支持的 stateid，本次验证使用提交 `f04ff36`。[LiF 输入](examples/lif/INPUT) · [原胞和轨道文件名](examples/lif/STRU) · [k 网格](examples/lif/KPT)

```bash
pp="$HOME/work/pp_orbs/SG15_ONCV_v1.0_upf"
orb="$HOME/work/pp_orbs/Orb-v2"
work=build/lif-q
mkdir -p "$work"
cp lr/examples/lif/{INPUT,STRU,KPT} "$work/"
printf 'pseudo_dir %s\norbital_dir %s\n' "$pp" "$orb" >> "$work/INPUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$work" && abacus > scf.log)

.venv/bin/python -m pip install -e '../stateid[symmetry]'
.venv/bin/python -m lr.finite_q "$work" --q 1/4 0 1/4 --nocc 3 --nvirt 4 --nroots 4 \
    --groups 1,2 3 --stateid "$work/delta.json" --output "$work/delta.npz"
mpiexec -n 2 .venv/bin/python -m lr.finite_q "$work" --q 1/2 0 1/2 --nocc 3 --nvirt 4 --nroots 5 \
    --groups 1,2 --stateid "$work/x.json"
```

Python 中可以直接取得结果。下面两次求解共享基态的轨道、AO 重叠矩阵和格点采样，在匹配的杂化基态上也复用 LibRI 交换积分。MPI 下所有 rank 以相同顺序求解，特征标可以只在 rank 0 上计算。

```python
from lr.finite_q import FiniteQTDA, PeriodicOrbitals

ground = PeriodicOrbitals("build/lif-q")
for q in ([0.25, 0, 0.25], [0.5, 0, 0.5]):
    roots = FiniteQTDA(ground, q, kernel="pbe", nocc=3, nvirt=4).solve(nroots=4)
    if ground.comm.rank == 0:
        report = roots.analyze([[1, 2]])
        print(roots.energies_ry[:2], report["little_co_group"])
        for op in report["subspaces"][0]["operations"]:
            print(op["rotation_fractional"], op["translation_fractional"], op["character"])
```

- `roots.amplitudes` 的四个轴依次是根、空穴 $k$、占据带 $i$、空带 $a$。`roots.to_stateid()` 将 `X`、$C(k)$ 和 $S(k)$ 的内存数组、实球谐 AO 标签、晶胞、能量及 $k\to[k+q]$ 索引放进 `TDAData`。可选的 NPZ 和 JSON 分别保存谱和分析报告。
- `nocc` 从 HOMO 向下取，`nvirt` 从 LUMO 向上取。纯 KS 输入默认使用所有已保存的带。读取已有 `ks-lr` 输入时沿用其带窗口。各 $k$ 的占据端和空带端使用带的全局序号。
- `analyze([[1,2],[3]])` 中根从 1 开始计数。省略分组时按相邻能量差 $10^{-4}$ eV 分组。所选带窗口、网格和根子空间须在小群操作下闭合。若最后一根切断多重态，增加 `nroots` 或指定前面完整的根组。默认报告激发算符的特征标，可传 `scope="total_state"` 包含基态行列式的相位。报告保留 Seitz 平移及复特征标。`little_co_group` 是相应旋转点群的 Hermann–Mauguin 符号。

## 固定 $q$ 扇区中的矩阵作用

令 $K=[k+q]$，$w_k$ 的和为 1。$\psi_{nk}=\sum_\mu\chi_{\mu k}C_{\mu n}(k)$ 采用 ABACUS 的 $e^{+2\pi i k\cdot R}$ 原胞 Bloch 相位。`X` 存在带 $\sqrt{w_k}$ 的正交跃迁坐标中，满足 $\sum_{kia}|X_{kia}|^2=1$。在一次矩阵向量乘中先构造有向跃迁密度

$$
t_{kia}(r)=\psi_{ik}^*(r)\psi_{aK}(r),\qquad
d_q(r)=\sum_{kia}\sqrt{w_k}\,t_{kia}(r)X_{kia}.
$$

把 $d_q=e^{i q_{\rm cart}\cdot r}\tilde d_q$ 的周期部分作 FFT。Hartree 在 Ry 中的乘子是 $8\pi/|G+q_{\rm cart}|^2$，使用基态电荷截断，只在总波矢为零时置零。非零 $q$ 的 $G=0$ 项参与计算。单重态的 Hartree 响应另乘 2。PBE/HSE 中对响应密度求梯度和对响应通量求散度都用 $i(G+q_{\rm cart})$，基态密度梯度用 $iG$。[FFT 与 Bloch 相位](../bloch.py) · [Libxc 导数](../xc/libxc.py)

记单重态局域响应势为 $v_q[d]$。它包含上述 Hartree 项和选定泛函的绝热 XC 响应，本地密度核以 Hartree 给出时，LDA 项为 $4f_{\rm xc}(r)d_q(r)$。最终作用是

$$
(AX)_{kia}=(\epsilon_{aK}-\epsilon_{ik})X_{kia}+
\sqrt{w_k}\int_{\Omega}t_{kia}^*(r)v_q[d_q](r)\,dr
+\alpha(K_{\rm x}X)_{kia}.
$$

最后一项用于 HF/HSE。pyabacus 和 pylri 的实数 Γ 点交换入口作用在电子网格对应的 Born–von Kármán 超胞。把两端轨道以 $e^{2\pi i k\cdot R}/\sqrt{N_k}$ 折到超胞，构造有向的 $P=\sum_k C_{ok}^*X_k C_{vK}^T$，分别收缩实部和虚部，把同一复交换矩阵投影回 $(k,K)$。LibRI 返回的作用已含交换负号和 Ry 换算，外层乘一次杂化比例。该实现要求均匀、含 Γ 的完整直积电子网格。超胞有 $N_k N_{\rm atom}$ 个原子，AO 矩阵的每条边是 $N_k N_{\rm AO}$，这是密集 k 网格上杂化计算的主要成本。RPA/LDA/PBE 的格点作用始终在原胞中进行。[超胞交换](src/periodic_exchange.py)

MPI 将原胞实空间格点沿 $x$ 分片，FFT 转置到倒空间的 $y$ 分片。各 rank 累加本地格点投影。交换的 RI 几何按第一原子分片，超胞 AO 矩阵按二维块循环分布。KS 系数、$S(k)$、跃迁向量和求出的根在各 rank 保留一份。中小型局域核问题分批施加势，并用矩阵乘法投影得到稠密 TDA 矩阵。更大的问题按需计算矩阵向量乘。两种途径都只在本地保存格点轨道，其规模为 $N_k N_{\rm grid,local}N_{\rm bands}$。部分谱的 LOBPCG 使用 $k\to[k+q]$ 的跃迁能隙预条件，并按同一对动量构造初猜。[并行 FFT](src/domain.py) · [初猜及求解器选择](../README.md#响应方程的求解器与初猜)

## LiF 的小群和激子特征标

同一岩盐原胞和 $4^3$ 体网格，PBE，取最高三条价带和最低四条导带，共 768 个跃迁。对前两根组成的二维子空间取表示矩阵的迹。原点取 Li，$C_4$ 和 $C_2$ 均绕 Γ–X 轴，$i$ 表示以原点为中心的反演。表中能量为该双重态的单根激发能。

| 原胞倒格坐标 $q$ | 小余群 | 操作代表数 | 激发能 (eV) | $\chi(E)$ | $\chi(C_4)$ | $\chi(C_2)$ | $\chi(i)$ | 表示 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| $(1/4,0,1/4)$，Γ–X 中点 | $C_{4v}$（4mm） | 8 | 9.583053 | 2 | 0 | −2 | 不属于小群 | $E$ |
| $(1/2,0,1/2)$，X | $D_{4h}$（4/mmm） | 16 | 10.076492 | 2 | 0 | −2 | −2 | $E_u$ |

这两个双重态的逐操作特征标等于横向极矢量的迹 $\operatorname{tr}R-\hat q^T R\hat q$，$R$ 是笛卡尔旋转，最大差分别为 $1.55\times10^{-9}$ 和 $1.09\times10^{-9}$。Γ–X 中点和反向动量前八根的最大能差为 $3.5\times10^{-13}$ Ry。实空间原胞平移 $L$ 在激发算符上给出 $e^{-2\pi i q\cdot L}$，例如沿第一原胞基矢平移在两个中点分别给出 $-i$ 和 $+i$。

在此体网格上，中点第三根为 10.482654 eV，四个镜面的特征标均为 $-1$，属于 $A_2$。另用 Γ–X 轴上的四点网格试算，同一动量下的第三根是 $A_1$（10.785138 eV）。

体网格的第 6 至第 9 条 KS 带在部分 $k$ 点发生简并，只取最低一条导带会触发 stateid 的轨道闭合检查。算例保存九条带并保留完整的四条导带。作为独立检查，在已有 ABACUS 的 $2^3$ 网格 LiF 基态上采用其五占据带、一空带窗口，$q=0$ 的最低六根与原生 PBE-TDA 最大差为 $5.16\times10^{-10}$ Ry。

## 超胞折叠验证

独立参考是在 H₂ 三倍超胞运行原生 ABACUS v3.11.0-beta14 的 Γ 点 KS-LR/LAPACK。原胞每个 $q$ 有三个跃迁，$q=0,\pm1/3$ 的九根合起来覆盖超胞完整跃迁空间。令 $W_q=U_o^*\otimes U_v$，轨道重叠 $U$ 在两次独立 SCF 的规范间变换。除全部本征值外，还逐元素比较每个 $q$ 扇区的矩阵及 $A_{\rm sc}W_q-W_q A_q$，后者也检验扇区间的泄漏。[可重跑的折叠验证](test/verify_finite_q.py)

| 核 | $\max\lvert A_q-W_q^\dagger A_{\rm sc}W_q\rvert$ (Ry) | 九个激发能的最大差 (Ry) |
|---|---:|---:|
| RPA | $1.52\times10^{-8}$ | $4.79\times10^{-10}$ |
| LDA | $9.93\times10^{-9}$ | $4.81\times10^{-10}$ |
| PBE | $9.88\times10^{-9}$ | $7.46\times10^{-10}$ |
| HF | $1.99\times10^{-8}$ | $4.06\times10^{-9}$ |
| HSE | $1.12\times10^{-8}$ | $1.05\times10^{-9}$ |

```bash
.venv/bin/python -m lr.test.verify_finite_q --work build/h2-lr-fold \
    --abacus /path/to/abacus --pp-orb /path/to/abacus-develop/tests/PP_ORB
OMP_NUM_THREADS=2 mpiexec -n 2 .venv/bin/python -m lr.test.verify_finite_q --work build/h2-lr-fold --reuse
```

两进程、每进程两线程的五种核通过相同对照。另一项解析平面波回归检验非零 $q$ 的 Coulomb 首项、跨区折回和独立轨道相位。内存接口的回归对占据/空轨道和二维简并根同时施加复数规范变换，并逐操作核对特征标。[相位与内存接口回归](test/test_finite_q.py)
