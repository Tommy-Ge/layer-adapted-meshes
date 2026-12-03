# layer-adapted-meshes（中文说明）

模型问题：$-\varepsilon u'' + b(x)u' + c(x)u = f$，$u(0)=u(1)=0$，$b\ge\beta>0$。ε 很小时，解在 x = 1 附近有宽度 O(ε) 的指数型边界层。

我对比了五种网格：均匀网格、Shishkin、Bakhvalov–Shishkin、Bakhvalov，以及用 de Boor 等分布算法、按弧长 monitor 迭代生成的自适应网格。差分格式用迎风和中心差分两种。误差按 Farrell 等人的 ε-一致标准来量：

$$E^N=\max_{\varepsilon=2^{-2},\dots,2^{-30}}\max_i|u(x_i)-U_i^N|,\qquad p^N=\log_2(E^N/E^{2N}).$$

N 最大取到 65 536，ε 最小到 2⁻³⁰。全部实验在笔记本 CPU 上约 5 秒跑完。

## 结论

| 要验证的结论 | 结果 |
|---|---|
| 均匀网格在 ε 很小时失效 | ✅ 迎风格式下，N 从 64 到 65 536，E^N 始终约为 0.34，p^N = 0。最坏情形总出现在 ε ≈ 1/(2N)。中心差分会振荡，E^N 可达 10⁵ |
| Shishkin 网格达到几乎一阶、与 ε 无关的一致收敛 | ✅ p^N 从 0.81 缓慢升到 0.91。若按 N⁻¹ln N 计算收敛阶，结果是 **1.00 ± 0.01** |
| Bakhvalov 网格更好（O(N⁻¹)，没有 ln N 因子） | ✅ σ ≥ 1.5 时 p^N = 1.00。σ = 2、N = 65 536 时误差是 Shishkin 的 1/2.8。⚠️ σ = 1 且 b ≡ β（P1）时处于临界情形，测试范围内表现和 Shishkin 一样，也是 N⁻¹ln N |
| 中心差分（σ = 2）在 Shishkin 网格上为 O(N⁻²ln²N)，在 Bakhvalov 网格上为 O(N⁻²) | ✅ 相对 N⁻¹ln N 的阶为 2.00；Bakhvalov 上 p^N = 2.00 |
| 不用 ε、β 的后验自适应网格（弧长等分布）也是 ε-一致的 | ✅ 网格自动长成 Bakhvalov 型分级（图 6），误差约为 N⁻¹ln N |

和“教科书一句话结论”不完全一致的地方，如实记录如下：

1. **“Bakhvalov 更好”依赖参数 σ。** σ = 1、且层的陡度恰好等于 β 时，Bakhvalov 网格在 N ≤ 65 536 范围内的误差反而大于 Shishkin。把 σ 调到 1.5 以上，立刻得到干净的 N⁻¹。
2. **Bakhvalov–Shishkin 网格需要 ε ≲ 1/N。** 它最后一个层内步长约为 σε ln 3/β，与 N 无关。当 ε 不太小（例如 ε = 2⁻⁶、N = 16 384）时，误差会停滞。只在 ε ≤ 1/N 范围内取最大值，就能恢复理论阶。
3. **均匀网格在 ε ≪ h 时节点误差反而很小**，因为整个层落在最后一个网格单元里。失效集中在 ε ≈ h 附近，所以 ε-一致性的判断必须对 ε 取 max。
4. **de Boor 等分布迭代需要阻尼**，否则在 P2 上会陷入 2-周期，达不到停止准则。

## 与 Hill & Madden 工作的联系

Bakhvalov 网格本质上是在对先验 monitor $\max\{1, K\varepsilon^{-1}e^{-\beta(1-x)/(\sigma\varepsilon)}\}$ 做等分布。实验 E5 只用离散解 U^N 的弧长做 monitor，就几乎还原了同样的网格分级。这正是 R. Hill & N. Madden《Generating layer-adapted meshes using mesh partial differential equations》（NMTMA 14(3), 2021）里 mesh PDE / 等分布思想的一维版本。他们的方法可以推广到二维非张量积网格。

图和完整表格见英文 [README.md](README.md) 与 [`results/tables.md`](results/tables.md)。复现命令：`make setup && make all`。
