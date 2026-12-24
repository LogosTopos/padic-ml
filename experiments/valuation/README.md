# 赋值、联合更新与 3 进模型

如果读出权重含有因子 $3^s$，其输入方向的第 $j$ 位最早只能在输出的第 $j+s$ 位显现。提前固定这个方向会在证据出现前排除可能的解。本分支从这个观察出发，研究哪些参数应同时更新、哪些应该等待，以及如何避免枚举所有数字组合。

**目前最有用的结论**是，允许尚不可观测的参数保持自由，再按当前残差决定新方向，能显著改善低位降秩的回归。对初始满秩的目标，统一和延迟两种调度在小实验中完全相同。这里的快速更新利用了模型的代数结构。导出接口仍保留上游的 SGD 和 Adam，所有新代码都在本目录。

## 结果导航

| 需要验证的问题 | 主要结果 | 推导与复现 |
|---|---|---|
| 原型的 99.2% 是否来自选位顺序 | 新种子下，随机选不同子节点时 44.1% 到 65.7%，优先保留未激活单元时 44.1% 到 99.4% | [独立审计](audit.md) · [小规模枚举对照](oracle/README.md) |
| 平方网络能否去掉枚举 | 更新已激活行，再对新残差做对称消元。放开固定锚后，两批各 1,000 个函数全恢复 | [联合更新与可识别性](lift.md) |
| 已有完整标签时应该用什么 | 配对查询下，一次全精度消元在同一批数据上快约 4.35 至 5.85 倍 | [专用对照](direct.md) |
| 超出二次型是否仍能做 | 为三次激活网络给出满秩条件下的恢复证明。交叉观测可训练 32,768 个参数。普通随机样本预处理更贵 | [三次网络与抗噪试验](cubic.md) |
| 半径上的 Muon 是否有用 | 只学习半径时，两个抽样标签任务的平均测试 KL 都高于普通动量 | [受控分类实验](muon.md) |
| 什么操作能扩展函数类 | 学习先线性投影再取位的门，保留进位信息。未知偏移任务提高 10.37 个百分点，稠密投影任务仍接近随机 | [多尺度门控](multiscale.md) |

## CPU 复现

从仓库根目录运行，使用 Python 3.12 及以上。本分支在 NumPy 2.3.5、JAX 0.12.2 上测过。下列第一组实验只依赖 NumPy。各脚本独立运行，输出均在标准输出。快速检查可给 cubic_bench 和 lift_bench 传入 --trials 4。默认计时均不包含生成标签。

```bash
python -m pip install -e ".[test]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python -m experiments.valuation.cubic_bench
python -m experiments.valuation.robust
python -m experiments.valuation.lift_bench --max-dim 8192
python -m experiments.valuation.direct
python -m experiments.valuation.audit --start 52000
python -m experiments.valuation.muon
python -m experiments.valuation.multiscale
```

验证本目录，包括与原库的交叉检查

```bash
python -m pytest -q experiments/valuation
JAX_ENABLE_X64=1 python -m pytest -q experiments/valuation
```

## 在自己的数据上使用

[cubic.py](cubic.py) 的输入是两组特征与一个标量标签。下例直接从整数前向生成训练集，训练代码只接收样本。输入维度 $d=8$，上下文宽度 $m=4$。5 位精度即模 243。

```python
import numpy as np
from experiments.valuation.cubic import prepare, fit
from experiments.valuation.disk import train

rng = np.random.default_rng(94000)
x = rng.integers(243, size=(192, 8))
g = rng.integers(243, size=(192, 4))
v = np.array([1, 6, 81, 0])
h = (x[:, :1] + x[:, 1:] @ rng.integers(243, size=(7, 4))) % 243
y = (((h + h**3) % 243) * v * g).sum(axis=1) % 243

a, b, labels = x[:64], g[:64], y[:64]
decoder = prepare(a, b)
net = fit(a, b, labels, 5, decoder)
assert net.depth == 5
assert np.array_equal(net.predict(x[64:], g[64:], 243), y[64:])

state, disks, trace = train(a, b, labels, digits=5)
print(state.depth, trace)
```

普通样本的形状为 X[B,d]、G[B,m]、y[B]。交叉布局的形状为 X[n,d]、G[l,m]、Y[n,l]，调用 prepare(x,g,grid=True)。只在所有输入与上下文组合都可观测时使用后者。相同设计可以复用预处理。两种模式都要求有符号整数，示例规模使用 int64。训练结果的 depth 表示通过验收的精度，低于请求值意味着提前停止。[disk.py](disk.py) 额外在普通样本上用原库圆盘的真实损失逐步验收，速度表只计 NumPy 版本。

## 后续实验

优先解决低位错标。普通随机样本的三次模型中，精确提升遇到一条错标即可失败，固定 16 次子样本提案也会随维数迅速退化。值得在同一错标预算下比较局部修正和允许暂缓决定的更新，并报告全部训练代价及未见数据上的距离。

另一条方向是把可学习的多尺度门放在低维联合更新之前，先测试稀疏和稠密投影任务，再考虑堆叠多层。当前门使用精确点输入。圆盘跨越分支时如何训练仍待验证。
