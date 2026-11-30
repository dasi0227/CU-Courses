## Search

### Search Framework

- **State**：问题在某一时刻的完整表示
- **Initial**：起始状态
- **Goal**：目标状态，代表问题的解
- **Successor**：能通过一个动作到达的后继状态
- **Action**：当前状态允许的状态转移
- **Cost**：每一步动作需要的代价
- **Generate**：转移到一个状态后得到其所有后继状态
- **Expand**：选择一个状态进行转移
- **Explored**：已经扩展的状态
- **Frontier**：已经生成但是还没扩展的状态
- **Tree Search**：不记录 explored，同一个状态可以多次展开
- **Graph Search**：记录 explored 到 closed set，每个状态只展开一次

### Search Function

**True Minimum Remaining Cost**：$h^*(n)$ 从 State n 到 Goal 的最小代价

**Heuristic Function**：$h(n)$ 从 State n 到 Goal 的估计代价

**Actual Path Cost**：$g(n)$ 从 Initial 到 State n 的累计代价

**Evalutaion Cost**：$f(n) = g(n) + h(n)$  从 Initial 到 Goal 的估计代价

**Step Cost**：$c(u,v)$ 是从状态 $u$ 到状态 $v$ 的代价

### Search Evaluation

| Criterion        | Definition                                            |
| ---------------- | ----------------------------------------------------- |
| Time Complexity  | 需要扩展多少节点                                      |
| Space Complexity | 需要存储多少信息                                      |
| Completeness     | 有解时是否一定能找到解                                |
| Optimality       | 找到解时是否一定是最优解                              |
| Admissibility    | \[ h(n)\le h^*(n) \] 保障 A* Tree Search 的最优性     |
| Consistency      | \(h(u)\le c(u,v)+h(v)\) 保障 A* Graph Search 的最优性 |

```text
证明 Admissibility → Optimality：
  令最优路径的目标节点为 X，次优路径的目标节点为 Y
  假设某个状态下，B 在 frontier 中，同时 A* 算法保证总有一个在最优路径上的节点 n 在 frontier 中
  对于 f(Y) = g(Y) + h(Y) = g(Y) + 0 = g(Y)
  对于 f(n) = g(n) + h(n) <= g(n) + h*(n) = g(X)
  又因为 g(X) < g(Y)
  所以 f(n) < f(Y)
  因此，下一个扩展的绝对不是 Y

证明 Consistency → Admissibility:
  令从任一节点 n0 开始的最优路径为 n0-n1-...-nk
  那么 h(n0) <= c(n0,n1) + h(n1) <= c(n0,n1,n2) + h(n2) <= ... <=  c(n1,n2,...,nk) + h(nk) = h*(n0)
  因此，总有 h(n) < h*(n)
  
证明 Consistency → Optimality:
	假设到某个节点 n 有一条最优路径和一条次优路径，同时 A* 算法保证总有一个在通往 n 的最优路径上的节点 m 在 frontier 中
	对于 f(n) = g(n) + h(n)
	对于 f(m) = g(m) + h(m) <= g(m) + cost(m, ..., n) + h(n) = f*(n)
	所以 f(n) > f*(n) >= f(m)
	因此，下一个扩展的绝对不是 n
```

### Search Algorithm

| Algorithm         | Frontier            | Completeness | Optimality | Time Complexity                                              | Space Complexity                                             |
| ----------------- | ------------------- | ------------ | ---------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| DFS               | 最晚加入，栈        | No           | No         | $O(b^m)$，一直探索到最大深度 m                               | $O(bm)$，只需要存当前路径                                    |
| BFS               | 最早加入，队列      | Yes          | Yes        | $O(b^d)$，只需探索到目标深度 d                               | $O(b^d)$，需要保留整个目标层                                 |
| IDS               | 最晚加入，栈        | Yes          | Yes        | $O(b^d)$，只需探索到目标深度 d                               | $O(bd)$，只需要存到目标层的路径                              |
| UCS               | `g(n)` 最小，最小堆 | Yes          | Yes        | $O\left(b^{1+\lfloor C^*/\varepsilon \rfloor}\right)$，根节点加上最大深度 | $O\left(b^{1+\lfloor C^*/\varepsilon \rfloor}\right)$，保留整个边缘集合 |
| Greedy Best-First | `h(n)` 最小，最小堆 | No           | No         | $O(b^m)$，最坏会搜索到最大深度 m                             | $O(b^m)$，最坏会搜索到最大深度 m                             |
| A*                | `f(n)` 最小，最小堆 | Yes          | Yes        | 取决于 h 质量                                                | 取决于 h 质量                                                |

## Bayes Nets

### Probability **Fundamentals**

**Joint Distribution**：\(P(X,Y)\)

**Marginal Distribution**：\(P(x)=\sum_y P(x,y)\)

**Conditional Distribution**：\(P(x\mid y)=\frac{P(x,y)}{P(y)}\)

**Chain Rule**：\[ P(X_1,\ldots,X_n) =\prod_{i=1}^n P(X_i\mid X_1,\ldots,X_{i-1}) \]

**Bayes' Rule**：\[ P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)} \]，根据结果 \(B\) 反向推断原因 \(A\) 的概率

**Unconditional Independence**：\[ X\perp Y \] → \[ P(X,Y)=P(X)P(Y) \] ，\[ P(X\mid Y)=P(X) \]

**Conditional Independence**：\[ X\perp Y\mid Z \] → \[ P(X,Y\mid Z)=P(X\mid Z)P(Y\mid Z) \]，\[ P(X\mid Y,Z)=P(X\mid Z) \]

### Bayesian Network

**Factorization**：\[ P(X_1,\ldots,X_n) =\prod_{i=1}^{n}P(X_i\mid Pa(X_i)) \]，其中 \(Pa(X_i)\) 表示 \(X_i\) 的父节点集合

**Local Markov Property**：$X_v \perp X_{\text{NonDesc}(v)} \mid X_{\text{Pa}(v)}$，给定一个节点的 Parents，该节点与它的所有 Non-Descendants 条件独立

**D-Separation**：$X \perp\!\!\!\perp_G Y \mid E$，被 E 阻断路径后，X 和 Y 关于 E 条件独立

| Structure    | DAG                    | unobserved Z | observed Z |
| ------------ | ---------------------- | ------------ | ---------- |
| Chain        | \(X\to Z\to Y\)        | Active       | Blocked    |
| Common Cause | \(X\leftarrow Z\to Y\) | Active       | Blocked    |
| Collider     | \(X\to Z\leftarrow Y\) | Blocked      | Active     |

### **Exact Inference**

**Probabilistic Inference**：\[ P(Q\mid e)=\frac{1}{Z}\sum_H P(Q,H,e) \]，\[ Z=\sum_q\widetilde P(q,e) \]

- **Query Variable (Q)**：需要计算概率的目标变量

- **Evidence Variable (E)**：需要固定取值的变量

- **Hidden Variable (H)**：需要求和消除的变量

**Factor**：一个将变量取值组合映射到概率数值的函数表

1. **Instantiation**：将变量固定为已知值
2. **Join**：\[ f_1(A,B)\times f_2(B,C)=f_3(A,B,C) \]，\[ f_3(a,b,c)=f_1(a,b)f_2(b,c) \]
3. **Elimination**：\[ f(A,B)\xrightarrow{\sum_A}g(B) \]，\[ g(b)=\sum_a f(a,b) \]
4. **Normalization**：$f_{\text{norm}}(X)=\frac{f(X)}{\sum_{X} f(X)}$

### Approximate Inference

| Method               | Definition                                                   | Cons                                                         |
| -------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| Prior Sampling       | 按照 Bayes Net 的拓扑顺序，从每个节点的条件概率分布中生成随机取值，最后用所有样本估计后验概率 | 不直接利用 Evidence，估计罕见条件事件时效率低                |
| Rejection Sampling   | 先按照 Prior Sampling 生成样本，再丢弃与 Evidence 不一致的样本，使用剩余的样本估计后验概率 | 罕见 Evidence 导致大量样本被丢弃                             |
| Likelihood Weighting | 先按照 Prior Sampling 生成样本，遇到证据变量就累乘 \[ w=\prod_{i=1}^{k}P(e_i\mid Pa(E_i)) \]，最后用所有样本的权重 \[ \hat P(Q=q\mid e) =\frac{\sum_{i=1}^{N}w_i\mathbf1(Q_i=q)} {\sum_{i=1}^{N}w_i} \] 估计条件概率 | Weight Degeneracy 让少数高权重样本主导概率估计，导致方差增大和有效样本数量下降 |
| Gibbs Sampling       | 固定 Evidence，随机初始化其他变量，然后每轮每次选择一个非证据变量根据 \[ P(X\mid MB(X)) \propto P(X\mid Pa(X)) \prod_{Y\in Ch(X)}P(Y\mid Pa(Y)) \] 归一化后重采样，所有非证据变量更新完后得到一个样本，重复多轮用所有样本估计后验概率 | Mixing 慢会导致 Burn-in 时间长，进而导致总采样时间更长       |

## Hidden Markov Model

### Markov Chain

**Transition Model**：\(P(X_t\mid X_{t-1})\)，隐藏状态的转移概率

**Stationarity Assumption**：\[ P(X_{t+1}\mid X_t)=P(X_2\mid X_1) \]，转移概率不随时间改变

**Stationary Distribution**：$\pi = \pi T$，一个概率分布经过一次状态转移后还是它自己

**Observation Model**：\(P(E_t\mid X_t)\)，给定当前隐藏状态时，观测状态的概率

**Markov Property**：\[ P(X_t\mid X_{1:t-1},E_{1:t-1}) =P(X_t\mid X_{t-1}) \]，当前隐藏状态只依赖于前一个隐藏状态，与更早的隐藏状态和更早的观测状态都无关

**Observation Independence**：\[ P(E_t\mid X_{1:t},E_{1:t-1}) =P(E_t\mid X_t) \]，当前观测状态只依赖于当前隐藏状态，与所有更早的状态都无关

**Joint Distribution**：\[ P(x_{1:t},e_{1:t}) =P(x_1)P(e_1\mid x_1) \prod_{i=2}^{t}P(x_i\mid x_{i-1})P(e_i\mid x_i) \]，整条状态序列的联合概率等于初始状态与每一步转移的连乘

### Filtering

**Belief State**：\[ B_t(x_t)=P(X_t=x_t\mid e_{1:t}) \]，利用从第 1 时刻到当前时刻的所有观测状态，推断对当前隐藏状态的概率分布

**HMM Filtering**：根据历史观测状态推断状态分布

1. **Prediction**：\[ B'_{t+1}(x_{t+1}) =\sum_{x_t}P(x_{t+1}\mid x_t)B_t(x_t) \]，在还没有看到观测状态 $e_{t+1}$ 时，预测下一时刻的状态分布
2. **Correction**：\[ B_{t+1}(x_{t+1}) \propto P(e_{t+1}\mid x_{t+1})B'_{t+1}(x_{t+1}) \]，在看到观测状态 $e_{t+1}$ 后，用它给状态分布加权

**Particle Filtering**：用 N 个带权重的样本来估计状态分布

1. **Elapse**：\[ x_{t+1}^{(i)} \sim P(X_{t+1}\mid X_t=x_t^{(i)}) \]，每个粒子按照转移模型采样一个新状态
2. **Weight**：\[w_{t+1}^{(i)} \propto P\!\left(e_{t+1} \mid x_{t+1}^{(i)}\right)\]，根据观测状态的概率分布为每个粒子计算权重
3. **Resample**：依据各个粒子的归一化权重，有放回地抽取 \(N\) 个新粒子















