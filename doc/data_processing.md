# 数据处理与 EZF MAC 统计说明

本文档说明 `SimulinkData` 如何从原始信道文件得到 `channel` 和 `weights` 张量，以及 `ezf_mac_count` 统计了哪些计算。

## 原始数据

原始 MATLAB 文件中每个用户的信道数据形状为：

```text
(time, subcarrier, tx, rx)
```

代码读取后会转置为：

$$
H_{u,t,k} \in \mathbb{C}^{N_{\mathrm{rx}} \times N_{\mathrm{tx}}}
$$

其中：

- $u$ 表示用户索引
- $t$ 表示时间索引
- $k$ 表示子载波索引
- $N_{\mathrm{rx}} = \texttt{num\_rx}$
- $N_{\mathrm{tx}} = \texttt{num\_tx}$
- $U = \texttt{num\_users}$

当前默认配置为：

$$
U = 16,\quad
N_{\mathrm{rx}} = 4,\quad
N_{\mathrm{tx}} = 256
$$

$$
N_{\mathrm{subc}} = 816,\quad
N_{\mathrm{subc/rbg}} = 48,\quad
N_{\mathrm{sum}} = 12,\quad
N_{\mathrm{time}} = 8
$$

每个 RBG 含 $N_{\mathrm{subc/rbg}} = 48$ 个子载波。为了降低计算量，每个 RBG 只取中间 $N_{\mathrm{sum}} = 12$ 个子载波参与计算。

RBG 数量为：

$$
N_{\mathrm{rbg}} =
\frac{N_{\mathrm{subc}}}{N_{\mathrm{subc/rbg}}}
$$

默认配置下：

$$
N_{\mathrm{rbg}} = \frac{816}{48} = 17
$$

## Channel 张量

对每个时间 $t$、RBG $r$、用户 $u$，取该 RBG 中间的 $N_{\mathrm{sum}}$ 个子载波信道：

$$
H_{t,r,u,k} \in \mathbb{C}^{N_{\mathrm{rx}} \times N_{\mathrm{tx}}},
\quad k = 1,\ldots,N_{\mathrm{sum}}
$$

然后对子载波求平均：

$$
\bar{H}_{t,r,u}
=
\frac{1}{N_{\mathrm{sum}}}
\sum_{k=1}^{N_{\mathrm{sum}}} H_{t,r,u,k}
$$

得到：

$$
\texttt{channel}[t,r,u] = \bar{H}_{t,r,u}
$$

`channel` 张量形状为：

```text
(num_time, num_rbg, num_users, num_rx, num_tx)
```

默认配置下：

```text
(8, 17, 16, 4, 256)
```

## SU Precoder

对每个时间 $t$、RBG $r$、用户 $u$，先根据该用户的多个子载波信道构造接收端相关矩阵：

$$
R_{t,r,u}
=
\sum_{k=1}^{N_{\mathrm{sum}}}
H_{t,r,u,k} H_{t,r,u,k}^{H}
$$

其中：

$$
R_{t,r,u} \in \mathbb{C}^{N_{\mathrm{rx}} \times N_{\mathrm{rx}}}
$$

然后对 $R_{t,r,u}$ 做 SVD：

$$
R_{t,r,u} = U \Sigma V^{H}
$$

代码中使用右奇异向量矩阵：

$$
V_{\mathrm{small}} = V
$$

再使用平均信道构造单用户预编码：

$$
W_{\mathrm{su}}
=
\bar{H}_{t,r,u}^{H} V_{\mathrm{small}}
$$

其中：

$$
\bar{H}_{t,r,u}^{H}
\in
\mathbb{C}^{N_{\mathrm{tx}} \times N_{\mathrm{rx}}}
$$

$$
V_{\mathrm{small}}
\in
\mathbb{C}^{N_{\mathrm{rx}} \times N_{\mathrm{rx}}}
$$

$$
W_{\mathrm{su}}
\in
\mathbb{C}^{N_{\mathrm{tx}} \times N_{\mathrm{rx}}}
$$

取前 $N_{\mathrm{stream}}$ 列并归一化：

$$
W_i
=
\operatorname{normalize}
\left(
W_{\mathrm{su}}[:, 1:N_{\mathrm{stream}}]
\right)
$$

默认配置下：

$$
W_i \in \mathbb{C}^{256 \times 4}
$$

## MU / EZF Precoder

对同一个时间 $t$ 和 RBG $r$，把所有用户的 $W_i$ 拼接：

$$
W_{\mathrm{concat}}
=
[W_1, W_2, \ldots, W_U]
$$

形状为：

$$
W_{\mathrm{concat}}
\in
\mathbb{C}^{N_{\mathrm{tx}} \times (U N_{\mathrm{stream}})}
$$

令：

$$
\tilde{H} = W_{\mathrm{concat}}^{H}
$$

因此：

$$
\tilde{H}
\in
\mathbb{C}^{(U N_{\mathrm{stream}}) \times N_{\mathrm{tx}}}
$$

构造正则化 Gram 矩阵：

$$
G
=
\tilde{H}\tilde{H}^{H} + \alpha I
$$

其中：

$$
G
\in
\mathbb{C}^{(U N_{\mathrm{stream}}) \times (U N_{\mathrm{stream}})}
$$

然后计算 EZF / MU 预编码：

$$
W_{\mathrm{mu}}
=
\left(
\tilde{H}^{H} G^{-1}
\right)^{T}
$$

最终 reshape 为：

$$
\texttt{weights}[t,r]
\in
\mathbb{C}^{U \times N_{\mathrm{stream}} \times N_{\mathrm{tx}}}
$$

整个 `weights` 张量形状为：

```text
(num_time, num_rbg, num_users, num_streams, num_tx)
```

默认配置下：

```text
(8, 17, 16, 4, 256)
```

## EZF MAC 统计范围

`ezf_mac_count` 统计的是：从 `channel` 对应的原始多子载波信道计算 `weights` 时，EZF 流程中的主要乘加计算量。

对每个时间 $t$ 和 RBG $r$，统计以下计算。

### 1. 每个用户的 SU 计算

对每个用户 $u$：

构造相关矩阵：

$$
R = \sum_k H_k H_k^H
$$

对应 einsum：

```text
abc,dbc -> ad
```

该项 MAC 由 `opt_einsum.contract_path` 估算。

对 $R \in \mathbb{C}^{N_{\mathrm{rx}} \times N_{\mathrm{rx}}}$ 做 SVD：

$$
R = U \Sigma V^H
$$

当前按截断 SVD 近似统计：

$$
\operatorname{MAC}_{\mathrm{svd}}
\approx
N_{\mathrm{rx}} N_{\mathrm{rx}} \operatorname{rank}
$$

其中：

$$
\operatorname{rank}
=
\min(N_{\mathrm{rx}}, N_{\mathrm{rx}})
=
N_{\mathrm{rx}}
$$

计算单用户预编码：

$$
W_{\mathrm{su}} = \bar{H}^{H}V
$$

矩阵乘法 MAC 为：

$$
\operatorname{MAC}_{\mathrm{su\_matmul}}
=
N_{\mathrm{tx}} N_{\mathrm{rx}} N_{\mathrm{rx}}
$$

### 2. 多用户 MU / EZF 计算

令：

$$
S = U N_{\mathrm{stream}}
$$

默认配置下：

$$
S = 16 \times 4 = 64
$$

构造 Gram 矩阵：

$$
G = \tilde{H}\tilde{H}^{H} + \alpha I
$$

其中：

$$
\tilde{H} \in \mathbb{C}^{S \times N_{\mathrm{tx}}}
$$

矩阵乘法 MAC 为：

$$
\operatorname{MAC}_{\mathrm{gram}}
=
S N_{\mathrm{tx}} S
$$

求逆：

$$
G^{-1}
$$

当前按矩阵求逆近似统计：

$$
\operatorname{MAC}_{\mathrm{inv}}
\approx
S^3
$$

计算 MU 预编码：

$$
W_{\mathrm{mu}}
=
\left(
\tilde{H}^{H}G^{-1}
\right)^T
$$

矩阵乘法 MAC 为：

$$
\operatorname{MAC}_{\mathrm{mu}}
=
N_{\mathrm{tx}} S S
$$

## 总 EZF MAC

对每个 $(t,r)$：

$$
\operatorname{MAC}_{\mathrm{SU,total}}
=
U
\left(
\operatorname{MAC}_{\mathrm{cov}}
+
\operatorname{MAC}_{\mathrm{svd}}
+
\operatorname{MAC}_{\mathrm{su\_matmul}}
\right)
$$

$$
\operatorname{MAC}_{\mathrm{MU,total}}
=
\operatorname{MAC}_{\mathrm{gram}}
+
\operatorname{MAC}_{\mathrm{inv}}
+
\operatorname{MAC}_{\mathrm{mu}}
$$

所以总计算量为：

$$
\texttt{ezf\_mac\_count}
=
N_{\mathrm{time}} N_{\mathrm{rbg}}
\left(
\operatorname{MAC}_{\mathrm{SU,total}}
+
\operatorname{MAC}_{\mathrm{MU,total}}
\right)
$$

默认配置下当前估计结果为：

$$
\texttt{ezf\_mac\_count} = 436871168
$$

## Calculation Expansion Ratio

当压缩对象是 `channel` 时，任务层会计算：

$$
\texttt{calculation\_expansion\_ratio}
=
\frac{
\texttt{decomposition\_mac\_count}
+
\texttt{reconstruction\_mac\_count}
+
\texttt{ezf\_mac\_count}
}{
\texttt{ezf\_mac\_count}
}
$$

它表示：

```text
先压缩 channel，再重建 channel，再做 EZF
```

相对于：

```text
直接做 EZF
```

的计算量膨胀比例。
