# 仓库结构说明

这个仓库是一个张量压缩性能测试平台。`src/` 下放可复用的数据、方法、任务、重建、张量网络、指标和类型定义；`experiments/` 下放运行入口、Hydra 配置和实验脚本。

## 主要模块

### `src.data`

数据模块负责加载张量，并以 `Tensor` 的形式提供给任务。

- `BaseData` 定义了 `get(split)`、`get_name()`、`get_size()` 和 `get_stats()`。
- `SimulinkData` 负责加载 Simulink 数据，可以从缓存加载，也可以从原始 MATLAB 文件预处理。
- 当前支持的张量名：
  - `channel`：形状为 `(time, rbg, user, rx, tx)`
  - `weights`：形状为 `(time, rbg, user, stream, tx)`
- 和数据集语义相关的统计量放在数据层，例如 `ezf_mac_count`，通过 `get_stats()` 返回。

### `src.methods`

方法模块实现压缩/分解算法。这是新增算法时最主要的扩展点。

每个压缩方法都应该继承 `BaseCompressMethod`，并实现：

```python
def fit(self, data: Tensor) -> None
def get_tensor_network(self) -> TensorNetwork
def get_factors(self) -> Mapping[str, Any]
```

`BaseMethod` 已经自动提供：

- `get_num_params()`：递归统计 `get_factors()` 返回的所有数组元素数量
- `get_storage_stats()`：基于因子数组估算存储开销
- `reconstruct()`：通过张量网络 contraction 重建

压缩方法需要在 `fit()` 里记录分解阶段计算量：

```python
self.last_stats = {"decomposition_mac_count": ...}
```

分解过程中涉及乘加计算的操作，应尽量使用 `src.methods.ops.MacCounter` 提供的支持 MAC 统计的算子。例如：

```python
counter = MacCounter()
U, S, V = counter.counted_svd_interface(matrix, n_eigenvecs=rank)
product = counter.counted_matmul(left, right)
self.last_stats = {"decomposition_mac_count": counter.count}
```

### `src.methods.ops`

这个模块放压缩方法内部可复用的 MAC 统计算子。它只服务于 `methods` 模块。

当前支持：

- `counted_svd_interface`
- `counted_matmul`
- `counted_scale_rows`

新增压缩方法时，如果分解阶段有需要计入 `decomposition_mac_count` 的乘加运算，应优先使用这里的 counted ops。

### `src.types` 中的 TensorNetwork

`TensorNetwork` 相关类型现在定义在 `src.types` 中，用于描述压缩因子如何 contraction 回稠密张量。

- `TensorNetworkNode` 表示一个节点张量和它的符号索引。
- `TensorNetwork` 根据节点构造 einsum 表达式。
- 重建阶段的 MAC 统计在 `TensorNetwork.contraction_stats()` 中完成，使用 `opt_einsum.contract_path` 估算 contraction cost。

### `src.reconstructors`

重建器负责把已经 fit 好的方法转成重建后的稠密张量。

- `ExactTNCReconstructor` 会精确 contraction 张量网络。
- `BaseReconstructor.reconstruct()` 会调用张量网络重建，并记录 `reconstruction_mac_count`。

### `src.tasks`

任务模块负责编排一次评估流程。

`CompressTask` 的流程是：

1. 从数据集取 fit 数据。
2. 调用压缩方法的 `fit()`。
3. 通过配置的 reconstructor 重建。
4. 计算压缩率和误差指标。
5. 合并 data、method、reconstructor 的统计量。
6. 如果存在 `ezf_mac_count`，计算 `calculation_expansion_ratio`。

任务层应保持通用。数据集相关逻辑放在 `src.data`；方法相关逻辑放在 `src.methods`。

### `src.metrics`

指标模块当前包含：

- `CR`
- `RMSE`
- `NMSE`
- `NMSE_dB`

### `experiments`

运行相关代码都放在这里。

- `experiments/conf.py`：Hydra dataclass 配置注册。
- `experiments/run.py`：Hydra 运行入口。
- `experiments/mvp/run.ps1`：固定的 MVP multirun 脚本。

Hydra 输出目录：

```text
experiments/${exp}/runs/
experiments/${exp}/multirun/
```

这些运行产物已经被 Git 忽略。
