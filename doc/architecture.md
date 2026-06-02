# 仓库结构说明

这个仓库是一个张量压缩性能测试平台。`src/` 下放可复用的数据、方法、任务、重建、张量网络、指标和类型定义；`experiments/` 下放运行入口、Hydra 配置和实验脚本。

## 主要模块

### `src.data`

数据模块负责加载张量，并以 `Tensor` 的形式提供给任务。

- `Data` 负责加载数据，可以从缓存加载，也可以从原始 MATLAB 文件预处理。
- 数据对象提供 `get_data()`、`get_channel()`、`get_weights()`、`get_v()`、`get_name()`、`get_size()` 和 `get_stats()`。
- 当前支持的张量名：
  - `channel`：形状为 `(time, rbg, user, rx, tx)`
  - `weights`：形状为 `(time, rbg, user, stream, tx)`
- 数据缓存中保存 `channel`、`weights`、接收方向张量 `v` 和稠密 EZF 的 `ezf_mac`。其中 `v` 的形状为 `(time, rbg, user, rx, stream)`，后续可作为直接基于压缩因子计算 EZF 的常量输入。

### `src.methods`

方法模块实现压缩/分解算法。这是新增算法时最主要的扩展点。

每个压缩方法都应该继承 `BaseMethod`，并实现：

```python
def _fit(self, data: Tensor) -> None
def get_tensor_network(self) -> TensorNetwork
```

`BaseMethod` 已经自动提供：

- `get_num_params()`：统计 `get_tensor_network()` 返回节点中的所有数组元素数量
- `reconstruct()`：通过张量网络 contraction 重建

`BaseMethod.fit()` 会自动重置计数器、调用子类 `_fit()`，并写入 `last_stats["decomposition_mac"]` 和 `fitted=True`。

分解过程中涉及乘加计算的操作，应尽量使用 `self.ops` 提供的支持 MAC 统计的基础算子。例如：

```python
product = self.ops.matmul(left, right)
```

### `src.methods.ops`

这个模块放压缩方法内部可复用的 MAC 统计算子。它只服务于 `methods` 模块。

当前支持：

- `matmul`

新增压缩方法时，通用操作优先使用这里带 MAC 统计的算子。方法独有的操作应在对应 method 文件中定义专属 `Ops(MACounter)` 子类，并在 method 类上声明 `ops_cls`；如果不声明，基类会使用默认 `MACounter`。

### `src.types` 中的 TensorNetwork

`TensorNetwork` 相关类型现在定义在 `src.types` 中，用于描述压缩因子如何 contraction 回稠密张量。

- `TensorNetworkNode` 表示一个节点张量和它的符号索引。
- `TensorNetwork` 根据节点构造 einsum 表达式。
- 重建阶段的 MAC 统计在 `TensorNetwork.contraction_stats()` 中完成，使用 `opt_einsum.contract_path` 估算 contraction cost。

### `src.reconstructors`

重建器负责把已经 fit 好的方法转成重建后的稠密张量。

- `ExactTNCReconstructor` 会精确 contraction 张量网络。
- `BaseReconstructor.reconstruct()` 会调用张量网络重建，并记录 `reconstruction_mac`。

### `src.tasks`

任务模块负责编排一次评估流程。

`CompressTask` 的流程是：

1. 从数据集取 fit 数据。
2. 调用压缩方法的 `fit()`。
3. 通过配置的 reconstructor 重建。
4. 计算压缩率和误差指标。
5. 合并 method、reconstructor 的统计量。

`EZFTask` 的流程是：

1. 复用已经 fit 完成的 method，不重复分解。
2. 当前基线实现仍然先重建完整 `channel`。
3. 使用数据层提供的稠密 EZF MAC 统计计算 `calculation_expansion_ratio`。

运行入口会根据数据名决定任务组合：`channel` 执行 `CompressTask` 后继续执行 `EZFTask`，`weights` 只执行 `CompressTask`。

任务层应保持通用。数据集相关逻辑放在 `src.data`；方法相关逻辑放在 `src.methods`。

### `src.metrics`

指标模块当前包含：

- `CR`
- `RMSE`
- `NMSE`
- `NMSE_dB`

### `experiments`

运行相关代码都放在这里。

- `experiments/conf.py`：Hydra dataclass 配置注册。这里不再配置 task。
- `experiments/run.py`：Hydra 运行入口，直接导入并编排 task。
- `experiments/*/run.ps1`：不同方法的固定实验脚本。

Hydra 输出目录：

```text
experiments/${exp}/runs/
experiments/${exp}/multirun/
```

这些运行产物已经被 Git 忽略。
