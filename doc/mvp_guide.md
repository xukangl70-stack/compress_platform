# 实验上手指南：跑通实验并接入新 Method

本文档面向想在本仓库中新增压缩方法的使用者。目标是先跑通当前实验，再理解一次运行从数据到指标的完整流程，最后知道如何把自己的 method 接进来测试。

## 1. 当前实验做了什么

实验入口仍然使用 Hydra 配置，但不再需要 Hydra 的 task 配置。`experiments/run.py` 会直接导入任务模块，并根据数据名决定任务路线：

- `channel`：先执行 `CompressTask`，再复用已经 fit 好的 method 执行 `EZFTask`。
- `weights`：只执行 `CompressTask`。

因此，脚本一般会同时对 `channel` 和 `weights` 启动两个 job。以 tensor train SVD 为例：

```powershell
powershell -ExecutionPolicy Bypass -File experiments\tensor_train_svd\run.ps1
```

该脚本等价于运行：

```text
experiments/run.py -m
```

并传入类似配置：

```text
exp=tensor_train_svd
data=data
method=tensor_train_svd
method.mode_order=[0,2,3,1,4]
method.tt_ranks=[1,8,64,224,256,1]
data.tensor_name=channel,weights
data.use_cache=true
reconstructor=sketch_edge
```

## 2. 运行前准备

确认依赖已经安装：

```powershell
pip install -r requirements.txt
```

确认数据缓存存在：

```text
data/preprocessed_tensors.npz
```

默认配置中 `use_cache=True`，所以实验会优先读取缓存。如果没有缓存，则会从原始 MATLAB 文件生成：

```text
data/5GNR_CDLC_Cell0_256T4R_16UE_15kHzSCS_363nsDS.mat
```

当前数据配置位于：

```text
experiments/conf.py
```

## 3. 跑通实验

在仓库根目录执行任意一个方法脚本，例如：

```powershell
powershell -ExecutionPolicy Bypass -File experiments\tensor_train_svd\run.ps1
```

正常情况下，终端会按任务分组输出结果。`channel` 会包含 Compression 和 EZF 两部分：

```text
[result] tensor_train_svd / data:channel
------------------------------------------------------------------------
Config
  method         tensor_train_svd
  reconstructor  sketch_edge
  output         ...
Compression Metrics
  channel_CR       ...
  channel_RMSE     ...
  channel_NMSE     ...
  channel_NMSE_dB  ...
Compression Compute
  decomposition_mac      ...
  reconstruction_mid_mac ...
  reconstruction_mac     ...
EZF Compute
  ezf_mac                       ...
  dense_ezf_mac                 ...
  calculation_expansion_ratio   ...
------------------------------------------------------------------------
```

`weights` 只包含 Compression 结果：

```text
[result] tensor_train_svd / data:weights
------------------------------------------------------------------------
Compression Metrics
  weights_CR       ...
  weights_RMSE     ...
  weights_NMSE     ...
  weights_NMSE_dB  ...
Compression Compute
  decomposition_mac   ...
  reconstruction_mac  ...
------------------------------------------------------------------------
```

输出目录位于：

```text
experiments/<exp>/multirun/<timestamp>/<job_id>/
```

每个 job 目录下会有：

```text
eval.json
config.json
.hydra/
```

`eval.json` 按任务保存结果：

```json
{
  "compression": {},
  "ezf": {}
}
```

其中 `weights` job 只有 `compression`。

## 4. 一次实验的完整流程

一次 job 的主入口是：

```text
experiments/run.py
```

核心流程如下：

```text
Hydra 配置
  -> instantiate data
  -> instantiate method
  -> instantiate reconstructor
  -> CompressTask.setup(...)
  -> CompressTask.run()
  -> 如果 data 是 channel，再执行 EZFTask.run()
  -> 保存 eval/config
```

### 4.1 数据阶段

数据类为：

```text
src.data.Data
```

它负责：

1. 读取缓存或原始 MATLAB 文件。
2. 得到 `channel` 和 `weights` 张量。
3. 构建 `weights` 时同步统计稠密 EZF 的 `ezf_mac`。
4. 通过 `get_data()` 向任务返回 `Tensor`。

数据输出的 `Tensor` 包含：

```python
Tensor(shape=..., dense=...)
```

### 4.2 Method 分解阶段

任务会调用：

```python
method.fit(data)
```

method 的 `fit()` 由基类负责，它会调用子类 `_fit()`，并自动记录：

```python
self.last_stats["decomposition_mac"]
```

如果你新增 method，分解阶段的通用乘加计算应使用 `self.ops` 提供的带统计算子；方法独有操作建议在对应 method 文件中定义专属 `Ops(MACounter)` 子类，并在 method 类上声明 `ops_cls`。如果不声明，基类会使用默认 `MACounter`。

### 4.3 重建阶段

method 需要提供：

```python
get_tensor_network()
```

重建器会 contract 这个 `TensorNetwork`，并记录：

```text
reconstruction_mac
```

重建 MAC 在 `src.types.TensorNetwork` 中基于 `opt_einsum.contract_path` 估算。使用 `SketchEdgeReconstructor` 时，重建器还会额外记录 sketch 相关 MAC。

### 4.4 压缩任务

任务类为：

```text
src.tasks.CompressTask
```

它会计算：

- 压缩率：`CR`
- 重建误差：`RMSE`
- 归一化误差：`NMSE`
- dB 形式误差：`NMSE_dB`

然后合并：

- method stats，例如 `decomposition_mac`
- reconstructor stats，例如 `reconstruction_mac`

### 4.5 EZF 任务

任务类为：

```text
src.tasks.EZFTask
```

`EZFTask` 要求 method 已经完成 `fit()`，不会重复分解。当前基线路线仍然是：

```text
压缩分解 -> 重建完整 channel -> 稠密 EZF
```

计算膨胀率为：

$$
\texttt{calculation\_expansion\_ratio}
=
\frac{
\texttt{decomposition\_mac}
+
\texttt{reconstruction\_mid\_mac}
+
\texttt{reconstruction\_mac}
+
\texttt{dense\_ezf\_mac}
}{
\texttt{ezf\_mac}
}
$$

后续要优化的方向，是让 `EZFTask` 直接基于 method fit 后得到的张量网络因子计算 EZF，减少或避免完整重建 `channel` 带来的 MAC。

## 5. 新增 Method 的步骤

### 5.1 新建方法文件

在：

```text
src/methods/
```

下新增文件，例如：

```text
src/methods/my_method.py
```

### 5.2 实现接口

新方法需要继承：

```python
BaseMethod
```

至少实现：

```python
def _fit(self, data: Tensor) -> None
def get_tensor_network(self) -> TensorNetwork
```

最小结构如下：

```python
from src.methods.base import BaseMethod
from src.methods.ops import MACounter
from src.types import Tensor, TensorNetwork


class MyCompressionOps(MACounter):
    def special_op(self, value):
        self.add(...)
        return ...


class MyCompression(BaseMethod):
    ops_cls = MyCompressionOps

    def _fit(self, data: Tensor) -> None:
        self.factors = ...

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")
        return ...
```

注意：

- 不需要自己写 `get_num_params()`。
- 父类会根据 `get_tensor_network()` 自动统计参数量。
- `get_tensor_network()` 的输出维度必须和原始张量一致。

### 5.3 导出方法

编辑：

```text
src/methods/__init__.py
```

加入：

```python
from .my_method import MyCompression
```

并加入 `__all__`。

### 5.4 注册 Hydra 配置

编辑：

```text
experiments/conf.py
```

新增配置：

```python
@dataclass
class MyCompressionCfg(MethodCfg):
    _target_: str = "src.methods.MyCompression"
    _name: str = "my_method"
    rank: int = 8
```

然后在 `register_configs()` 的 `cfg_list` 中加入：

```python
MyCompressionCfg
```

### 5.5 修改实验脚本

可以复制一个现有脚本，例如：

```text
experiments\tensor_train_svd\run.ps1
```

然后把：

```powershell
"method=tensor_train_svd"
```

改成：

```powershell
"method=my_method"
```

如果新方法需要额外参数，也在 `$Overrides` 中加入，例如：

```powershell
"method.rank=8"
```

### 5.6 运行实验

再次执行对应脚本并查看：

```text
experiments/<exp>/multirun/<timestamp>/<job_id>/eval.json
```

## 6. 新方法自检清单

新增 method 后，请确认：

- `fit(data)` 能正常运行。
- 子类实现 `_fit(data)`，不要覆写 `fit(data)`。
- `_fit(data)` 中需要计入 MAC 的操作使用 `self.ops`；方法独有操作通过专属 `Ops(MACounter)` 子类补充，并在 method 类上声明 `ops_cls`。
- 基类会自动设置 `self.fitted = True` 和 `self.last_stats["decomposition_mac"]`。
- `get_tensor_network()` 返回合法的 `TensorNetwork`。
- `get_num_params()` 不需要子类实现。
- `src/methods/__init__.py` 已导出新类。
- `experiments/conf.py` 已注册新配置。
- 实验脚本已切换到新 method。
- `channel` 和 `weights` 两个 job 都能跑通。

## 7. 常见问题

### 找不到 method target

如果 Hydra 报：

```text
Error locating target 'src.methods.XXX'
```

通常是：

- 没有在 `src/methods/__init__.py` 中导出
- `_target_` 写错
- 类名和配置不一致

### 参数量不对

检查 `get_tensor_network()` 返回的节点是否包含所有压缩因子。

### decomposition_mac 为 0

检查 `_fit()` 中需要计入 MAC 的操作是否使用了 `self.ops`，以及 method 如果有专属 ops，是否声明了 `ops_cls`。

### 重建 shape 不一致

检查 `get_tensor_network()` 的：

- 每个 `TensorNetworkNode.indices`
- `output_indices`
- 每个节点 tensor 的维度和索引数量是否一致
