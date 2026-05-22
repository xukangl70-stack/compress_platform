# MVP 上手指南：跑通实验并接入新 Method

本文档面向想在本仓库中新增压缩方法的使用者。目标是先跑通当前 MVP，再理解一次实验从数据到指标的完整流程，最后知道如何把自己的 method 接进来测试。

## 1. MVP 做了什么

当前 MVP 使用 channel/weights 数据，分别对两个张量做压缩实验：

- `channel`
- `weights`

运行脚本为：

```powershell
powershell -ExecutionPolicy Bypass -File experiments\mvp\run.ps1
```

脚本内部固定使用 Hydra multirun，等价于运行：

```text
experiments/run.py -m
```

并传入以下配置：

```text
exp=mvp
task=compress
data=data
method=tensor_ring_svd
method.mode_order=[0,2,3,1,4]
method.tr_ranks=[1,8,64,224,256,1]
data.tensor_name=channel,weights
```

因此一次 MVP 会启动两个 job：

```text
job 0: data.tensor_name=channel
job 1: data.tensor_name=weights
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

默认配置中 `use_cache=True`，所以 MVP 会优先读取缓存。如果没有缓存，则会尝试从原始 MATLAB 文件生成：

```text
data/5GNR_CDLC_Cell0_256T4R_16UE_15kHzSCS_363nsDS.mat
```

当前数据配置位于：

```text
experiments/conf.py
```

对应 dataclass 是：

```python
class DataConfig(DataCfg):
    ...
```

## 3. 跑通 MVP

在仓库根目录执行：

```powershell
powershell -ExecutionPolicy Bypass -File experiments\mvp\run.ps1
```

正常情况下，终端会看到类似输出：

```text
[HYDRA] Launching 2 jobs locally
[result] exp=mvp data=data:channel method=tensor_ring_svd reconstructor=exact
  channel_CR: ...
  channel_NMSE_dB: ...
  ezf_mac_count: ...
  decomposition_mac_count: ...
  reconstruction_mac_count: ...
  calculation_expansion_ratio: ...

[result] exp=mvp data=data:weights method=tensor_ring_svd reconstructor=exact
  weights_CR: ...
  weights_NMSE_dB: ...
  decomposition_mac_count: ...
  reconstruction_mac_count: ...
```

输出目录位于：

```text
experiments/mvp/multirun/<timestamp>/<job_id>/
```

其中：

- `0/` 通常对应 `channel`
- `1/` 通常对应 `weights`

每个 job 目录下会有：

```text
eval.json
config.json
.hydra/
```

主要看 `eval.json` 即可，`config.json` 记录本次运行配置。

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
  -> instantiate task
  -> instantiate reconstructor
  -> task.setup(...)
  -> task.run()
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
3. 构建 `weights` 时同步统计 `ezf_mac_count`。
4. 通过 `get_data()` 向任务返回 `Tensor`。

数据输出的 `Tensor` 包含：

```python
Tensor(shape=..., dense=...)
```

### 4.2 Method 分解阶段

method 类为：

```text
src.methods.TensorRingSVDCompression
```

任务会调用：

```python
method.fit(data_fit)
```

method 的 `fit()` 由基类负责，它会调用子类 `_fit()`，并自动记录：

```python
self.last_stats["decomposition_mac_count"]
```

如果你新增 method，分解阶段的通用乘加计算应使用 `self.ops` 提供的带统计算子；方法独有操作建议在对应 method 文件中定义专属 `Ops(MacCounter)` 子类，并在 method 类上声明 `ops_cls`。如果不声明，基类会使用默认 `MacCounter`。

### 4.3 重建阶段

当前重建器为：

```text
src.reconstructors.ExactTNCReconstructor
```

method 需要提供：

```python
get_tensor_network()
```

重建器会 contract 这个 `TensorNetwork`，并记录：

```text
reconstruction_mac_count
```

重建 MAC 在 `src.types.TensorNetwork` 中基于 `opt_einsum.contract_path` 估算。

### 4.4 指标阶段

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

- data stats，例如 `ezf_mac_count`
- method stats，例如 `decomposition_mac_count`
- reconstructor stats，例如 `reconstruction_mac_count`

当当前张量是 `channel` 时，还会使用 `ezf_mac_count` 计算：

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
def get_factors(self) -> Mapping[str, Any]
def get_tensor_network(self) -> TensorNetwork
```

最小结构如下：

```python
from typing import Any, Mapping

from src.methods.base import BaseMethod
from src.methods.ops import MacCounter
from src.types import Tensor
from src.types import TensorNetwork


class MyCompressionOps(MacCounter):
    def special_op(self, value):
        self.add(...)
        return ...


class MyCompression(BaseMethod):
    ops_cls = MyCompressionOps

    def _fit(self, data: Tensor) -> None:
        # TODO: 在这里实现分解逻辑
        # 需要计入 MAC 的通用操作通过 self.ops 提供的算子执行

        self.factors = ...

    def get_factors(self) -> Mapping[str, Any]:
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing factors.")
        return {"factors": self.factors}

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")
        # TODO: 返回由分解因子构造的 TensorNetwork
        return ...
```

注意：

- 不需要自己写 `get_num_params()`。
- 父类会根据 `get_factors()` 自动统计参数量。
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

并加入 `__all__`：

```python
__all__ = [
    "TensorRingSVDCompression",
    "MyCompression",
]
```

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

### 5.5 修改 MVP 脚本

编辑：

```text
experiments/mvp/run.ps1
```

把：

```powershell
"method=tensor_ring_svd"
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

再次执行：

```powershell
powershell -ExecutionPolicy Bypass -File experiments\mvp\run.ps1
```

查看：

```text
experiments/mvp/multirun/<timestamp>/<job_id>/eval.json
```

## 6. 新方法自检清单

新增 method 后，请确认：

- `fit(data)` 能正常运行。
- 子类实现 `_fit(data)`，不要覆写 `fit(data)`。
- `_fit(data)` 中需要计入 MAC 的操作使用 `self.ops`；方法独有操作通过专属 `Ops(MacCounter)` 子类补充，并在 method 类上声明 `ops_cls`。
- 基类会自动设置 `self.fitted = True` 和 `self.last_stats["decomposition_mac_count"]`。
- `get_factors()` 返回字典，且包含所有分解因子。
- `get_tensor_network()` 返回合法的 `TensorNetwork`。
- `get_num_params()` 不需要子类实现。
- `src/methods/__init__.py` 已导出新类。
- `experiments/conf.py` 已注册新配置。
- `experiments/mvp/run.ps1` 已切换到新 method。
- MVP 能同时跑通 `channel` 和 `weights` 两个 job。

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

检查 `get_factors()` 是否返回了所有压缩因子。

父类只会统计 `get_factors()` 返回内容中的数组。

### decomposition_mac_count 为 0

检查 `_fit()` 中需要计入 MAC 的操作是否使用了 `self.ops`，以及 method 如果有专属 ops，是否声明了 `ops_cls`。

### 重建 shape 不一致

检查 `get_tensor_network()` 的：

- 每个 `TensorNetworkNode.indices`
- `output_indices`
- 每个节点 tensor 的维度和索引数量是否一致
