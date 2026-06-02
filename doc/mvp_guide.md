# MVP 涓婃墜鎸囧崡锛氳窇閫氬疄楠屽苟鎺ュ叆鏂?Method

鏈枃妗ｉ潰鍚戞兂鍦ㄦ湰浠撳簱涓柊澧炲帇缂╂柟娉曠殑浣跨敤鑰呫€傜洰鏍囨槸鍏堣窇閫氬綋鍓?MVP锛屽啀鐞嗚В涓€娆″疄楠屼粠鏁版嵁鍒版寚鏍囩殑瀹屾暣娴佺▼锛屾渶鍚庣煡閬撳浣曟妸鑷繁鐨?method 鎺ヨ繘鏉ユ祴璇曘€?
## 1. MVP 鍋氫簡浠€涔?
褰撳墠 MVP 浣跨敤 channel/weights 鏁版嵁锛屽垎鍒涓や釜寮犻噺鍋氬帇缂╁疄楠岋細

- `channel`
- `weights`

杩愯鑴氭湰涓猴細

```powershell
powershell -ExecutionPolicy Bypass -File experiments\mvp\run.ps1
```

鑴氭湰鍐呴儴鍥哄畾浣跨敤 Hydra multirun锛岀瓑浠蜂簬杩愯锛?
```text
experiments/run.py -m
```

骞朵紶鍏ヤ互涓嬮厤缃細

```text
exp=mvp
task=compress
data=data
method=tensor_ring_svd
method.mode_order=[0,2,3,1,4]
method.tr_ranks=[1,8,64,224,256,1]
data.tensor_name=channel,weights
```

鍥犳涓€娆?MVP 浼氬惎鍔ㄤ袱涓?job锛?
```text
job 0: data.tensor_name=channel
job 1: data.tensor_name=weights
```

## 2. 杩愯鍓嶅噯澶?
纭渚濊禆宸茬粡瀹夎锛?
```powershell
pip install -r requirements.txt
```

纭鏁版嵁缂撳瓨瀛樺湪锛?
```text
data/preprocessed_tensors.npz
```

榛樿閰嶇疆涓?`use_cache=True`锛屾墍浠?MVP 浼氫紭鍏堣鍙栫紦瀛樸€傚鏋滄病鏈夌紦瀛橈紝鍒欎細灏濊瘯浠庡師濮?MATLAB 鏂囦欢鐢熸垚锛?
```text
data/5GNR_CDLC_Cell0_256T4R_16UE_15kHzSCS_363nsDS.mat
```

褰撳墠鏁版嵁閰嶇疆浣嶄簬锛?
```text
experiments/conf.py
```

瀵瑰簲 dataclass 鏄細

```python
class DataConfig(DataCfg):
    ...
```

## 3. 璺戦€?MVP

鍦ㄤ粨搴撴牴鐩綍鎵ц锛?
```powershell
powershell -ExecutionPolicy Bypass -File experiments\mvp\run.ps1
```

姝ｅ父鎯呭喌涓嬶紝缁堢浼氱湅鍒扮被浼艰緭鍑猴細

```text
[HYDRA] Launching 2 jobs locally
[result] exp=mvp data=data:channel method=tensor_ring_svd reconstructor=exact
  channel_CR: ...
  channel_NMSE_dB: ...
  ezf_mac: ...
  decomposition_mac: ...
  reconstruction_mac: ...
  calculation_expansion_ratio: ...

[result] exp=mvp data=data:weights method=tensor_ring_svd reconstructor=exact
  weights_CR: ...
  weights_NMSE_dB: ...
  decomposition_mac: ...
  reconstruction_mac: ...
```

杈撳嚭鐩綍浣嶄簬锛?
```text
experiments/mvp/multirun/<timestamp>/<job_id>/
```

鍏朵腑锛?
- `0/` 閫氬父瀵瑰簲 `channel`
- `1/` 閫氬父瀵瑰簲 `weights`

姣忎釜 job 鐩綍涓嬩細鏈夛細

```text
eval.json
config.json
.hydra/
```

涓昏鐪?`eval.json` 鍗冲彲锛宍config.json` 璁板綍鏈杩愯閰嶇疆銆?
## 4. 涓€娆″疄楠岀殑瀹屾暣娴佺▼

涓€娆?job 鐨勪富鍏ュ彛鏄細

```text
experiments/run.py
```

鏍稿績娴佺▼濡備笅锛?
```text
Hydra 閰嶇疆
  -> instantiate data
  -> instantiate method
  -> instantiate task
  -> instantiate reconstructor
  -> task.setup(...)
  -> task.run()
  -> 淇濆瓨 eval/config
```

### 4.1 鏁版嵁闃舵

鏁版嵁绫讳负锛?
```text
src.data.Data
```

瀹冭礋璐ｏ細

1. 璇诲彇缂撳瓨鎴栧師濮?MATLAB 鏂囦欢銆?2. 寰楀埌 `channel` 鍜?`weights` 寮犻噺銆?3. 鏋勫缓 `weights` 鏃跺悓姝ョ粺璁?`ezf_mac`銆?4. 閫氳繃 `get_data()` 鍚戜换鍔¤繑鍥?`Tensor`銆?
鏁版嵁杈撳嚭鐨?`Tensor` 鍖呭惈锛?
```python
Tensor(shape=..., dense=...)
```

### 4.2 Method 鍒嗚В闃舵

method 绫讳负锛?
```text
src.methods.TensorRingSVDCompression
```

浠诲姟浼氳皟鐢細

```python
method.fit(data_fit)
```

method 鐨?`fit()` 鐢卞熀绫昏礋璐ｏ紝瀹冧細璋冪敤瀛愮被 `_fit()`锛屽苟鑷姩璁板綍锛?
```python
self.last_stats["decomposition_mac"]
```

濡傛灉浣犳柊澧?method锛屽垎瑙ｉ樁娈电殑閫氱敤涔樺姞璁＄畻搴斾娇鐢?`self.ops` 鎻愪緵鐨勫甫缁熻绠楀瓙锛涙柟娉曠嫭鏈夋搷浣滃缓璁湪瀵瑰簲 method 鏂囦欢涓畾涔変笓灞?`Ops(MACounter)` 瀛愮被锛屽苟鍦?method 绫讳笂澹版槑 `ops_cls`銆傚鏋滀笉澹版槑锛屽熀绫讳細浣跨敤榛樿 `MACounter`銆?
### 4.3 閲嶅缓闃舵

褰撳墠閲嶅缓鍣ㄤ负锛?
```text
src.reconstructors.ExactTNCReconstructor
```

method 闇€瑕佹彁渚涳細

```python
get_tensor_network()
```

閲嶅缓鍣ㄤ細 contract 杩欎釜 `TensorNetwork`锛屽苟璁板綍锛?
```text
reconstruction_mac
```

閲嶅缓 MAC 鍦?`src.types.TensorNetwork` 涓熀浜?`opt_einsum.contract_path` 浼扮畻銆?
### 4.4 鎸囨爣闃舵

浠诲姟绫讳负锛?
```text
src.tasks.CompressTask
```

瀹冧細璁＄畻锛?
- 鍘嬬缉鐜囷細`CR`
- 閲嶅缓璇樊锛歚RMSE`
- 褰掍竴鍖栬宸細`NMSE`
- dB 褰㈠紡璇樊锛歚NMSE_dB`

鐒跺悗鍚堝苟锛?
- data stats锛屼緥濡?`ezf_mac`
- method stats锛屼緥濡?`decomposition_mac`
- reconstructor stats锛屼緥濡?`reconstruction_mac`

褰撳綋鍓嶅紶閲忔槸 `channel` 鏃讹紝杩樹細浣跨敤 `ezf_mac` 璁＄畻锛?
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

## 5. 鏂板 Method 鐨勬楠?
### 5.1 鏂板缓鏂规硶鏂囦欢

鍦細

```text
src/methods/
```

涓嬫柊澧炴枃浠讹紝渚嬪锛?
```text
src/methods/my_method.py
```

### 5.2 瀹炵幇鎺ュ彛

鏂版柟娉曢渶瑕佺户鎵匡細

```python
BaseMethod
```

鑷冲皯瀹炵幇锛?
```python
def _fit(self, data: Tensor) -> None
def get_factors(self) -> Mapping[str, Any]
def get_tensor_network(self) -> TensorNetwork
```

鏈€灏忕粨鏋勫涓嬶細

```python
from typing import Any, Mapping

from src.methods.base import BaseMethod
from src.methods.ops import MACounter
from src.types import Tensor
from src.types import TensorNetwork


class MyCompressionOps(MACounter):
    def special_op(self, value):
        self.add(...)
        return ...


class MyCompression(BaseMethod):
    ops_cls = MyCompressionOps

    def _fit(self, data: Tensor) -> None:
        # TODO: 鍦ㄨ繖閲屽疄鐜板垎瑙ｉ€昏緫
        # 闇€瑕佽鍏?MAC 鐨勯€氱敤鎿嶄綔閫氳繃 self.ops 鎻愪緵鐨勭畻瀛愭墽琛?
        self.factors = ...

    def get_factors(self) -> Mapping[str, Any]:
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing factors.")
        return {"factors": self.factors}

    def get_tensor_network(self) -> TensorNetwork:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")
        # TODO: 杩斿洖鐢卞垎瑙ｅ洜瀛愭瀯閫犵殑 TensorNetwork
        return ...
```

娉ㄦ剰锛?
- 涓嶉渶瑕佽嚜宸卞啓 `get_num_params()`銆?- 鐖剁被浼氭牴鎹?`get_factors()` 鑷姩缁熻鍙傛暟閲忋€?- `get_tensor_network()` 鐨勮緭鍑虹淮搴﹀繀椤诲拰鍘熷寮犻噺涓€鑷淬€?
### 5.3 瀵煎嚭鏂规硶

缂栬緫锛?
```text
src/methods/__init__.py
```

鍔犲叆锛?
```python
from .my_method import MyCompression
```

骞跺姞鍏?`__all__`锛?
```python
__all__ = [
    "TensorRingSVDCompression",
    "MyCompression",
]
```

### 5.4 娉ㄥ唽 Hydra 閰嶇疆

缂栬緫锛?
```text
experiments/conf.py
```

鏂板閰嶇疆锛?
```python
@dataclass
class MyCompressionCfg(MethodCfg):
    _target_: str = "src.methods.MyCompression"
    _name: str = "my_method"
    rank: int = 8
```

鐒跺悗鍦?`register_configs()` 鐨?`cfg_list` 涓姞鍏ワ細

```python
MyCompressionCfg
```

### 5.5 淇敼 MVP 鑴氭湰

缂栬緫锛?
```text
experiments/mvp/run.ps1
```

鎶婏細

```powershell
"method=tensor_ring_svd"
```

鏀规垚锛?
```powershell
"method=my_method"
```

濡傛灉鏂版柟娉曢渶瑕侀澶栧弬鏁帮紝涔熷湪 `$Overrides` 涓姞鍏ワ紝渚嬪锛?
```powershell
"method.rank=8"
```

### 5.6 杩愯瀹為獙

鍐嶆鎵ц锛?
```powershell
powershell -ExecutionPolicy Bypass -File experiments\mvp\run.ps1
```

鏌ョ湅锛?
```text
experiments/mvp/multirun/<timestamp>/<job_id>/eval.json
```

## 6. 鏂版柟娉曡嚜妫€娓呭崟

鏂板 method 鍚庯紝璇风‘璁わ細

- `fit(data)` 鑳芥甯歌繍琛屻€?- 瀛愮被瀹炵幇 `_fit(data)`锛屼笉瑕佽鍐?`fit(data)`銆?- `_fit(data)` 涓渶瑕佽鍏?MAC 鐨勬搷浣滀娇鐢?`self.ops`锛涙柟娉曠嫭鏈夋搷浣滈€氳繃涓撳睘 `Ops(MACounter)` 瀛愮被琛ュ厖锛屽苟鍦?method 绫讳笂澹版槑 `ops_cls`銆?- 鍩虹被浼氳嚜鍔ㄨ缃?`self.fitted = True` 鍜?`self.last_stats["decomposition_mac"]`銆?- `get_factors()` 杩斿洖瀛楀吀锛屼笖鍖呭惈鎵€鏈夊垎瑙ｅ洜瀛愩€?- `get_tensor_network()` 杩斿洖鍚堟硶鐨?`TensorNetwork`銆?- `get_num_params()` 涓嶉渶瑕佸瓙绫诲疄鐜般€?- `src/methods/__init__.py` 宸插鍑烘柊绫汇€?- `experiments/conf.py` 宸叉敞鍐屾柊閰嶇疆銆?- `experiments/mvp/run.ps1` 宸插垏鎹㈠埌鏂?method銆?- MVP 鑳藉悓鏃惰窇閫?`channel` 鍜?`weights` 涓や釜 job銆?
## 7. 甯歌闂

### 鎵句笉鍒?method target

濡傛灉 Hydra 鎶ワ細

```text
Error locating target 'src.methods.XXX'
```

閫氬父鏄細

- 娌℃湁鍦?`src/methods/__init__.py` 涓鍑?- `_target_` 鍐欓敊
- 绫诲悕鍜岄厤缃笉涓€鑷?
### 鍙傛暟閲忎笉瀵?
妫€鏌?`get_factors()` 鏄惁杩斿洖浜嗘墍鏈夊帇缂╁洜瀛愩€?
鐖剁被鍙細缁熻 `get_factors()` 杩斿洖鍐呭涓殑鏁扮粍銆?
### decomposition_mac 涓?0

妫€鏌?`_fit()` 涓渶瑕佽鍏?MAC 鐨勬搷浣滄槸鍚︿娇鐢ㄤ簡 `self.ops`锛屼互鍙?method 濡傛灉鏈変笓灞?ops锛屾槸鍚﹀０鏄庝簡 `ops_cls`銆?
### 閲嶅缓 shape 涓嶄竴鑷?
妫€鏌?`get_tensor_network()` 鐨勶細

- 姣忎釜 `TensorNetworkNode.indices`
- `output_indices`
- 姣忎釜鑺傜偣 tensor 鐨勭淮搴﹀拰绱㈠紩鏁伴噺鏄惁涓€鑷?