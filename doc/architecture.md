# 浠撳簱缁撴瀯璇存槑

杩欎釜浠撳簱鏄竴涓紶閲忓帇缂╂€ц兘娴嬭瘯骞冲彴銆俙src/` 涓嬫斁鍙鐢ㄧ殑鏁版嵁銆佹柟娉曘€佷换鍔°€侀噸寤恒€佸紶閲忕綉缁溿€佹寚鏍囧拰绫诲瀷瀹氫箟锛沗experiments/` 涓嬫斁杩愯鍏ュ彛銆丠ydra 閰嶇疆鍜屽疄楠岃剼鏈€?
## 涓昏妯″潡

### `src.data`

鏁版嵁妯″潡璐熻矗鍔犺浇寮犻噺锛屽苟浠?`Tensor` 鐨勫舰寮忔彁渚涚粰浠诲姟銆?
- `Data` 璐熻矗鍔犺浇鏁版嵁锛屽彲浠ヤ粠缂撳瓨鍔犺浇锛屼篃鍙互浠庡師濮?MATLAB 鏂囦欢棰勫鐞嗐€?- 鏁版嵁瀵硅薄鎻愪緵 `get_data()`銆乣get_name()`銆乣get_size()` 鍜?`get_stats()`銆?- 褰撳墠鏀寔鐨勫紶閲忓悕锛?  - `channel`锛氬舰鐘朵负 `(time, rbg, user, rx, tx)`
  - `weights`锛氬舰鐘朵负 `(time, rbg, user, stream, tx)`
- 鍜屾暟鎹泦璇箟鐩稿叧鐨勭粺璁￠噺鏀惧湪鏁版嵁灞傦紝渚嬪鏋勫缓 `weights` 鏃跺悓姝ョ粺璁＄殑 `ezf_mac`锛岄€氳繃 `get_stats()` 杩斿洖銆?
### `src.methods`

鏂规硶妯″潡瀹炵幇鍘嬬缉/鍒嗚В绠楁硶銆傝繖鏄柊澧炵畻娉曟椂鏈€涓昏鐨勬墿灞曠偣銆?
姣忎釜鍘嬬缉鏂规硶閮藉簲璇ョ户鎵?`BaseMethod`锛屽苟瀹炵幇锛?
```python
def _fit(self, data: Tensor) -> None
def get_tensor_network(self) -> TensorNetwork
def get_factors(self) -> Mapping[str, Any]
```

`BaseMethod` 宸茬粡鑷姩鎻愪緵锛?
- `get_num_params()`锛氶€掑綊缁熻 `get_factors()` 杩斿洖鐨勬墍鏈夋暟缁勫厓绱犳暟閲?- `reconstruct()`锛氶€氳繃寮犻噺缃戠粶 contraction 閲嶅缓

`BaseMethod.fit()` 浼氳嚜鍔ㄩ噸缃鏁板櫒銆佽皟鐢ㄥ瓙绫?`_fit()`锛屽苟鍐欏叆 `last_stats["decomposition_mac"]` 鍜?`fitted=True`銆?
鍒嗚В杩囩▼涓秹鍙婁箻鍔犺绠楃殑鎿嶄綔锛屽簲灏介噺浣跨敤 `self.ops` 鎻愪緵鐨勬敮鎸?MAC 缁熻鐨勫熀纭€绠楀瓙銆備緥濡傦細

```python
product = self.ops.matmul(left, right)
```

### `src.methods.ops`

杩欎釜妯″潡鏀惧帇缂╂柟娉曞唴閮ㄥ彲澶嶇敤鐨?MAC 缁熻绠楀瓙銆傚畠鍙湇鍔′簬 `methods` 妯″潡銆?
褰撳墠鏀寔锛?
- `matmul`
- `add`

鏂板鍘嬬缉鏂规硶鏃讹紝閫氱敤鎿嶄綔浼樺厛浣跨敤杩欓噷甯?MAC 缁熻鐨勭畻瀛愩€傛柟娉曠嫭鏈夌殑鎿嶄綔搴斿湪瀵瑰簲 method 鏂囦欢涓畾涔変笓灞?`Ops(MACounter)` 瀛愮被锛屽苟鍦?method 绫讳笂澹版槑 `ops_cls`锛涘鏋滀笉澹版槑锛屽熀绫讳細浣跨敤榛樿 `MACounter`銆?
### `src.types` 涓殑 TensorNetwork

`TensorNetwork` 鐩稿叧绫诲瀷鐜板湪瀹氫箟鍦?`src.types` 涓紝鐢ㄤ簬鎻忚堪鍘嬬缉鍥犲瓙濡備綍 contraction 鍥炵瀵嗗紶閲忋€?
- `TensorNetworkNode` 琛ㄧず涓€涓妭鐐瑰紶閲忓拰瀹冪殑绗﹀彿绱㈠紩銆?- `TensorNetwork` 鏍规嵁鑺傜偣鏋勯€?einsum 琛ㄨ揪寮忋€?- 閲嶅缓闃舵鐨?MAC 缁熻鍦?`TensorNetwork.contraction_stats()` 涓畬鎴愶紝浣跨敤 `opt_einsum.contract_path` 浼扮畻 contraction cost銆?
### `src.reconstructors`

閲嶅缓鍣ㄨ礋璐ｆ妸宸茬粡 fit 濂界殑鏂规硶杞垚閲嶅缓鍚庣殑绋犲瘑寮犻噺銆?
- `ExactTNCReconstructor` 浼氱簿纭?contraction 寮犻噺缃戠粶銆?- `BaseReconstructor.reconstruct()` 浼氳皟鐢ㄥ紶閲忕綉缁滈噸寤猴紝骞惰褰?`reconstruction_mac`銆?
### `src.tasks`

浠诲姟妯″潡璐熻矗缂栨帓涓€娆¤瘎浼版祦绋嬨€?
`CompressTask` 鐨勬祦绋嬫槸锛?
1. 浠庢暟鎹泦鍙?fit 鏁版嵁銆?2. 璋冪敤鍘嬬缉鏂规硶鐨?`fit()`銆?3. 閫氳繃閰嶇疆鐨?reconstructor 閲嶅缓銆?4. 璁＄畻鍘嬬缉鐜囧拰璇樊鎸囨爣銆?5. 鍚堝苟 data銆乵ethod銆乺econstructor 鐨勭粺璁￠噺銆?6. 褰撳綋鍓嶅紶閲忔槸 `channel` 鏃讹紝浣跨敤 `ezf_mac` 璁＄畻 `calculation_expansion_ratio`銆?
浠诲姟灞傚簲淇濇寔閫氱敤銆傛暟鎹泦鐩稿叧閫昏緫鏀惧湪 `src.data`锛涙柟娉曠浉鍏抽€昏緫鏀惧湪 `src.methods`銆?
### `src.metrics`

鎸囨爣妯″潡褰撳墠鍖呭惈锛?
- `CR`
- `RMSE`
- `NMSE`
- `NMSE_dB`

### `experiments`

杩愯鐩稿叧浠ｇ爜閮芥斁鍦ㄨ繖閲屻€?
- `experiments/conf.py`锛欻ydra dataclass 閰嶇疆娉ㄥ唽銆?- `experiments/run.py`锛欻ydra 杩愯鍏ュ彛銆?- `experiments/mvp/run.ps1`锛氬浐瀹氱殑 MVP multirun 鑴氭湰銆?
Hydra 杈撳嚭鐩綍锛?
```text
experiments/${exp}/runs/
experiments/${exp}/multirun/
```

杩欎簺杩愯浜х墿宸茬粡琚?Git 蹇界暐銆?