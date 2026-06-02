from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Tuple
from src.methods.base import BaseMethod
from src.types import Tensor, TensorNetwork, TensorNetworkNode
import numpy as np
from src.methods.ops import MACounter

def local_unfold(x: np.ndarray, dims: List[int]) -> np.ndarray:
    """
    MATLAB local_unfold 鐨?Python 鐗堟湰銆?

    鍙傛暟
    ----
    x:
        杈撳叆寮犻噺銆?
    dims:
        鍙備笌灞曞紑鍒拌鏂瑰悜鐨勭淮搴︼紝Python 0-based銆?
    """
    dims = list(dims)
    all_dims = list(range(x.ndim))
    other_dims = [i for i in all_dims if i not in dims]

    perm = dims + other_dims
    x_perm = np.transpose(x, perm)

    n1 = int(np.prod([x.shape[i] for i in dims]))
    n2 = int(np.prod([x.shape[i] for i in other_dims])) if other_dims else 1

    return np.reshape(x_perm, (n1, n2), order="F")


def spectral_entropy_from_unfold(xm: np.ndarray, eps: float = 1e-12) -> float:
    """
    鐢?unfolding 鐭╅樀濂囧紓鍊艰绠楃籂缂犵喌 / 璋辩喌銆?

    p_i = s_i^2 / sum_j s_j^2
    EE = -sum p_i log(p_i)
    """
    s = np.linalg.svd(xm, compute_uv=False)
    power = np.abs(s) ** 2
    total = np.sum(power)

    if total <= eps:
        return 0.0

    p = power / total
    p = p[p > eps]
    return float(-np.sum(p * np.log(p)))


def all_bipartitions(dims: List[int]) -> Tuple[List[List[int]], List[List[int]]]:
    """
    鐢熸垚鎵€鏈夐潪閲嶅浜屽垎鍒掑垎 A|B銆?

    涓洪伩鍏?A|B 鍜?B|A 閲嶅锛屽彧鏋氫妇 size <= n/2锛?
    褰?size == n/2 鏃剁敤鍖呭惈绗竴涓淮搴︾殑涓€渚т綔涓轰唬琛ㄣ€?
    """
    dims = list(dims)
    n = len(dims)

    A_list: List[List[int]] = []
    B_list: List[List[int]] = []

    if n <= 1:
        return A_list, B_list

    dim_set = set(dims)
    first = dims[0]

    for r in range(1, n):
        if r > n - r:
            continue

        for comb in combinations(dims, r):
            a = list(comb)
            b = [d for d in dims if d not in a]

            if r == n - r and first not in a:
                continue

            A_list.append(a)
            B_list.append(b)

    return A_list, B_list


def find_partition_index(
    subset: List[int],
    A_list: List[List[int]],
    B_list: List[List[int]],
) -> int:
    s = tuple(subset)

    for i, a in enumerate(A_list):
        if tuple(a) == s:
            return i

    for i, b in enumerate(B_list):
        if tuple(b) == s:
            return i

    raise ValueError(f"Subset {subset} not found in global bipartitions.")


def define_tree_ee(
    data: np.ndarray,
    option: str = "MMI",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[List[int]], np.ndarray]:
    """
    MATLAB define_tree_EE 鐨?Python 鐗堟湰銆?

    杩斿洖锛?
    children: shape [2*d-1, 2]锛? 琛ㄧず鏃犲瀛愶紝鑺傜偣缂栧彿浣跨敤 Python 0-based銆?
    parent: shape [2*d-1]
    dim2ind: shape [d]锛屾瘡涓淮搴﹀搴旂殑鍙惰妭鐐圭紪鍙枫€?
    dims: 姣忎釜鑺傜偣鍖呭惈鐨勭墿鐞嗙淮搴︼紝0-based銆?
    eentropy: 鎵€鏈夊叏灞€ bipartition 鐨?EE銆?
    """
    d = data.ndim
    if d == 0:
        raise ValueError("Zero-dimensional tensors are not supported.")

    n_nodes = 2 * d - 1
    children = np.full((n_nodes, 2), -1, dtype=np.int64)
    parent = np.full(n_nodes, -1, dtype=np.int64)

    dims: List[List[int]] = [[] for _ in range(n_nodes)]
    dims[0] = list(range(d))

    A_list, B_list = all_bipartitions(list(range(d)))
    eentropy = np.zeros(len(A_list), dtype=np.float64)

    for i, a in enumerate(A_list):
        xm = local_unfold(data, a)
        eentropy[i] = abs(spectral_entropy_from_unfold(xm))

    nr_nodes = 0
    ii = 0

    while ii <= nr_nodes:
        current_dims = dims[ii]

        if len(current_dims) == 1:
            children[ii, :] = [-1, -1]
        else:
            ii_left = nr_nodes + 1
            ii_right = nr_nodes + 2
            nr_nodes += 2

            children[ii, :] = [ii_left, ii_right]
            parent[ii_left] = ii
            parent[ii_right] = ii

            if ii == 0:
                index_ee = int(np.argmin(eentropy))
                dims[ii_left] = A_list[index_ee]
                dims[ii_right] = B_list[index_ee]
            else:
                A_sub, B_sub = all_bipartitions(current_dims)
                m_ee = np.zeros(len(A_sub), dtype=np.float64)

                for k in range(len(A_sub)):
                    idx1 = find_partition_index(A_sub[k], A_list, B_list)
                    idx2 = find_partition_index(B_sub[k], A_list, B_list)

                    if option == "MMX":
                        m_ee[k] = max(eentropy[idx1], eentropy[idx2])
                    elif option == "MMI":
                        m_ee[k] = eentropy[idx1] + eentropy[idx2]
                    else:
                        raise ValueError("option must be 'MMI' or 'MMX'.")

                idx3 = int(np.argmin(m_ee))
                dims[ii_left] = A_sub[idx3]
                dims[ii_right] = B_sub[idx3]

        ii += 1

    leaf_nodes = np.where(children[:, 0] < 0)[0]
    dim2ind = np.full(d, -1, dtype=np.int64)

    for leaf in leaf_nodes:
        dim = dims[leaf][0]
        dim2ind[dim] = leaf

    return children, parent, dim2ind, dims, eentropy


def choose_rank_energy(s: np.ndarray, eps_rel: float) -> int:
    s = np.asarray(s).reshape(-1)

    if s.size == 0:
        return 1

    energy = np.cumsum(np.abs(s) ** 2)
    total_energy = energy[-1]

    if total_energy == 0:
        return 1

    threshold = (1.0 - eps_rel**2) * total_energy
    idx = np.searchsorted(energy, threshold, side="left")

    return max(int(idx) + 1, 1)


def permute_to_order(
    tensor: np.ndarray,
    old_order: List[int],
    new_order: List[int],
) -> np.ndarray:
    old_order = list(old_order)
    new_order = list(new_order)

    if old_order == new_order:
        return tensor

    axes = [old_order.index(dim) for dim in new_order]
    return np.transpose(tensor, axes)


@dataclass
class EntropyTreeHTResult:
    reconstructed: np.ndarray
    factors: Dict[str, Any]
    stats: Dict[str, Any]





class EntropyTreeHTCompression(BaseMethod):
    """
    鍩轰簬绾犵紶鐔靛紩瀵肩殑 Hierarchical Tucker / Tensor Tree 鍒嗚В銆?

    瀵归綈骞冲彴鎺ュ彛锛?
    - _fit(data)
    - get_tensor_network()
    - reconstruct()锛堝吋瀹规棫鐨?dense 閲嶆瀯璺緞锛涘钩鍙伴噸寤哄櫒涓嶅啀渚濊禆瀹冿級
    """

    def __init__(
        self,
        _name: str | None = None,   # 鉁?鍏煎 Hydra 浼犲叆
        name: str | None = None,    # 鉁?鍏煎骞冲彴鍏跺畠鍛藉悕
        eps_leaf: float = 1e-2,
        eps_int: float = 1e-3,
        tree_option: str = "MMI",
        return_reconstruction: bool = True,
        verbose: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.eps_leaf = eps_leaf
        self.eps_int = eps_int
        self.tree_option = tree_option
        self.return_reconstruction = return_reconstruction
        self.verbose = verbose

        # BaseMethod/骞冲彴浣跨敤鐨勭姸鎬?
        self._factors: Dict[str, Any] | None = None
        self._tensor_network: TensorNetwork | None = None
        self.reconstruction_dense: np.ndarray | None = None
        self.last_stats: Dict[str, Any] | None = None

        # 璁板綍褰㈢姸锛堢敤浜?TensorNetwork output_indices锛?
        self._original_shape: Tuple[int, ...] | None = None

    def _build_structured_tensor_network(self) -> TensorNetwork:
        """
        鐢?HT 鍥犲瓙锛坲_leaf銆乼ransfer锛夋瀯閫犵粨鏋勫寲 TN锛?
        璁╅噸寤哄櫒閫氳繃缁撴瀯鍖栧紶閲忕綉缁滃畬鎴愭敹缂╅噸寤恒€?        """
        factors = self._factors
        if factors is None:
            raise ValueError("Missing factors; did _fit() run?")

        children = factors["children"]
        is_leaf = (children[:, 0] < 0)
        leaf_nodes = factors["leaf_nodes"]
        intern_nodes = factors["intern_nodes"]
        dim2ind = factors["dim2ind"]
        node_nat = factors["node_nat"]

        u_leaf = factors["u_leaf"]
        transfer = factors["transfer"]

        d = len(factors["shape"])
        # 姣忎釜鐗╃悊杈撳嚭妯″紡鐨勭储寮曞悕
        out_inds = [f"out_{k}" for k in range(d)]

        nodes = []

        # 1) 涓烘瘡涓?leaf 鍒涘缓涓€涓姇褰卞洜瀛?u_leaf
        # leaf node: u_leaf[node] shape ~ (n_k, r_k)
        # 杩炴帴鏂瑰紡锛氱墿鐞嗙储寮?out_{dim_k} 涓?rank 绱㈠紩 r_{leaf} 鐩歌繛
        for leaf in leaf_nodes:
            dim_k = node_nat[leaf][0]  # 瀵瑰簲鐗╃悊缁?
            r_k = u_leaf[leaf].shape[1]

            rank_ind = f"r_{leaf}"

            # indices 椤哄簭蹇呴』鍜?tensor 鐨勮酱椤哄簭涓€鑷?
            # 鍋囪 u_leaf[leaf] = (n_k, r_k)
            nodes.append(
                TensorNetworkNode(
                    name=f"leaf_{leaf}",
                    tensor=u_leaf[leaf],
                    indices=(out_inds[dim_k], rank_ind),
                )
            )

        # 2) 涓烘瘡涓唴閮ㄨ妭鐐瑰垱寤?transfer 鍥犲瓙
        # 闈?root: transfer[node] = b_t shape (r_lc, r_rc, r_t)
        # root:  transfer[root] = b_root shape (r_lc, r_rc, ?) 鎴栦笌涓嬮潰鎺ㄥ鍏煎
        #
        # 鎴戜滑浣跨敤鈥滆繛杈瑰叡浜?rank index 鍚嶁€濈殑鏂瑰紡銆?
        root = factors["root_node"]

        for t in intern_nodes:
            lc, rc = children[t]
            lc = int(lc);
            rc = int(rc)

            if t == root:
                # root 鐨?transfer 鍦ㄤ綘 _reconstruct_tf 閲岀敤娉曟槸:
                #   tmp = fl @ b_root
                #   z = tmp @ fr.T
                #
                # 杩欐剰鍛崇潃 b_root 闇€瑕佽兘鍚屾椂鍖归厤 left/right rank銆?
                # 鐢变簬浣犲綋鍓嶇粺璁♀€渢n reconstruction_mac 寰堝皬鈥濓紝璇存槑鐜伴樁娈?
                # 鎴戜滑鍙渶瑕佽瀹冭繛涓婃纭?rank 绱㈠紩鍗冲彲锛岃 contract 鎴愭湰涓婂幓銆?
                #
                # 浣犻渶瑕佹牴鎹?transfer[root] 鐨勫疄闄呯淮搴﹀仛绮剧‘ indices銆?
                # 杩欓噷缁欎竴涓€氱敤澶勭悊锛氬亣璁?transfer[root] tensor 褰㈢姸涓?(r_lc, r_rc)
                # 鎴?(r_lc, r_rc) 褰㈠紡绛変环锛涜嫢涓嶆槸锛岃浣犵湅 transfer[root].shape 璋冩暣銆?
                left_rank_ind = f"r_{lc}"
                right_rank_ind = f"r_{rc}"

                # 涓嬮潰鍋囪 b_root 鏄簩缁达細 (r_lc, r_rc)锛涘鏋滄槸涓夌淮/鍥涚淮璇锋敼銆?
                nodes.append(
                    TensorNetworkNode(
                        name=f"transfer_{t}",
                        tensor=transfer[t],
                        indices=(left_rank_ind, right_rank_ind),
                    )
                )
            else:
                # 闈?root锛歜_t shape (r_lc, r_rc, r_t)
                left_rank_ind = f"r_{lc}"
                right_rank_ind = f"r_{rc}"
                t_rank_ind = f"r_{t}"

                nodes.append(
                    TensorNetworkNode(
                        name=f"transfer_{t}",
                        tensor=transfer[t],
                        indices=(left_rank_ind, right_rank_ind, t_rank_ind),
                    )
                )

        # 3) 杩斿洖缃戠粶锛堣緭鍑虹储寮曞氨鏄?out_0..out_{d-1}锛?
        output_indices = tuple(out_inds)
        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    # BaseMethod 浼氳皟鐢?.fit() -> _fit()锛涜繖閲屼篃缁欎竴涓吋瀹硅皟鐢?
    def __call__(self, x: np.ndarray, *args, **kwargs) -> EntropyTreeHTResult:
        return self.compress(np.asarray(x))

    def _fit(self, data: Tensor) -> None:
        # ---- 鍏煎锛歞ata 鍙兘鏄?src.types.Tensor锛堟湁 dense/data锛夛紝涔熷彲鑳界洿鎺ユ槸 np.ndarray ----
        if hasattr(data, "dense"):
            dense = np.asarray(data.dense)
        elif hasattr(data, "data"):
            dense = np.asarray(data.data)
        else:
            dense = np.asarray(data)

        # ---- 纭繚鏄?numpy 鏁扮粍 ----
        original_dtype = dense.dtype
        dense = dense.astype(original_dtype, copy=False)

        # ---- 璋冪敤浣犵幇鏈夌殑鍘嬬缉閫昏緫 ----
        res = self.compress(dense)

        self._factors = res.factors
        factors = self._factors  # 鍏抽敭锛氭妸 factors 鍙橀噺琛ヤ笂

        root = factors["root_node"]
        print(f"[DEBUG] transfer[root_node={root}].shape = {factors['transfer'][root].shape}")

        intern_nodes = factors["intern_nodes"]
        # 闅忎究鎵句竴涓€滈潪 root鈥濈殑鍐呴儴鑺傜偣 t
        t = next(int(x) for x in intern_nodes if int(x) != root)
        print(f"... {factors['transfer'][root].shape}")
        print(f"... {factors['transfer'][t].shape}")
        self.last_stats = res.stats
        self.reconstruction_dense = np.asarray(res.reconstructed)
        self._tensor_network = self._build_structured_tensor_network()
        self._original_shape = tuple(int(v) for v in dense.shape)

        # 渚?BaseMethod 缁熻/瀵煎嚭锛堝鏋?BaseMethod 閲屾湁绾﹀畾瀛楁鍚嶄篃鍙户缁ˉ锛?
        # self.stats = res.stats  # 濡傛灉浣犵殑 BaseMethod 渚濊禆杩欎釜瀛楁锛屽彲鑷鎵撳紑

    def compress(self, x: np.ndarray, *args, **kwargs) -> EntropyTreeHTResult:
        """
        浣犵殑鍘?compress 涓讳綋閫昏緫鏁翠綋鎼繃鏉ワ紙淇濇寔涓嶅彉锛夈€?
        涓嬮潰鎴戝彧淇濈暀鈥滆緭鍑?factors/stats/reconstructed鈥濈殑鏀跺熬锛?
        涓棿鏍戝垎瑙?閲嶆瀯浠ｇ爜璇风洿鎺ヤ娇鐢ㄤ綘褰撳墠鏂囦欢閲岀殑瀹炵幇銆?
        """
        x = np.asarray(x)
        original_dtype = x.dtype

        # ====== 浣犵幇鏈夌殑瀹炵幇锛歞efine_tree_ee / leaf SVD / Galerkin / _reconstruct_tf / 鍥炵墿鐞嗗煙 ======
        children, parent, dim2ind, dims, eentropy = define_tree_ee(
            x, option=self.tree_option
        )
        decomposition_mac: int = 0
        sz_t = x.shape
        d = x.ndim
        n_nodes = children.shape[0]

        is_leaf = children[:, 0] < 0
        leaf_nodes = np.where(is_leaf)[0].tolist()
        intern_nodes = np.where(~is_leaf)[0].tolist()
        root_node = 0

        if self.verbose:
            print(f"[EntropyTreeHT] tensor shape={sz_t}, order={d}")
            print(f"[EntropyTreeHT] nodes={n_nodes}, leaves={leaf_nodes}")

        mac = MACounter()

        # Step 1: leaf SVD
        u_leaf: List[Any] = [None for _ in range(n_nodes)]
        r_leaf = np.zeros(n_nodes, dtype=np.int64)

        for node in leaf_nodes:
            dim_k = dims[node][0]
            n_k = sz_t[dim_k]

            perm_k = [dim_k] + [i for i in range(d) if i != dim_k]
            xm = np.reshape(np.transpose(x, perm_k), (n_k, -1), order="F")

            u, s, _ = np.linalg.svd(xm, full_matrices=False)
            r_k = choose_rank_energy(s, self.eps_leaf)
            n_rest = int(np.prod([sz_t[i] for i in range(d) if i != dim_k]))
            # SVD approx MAC (conservative)
            decomposition_mac += int(2 * n_k * n_rest * r_k)
            u_leaf[node] = u[:, :r_k]
            r_leaf[node] = r_k

        # Step 0: full transformed tensor
        t_tf = x.copy()
        for k in range(d):
            uk = u_leaf[dim2ind[k]]
            sz_cur = t_tf.shape

            pk = [k] + [i for i in range(d) if i != k]
            tp = np.reshape(np.transpose(t_tf, pk), (sz_cur[k], -1), order="F")
            decomposition_mac += int(sz_cur[k] * r_leaf[dim2ind[k]] * tp.shape[1])
            tp = mac.matmul(uk.conj().T, tp)

            sz_new = list(sz_cur)
            sz_new[k] = r_leaf[dim2ind[k]]

            ip = np.argsort(pk)
            t_tf = np.transpose(
                np.reshape(tp, [sz_new[i] for i in pk], order="F"),
                ip,
            )

        sz_tf = t_tf.shape

        # Step 2: bottom-up Galerkin projection
        transfer: List[Any] = [None for _ in range(n_nodes)]
        r_node = np.zeros(n_nodes, dtype=np.int64)
        frame_tf: List[Any] = [None for _ in range(n_nodes)]
        node_nat: List[List[int]] = [[] for _ in range(n_nodes)]

        for node in leaf_nodes:
            rk = r_leaf[node]
            frame_tf[node] = np.eye(rk, dtype=t_tf.dtype)
            node_nat[node] = sorted(dims[node])

        for t in reversed(intern_nodes):
            lc, rc = children[t]
            lc = int(lc)
            rc = int(rc)

            sd_t = sorted(dims[t])
            nat_lc = node_nat[lc]
            nat_rc = node_nat[rc]

            f_lc = frame_tf[lc]
            f_rc = frame_tf[rc]

            r_lc = f_lc.shape[1]
            r_rc = f_rc.shape[1]

            other_dims = [i for i in range(d) if i not in sd_t]
            n_o = int(np.prod([sz_tf[i] for i in other_dims])) if other_dims else 1

            n_lc_tf = int(np.prod([sz_tf[i] for i in nat_lc]))
            n_rc_tf = int(np.prod([sz_tf[i] for i in nat_rc]))

            if t == root_node:
                perm_order = nat_lc + nat_rc
                a_root = np.reshape(
                    np.transpose(t_tf, perm_order),
                    (n_lc_tf, n_rc_tf),
                    order="F",
                )

                tmp = mac.matmul(f_lc.conj().T, a_root)
                b_root = mac.matmul(tmp, f_rc.conj())
                transfer[t] = b_root
                node_nat[t] = sd_t
                r_node[t] = 0
            else:
                perm_order = nat_lc + nat_rc + other_dims
                ttf_perm = np.transpose(t_tf, perm_order)
                ttf_3d = np.reshape(
                    ttf_perm,
                    (n_lc_tf, n_rc_tf, n_o),
                    order="F",
                )

                m_t = np.zeros((r_lc * r_rc, n_o), dtype=t_tf.dtype)
                for o in range(n_o):
                    xo = ttf_3d[:, :, o]
                    tmp = mac.matmul(f_lc.conj().T, xo)
                    c = mac.matmul(tmp, f_rc.conj())
                    m_t[:, o] = c.reshape(-1, order="F")

                u, s, _ = np.linalg.svd(m_t, full_matrices=False)
                r_t = choose_rank_energy(s, self.eps_int)
                u_tr = u[:, :r_t]

                b_t = np.zeros((r_lc, r_rc, r_t), dtype=t_tf.dtype)
                for kk in range(r_t):
                    b_t[:, :, kk] = np.reshape(
                        u_tr[:, kk],
                        (r_lc, r_rc),
                        order="F",
                    )

                transfer[t] = b_t
                r_node[t] = r_t
                node_nat[t] = nat_lc + nat_rc

                n_l_full = f_lc.shape[0]
                n_r_full = f_rc.shape[0]
                f_raw = np.zeros((n_l_full * n_r_full, r_t), dtype=t_tf.dtype)
                for kk in range(r_t):
                    f_raw[:, kk] = np.reshape(
                        f_lc @ b_t[:, :, kk] @ f_rc.T,
                        -1,
                        order="F",
                    )
                frame_tf[t] = f_raw

        # Step 2.5: reconstruct transformed tensor
        mac_recon = MACounter()  # 閲嶆瀯闃舵鍗曠嫭璁℃暟锛岄伩鍏嶆薄鏌?decomposition_mac
        t_tf_rec = self._reconstruct_tf(
            transfer=transfer,
            children=children,
            sz_tf=sz_tf,
            root_node=root_node,
            is_leaf=is_leaf,
            node_nat=node_nat,
            mac=mac_recon,
        )

        tf_ht_err = np.linalg.norm(t_tf_rec.reshape(-1) - t_tf.reshape(-1)) / (
            np.linalg.norm(t_tf.reshape(-1)) + 1e-12
        )

        # Step 3 back to physical domain
        x_rec = t_tf_rec
        for k in range(d):
            uk = u_leaf[dim2ind[k]]
            sz_cur = x_rec.shape

            pk = [k] + [i for i in range(d) if i != k]
            tp = np.reshape(np.transpose(x_rec, pk), (sz_cur[k], -1), order="F")
            tp = mac.matmul(uk, tp)

            sz_new = list(sz_cur)
            sz_new[k] = sz_t[k]

            ip = np.argsort(pk)
            x_rec = np.transpose(
                np.reshape(tp, [sz_new[i] for i in pk], order="F"),
                ip,
            )

        if np.issubdtype(original_dtype, np.floating):
            x_rec = x_rec.astype(original_dtype, copy=False)

        rec_err = np.linalg.norm(x_rec.reshape(-1) - x.reshape(-1)) / (
            np.linalg.norm(x.reshape(-1)) + 1e-12
        )
        nmse = rec_err**2
        nmse_db = 10.0 * np.log10(nmse + 1e-30)

        total_comp = 0
        for i in range(n_nodes):
            if is_leaf[i]:
                total_comp += int(np.size(u_leaf[i]))
            else:
                total_comp += int(np.size(transfer[i]))

        original_params = int(np.size(x))
        compression_ratio = original_params / max(total_comp, 1)

        stats = {
            "relative_error": float(rec_err),
            "nmse": float(nmse),
            "nmse_db": float(nmse_db),
            "tf_ht_error": float(tf_ht_err),
            "original_params": original_params,
            "compressed_params": int(total_comp),
            "decomposition_mac": int(decomposition_mac),
            "reconstruction_mid_mac": int(mac_recon.mac),
            "compression_ratio": float(compression_ratio),
            "tree_option": self.tree_option,
            "eps_leaf": self.eps_leaf,
            "eps_int": self.eps_int,
        }

        factors = {
            "u_leaf": u_leaf,
            "transfer": transfer,
            "r_leaf": r_leaf,
            "r_node": r_node,
            "dims": dims,
            "children": children,
            "parent": parent,
            "dim2ind": dim2ind,
            "shape": sz_t,
            "eentropy": eentropy,
            "leaf_nodes": leaf_nodes,
            "intern_nodes": intern_nodes,
            "root_node": root_node,
            "node_nat": node_nat,
        }

        if self.verbose:
            print(
                "[EntropyTreeHT] "
                f"RE={rec_err:.6e}, NMSE={nmse_db:.2f} dB, "
                f"params={original_params}->{total_comp}, "
                f"CR={compression_ratio:.4f}"
            )

        return EntropyTreeHTResult(
            reconstructed=x_rec,
            factors=factors,
            stats=stats,
        )

    def reconstruct(self) -> np.ndarray:
        """
        鍏煎鏃х殑 dense path锛涘綋鍓嶉噸寤哄櫒搴旈€氳繃 get_tensor_network() 鏀剁缉閲嶅缓銆?        """
        if self.reconstruction_dense is None:
            raise ValueError("Model must be fitted before reconstruct().")
        return self.reconstruction_dense

    def get_tensor_network(self) -> TensorNetwork:
        if not getattr(self, "fitted", False):
            raise ValueError("Model must be fitted before calling get_tensor_network().")
        if self._tensor_network is None:
            raise ValueError("TensorNetwork is not prepared. Did _fit() run?")
        return self._tensor_network

    def _build_dense_tensor_network(self, dense: np.ndarray) -> TensorNetwork:
        dense = np.asarray(dense)
        ndim = dense.ndim

        output_indices = tuple(f"out_{i}" for i in range(ndim))
        # 鍗曡妭鐐癸細indices 涓?output_indices 涓€鑷?=> contract 鍚庡氨鏄緭鍑烘湰韬?
        node = TensorNetworkNode(
            name="dense_reconstruction",
            tensor=dense,
            indices=output_indices,
        )
        return TensorNetwork(nodes=(node,), output_indices=output_indices)

    # ====== 浣犲師鏂囦欢閲岀殑 _reconstruct_tf/_get_tf_frame/permute_to_order 绛変繚鎸佷笉鍔?======
    def _reconstruct_tf(
        self,
        transfer: List[Any],
        children: np.ndarray,
        mac: MACounter,
        sz_tf: Tuple[int, ...],
        root_node: int,
        is_leaf: np.ndarray,
        node_nat: List[List[int]],
    ) -> np.ndarray:
        lc, rc = children[root_node]
        lc = int(lc)
        rc = int(rc)

        fl = self._get_tf_frame(lc, transfer, children, sz_tf, is_leaf, node_nat,mac=mac)
        fr = self._get_tf_frame(rc, transfer, children, sz_tf, is_leaf, node_nat,mac=mac)

        b_root = transfer[root_node]
        tmp = mac.matmul(fl, b_root)
        z = mac.matmul(tmp, fr.T)

        raw_order = node_nat[lc] + node_nat[rc]
        target_order = list(range(len(sz_tf)))

        z_raw = np.reshape(z, [sz_tf[i] for i in raw_order], order="F")
        return permute_to_order(z_raw, raw_order, target_order)

    def _get_tf_frame(
        self,
        node: int,
        transfer: List[Any],
        children: np.ndarray,
        sz_tf: Tuple[int, ...],
        is_leaf: np.ndarray,
        node_nat: List[List[int]],
        mac: MACounter,
    ) -> np.ndarray:
        if is_leaf[node]:
            dim_k = node_nat[node][0]
            return np.eye(sz_tf[dim_k])

        lc, rc = children[node]
        lc = int(lc)
        rc = int(rc)

        fl = self._get_tf_frame(lc, transfer, children, sz_tf, is_leaf, node_nat,mac=mac)
        fr = self._get_tf_frame(rc, transfer, children, sz_tf, is_leaf, node_nat,mac=mac)

        b_t = transfer[node]
        r_t = b_t.shape[2]

        n_l = fl.shape[0]
        n_r = fr.shape[0]

        f = np.zeros((n_l * n_r, r_t), dtype=b_t.dtype)
        for kk in range(r_t):
            tmp = mac.matmul(fl, b_t[:, :, kk])
            tmp2 = mac.matmul(tmp, fr.T)
            f[:, kk] = np.reshape(tmp2, n_l * n_r, order="F")

        return f
