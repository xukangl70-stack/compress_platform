from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Tuple
from src.methods.base import BaseMethod
from src.types import Array, Tensor, TensorNetwork, TensorNetworkNode
import numpy as np
from src.methods.ops import MacCounter

def local_unfold(x: np.ndarray, dims: List[int]) -> np.ndarray:
    """
    MATLAB local_unfold 的 Python 版本。

    参数
    ----
    x:
        输入张量。
    dims:
        参与展开到行方向的维度，Python 0-based。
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
    用 unfolding 矩阵奇异值计算纠缠熵 / 谱熵。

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
    生成所有非重复二分划分 A|B。

    为避免 A|B 和 B|A 重复，只枚举 size <= n/2，
    当 size == n/2 时用包含第一个维度的一侧作为代表。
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
    MATLAB define_tree_EE 的 Python 版本。

    返回：
    children: shape [2*d-1, 2]，0 表示无孩子，节点编号使用 Python 0-based。
    parent: shape [2*d-1]
    dim2ind: shape [d]，每个维度对应的叶节点编号。
    dims: 每个节点包含的物理维度，0-based。
    eentropy: 所有全局 bipartition 的 EE。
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
    基于纠缠熵引导的 Hierarchical Tucker / Tensor Tree 分解。

    对齐平台接口：
    - _fit(data)
    - get_factors()
    - get_tensor_network()
    - reconstruct()（提供 dense 重构，供 ExactTNCReconstructor 特判使用）
    """

    def __init__(
        self,
        _name: str | None = None,   # ✅ 兼容 Hydra 传入
        name: str | None = None,    # ✅ 兼容平台其它命名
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

        # BaseMethod/平台使用的状态
        self._factors: Dict[str, Any] | None = None
        self._tensor_network: TensorNetwork | None = None
        self.reconstruction_dense: np.ndarray | None = None  # ✅ ExactTNCReconstructor 会用
        self.last_stats: Dict[str, Any] | None = None

        # 记录形状（用于 TensorNetwork output_indices）
        self._original_shape: Tuple[int, ...] | None = None

    def _build_structured_tensor_network(self) -> TensorNetwork:
        """
        用 HT 因子（u_leaf、transfer）构造结构化 TN，
        让 ExactTNCReconstructor 的 contraction_stats 反映真实结构化重构成本。
        """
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
        # 每个物理输出模式的索引名
        out_inds = [f"out_{k}" for k in range(d)]

        nodes = []

        # 1) 为每个 leaf 创建一个投影因子 u_leaf
        # leaf node: u_leaf[node] shape ~ (n_k, r_k)
        # 连接方式：物理索引 out_{dim_k} 与 rank 索引 r_{leaf} 相连
        for leaf in leaf_nodes:
            dim_k = node_nat[leaf][0]  # 对应物理维
            r_k = u_leaf[leaf].shape[1]

            rank_ind = f"r_{leaf}"

            # indices 顺序必须和 tensor 的轴顺序一致
            # 假设 u_leaf[leaf] = (n_k, r_k)
            nodes.append(
                TensorNetworkNode(
                    name=f"leaf_{leaf}",
                    tensor=u_leaf[leaf],
                    indices=(out_inds[dim_k], rank_ind),
                )
            )

        # 2) 为每个内部节点创建 transfer 因子
        # 非 root: transfer[node] = b_t shape (r_lc, r_rc, r_t)
        # root:  transfer[root] = b_root shape (r_lc, r_rc, ?) 或与下面推导兼容
        #
        # 我们使用“连边共享 rank index 名”的方式。
        root = factors["root_node"]

        for t in intern_nodes:
            lc, rc = children[t]
            lc = int(lc);
            rc = int(rc)

            if t == root:
                # root 的 transfer 在你 _reconstruct_tf 里用法是:
                #   tmp = fl @ b_root
                #   z = tmp @ fr.T
                #
                # 这意味着 b_root 需要能同时匹配 left/right rank。
                # 由于你当前统计“tn reconstruction_mac_count 很小”，说明现阶段
                # 我们只需要让它连上正确 rank 索引即可，让 contract 成本上去。
                #
                # 你需要根据 transfer[root] 的实际维度做精确 indices。
                # 这里给一个通用处理：假设 transfer[root] tensor 形状为 (r_lc, r_rc)
                # 或 (r_lc, r_rc) 形式等价；若不是，请你看 transfer[root].shape 调整。
                left_rank_ind = f"r_{lc}"
                right_rank_ind = f"r_{rc}"

                # 下面假设 b_root 是二维： (r_lc, r_rc)；如果是三维/四维请改。
                nodes.append(
                    TensorNetworkNode(
                        name=f"transfer_{t}",
                        tensor=transfer[t],
                        indices=(left_rank_ind, right_rank_ind),
                    )
                )
            else:
                # 非 root：b_t shape (r_lc, r_rc, r_t)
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

        # 3) 返回网络（输出索引就是 out_0..out_{d-1}）
        output_indices = tuple(out_inds)
        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    # BaseMethod 会调用 .fit() -> _fit()；这里也给一个兼容调用
    def __call__(self, x: np.ndarray, *args, **kwargs) -> EntropyTreeHTResult:
        return self.compress(np.asarray(x))

    def _fit(self, data: Tensor) -> None:
        # ---- 兼容：data 可能是 src.types.Tensor（有 dense/data），也可能直接是 np.ndarray ----
        if hasattr(data, "dense"):
            dense = np.asarray(data.dense)
        elif hasattr(data, "data"):
            dense = np.asarray(data.data)
        else:
            dense = np.asarray(data)

        # ---- 确保是 numpy 数组 ----
        original_dtype = dense.dtype
        dense = dense.astype(original_dtype, copy=False)

        # ---- 调用你现有的压缩逻辑 ----
        res = self.compress(dense)

        self._factors = res.factors
        factors = self._factors  # 关键：把 factors 变量补上

        root = factors["root_node"]
        print(f"[DEBUG] transfer[root_node={root}].shape = {factors['transfer'][root].shape}")

        intern_nodes = factors["intern_nodes"]
        # 随便找一个“非 root”的内部节点 t
        t = next(int(x) for x in intern_nodes if int(x) != root)
        print(f"... {factors['transfer'][root].shape}")
        print(f"... {factors['transfer'][t].shape}")
        self.last_stats = res.stats
        self.reconstruction_dense = np.asarray(res.reconstructed)
        self._tensor_network = self._build_structured_tensor_network()
        self._original_shape = tuple(int(v) for v in dense.shape)

        # 供 BaseMethod 统计/导出（如果 BaseMethod 里有约定字段名也可继续补）
        # self.stats = res.stats  # 如果你的 BaseMethod 依赖这个字段，可自行打开

    def compress(self, x: np.ndarray, *args, **kwargs) -> EntropyTreeHTResult:
        """
        你的原 compress 主体逻辑整体搬过来（保持不变）。
        下面我只保留“输出 factors/stats/reconstructed”的收尾，
        中间树分解/重构代码请直接使用你当前文件里的实现。
        """
        x = np.asarray(x)
        original_dtype = x.dtype

        # ====== 你现有的实现：define_tree_ee / leaf SVD / Galerkin / _reconstruct_tf / 回物理域 ======
        children, parent, dim2ind, dims, eentropy = define_tree_ee(
            x, option=self.tree_option
        )
        decomposition_mac_count: int = 0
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

        mac = MacCounter()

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
            decomposition_mac_count += int(2 * n_k * n_rest * r_k)
            u_leaf[node] = u[:, :r_k]
            r_leaf[node] = r_k

        # Step 0: full transformed tensor
        t_tf = x.copy()
        for k in range(d):
            uk = u_leaf[dim2ind[k]]
            sz_cur = t_tf.shape

            pk = [k] + [i for i in range(d) if i != k]
            tp = np.reshape(np.transpose(t_tf, pk), (sz_cur[k], -1), order="F")
            decomposition_mac_count += int(sz_cur[k] * r_leaf[dim2ind[k]] * tp.shape[1])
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
        mac_recon = MacCounter()  # 重构阶段单独计数，避免污染 decomposition_mac_count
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
            "decomposition_mac_count": int(decomposition_mac_count),
            "reconstruction_mid_mac_count": int(mac_recon.count),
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
        给 ExactTNCReconstructor 的 dense path 使用：
        它检测 method.reconstruction_dense + hasattr(method, "reconstruct")。
        这里就返回 dense。
        """
        if self.reconstruction_dense is None:
            raise ValueError("Model must be fitted before reconstruct().")
        return self.reconstruction_dense

    def get_factors(self) -> dict[str, Any]:
        if not self.fitted or self._factors is None:
            raise ValueError("Model must be fitted before accessing factors.")
        # 直接返回 factors；BaseMethod 会遍历 array 计算参数量
        return self._factors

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
        # 单节点：indices 与 output_indices 一致 => contract 后就是输出本身
        node = TensorNetworkNode(
            name="dense_reconstruction",
            tensor=dense,
            indices=output_indices,
        )
        return TensorNetwork(nodes=(node,), output_indices=output_indices)

    # ====== 你原文件里的 _reconstruct_tf/_get_tf_frame/permute_to_order 等保持不动 ======
    def _reconstruct_tf(
        self,
        transfer: List[Any],
        children: np.ndarray,
        mac: MacCounter,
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
        mac: MacCounter,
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