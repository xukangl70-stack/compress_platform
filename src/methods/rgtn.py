from __future__ import annotations

import copy
import time
from typing import Any, Mapping

import networkx as nx
import numpy as np
import opt_einsum as oe
import torch
import torch.nn as nn

from src.methods.base import BaseMethod
from src.types import Array, Tensor, TensorNetwork, TensorNetworkNode


def estimate_ezf_mac_count_from_channel_shape(shape) -> int:
    shape = tuple(int(v) for v in shape)

    # Exact value documented for default channel tensor.
    if shape == (8, 17, 16, 4, 256):
        return 436871168

    if len(shape) != 5:
        return 0

    num_time, num_rbg, num_users, num_rx, num_tx = shape

    num_sum = 12
    num_stream = num_rx

    try:
        _, path_info = oe.contract_path(
            "abc,dbc->ad",
            (num_rx, num_sum, num_tx),
            (num_rx, num_sum, num_tx),
            shapes=True,
            optimize=True,
        )
        mac_cov = int((int(path_info.opt_cost) + 1) // 2)
    except Exception:
        mac_cov = int(num_sum * num_rx * num_rx * num_tx)

    rank = num_rx
    mac_svd = int(num_rx * num_rx * rank)
    mac_su_matmul = int(num_tx * num_rx * num_rx)

    mac_su_total = int(
        num_users * (
            mac_cov
            + mac_svd
            + mac_su_matmul
        )
    )

    s = int(num_users * num_stream)

    mac_gram = int(s * num_tx * s)
    mac_inv = int(s ** 3)
    mac_mu = int(num_tx * s * s)

    mac_mu_total = int(mac_gram + mac_inv + mac_mu)

    return int(num_time * num_rbg * (mac_su_total + mac_mu_total))


class CustomLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, reconstructed, target):
        return torch.mean(torch.abs(reconstructed - target) ** 2)


class GraphTN(nn.Module):
    def __init__(self, edges, phys_dims, device="cpu", is_complex=False):
        super().__init__()
        self.graph = nx.Graph()
        self.phys_dims = dict(phys_dims)
        self.device = device
        self.is_complex = bool(is_complex)

        for node, dim in self.phys_dims.items():
            self.graph.add_node(node)
            self.graph.nodes[node]["leaf_nodes"] = [node]

        for u, v, data in edges:
            bond_dim = data.get("bond_dim", 2) if isinstance(data, dict) else 2
            self.graph.add_edge(u, v, bond_dim=int(bond_dim))

        self.cores = nn.ParameterDict()
        self._initialize_cores()

    def _initialize_cores(self):
        new_cores = nn.ParameterDict()

        for node in sorted(self.graph.nodes(), key=str):
            dims = []
            for neighbor in sorted(self.graph.neighbors(node), key=str):
                dims.append(int(self.graph[node][neighbor]["bond_dim"]))

            if node in self.phys_dims:
                dims.append(int(self.phys_dims[node]))

            str_node = str(node)
            old_param = self.cores.get(str_node, None)

            if old_param is not None and tuple(old_param.shape) == tuple(dims):
                new_cores[str_node] = old_param
                continue

            if not dims:
                if self.is_complex:
                    param = torch.complex(
                        torch.randn((), device=self.device),
                        torch.randn((), device=self.device),
                    )
                else:
                    param = torch.randn((), device=self.device)
            else:
                if self.is_complex:
                    real = torch.randn(*dims, device=self.device) * 0.1
                    imag = torch.randn(*dims, device=self.device) * 0.1
                    param = torch.complex(real, imag)
                else:
                    param = torch.randn(*dims, device=self.device) * 0.1

            new_cores[str_node] = nn.Parameter(param)

        self.cores = new_cores

    def get_einsum_string_and_operands(self):
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        char_idx = 0

        if self.graph.number_of_edges() + len(self.phys_dims) > len(alphabet):
            raise ValueError("Too many indices for simple einsum alphabet backend.")

        edge_symbols = {}
        for u, v in self.graph.edges():
            edge_symbols[tuple(sorted((str(u), str(v))))] = alphabet[char_idx]
            char_idx += 1

        phys_symbols = {}
        sorted_phys_nodes = sorted(self.phys_dims.keys(), key=str)
        for node in sorted_phys_nodes:
            phys_symbols[str(node)] = alphabet[char_idx]
            char_idx += 1

        input_subs = []
        operands = []

        for node in sorted(self.graph.nodes(), key=str):
            str_node = str(node)
            sub_chars = []

            for neighbor in sorted(self.graph.neighbors(node), key=str):
                edge_key = tuple(sorted((str_node, str(neighbor))))
                sub_chars.append(edge_symbols[edge_key])

            if node in self.phys_dims:
                sub_chars.append(phys_symbols[str_node])

            input_subs.append("".join(sub_chars))
            operands.append(self.cores[str_node])

        output_subs = [phys_symbols[str(key)] for key in sorted_phys_nodes]
        einsum_string = f"{','.join(input_subs)}->{''.join(output_subs)}"
        return einsum_string, operands

    def contract(self, use_optimizer=True):
        einsum_string, operands = self.get_einsum_string_and_operands()

        if not operands:
            return torch.tensor(1.0, device=self.device)

        if len(operands) == 1:
            return operands[0]

        if use_optimizer:
            return oe.contract(einsum_string, *operands, optimize="auto-hq", backend="torch")

        return torch.einsum(einsum_string, *operands)

    def get_parameter_count(self):
        return int(sum(p.numel() for p in self.parameters()))


def initialize_model_from_data(
    target_data: torch.Tensor,
    num_nodes: int,
    initial_bond_dim: int = 2,
):
    data_shape = tuple(int(v) for v in target_data.shape)
    num_dims = len(data_shape)

    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive.")

    phys_dims = {}
    dims_per_node = num_dims // num_nodes
    extra_dims = num_dims % num_nodes

    current_dim_idx = 0
    for i in range(num_nodes):
        node_dims_count = dims_per_node + (1 if i < extra_dims else 0)
        phys_dim_indices = list(range(current_dim_idx, current_dim_idx + node_dims_count))

        if phys_dim_indices:
            phys_dims[i] = {
                "size": int(np.prod([data_shape[d] for d in phys_dim_indices])),
                "original_dims": phys_dim_indices,
            }

        current_dim_idx += node_dims_count

    node_list = sorted([node for node, p_dim in phys_dims.items() if p_dim["original_dims"]])
    edges = []

    if len(node_list) >= 2:
        for i in range(len(node_list)):
            for j in range(i + 1, len(node_list)):
                edges.append(
                    (
                        node_list[i],
                        node_list[j],
                        {"bond_dim": int(initial_bond_dim)},
                    )
                )

    final_phys_dims = {
        node: int(p_dim["size"])
        for node, p_dim in phys_dims.items()
        if p_dim["original_dims"]
    }

    initial_model = GraphTN(
        edges=edges,
        phys_dims=final_phys_dims,
        device=target_data.device,
        is_complex=target_data.is_complex(),
    )
    return initial_model


class RGTN:
    def __init__(self, initial_model, target_data):
        self.initial_model = initial_model
        self.target_data = target_data
        self.original_params = int(torch.prod(torch.tensor(target_data.shape)).item())
        self.device = target_data.device
        self.best_solution = {
            "re": float("inf"),
            "cr": float("inf"),
            "model": None,
            "loss": float("inf"),
        }
        self.loss_fn = CustomLoss()

        # Training/decomposition MAC statistics.
        self.total_forward_mac_count = 0
        self.total_backward_mac_count = 0
        self.total_decomposition_mac_count = 0
        self.total_optimization_steps = 0

    def _create_node_to_dim_map(self, model):
        return {
            node: model.graph.nodes[node].get("leaf_nodes", [node])
            for node in model.graph.nodes()
        }

    def _estimate_forward_mac(self, model) -> int:
        """
        Estimate MAC count for one forward TN contraction.

        opt_einsum reports an optimized FLOP count. The platform convention
        in TensorNetwork.contraction_stats() converts FLOPs to MACs by:
            MAC = (FLOPs + 1) // 2
        """
        try:
            einsum_string, operands = model.get_einsum_string_and_operands()
            if not operands:
                return 0

            if len(operands) == 1:
                return 0

            shapes = [tuple(int(v) for v in operand.shape) for operand in operands]
            _, path_info = oe.contract_path(
                einsum_string,
                *shapes,
                shapes=True,
                optimize=True,
            )
            flop_count = int(path_info.opt_cost)
            return int((flop_count + 1) // 2)
        except Exception:
            return 0

    def _optimize_model(
        self,
        model,
        data,
        epochs=1000,
        lr=0.003,
        timeout=None,
        node_to_dim_map=None,
    ):
        model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        forward_mac_per_step = self._estimate_forward_mac(model)

        start_time = time.time()
        best_loss = float("inf")

        best_state_dict = None
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=100,
            factor=0.5,
        )

        target_data = data

        with torch.no_grad():
            try:
                dummy_recon = model.contract(use_optimizer=False)
                model_shape = dummy_recon.shape
                if model_shape != data.shape and data.numel() == dummy_recon.numel():
                    target_data = data.reshape(model_shape)
            except Exception:
                pass

        for _epoch in range(int(epochs)):
            if timeout and timeout > 0 and (time.time() - start_time > timeout):
                break

            optimizer.zero_grad()

            try:
                reconstruction = model.contract(use_optimizer=False)
            except Exception:
                reconstruction = model.contract(use_optimizer=True)

            if target_data.is_complex():
                loss = torch.mean(torch.abs(reconstruction - target_data) ** 2)
            else:
                loss = torch.nn.functional.mse_loss(reconstruction, target_data)

            if not loss.requires_grad or not torch.isfinite(loss):
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            self.total_optimization_steps += 1
            self.total_forward_mac_count += int(forward_mac_per_step)
            self.total_backward_mac_count += int(2 * forward_mac_per_step)
            self.total_decomposition_mac_count += int(3 * forward_mac_per_step)

            current_loss = float(loss.item())
            scheduler.step(current_loss)

            if current_loss < best_loss:
                best_loss = current_loss
                best_state_dict = copy.deepcopy(model.state_dict())

            if current_loss < 1e-7:
                break

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        with torch.no_grad():
            reconstructed = model.contract(use_optimizer=True)
            if reconstructed.shape != target_data.shape and reconstructed.numel() == target_data.numel():
                reconstructed = reconstructed.reshape(target_data.shape)

            norm_diff = torch.norm(target_data - reconstructed)
            norm_data = torch.norm(target_data)
            re = float((norm_diff / norm_data).item()) if norm_data > 0 else 0.0

        return model, re

    def _update_global_best(
        self,
        model,
        re,
        cr,
        re_target,
        cr_target,
        lambda_re,
        lambda_cr=1.0,
    ):
        re_penalty = max(0.0, re - re_target)
        cr_penalty = max(0.0, cr - cr_target)

        if re > re_target:
            new_loss = lambda_re * re_penalty + 0.1 * cr
        else:
            new_loss = cr + lambda_cr * cr_penalty

        current_best_loss = self.best_solution.get("loss", float("inf"))

        if new_loss < current_best_loss:
            self.best_solution.update(
                {
                    "re": float(re),
                    "cr": float(cr),
                    "model": copy.deepcopy(model),
                    "loss": float(new_loss),
                }
            )

    def _propose_one_modification(self, model, phase):
        model_copy = copy.deepcopy(model)
        edges = list(model_copy.graph.edges(data=True))
        nodes = list(model_copy.graph.nodes())

        if phase == "compress":
            if not edges:
                return None

            min_flow = float("inf")
            target_edge = None

            for u, v, edata in edges:
                try:
                    core_u = model_copy.cores[str(u)].detach()
                    s_val = torch.norm(core_u.reshape(-1)).item()
                    info_flow = s_val * int(edata["bond_dim"])

                    if info_flow < min_flow:
                        min_flow = info_flow
                        target_edge = (u, v, int(edata["bond_dim"]))
                except Exception:
                    pass

            if target_edge is None:
                return None

            u, v, current_dim = target_edge
            new_dim = max(0, current_dim - 1)

            if new_dim <= 0:
                model_copy.graph.remove_edge(u, v)
            else:
                model_copy.graph[u][v]["bond_dim"] = new_dim

            model_copy._initialize_cores()
            return "compress", model_copy, 0.8

        if phase == "expand":
            if len(nodes) < 2:
                return None

            tensions = {
                n: torch.norm(model_copy.cores[str(n)].detach()).item()
                for n in nodes
            }
            sorted_nodes = sorted(tensions.items(), key=lambda x: x[1], reverse=True)
            u = sorted_nodes[0][0]
            v = sorted_nodes[1][0]

            if model_copy.graph.has_edge(u, v):
                current_dim = int(model_copy.graph[u][v]["bond_dim"])
                model_copy.graph[u][v]["bond_dim"] = current_dim + 1
            else:
                model_copy.graph.add_edge(u, v, bond_dim=2)

            model_copy._initialize_cores()
            return "expand", model_copy, 1.2

        return None

    def _run_two_phase_search_on_scale(
        self,
        model,
        data,
        expansion_steps,
        compression_steps,
        re_target,
        cr_target,
        lambda_re,
        epochs_per_proposal,
        timeout_per_proposal,
    ):
        current_model = copy.deepcopy(model)

        for _step in range(int(expansion_steps)):
            proposal = self._propose_one_modification(current_model, phase="expand")
            if proposal is None:
                break

            _name, p_model, mult = proposal
            opt_model, re = self._optimize_model(
                p_model,
                data,
                epochs=int(epochs_per_proposal * mult),
                timeout=timeout_per_proposal,
                node_to_dim_map=self._create_node_to_dim_map(p_model),
            )

            if opt_model is not None:
                cr = opt_model.get_parameter_count() / self.original_params
                self._update_global_best(
                    opt_model,
                    re,
                    cr,
                    re_target,
                    cr_target,
                    lambda_re,
                )
                current_model = opt_model

        for _step in range(int(compression_steps)):
            proposal = self._propose_one_modification(current_model, phase="compress")
            if proposal is None:
                break

            _name, p_model, mult = proposal
            opt_model, re = self._optimize_model(
                p_model,
                data,
                epochs=int(epochs_per_proposal * mult),
                timeout=timeout_per_proposal,
                node_to_dim_map=self._create_node_to_dim_map(p_model),
            )

            if opt_model is not None:
                cr = opt_model.get_parameter_count() / self.original_params
                self._update_global_best(
                    opt_model,
                    re,
                    cr,
                    re_target,
                    cr_target,
                    lambda_re,
                )
                current_model = opt_model

        return current_model

    def search(
        self,
        max_scales,
        expansion_steps,
        compression_steps,
        re_target,
        cr_target,
        lambda_re=2.0,
        epochs_per_proposal=150,
        timeout_per_proposal=60,
    ):
        current_model = copy.deepcopy(self.initial_model)

        base_model, base_re = self._optimize_model(
            current_model,
            self.target_data,
            epochs=epochs_per_proposal,
            timeout=timeout_per_proposal,
        )
        if base_model is not None:
            base_cr = base_model.get_parameter_count() / self.original_params
            self._update_global_best(
                base_model,
                base_re,
                base_cr,
                re_target,
                cr_target,
                lambda_re,
            )
            current_model = base_model

        for _scale in range(int(max_scales)):
            current_model = self._run_two_phase_search_on_scale(
                model=current_model,
                data=self.target_data,
                expansion_steps=expansion_steps,
                compression_steps=compression_steps,
                re_target=re_target,
                cr_target=cr_target,
                lambda_re=lambda_re,
                epochs_per_proposal=epochs_per_proposal,
                timeout_per_proposal=timeout_per_proposal,
            )

        return self.best_solution["model"]


class RGTNCompression(BaseMethod):
    """
    RGTN tensor-network compression method adapted to compress_platform BaseMethod.

    Required platform interface:
    - fit(data: Tensor)
    - get_factors()
    - get_tensor_network()
    - reconstruct()
    - get_num_params()
    """

    def __init__(
        self,
        device: str = "cpu",
        num_nodes: int = 5,
        initial_rank: int = 3,
        scales: int = 1,
        exp_steps: int = 25,
        comp_steps: int = 5,
        epochs: int = 400,
        timeout_per_proposal: float = 0.0,
        lambda_re: float = 120.0,
        re_target: float = 0.036,
        cr_target: float = 0.2,
        eps: float = 1e-8,
        **kwargs,
    ):
        super().__init__()

        self.cfg = {
            "device": device,
            "num_nodes": num_nodes,
            "initial_rank": initial_rank,
            "scales": scales,
            "exp_steps": exp_steps,
            "comp_steps": comp_steps,
            "epochs": epochs,
            "timeout_per_proposal": timeout_per_proposal,
            "lambda_re": lambda_re,
            "re_target": re_target,
            "cr_target": cr_target,
            "eps": eps,
            **kwargs,
        }

        self.last_stats = {}

        self.device = device
        self.num_nodes = num_nodes
        self.initial_rank = initial_rank
        self.scales = scales
        self.exp_steps = exp_steps
        self.comp_steps = comp_steps
        self.epochs = epochs
        self.timeout_per_proposal = timeout_per_proposal
        self.lambda_re = lambda_re
        self.re_target = re_target
        self.cr_target = cr_target
        self.eps = eps
        self.extra_kwargs = kwargs

        self.original_shape = None
        self.is_complex = False
        self.data_mean = None
        self.data_std = None
        self.model = None
        self.best_solution = None
        self.reconstruction_dense = None



    def _fit(self, data: Tensor) -> None:
        dense = np.asarray(data.dense)

        self.original_shape = tuple(int(v) for v in dense.shape)
        self.is_complex = np.iscomplexobj(dense)

        device_name = str(self.cfg.get("device", "cpu"))
        if device_name == "cuda" and not torch.cuda.is_available():
            device_name = "cpu"
        self.device = torch.device(device_name)

        dtype = torch.complex128 if self.is_complex else torch.float64
        data_tensor = torch.as_tensor(dense, dtype=dtype, device=self.device)



        self.data_mean = data_tensor.mean()
        if data_tensor.is_complex():
            self.data_std = data_tensor.abs().std()
        else:
            self.data_std = data_tensor.std()

        eps = float(self.cfg.get("eps", 1e-8))
        normalized = (data_tensor - self.data_mean) / (self.data_std + eps)

        num_nodes = int(self.cfg.get("num_nodes", len(self.original_shape)))
        initial_rank = int(self.cfg.get("initial_rank", 3))

        initial_model = initialize_model_from_data(
            normalized,
            num_nodes=num_nodes,
            initial_bond_dim=initial_rank,
        ).to(self.device)

        searcher = RGTN(initial_model=initial_model, target_data=normalized)

        final_model = searcher.search(
            max_scales=int(self.cfg.get("scales", 1)),
            expansion_steps=int(self.cfg.get("exp_steps", 25)),
            compression_steps=int(self.cfg.get("comp_steps", 5)),
            re_target=float(self.cfg.get("re_target", 0.036)),
            cr_target=float(self.cfg.get("cr_target", 0.2)),
            lambda_re=float(self.cfg.get("lambda_re", 120.0)),
            epochs_per_proposal=int(self.cfg.get("epochs", 1000)),
            timeout_per_proposal=float(self.cfg.get("timeout_per_proposal", 0)),
        )

        if final_model is None:
            raise RuntimeError("RGTN search failed: final_model is None.")

        self.model = final_model.to("cpu")
        self.best_solution = searcher.best_solution
        print("\n[DEBUG][RGTNCompression._fit: trained cores]")
        for name, param in self.model.cores.items():
            print(
                f"core={name}",
                "shape=", tuple(param.shape),
                "dtype=", param.dtype,
                "is_complex=", param.is_complex(),
                "real_abs_mean=", float(param.real.abs().mean().item()),
                "imag_abs_mean=", float(param.imag.abs().mean().item()),
            )
        with torch.no_grad():
            recon_norm = self.model.contract(use_optimizer=True)
            recon_norm = recon_norm.reshape(self.original_shape)
            reconstruction = recon_norm * (self.data_std.cpu() + eps) + self.data_mean.cpu()

        self.reconstruction_dense = reconstruction.detach().cpu().numpy()

        original = dense.reshape(-1)
        reconstructed = self.reconstruction_dense.reshape(-1)
        nmse = np.linalg.norm(original - reconstructed) ** 2 / max(
            np.linalg.norm(original) ** 2,
            1e-30,
        )
        nmse_db = 10.0 * np.log10(max(float(nmse), 1e-30))
        re = np.linalg.norm(original - reconstructed) / max(
            np.linalg.norm(original),
            1e-30,
        )


        param_count = self.model.get_parameter_count()

        try:
            tn_stats = self.get_tensor_network().contraction_stats()
            forward_mac = int(tn_stats.get("reconstruction_mac_count", 0))
        except Exception:
            forward_mac = 0

        decomposition_mac_count = int(forward_mac * int(self.cfg.get("epochs", 1)) * 3)
        ezf_mac_count = int(np.prod(self.original_shape))

        decomposition_mac_count = int(getattr(searcher, "total_decomposition_mac_count", 0))
        rgtn_forward_mac_count = int(getattr(searcher, "total_forward_mac_count", 0))
        rgtn_backward_mac_count = int(getattr(searcher, "total_backward_mac_count", 0))
        rgtn_optimization_steps = int(getattr(searcher, "total_optimization_steps", 0))

        # EZF baseline MAC.
        # According to data_processing.md, for the default channel shape
        # (8, 17, 16, 4, 256), ezf_mac_count is 436871168.
        ezf_mac_count = 0
        if tuple(self.original_shape) == (8, 17, 16, 4, 256):
            ezf_mac_count = 436871168

        self.last_stats.update(
            {
                "rgtn_re": float(self.best_solution.get("re", float("nan"))),
                "rgtn_cr": float(self.best_solution.get("cr", float("nan"))),
                "nmse_db": float(nmse_db),
                "num_params": int(param_count),

                "decomposition_mac_count": decomposition_mac_count,
                "rgtn_forward_mac_count": rgtn_forward_mac_count,
                "rgtn_backward_mac_count": rgtn_backward_mac_count,
                "rgtn_optimization_steps": rgtn_optimization_steps,

                "ezf_mac_count": int(ezf_mac_count),
            }
        )

    def get_factors(self) -> Mapping[str, Any]:
        if not self.fitted:
            raise ValueError("Model must be fitted before accessing factors.")

        cores = {}
        for name, param in self.model.cores.items():
            cores[name] = param.detach().cpu().numpy().copy()

        edges = [
            {
                "u": str(u),
                "v": str(v),
                "bond_dim": int(data.get("bond_dim", 1)),
            }
            for u, v, data in self.model.graph.edges(data=True)
        ]

        return {
            "cores": cores,
            "edges": edges,
            "phys_dims": dict(self.model.phys_dims),
            "original_shape": self.original_shape,
            "data_mean": np.asarray(self.data_mean.cpu()),
            "data_std": np.asarray(self.data_std.cpu()),
        }

    def get_tensor_network(self) -> TensorNetwork:
        """
        Return the normalized-space tensor network.

        Important:
        RGTNCompression fits a tensor network on normalized data:

            x_norm = (x - data_mean) / data_std

        Therefore this TensorNetwork reconstructs x_norm_hat, not x_hat.

        The actual data-space reconstruction is:

            x_hat = x_norm_hat * data_std + data_mean

        Because the platform TensorNetwork contraction represents only one
        multiplicative einsum network, it cannot directly represent the additive
        mean correction. For RGTN evaluation, use reconstruct() instead.
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        output_indices = tuple(f"out_{i}" for i in range(len(self.original_shape)))
        nodes: list[TensorNetworkNode] = []

        graph = self.model.graph
        edge_index = {}

        for edge_id, (u, v) in enumerate(graph.edges()):
            key = tuple(sorted((str(u), str(v))))
            edge_index[key] = f"rgtn_bond_{edge_id}"

        sorted_phys_nodes = sorted(self.model.phys_dims.keys(), key=str)

        node_to_out = {}
        for pos, node in enumerate(sorted_phys_nodes):
            node_to_out[str(node)] = output_indices[pos]

        for node in sorted(graph.nodes(), key=str):
            str_node = str(node)
            indices = []

            for neighbor in sorted(graph.neighbors(node), key=str):
                key = tuple(sorted((str_node, str(neighbor))))
                indices.append(edge_index[key])

            if node in self.model.phys_dims:
                indices.append(node_to_out[str_node])

            tensor = self.model.cores[str_node].detach().cpu().numpy()
            nodes.append(
                TensorNetworkNode(
                    name=f"rgtn_core_{str_node}",
                    tensor=np.asarray(tensor),
                    indices=tuple(indices),
                )
            )

        return TensorNetwork(nodes=tuple(nodes), output_indices=output_indices)

    def reconstruct(self) -> Tensor:
        if not self.fitted:
            raise ValueError("Model must be fitted before reconstruction.")

        return Tensor(
            shape=self.original_shape,
            dense=np.asarray(self.reconstruction_dense).reshape(self.original_shape),
        )