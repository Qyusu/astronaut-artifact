from typing import List, Optional, Tuple, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class KFAOAnsatz(BaseVQEAnsatz):
    """Krylov-Filtered Alternating Operator Ansatz (KFAO).

    Each layer applies three operator blocks with shared scalar parameters (alpha, beta, gamma):
    - Diagonal one-body phases: exp(i alpha * sum_p omega_p Z_p) -> implemented by RZ with phi=-2*alpha*omega_p
    - Exchange block within spin sectors: exp(i beta * sum v_{ia} (XX+YY)) -> SingleExcitation with angle beta*v_{ia}
    - Diagonal two-body Jastrow: exp(i gamma * sum_{p<q} u_{pq} Z_p Z_q) -> IsingZZ with phi=-2*gamma*u_{pq}

    Weights omega_p, v_{ia}, u_{pq} are built automatically from topology heuristics and normalized
    to max |.|=1. Exchange and ZZ supports are pruned to maintain moderate degree.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        L (int, optional): Number of layers (depth). Defaults to 3.
        ex_avg_degree (int, optional): Target average degree driver for exchange sparsity. Defaults to 10.
        zz_avg_degree (int, optional): Target average degree driver for ZZ sparsity. Defaults to 10.
        tau_ex (float, optional): Relative threshold [0,1] for pruning exchange edges. Defaults to 0.1.
        tau_zz (float, optional): Relative threshold [0,1] for pruning ZZ pairs. Defaults to 0.1.
        ex_top_k (Optional[int], optional): Max virtual partners per occupied (per spin). If None, derived
            from ex_avg_degree as max(1, ex_avg_degree//2). Defaults to None.
        zz_range (Optional[int], optional): Max wire distance for ZZ pairs (p,q). If None, derived from
            zz_avg_degree as max(1, ceil(zz_avg_degree/2)). Defaults to None.
        spin_order (str, optional): Spin ordering across wires: {'interleaved','block'}. Defaults to 'interleaved'.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        ex_avg_degree: int = 10,
        zz_avg_degree: int = 10,
        tau_ex: float = 0.1,
        tau_zz: float = 0.1,
        ex_top_k: Optional[int] = None,
        zz_range: Optional[int] = None,
        spin_order: str = "interleaved",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L = max(1, int(L))
        self.ex_avg_degree = max(1, int(ex_avg_degree))
        self.zz_avg_degree = max(1, int(zz_avg_degree))
        self.tau_ex = max(0.0, min(1.0, float(tau_ex)))
        self.tau_zz = max(0.0, min(1.0, float(tau_zz)))
        self.ex_top_k = ex_top_k  # derive below if None
        self.zz_range = zz_range  # derive below if None
        self.spin_order = spin_order if spin_order in {"interleaved", "block"} else "interleaved"

        # Electrons and spin partition (closed-shell if only total available)
        ne_active = self._safe_int(self.hamiltonian.get_active_electrons())
        ne_total = self._safe_int(self.hamiltonian.get_electrons())
        ne = ne_active if ne_active > 0 else ne_total
        self.n_alpha = math.ceil(ne / 2)
        self.n_beta = math.floor(ne / 2)

        # Spin wire lists
        self.alpha_wires, self.beta_wires = self._build_spin_wires(self.n_qubits, self.spin_order)
        self.n_alpha = min(self.n_alpha, len(self.alpha_wires))
        self.n_beta = min(self.n_beta, len(self.beta_wires))

        # HF reference occupancy
        self.occ_alpha = self.alpha_wires[: self.n_alpha]
        self.virt_alpha = self.alpha_wires[self.n_alpha :]
        self.occ_beta = self.beta_wires[: self.n_beta]
        self.virt_beta = self.beta_wires[self.n_beta :]

        # Derived sparsity controls
        if self.ex_top_k is None:
            self.ex_top_k = max(1, self.ex_avg_degree // 2)
        if self.zz_range is None:
            self.zz_range = max(1, math.ceil(self.zz_avg_degree / 2))

        # Precompute index maps within spin sectors
        self.pos_alpha = {w: i for i, w in enumerate(self.alpha_wires)}
        self.pos_beta = {w: i for i, w in enumerate(self.beta_wires)}

        # Build weights
        self.omega: List[float] = self._build_omega()
        self.ex_edges_alpha: List[Tuple[int, int, float]] = self._build_exchange_edges(self.occ_alpha, self.virt_alpha, spin="alpha")
        self.ex_edges_beta: List[Tuple[int, int, float]] = self._build_exchange_edges(self.occ_beta, self.virt_beta, spin="beta")
        self.zz_pairs: List[Tuple[int, int, float]] = self._build_zz_pairs()

        # Parameter count: 3 scalars per layer
        self.n_params = 3 * self.L

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the KFAO ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare HF reference
        for w in self.occ_alpha:
            qml.PauliX(wires=w)
        for w in self.occ_beta:
            qml.PauliX(wires=w)

        # Layers
        for layer in range(self.L):
            a_idx = 3 * layer
            b_idx = 3 * layer + 1
            g_idx = 3 * layer + 2

            # Diagonal one-body: RZ on each wire with phi = -2 * alpha * omega
            alpha = params[a_idx]
            for w in range(self.n_qubits):
                qml.RZ(phi=-2.0 * alpha * self.omega[w], wires=w)

            # Exchange within spin sectors using SingleExcitation(phi = beta * v)
            beta = params[b_idx]
            for (i, a, v) in self.ex_edges_alpha:
                qml.SingleExcitation(phi=beta * v, wires=[i, a])
            for (i, a, v) in self.ex_edges_beta:
                qml.SingleExcitation(phi=beta * v, wires=[i, a])

            # Diagonal two-body Jastrow: IsingZZ with phi = -2 * gamma * u
            gamma = params[g_idx]
            for (p, q, u) in self.zz_pairs:
                qml.IsingZZ(phi=-2.0 * gamma * u, wires=[p, q])

    # ---------------------- Helpers ----------------------
    @staticmethod
    def _safe_int(x: Optional[int]) -> int:
        try:
            return int(x) if x is not None else 0
        except Exception:
            return 0

    @staticmethod
    def _build_spin_wires(n_qubits: int, spin_order: str) -> Tuple[List[int], List[int]]:
        if spin_order == "block":
            half = n_qubits // 2
            alpha = list(range(0, half))
            beta = list(range(half, n_qubits))
        else:  # interleaved
            alpha = [w for w in range(n_qubits) if w % 2 == 0]
            beta = [w for w in range(n_qubits) if w % 2 == 1]
        return alpha, beta

    def _build_omega(self) -> List[float]:
        # Smooth, spin-local ramp around the Fermi boundary; normalize to max |omega| = 1
        omega = [0.0] * self.n_qubits
        for wires, n_occ in [(self.alpha_wires, self.n_alpha), (self.beta_wires, self.n_beta)]:
            N = len(wires)
            if N == 0:
                continue
            boundary = n_occ - 0.5
            sigma = max(1.0, N / 6.0)
            vals: List[float] = []
            for w in wires:
                idx = self.pos_alpha[w] if w in self.pos_alpha else self.pos_beta[w]
                x = (idx - boundary) / sigma
                vals.append(math.tanh(x))  # in (-1,1)
            # write back
            for w, val in zip(wires, vals):
                omega[w] = float(val)
        # normalize
        maxabs = max([abs(x) for x in omega]) if self.n_qubits > 0 else 1.0
        if maxabs == 0.0:
            maxabs = 1.0
        omega = [x / maxabs for x in omega]
        return omega

    def _ex_weight(self, i_w: int, a_w: int, spin: str) -> float:
        if spin == "alpha":
            di = abs(self.pos_alpha[a_w] - self.pos_alpha[i_w])
        else:
            di = abs(self.pos_beta[a_w] - self.pos_beta[i_w])
        base = 1.0 / (1.0 + float(di))
        # favor near-Fermi excitations: boost when indices near boundary
        if spin == "alpha":
            bnd = self.n_alpha - 0.5
            i_idx = self.pos_alpha[i_w]
            a_idx = self.pos_alpha[a_w]
        else:
            bnd = self.n_beta - 0.5
            i_idx = self.pos_beta[i_w]
            a_idx = self.pos_beta[a_w]
        proximity = math.exp(-abs(i_idx - bnd) / 2.0) * math.exp(-abs(a_idx - bnd) / 2.0)
        return base * (0.7 + 0.3 * proximity)

    def _build_exchange_edges(self, occ: List[int], virt: List[int], spin: str) -> List[Tuple[int, int, float]]:
        if len(occ) == 0 or len(virt) == 0:
            return []
        edges: List[Tuple[int, int, float]] = []
        # For each occupied, choose top-k virtuals by weight with relative pruning
        for i in occ:
            cands: List[Tuple[float, int]] = []
            for a in virt:
                w = self._ex_weight(i, a, spin)
                cands.append((w, a))
            if len(cands) == 0:
                continue
            maxw = max(w for (w, _) in cands)
            thr = self.tau_ex * maxw
            cands = [(w, a) for (w, a) in cands if w >= thr]
            cands.sort(key=lambda t: t[0], reverse=True)
            topk = min(self.ex_top_k if self.ex_top_k is not None else 1, len(cands))
            for w, a in cands[:topk]:
                edges.append((i, a, w))
        # Normalize weights to max 1
        if len(edges) == 0:
            return []
        maxw_all = max(abs(w) for (_, _, w) in edges)
        if maxw_all <= 0.0:
            maxw_all = 1.0
        edges = [(i, a, float(w) / maxw_all) for (i, a, w) in edges]
        return edges

    def _zz_weight(self, p: int, q: int) -> float:
        d = abs(q - p)
        base = 1.0 / (1.0 + float(d))
        # Boost for pairs both occupied (strong Coulomb) and slight boost for occ-virt
        occ_set = set(self.occ_alpha + self.occ_beta)
        if p in occ_set and q in occ_set:
            return 1.2 * base
        if (p in occ_set) ^ (q in occ_set):
            return 1.0 * base
        return 0.8 * base

    def _build_zz_pairs(self) -> List[Tuple[int, int, float]]:
        pairs: List[Tuple[int, int, float]] = []
        if self.n_qubits < 2:
            return pairs
        # Candidate pairs up to distance zz_range
        cands: List[Tuple[float, Tuple[int, int]]] = []
        for p in range(self.n_qubits):
            for d in range(1, self.zz_range + 1):
                q = p + d
                if q < self.n_qubits:
                    w = self._zz_weight(p, q)
                    cands.append((w, (p, q)))
        if len(cands) == 0:
            return pairs
        maxw = max(w for (w, _) in cands)
        thr = self.tau_zz * maxw
        for w, (p, q) in cands:
            if w >= thr:
                pairs.append((p, q, w))
        if len(pairs) == 0:
            return []
        maxw_sel = max(abs(w) for (_, _, w) in pairs)
        if maxw_sel <= 0.0:
            maxw_sel = 1.0
        pairs = [(p, q, float(w) / maxw_sel) for (p, q, w) in pairs]
        return pairs
