from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class PDSAGLRJFinalAnsatz(BaseVQEAnsatz):
    """PD-SAG-LRJ (final): Front-Seed Pair-Doubles → Spin-Safe Gaussian → Low-Rank + Symmetric Residual Jastrow.

    Unitary order:
    |Psi> = U_PD(eta) · [∏_{c=1..C} U_G^{SA}(kappa^c, lambda^c)] · U_J^{LR}(a) · U_J^{res}(delta) |HF>.

    - Independent of the number of qubits; adapts to the Hamiltonian's qubit count.
    - Uses only MolecularHamiltonian.get_* methods.
    - No measurements; only state preparation and parametrized unitaries.

    Key hyperparameters (robust defaults chosen for accuracy vs. depth):
    - C: number of spin-adapted exchange cycles (default 2).
    - pair_range: PD occ-virt distance window (default 3).
    - max_pd_pairs: cap on number of PD modes (default adaptive ≤8).
    - g_range: exchange edge range (default 2).
    - j_range: residual Jastrow edge range (default 2).
    - topology: 'line' or 'ring' connectivity for spatial graphs (default 'line').
    - apply_hf_prep: prepare HF-like reference state (default True).
    - assume_closed_shell: derive occupied count from Ne/2 (default True).
    - R: number of low-rank LR modes (default 2).
    - lr_mode_type: 'dct' or 'localized' fixed, spin-symmetric weights v_{rp} (default 'dct').
    - lr_prune_tau: retain top-weight LR pairs until cumulative weight ≥ tau (default 0.90).
    - lr_impl: 'auto', 'sparse', or 'ancilla' (default 'auto').
    - ancilla_wire: optional wire index to use for ancilla-parity LR implementation (Option C). If None, falls back.

    Trainable parameters (order):
    [eta (|PD|) | kappa^1 (|S_G|) | lambda^1 (N_spatial) | ... | kappa^C | lambda^C | a (R) | delta (|E_res|)]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        C: int = 2,
        pair_range: int = 3,
        max_pd_pairs: Optional[int] = None,
        g_range: int = 2,
        j_range: int = 2,
        topology: str = "line",
        apply_hf_prep: bool = True,
        assume_closed_shell: bool = True,
        R: int = 2,
        lr_mode_type: str = "dct",
        lr_prune_tau: float = 0.90,
        lr_impl: str = "auto",
        ancilla_wire: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core system sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Electrons (prefer active if available)
        ne_act = self.hamiltonian.get_active_electrons()
        ne_tot = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(ne_act) if isinstance(ne_act, int) and ne_act > 0 else int(ne_tot)
        if self.n_electrons < 0:
            self.n_electrons = 0

        # Hyperparameters
        self.C: int = max(0, int(C))
        self.pair_range: int = max(0, int(pair_range))
        self.g_range: int = max(0, int(g_range))
        self.j_range: int = max(0, int(j_range))
        self.topology: str = topology if topology in ("line", "ring") else "line"
        self.apply_hf_prep: bool = bool(apply_hf_prep)
        self.assume_closed_shell: bool = bool(assume_closed_shell)
        self.R: int = max(0, int(R))
        self.lr_mode_type: str = lr_mode_type if lr_mode_type in ("dct", "localized") else "dct"
        self.lr_prune_tau: float = float(lr_prune_tau) if 0.0 < lr_prune_tau <= 1.0 else 0.90
        self.lr_impl: str = lr_impl if lr_impl in ("auto", "sparse", "ancilla") else "auto"
        self.ancilla_wire: Optional[int] = ancilla_wire

        # Occupied pairs
        self.n_occ_pairs: int = self._infer_n_occ_pairs(self.n_electrons)

        # Graph definitions (frozen layout)
        self.g_edges: List[Tuple[int, int]] = self._build_graph_edges(
            n_spatial=self.n_spatial, max_range=self.g_range, topology=self.topology
        )
        self.res_edges: List[Tuple[int, int]] = self._build_graph_edges(
            n_spatial=self.n_spatial, max_range=self.j_range, topology=self.topology
        )

        # Pair-doubles modes (occ→virt up to range and capped by K)
        pd_all = self._enumerate_pd_pairs(
            n_spatial=self.n_spatial, n_occ_pairs=self.n_occ_pairs, pair_range=self.pair_range
        )
        if max_pd_pairs is None:
            k_cap = min(8, len(pd_all))
        else:
            k_cap = max(0, min(int(max_pd_pairs), len(pd_all)))
        self.pd_pairs: List[Tuple[int, int]] = pd_all[:k_cap]

        # Low-rank mode weights v_{r,p}
        self.lr_modes: List[List[float]] = self._build_lr_modes(
            R=self.R, n_spatial=self.n_spatial, mode_type=self.lr_mode_type
        )
        # Pruned LR pair lists per mode according to tau
        self.lr_mode_pairs: List[List[Tuple[int, int]]] = []
        self._avg_lr_pairs: float = 0.0
        for v in self.lr_modes:
            pairs = self._prune_lr_pairs(v=v, tau=self.lr_prune_tau)
            self.lr_mode_pairs.append(pairs)
            self._avg_lr_pairs += len(pairs)
        if self.R > 0:
            self._avg_lr_pairs /= float(self.R)

        # Choose LR implementation if auto
        self.lr_impl_effective: str = self.lr_impl
        if self.lr_impl_effective == "auto":
            # Heuristic: sparse if few pairs, else ancilla if provided; otherwise sparse
            if self._avg_lr_pairs < 0.4 * self.n_spatial:
                self.lr_impl_effective = "sparse"
            else:
                self.lr_impl_effective = "ancilla" if (self.ancilla_wire is not None) else "sparse"

        # Parameter accounting
        self.pd_count: int = len(self.pd_pairs)
        self.g_kappa_count_per_cycle: int = len(self.g_edges)
        self.g_lambda_count_per_cycle: int = self.n_spatial
        self.lr_count: int = self.R  # a_r per mode
        self.res_count: int = len(self.res_edges)  # delta per residual edge

        self.n_params: int = (
            self.pd_count
            + self.C * (self.g_kappa_count_per_cycle + self.g_lambda_count_per_cycle)
            + self.lr_count
            + self.res_count
        )

        # Slices for parameter vector
        idx = 0
        self.slice_eta: slice = slice(idx, idx + self.pd_count)
        idx += self.pd_count
        self.slices_kappa: List[slice] = []
        self.slices_lambda: List[slice] = []
        for _ in range(self.C):
            s_k = slice(idx, idx + self.g_kappa_count_per_cycle)
            idx += self.g_kappa_count_per_cycle
            s_l = slice(idx, idx + self.g_lambda_count_per_cycle)
            idx += self.g_lambda_count_per_cycle
            self.slices_kappa.append(s_k)
            self.slices_lambda.append(s_l)
        self.slice_a: slice = slice(idx, idx + self.lr_count)
        idx += self.lr_count
        self.slice_delta: slice = slice(idx, idx + self.res_count)
        # idx should now equal n_params

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the PD-SAG-LRJ (final) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector with shape (n_params,).
        """
        # Reference |HF> (first Ne spin-orbitals occupied)
        if self.apply_hf_prep:
            self._prepare_hf_state(n_electrons=self.n_electrons)

        # Front: Pair-Doubles U_PD(eta)
        for k, (i_occ, a_vir) in enumerate(self.pd_pairs):
            theta = params[self.slice_eta][k]
            wa = 2 * i_occ
            wb = wa + 1
            wc = 2 * a_vir
            wd = wc + 1
            if max(wa, wb, wc, wd) < self.n_qubits:
                qml.DoubleExcitation(phi=theta, wires=[wa, wb, wc, wd])

        # Middle: C cycles of spin-adapted Gaussian exchanges U_G^{SA}
        for c in range(self.C):
            # Exchange edges with tied spin angles
            kappas = params[self.slices_kappa[c]] if self.g_kappa_count_per_cycle > 0 else []
            for e_idx, (p, q) in enumerate(self.g_edges):
                if e_idx < len(kappas):
                    self._apply_spin_adapted_exchange(p=p, q=q, theta=kappas[e_idx])
            # On-site Z phases (both spins)
            lambdas = params[self.slices_lambda[c]] if self.g_lambda_count_per_cycle > 0 else []
            for p in range(min(self.n_spatial, len(lambdas))):
                lam = lambdas[p]
                wa = 2 * p
                wb = wa + 1
                if wa < self.n_qubits:
                    qml.RZ(phi=lam, wires=wa)
                if wb < self.n_qubits:
                    qml.RZ(phi=lam, wires=wb)

        # Low-Rank Jastrow U_J^{LR}(a): product over modes r of exp(-i a_r (sum_p v_{rp} n_p_tot)^2)
        if self.R > 0:
            impl = self.lr_impl_effective
            for r in range(self.R):
                a_r = params[self.slice_a][r]
                v = self.lr_modes[r] if r < len(self.lr_modes) else [0.0] * self.n_spatial
                # Single-site contributions: exp(-i a_r v_p^2 n_{pσ}) for both spins σ
                for p in range(self.n_spatial):
                    theta_single = a_r * (v[p] * v[p])
                    wa = 2 * p
                    wb = wa + 1
                    if wa < self.n_qubits:
                        qml.RZ(phi=-theta_single, wires=wa)
                    if wb < self.n_qubits:
                        qml.RZ(phi=-theta_single, wires=wb)
                # Pair contributions (pruned)
                pairs = self.lr_mode_pairs[r] if r < len(self.lr_mode_pairs) else []
                for (p, q) in pairs:
                    theta_pair = 2.0 * a_r * v[p] * v[q]
                    self._apply_density_density_spatial(theta=theta_pair, p=p, q=q, impl=impl)

        # Residual symmetric Jastrow U_J^{res}(delta) over short-range edges
        if self.res_count > 0:
            deltas = params[self.slice_delta]
            for e_idx, (p, q) in enumerate(self.res_edges):
                if e_idx < len(deltas):
                    self._apply_density_density_spatial(theta=deltas[e_idx], p=p, q=q, impl="sparse")

    # --------------------- Helper methods ---------------------

    def _infer_n_occ_pairs(self, n_electrons: int) -> int:
        if self.assume_closed_shell:
            return max(0, min(self.n_spatial, n_electrons // 2))
        return max(0, min(self.n_spatial, int(math.floor(n_electrons / 2))))

    def _prepare_hf_state(self, n_electrons: int) -> None:
        ne = max(0, min(self.n_qubits, int(n_electrons)))
        for w in range(ne):
            qml.PauliX(wires=w)

    def _build_graph_edges(
        self, n_spatial: int, max_range: int, topology: str
    ) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if n_spatial <= 1 or max_range <= 0:
            return edges
        for d in range(1, max_range + 1):
            for p in range(n_spatial):
                if topology == "ring":
                    q = (p + d) % n_spatial
                    if p == q:
                        continue
                    a, b = (p, q) if p < q else (q, p)
                    if (a, b) not in edges:
                        edges.append((a, b))
                else:  # line
                    q = p + d
                    if q < n_spatial:
                        edges.append((p, q))
        return edges

    def _enumerate_pd_pairs(
        self, n_spatial: int, n_occ_pairs: int, pair_range: int
    ) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if n_spatial <= 1 or n_occ_pairs <= 0 or pair_range <= 0:
            return pairs
        # Prefer closest occ→virt first (deterministic)
        for dist in range(1, pair_range + 1):
            for i in range(n_occ_pairs):
                a = i + dist + (n_occ_pairs - 1 - i)
                # Re-derive a looping over all virt maintaining distance
                for a in range(n_occ_pairs, n_spatial):
                    if (a - i) == dist:
                        pairs.append((i, a))
        # Fallback include any remaining within range (already covered by dist loop)
        return pairs

    def _build_lr_modes(self, R: int, n_spatial: int, mode_type: str) -> List[List[float]]:
        modes: List[List[float]] = []
        if R <= 0 or n_spatial <= 0:
            return modes
        if mode_type == "dct":
            # DCT-II like, r = 1..R
            for r in range(1, R + 1):
                v: List[float] = []
                for p in range(n_spatial):
                    ang = math.pi * (p + 0.5) * r / float(n_spatial)
                    v.append(math.cos(ang))
                self._normalize(v)
                modes.append(v)
        else:  # localized Gaussian windows
            # Centers spread across chain
            for r in range(R):
                center = (r + 0.5) * (n_spatial / float(R))
                width = max(1.0, 0.35 * n_spatial / float(R))
                v: List[float] = []
                for p in range(n_spatial):
                    x = (p + 0.5) - center
                    v.append(math.exp(-(x * x) / (2.0 * width * width)))
                self._normalize(v)
                modes.append(v)
        return modes

    def _normalize(self, v: List[float]) -> None:
        norm2 = sum(vi * vi for vi in v)
        if norm2 <= 1e-12:
            # uniform fallback
            val = 1.0 / math.sqrt(max(1, len(v)))
            for i in range(len(v)):
                v[i] = val
        else:
            inv = 1.0 / math.sqrt(norm2)
            for i in range(len(v)):
                v[i] *= inv

    def _prune_lr_pairs(self, v: List[float], tau: float) -> List[Tuple[int, int]]:
        # Rank pairs by |v_p v_q|, keep until cumulative weight ≥ tau
        pairs_all: List[Tuple[int, int, float]] = []
        n = len(v)
        total = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                w = abs(v[p] * v[q])
                if w > 0.0:
                    pairs_all.append((p, q, w))
                    total += w
        if total <= 1e-18:
            return []
        pairs_all.sort(key=lambda x: x[2], reverse=True)
        keep: List[Tuple[int, int]] = []
        acc = 0.0
        for (p, q, w) in pairs_all:
            keep.append((p, q))
            acc += w
            if acc / total >= tau:
                break
        if not keep and pairs_all:
            p0, q0, _ = pairs_all[0]
            keep.append((p0, q0))
        return keep

    def _apply_spin_adapted_exchange(self, p: int, q: int, theta: float) -> None:
        wa = 2 * p
        wb = 2 * q
        wc = wa + 1
        wd = wb + 1
        if max(wa, wb) < self.n_qubits:
            qml.SingleExcitation(phi=theta, wires=[wa, wb])
        if max(wc, wd) < self.n_qubits:
            qml.SingleExcitation(phi=theta, wires=[wc, wd])

    def _apply_density_density_spatial(self, theta: float, p: int, q: int, impl: str) -> None:
        # Implements exp(-i theta (n_{pα}+n_{pβ})(n_{qα}+n_{qβ})) exactly via commuting factors.
        for s_p in (0, 1):
            for s_q in (0, 1):
                i = 2 * p + s_p
                j = 2 * q + s_q
                if max(i, j) >= self.n_qubits:
                    continue
                # Singles from n_i n_j decomposition
                qml.RZ(phi=-(theta / 2.0), wires=i)
                qml.RZ(phi=-(theta / 2.0), wires=j)
                # ZZ piece: exp(-i (theta/4) Z_i Z_j) == IsingZZ(phi=theta/2)
                if impl == "ancilla" and (self.ancilla_wire is not None) and (self.ancilla_wire >= self.n_qubits):
                    self._zz_with_ancilla(phi=(theta / 2.0), i=i, j=j, anc=self.ancilla_wire)
                else:
                    qml.IsingZZ(phi=(theta / 2.0), wires=[i, j])

    def _zz_with_ancilla(self, phi: float, i: int, j: int, anc: int) -> None:
        # Exact parity gadget for exp(-i phi/2 Z_i Z_j)
        qml.CNOT(wires=[i, anc])
        qml.CNOT(wires=[j, anc])
        qml.RZ(phi=phi, wires=anc)
        qml.CNOT(wires=[j, anc])
        qml.CNOT(wires=[i, anc])
