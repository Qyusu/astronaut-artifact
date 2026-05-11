from typing import cast, Optional, Dict, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HExOVBLRARMask(BaseVQEAnsatz):
    """HEx-OVB-LR+AR-Mask: Heisenberg IG with Adaptive Rank-2 and continuous sparse residual mask.

    Structure (independent of number of qubits):
      - HF preparation
      - Global start RZ
      - OV seed (Heisenberg on occupied-virtual matching)
      - Spin-exchange XY on spatial pairs
      - OVB butterfly stages (XOR pairing per stage)
      - fFFT diagonal block (QFT -> ZZ/Z -> QFT†), optional
      - Local mean-field diagonal pairing (basis change + ZZ/Z + inverse)
      - Two pair-excitation matchings (even/odd)
      - L macro-layers: base IG on alternating matchings with low-rank rank-2 coefficients per layer
        plus sparse residual edges with continuous mask m(sigmoid(beta*(score - tau)))
      - Global end RZ

    Args:
        device: backend device wrapper
        hamiltonian: Molecular Hamiltonian (strict accessor API)
        L: number of Heisenberg macro-layers (default scales with log2(n))
        beta_mask: sigmoid slope for residual mask m (default 50.0)
        tau_mask: residual threshold for mask (default 0.02)
        use_gumbel: if True, approximate Gumbel-concrete via temperature; here used as a temperature on sigmoid
        gumbel_temp: temperature for mask smoothing if use_gumbel (default 0.5)
        benes_period: insert routing layer every k layers (default 2)
        use_ffft: enable fFFT-like diagonal block (default True)
        micro_freq: insert lightweight RX jitter every k layers (0 disables)
        residual_budget: residual edges per layer; if None, set via rule R_max = ceil(0.5*N_s) if N_s<=20 else ceil(0.25*N_s)
        use_fermionic_swap: if True, routing uses FermionicSWAP(pi); else SWAP
        seed: optional seed to deterministically construct residual edge sets
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        beta_mask: float = 50.0,
        tau_mask: float = 0.02,
        use_gumbel: bool = False,
        gumbel_temp: float = 0.5,
        benes_period: int = 2,
        use_ffft: bool = True,
        micro_freq: int = 0,
        residual_budget: Optional[int] = None,
        use_fermionic_swap: bool = True,
        seed: Optional[int] = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Active metadata via allowed API only
        active_e = self.hamiltonian.get_active_electrons()
        if not active_e:
            active_e = self.hamiltonian.get_electrons()
        self._active_elec = int(active_e) if active_e is not None else max(0, self.n_qubits // 2)

        act_so = self.hamiltonian.get_active_spin_orbitals()
        if not act_so:
            act_so = self.hamiltonian.get_spin_orbitals()
        so = int(act_so) if act_so is not None else self.n_qubits
        self._n_spatial = max(1, so // 2)

        # Hyperparameters
        n = self.n_qubits
        default_L = max(2, int(math.ceil(math.log2(max(2, n)))) + 1)
        self.L = int(L) if L is not None else default_L
        self.beta_mask = float(beta_mask)
        self.tau_mask = float(tau_mask)
        self.use_gumbel = bool(use_gumbel)
        self.gumbel_temp = float(max(1e-3, gumbel_temp))
        self.benes_period = max(1, int(benes_period))
        self.use_ffft = bool(use_ffft)
        self.micro_freq = max(0, int(micro_freq))
        self.use_fermionic_swap = bool(use_fermionic_swap)
        self.seed = seed

        if residual_budget is None:
            # R_max default scaling with number of spatial orbitals
            if self._n_spatial <= 20:
                self.R_per_layer = int(math.ceil(0.5 * self._n_spatial))
            else:
                self.R_per_layer = int(math.ceil(0.25 * self._n_spatial))
        else:
            self.R_per_layer = max(0, int(residual_budget))

        # Structural precomputation
        self.T_OVB = max(0, int(math.ceil(math.log2(max(1, (n - self._active_elec))))) ) if n > 1 else 0
        self._residual_edges_per_layer: List[List[Tuple[int, int]]] = self._build_residual_edges()

        # Parameter indexing layout
        idx = 0
        self.param_index: Dict[str, object] = {}

        # Start RZ scalar
        self.param_index["alpha_start"] = idx; idx += 1

        # OV seed + spin-exchange
        self.param_index["alpha_ov"] = idx; idx += 1
        self.param_index["eta_sx"] = idx; idx += 1

        # OVB stage angles
        if self.T_OVB > 0:
            self.param_index["alpha_ovb"] = slice(idx, idx + self.T_OVB)
            idx += self.T_OVB
        else:
            self.param_index["alpha_ovb"] = slice(idx, idx)

        # fFFT diag (phi, psi)
        self.param_index["phi_ffft"] = idx; idx += 1
        self.param_index["psi_ffft"] = idx; idx += 1

        # Local MF diag (phi, psi)
        self.param_index["phi_loc"] = idx; idx += 1
        self.param_index["psi_loc"] = idx; idx += 1

        # Pair-excitation two matchings
        self.param_index["gamma1"] = idx; idx += 1
        self.param_index["gamma2"] = idx; idx += 1

        # Low-rank per-layer blocks and residuals
        self.layer_blocks: List[Dict[str, object]] = []
        for ell in range(self.L):
            block: Dict[str, object] = {}
            # bias
            block["b_idx"] = idx; idx += 1
            # u, v, x, y vectors (length n)
            block["u_slice"] = slice(idx, idx + n); idx += n
            block["v_slice"] = slice(idx, idx + n); idx += n
            block["x_slice"] = slice(idx, idx + n); idx += n
            block["y_slice"] = slice(idx, idx + n); idx += n
            # residual edges: scores and deltas (each length R_per_layer)
            edges = self._residual_edges_per_layer[ell]
            rL = len(edges)
            block["res_edges"] = edges
            if rL > 0:
                block["res_scores_slice"] = slice(idx, idx + rL); idx += rL
                block["res_delta_slice"] = slice(idx, idx + rL); idx += rL
            else:
                block["res_scores_slice"] = slice(idx, idx)
                block["res_delta_slice"] = slice(idx, idx)
            self.layer_blocks.append(block)

        # End RZ scalar
        self.param_index["alpha_end"] = idx; idx += 1

        self.n_params = idx

    # ---------------- Utility: pair generators ----------------
    def _pairs_even_odd(self, start: int = 0) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(start, self.n_qubits - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _spin_exchange_pairs(self) -> List[Tuple[int, int]]:
        # spatial (alpha,beta) adjacent assumption: (2i, 2i+1)
        n = self.n_qubits
        count = min(n // 2, self._n_spatial)
        return [(2 * i, 2 * i + 1) for i in range(count) if 2 * i + 1 < n]

    def _ov_pairs(self) -> List[Tuple[int, int]]:
        occ = max(0, min(self._active_elec, self.n_qubits))
        if occ == 0 or occ >= self.n_qubits:
            return []
        vir = self.n_qubits - occ
        m = min(occ, vir)
        pairs: List[Tuple[int, int]] = []
        for i in range(m):
            o = i
            v = occ + (i % vir)
            if v < self.n_qubits:
                pairs.append((o, v))
        return pairs

    def _ovb_pairs_stage(self, t: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        n = self.n_qubits
        mask = 1 << t
        seen = set()
        for i in range(n):
            j = i ^ mask
            if j < n:
                a, b = (i, j) if i < j else (j, i)
                if a != b and (a, b) not in seen:
                    seen.add((a, b))
                    pairs.append((a, b))
        return pairs

    def _long_range_pool(self) -> List[Tuple[int, int]]:
        # Build a deterministic pool of long-range pairs (i, (i+d) mod n) for large d
        n = self.n_qubits
        pool = []
        d_list = []
        if n >= 4:
            # descending distances emphasizing long-range
            for d in range(n // 2, 1, -max(1, n // 8)):
                d_list.append(d)
            # ensure include some medium distances
            for d in range(max(2, n // 4), 1, -max(1, n // 10)):
                if d not in d_list:
                    d_list.append(d)
        seen = set()
        for d in d_list:
            for i in range(n):
                j = (i + d) % n
                a, b = (i, j) if i < j else (j, i)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                pool.append((a, b))
        return pool

    def _build_residual_edges(self) -> List[List[Tuple[int, int]]]:
        n = self.n_qubits
        L = self.L
        R = max(0, self.R_per_layer)
        if n < 4 or R == 0:
            return [[] for _ in range(L)]
        pool = self._long_range_pool()
        if not pool:
            return [[] for _ in range(L)]
        # Deterministic rotation of pool per layer
        edges_per_layer: List[List[Tuple[int, int]]] = []
        for ell in range(L):
            start = (ell * R) % max(1, len(pool))
            layer_edges = []
            k = 0
            idx_pool = start
            while k < R and len(layer_edges) < len(pool):
                layer_edges.append(pool[idx_pool % len(pool)])
                idx_pool += 1
                k += 1
            edges_per_layer.append(layer_edges)
        return edges_per_layer

    # ---------------- Primitive gates ----------------
    def _apply_heis(self, angle, i: int, j: int) -> None:
        qml.IsingXX(phi=angle, wires=[i, j])
        qml.IsingYY(phi=angle, wires=[i, j])
        qml.IsingZZ(phi=angle, wires=[i, j])

    def _apply_xy(self, angle, i: int, j: int) -> None:
        qml.IsingXX(phi=angle, wires=[i, j])
        qml.IsingYY(phi=angle, wires=[i, j])

    def _route_benes(self) -> None:
        # two disjoint layers of (f)SWAP
        pairs0 = self._pairs_even_odd(start=0)
        pairs1 = self._pairs_even_odd(start=1)
        if self.use_fermionic_swap:
            for (i, j) in pairs0:
                qml.FermionicSWAP(phi=math.pi, wires=[i, j])
            for (i, j) in pairs1:
                if j < self.n_qubits:
                    qml.FermionicSWAP(phi=math.pi, wires=[i, j])
        else:
            for (i, j) in pairs0:
                qml.SWAP(wires=[i, j])
            for (i, j) in pairs1:
                if j < self.n_qubits:
                    qml.SWAP(wires=[i, j])

    # ---------------- Circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        n = self.n_qubits
        if n == 0:
            return

        # HF preparation: fill first active electrons
        occ = max(0, min(self._active_elec, n))
        for i in range(occ):
            qml.PauliX(wires=i)

        # Start RZ
        alpha_start = params[self.param_index["alpha_start"]]
        for w in range(n):
            qml.RZ(phi=alpha_start, wires=w)

        # OV seed
        alpha_ov = params[self.param_index["alpha_ov"]]
        for (i, j) in self._ov_pairs():
            self._apply_heis(angle=alpha_ov, i=i, j=j)

        # Spin-exchange XY
        eta_sx = params[self.param_index["eta_sx"]]
        for (i, j) in self._spin_exchange_pairs():
            self._apply_xy(angle=eta_sx, i=i, j=j)

        # OVB butterfly
        alpha_ovb = params[self.param_index["alpha_ovb"]]
        for t in range(self.T_OVB):
            ang_t = alpha_ovb[t]
            for (i, j) in self._ovb_pairs_stage(t):
                self._apply_heis(angle=ang_t, i=i, j=j)

        # fFFT-like diagonalization
        if self.use_ffft and n >= 2:
            qml.QFT(wires=list(range(n)))
            phi_ffft = params[self.param_index["phi_ffft"]]
            psi_ffft = params[self.param_index["psi_ffft"]]
            for (i, j) in self._spin_exchange_pairs():
                qml.IsingZZ(phi=phi_ffft, wires=[i, j])
                qml.RZ(phi=psi_ffft, wires=i)
                qml.RZ(phi=psi_ffft, wires=j)
            qml.adjoint(qml.QFT)(wires=list(range(n)))

        # Local MF diag
        phi_loc = params[self.param_index["phi_loc"]]
        psi_loc = params[self.param_index["psi_loc"]]
        for w in range(n):
            qml.Hadamard(wires=w)
            qml.S(wires=w)
        for (i, j) in self._spin_exchange_pairs():
            qml.IsingZZ(phi=phi_loc, wires=[i, j])
            qml.RZ(phi=psi_loc, wires=i)
            qml.RZ(phi=psi_loc, wires=j)
        for w in range(n):
            qml.adjoint(qml.S)(wires=w)
            qml.Hadamard(wires=w)

        # Pair-excitation two matchings
        gamma1 = params[self.param_index["gamma1"]]
        for (i, j) in self._pairs_even_odd(start=0):
            self._apply_xy(angle=gamma1, i=i, j=j)
        gamma2 = params[self.param_index["gamma2"]]
        for (i, j) in self._pairs_even_odd(start=1):
            if j < n:
                self._apply_xy(angle=gamma2, i=i, j=j)

        # Macro-layers with LR+AR mask residuals
        for ell in range(self.L):
            block = self.layer_blocks[ell]
            b = params[block["b_idx"]]
            u = params[block["u_slice"]]
            v = params[block["v_slice"]]
            x = params[block["x_slice"]]
            y = params[block["y_slice"]]

            # Base IG on alternating matchings
            if ell % 2 == 0:
                base_pairs = self._pairs_even_odd(start=0)
            else:
                base_pairs = self._pairs_even_odd(start=1)
            for (i, j) in base_pairs:
                if j >= n:
                    continue
                alpha_lr = b + (u[i] * v[j] + u[j] * v[i]) + (x[i] * y[j] + x[j] * y[i])
                self._apply_heis(angle=alpha_lr, i=i, j=j)

            # Residual sparse edges with mask
            res_edges: List[Tuple[int, int]] = block["res_edges"]  # type: ignore
            rL = len(res_edges)
            if rL > 0:
                scores = params[block["res_scores_slice"]]
                deltas = params[block["res_delta_slice"]]
                for k in range(rL):
                    (i, j) = res_edges[k]
                    alpha_lr = b + (u[i] * v[j] + u[j] * v[i]) + (x[i] * y[j] + x[j] * y[i])
                    score = scores[k]
                    temp = self.gumbel_temp if self.use_gumbel else 1.0
                    z = self.beta_mask * (score - self.tau_mask) / max(1e-6, temp)
                    m = 1.0 / (1.0 + qml.numpy.exp(-z))
                    alpha_tot = alpha_lr + m * deltas[k]
                    self._apply_heis(angle=alpha_tot, i=i, j=j)

            # Optional routing and micro jitter
            if ((ell + 1) % self.benes_period) == 0:
                self._route_benes()
            if self.micro_freq > 0 and ((ell + 1) % self.micro_freq) == 0:
                for w in range(n):
                    qml.RX(phi=0.03, wires=w)

        # End RZ
        alpha_end = params[self.param_index["alpha_end"]]
        for w in range(n):
            qml.RZ(phi=alpha_end, wires=w)
