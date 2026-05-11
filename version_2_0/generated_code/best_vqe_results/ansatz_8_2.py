from typing import List, Dict, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARApiK2PalGGv3(BaseVQEAnsatz):
    """SAGA-RAπ-K2-Pal-GG-v3: Prolongation-Safe Grouped-Gain Ansatz

    Palindromic K=2 layered ansatz with grouped gains, low-rank pair mixer
    with gated modes, and budgeted orthonormal coordinates per group.

    Parameters are organized per layer: global blocks then per-group blocks.
    The circuit scales linearly with the number of qubits and is number-agnostic.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        L: number of palindromic layers
        r_max: number of low-rank modes for pair mixer
        d_res: residual feature dimension per mode
        D_max: capped group local dimension used by orthonormal core
        target_group_size: target number of qubits per group
        s_pair: number of pair-hopping partners per occupied qubit
        near_count: number of near partners per occupied qubit (mixer)
        far_count: number of far partners per occupied qubit (mixer)
        include_pi: include global ring (pi) mixer in each layer
        gate_tau: temperature for gated mode sigmoids
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 4,
        r_max: int = 3,
        d_res: int = 1,
        D_max: int = 6,
        target_group_size: int = 4,
        s_pair: int = 2,
        near_count: int = 3,
        far_count: int = 3,
        include_pi: bool = True,
        gate_tau: float = 0.3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        ae = int(self.hamiltonian.get_active_electrons())
        te = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = int(max(0, min(self.n_qubits, ae if ae > 0 else te)))

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.r_max: int = max(1, int(r_max))
        self.d_res: int = max(0, int(d_res))
        self.D_max: int = max(2, int(D_max))
        self.target_group_size: int = max(2, int(target_group_size))
        self.s_pair: int = max(1, int(s_pair))
        self.near_count: int = max(0, int(near_count))
        self.far_count: int = max(0, int(far_count))
        self.include_pi: bool = bool(include_pi)
        self.gate_tau: float = float(max(1e-6, gate_tau))

        # Occupied/virtual split (spin-orbital indexing)
        self.N_occ: int = int(min(self.n_electrons, self.n_qubits))
        self.N_vir: int = int(max(0, self.n_qubits - self.N_occ))

        # Deterministic grouping by contiguous chunks
        self.groups: List[List[int]] = self._build_groups(self.n_qubits, self.target_group_size)
        self.G: int = len(self.groups)
        self.group_of: List[int] = [-1] * self.n_qubits
        self.local_index: List[int] = [-1] * self.n_qubits
        for gi, idxs in enumerate(self.groups):
            for li, w in enumerate(idxs):
                self.group_of[w] = gi
                self.local_index[w] = li

        # Per-group dimensions and parameter block sizes
        self.group_dims: List[int] = [len(idxs) for idxs in self.groups]
        self.group_D: List[int] = [min(nr, self.D_max) for nr in self.group_dims]

        # Global per-layer parameter sizes
        self._global_sizes: Dict[str, int] = {
            "phase": self.n_qubits,
            "occvir": 2,
            "backbone": self.N_occ,
            "mixers": 4,  # near_fwd, far_fwd, near_bwd, far_bwd
            "pi": (1 if self.include_pi else 0),
            "group_gains": self.G,
            "pair_fwd": self.r_max,
            "pair_bwd": self.r_max,
        }
        self._global_order: List[str] = [
            "phase",
            "occvir",
            "backbone",
            "mixers",
            "pi",
            "group_gains",
            "pair_fwd",
            "pair_bwd",
        ]
        self._global_total: int = sum(self._global_sizes[k] for k in self._global_order)

        # Per-group sizes
        self._group_sizes: List[Dict[str, int]] = []
        self._group_totals: List[int] = []
        for gi in range(self.G):
            D = self.group_D[gi]
            n = self.group_dims[gi]
            sizes = {
                "angles": D * (D - 1) // 2,  # Givens angles for D×D orthogonal
                "alpha": self.r_max,  # gating parameters
                "U": self.r_max * self.d_res,  # residual map (r_max × d_res)
                "beta": n * self.d_res,  # per-orbital residual coords
            }
            self._group_sizes.append(sizes)
            self._group_totals.append(sum(sizes.values()))

        # Compute per-group base offsets within a layer (after global block)
        self._group_base_offsets: List[int] = []
        acc = self._global_total
        for gi in range(self.G):
            self._group_base_offsets.append(acc)
            acc += self._group_totals[gi]

        # Per-layer total and total params
        self._layer_param_count: int = acc  # after last group's acc
        self.n_params: int = self.L * self._layer_param_count

        # HF basis state for initialization
        self._hf_state = self._hartree_fock_bitstring(self.n_qubits, self.N_occ)

    def _hartree_fock_bitstring(self, n: int, ne: int):
        import numpy as _np

        bs = _np.zeros(n, dtype=int)
        if ne > 0:
            bs[: min(ne, n)] = 1
        return bs

    def _build_groups(self, n: int, gsize: int) -> List[List[int]]:
        groups: List[List[int]] = []
        start = 0
        while start < n:
            groups.append(list(range(start, min(n, start + gsize))))
            start += gsize
        return groups

    def _layer_base(self, layer: int) -> int:
        return layer * self._layer_param_count

    def _global_slices(self, layer: int) -> Dict[str, slice]:
        base = self._layer_base(layer)
        slc: Dict[str, slice] = {}
        o = 0
        for key in self._global_order:
            m = self._global_sizes[key]
            slc[key] = slice(base + o, base + o + m)
            o += m
        return slc

    def _group_slices(self, layer: int, gi: int) -> Dict[str, slice]:
        base = self._layer_base(layer) + self._group_base_offsets[gi]
        slc: Dict[str, slice] = {}
        o = 0
        for key in ["angles", "alpha", "U", "beta"]:
            m = self._group_sizes[gi][key]
            slc[key] = slice(base + o, base + o + m)
            o += m
        return slc

    def _orthogonal_from_givens(self, D: int, angles_vec) -> "qml.numpy.ndarray":
        qnp = qml.numpy
        M = qnp.eye(D)
        # order pairs (i<j) lexicographically
        idx = 0
        for i in range(D - 1):
            for j in range(i + 1, D):
                theta = angles_vec[idx]
                idx += 1
                c = qnp.cos(theta)
                s = qnp.sin(theta)
                G = qnp.eye(D)
                # 2D rotation in (i,j) plane
                G = G.copy()
                if hasattr(G, "at"):
                    G = G.at[i, i].set(c)
                    G = G.at[j, j].set(c)
                    G = G.at[i, j].set(-s)
                    G = G.at[j, i].set(s)
                else:
                    G = self._set_entry(G, i, i, c)
                    G = self._set_entry(G, j, j, c)
                    G = self._set_entry(G, i, j, -s)
                    G = self._set_entry(G, j, i, s)
                M = qnp.matmul(M, G)
        return M

    def _set_entry(self, A, i, j, val):
        # Fallback setter for autograd numpy ensuring scalar-like assignment without casting to Python float
        qnp = qml.numpy
        B = qnp.array(A)
        B = B.copy()
        v = qnp.squeeze(qnp.array(val))  # ensure 0-D array
        B[i, j] = v
        return B

    def _sigmoid(self, x):
        qnp = qml.numpy
        return 1.0 / (1.0 + qnp.exp(-x))

    def _apply_occvir_half(self, gamma_occ, gamma_vir) -> None:
        for w in range(self.N_occ):
            qml.RY(phi=gamma_occ, wires=w)
        for w in range(self.N_occ, self.n_qubits):
            qml.RY(phi=gamma_vir, wires=w)

    def _apply_backbone(self, thetas) -> None:
        # Pair each occupied with a virtual partner in a round-robin manner
        if self.N_vir == 0:
            return
        for p in range(self.N_occ):
            q = self.N_occ + (p % self.N_vir)
            qml.SingleExcitation(phi=thetas[p], wires=[p, q])

    def _near_far_partners(self, p: int) -> Tuple[List[int], List[int]]:
        # Select near and far virtual partners by index distance
        virs = list(range(self.N_occ, self.n_qubits))
        if len(virs) == 0:
            return [], []
        dists = [(q, abs(q - p)) for q in virs]
        dists.sort(key=lambda t: t[1])
        near = [q for q, _ in dists[: self.near_count]] if self.near_count > 0 else []
        far = [q for q, _ in dists[self.near_count : self.near_count + self.far_count]] if self.far_count > 0 else []
        return near, far

    def _apply_mixer_block(self, gamma_near, gamma_far, group_gains) -> None:
        qnp = qml.numpy
        for p in range(self.N_occ):
            g = group_gains[self.group_of[p]]
            near, far = self._near_far_partners(p)
            if len(near) > 0:
                weights = qnp.array([1.0 / (abs(q - p) + 1.0) for q in near])
                weights = weights / qnp.sum(weights)
                for w, q in zip(weights, near):
                    qml.SingleExcitation(phi=g * gamma_near * w, wires=[p, q])
            if len(far) > 0:
                weights = qnp.array([1.0 / (abs(q - p) + 1.0) for q in far])
                weights = weights / qnp.sum(weights)
                for w, q in zip(weights, far):
                    qml.SingleExcitation(phi=g * gamma_far * w, wires=[p, q])

    def _pair_partners(self, p: int) -> List[int]:
        # Top s_pair virtual partners by proximity
        virs = list(range(self.N_occ, self.n_qubits))
        if len(virs) == 0:
            return []
        ranked = sorted(virs, key=lambda q: abs(q - p))
        return ranked[: self.s_pair]

    def _apply_pair_block(self, s_tilde, lambdas, gammas) -> None:
        # theta_{pq} = sum_k lambda_k * gamma_k * s_p[k] * s_q[k]
        r = self.r_max
        for p in range(self.N_occ):
            qs = self._pair_partners(p)
            lam = lambdas[self.group_of[p]]  # shape (r,)
            for q in qs:
                acc = 0.0
                for k in range(r):
                    acc = acc + lam[k] * gammas[k] * s_tilde[p, k] * s_tilde[q, k]
                qml.SingleExcitation(phi=acc, wires=[p, q])

    def _apply_pi_ring(self, gamma_pi) -> None:
        if not self.include_pi or self.n_qubits < 2:
            return
        for w in range(self.n_qubits):
            qml.SingleExcitation(phi=gamma_pi, wires=[w, (w + 1) % self.n_qubits])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Prepare HF reference state
        qml.BasisState(state=self._hf_state, wires=list(range(self.n_qubits)))

        qnp = qml.numpy

        for ell in range(self.L):
            gslc = self._global_slices(ell)
            # Global parameters
            ph = params[gslc["phase"]]
            gv = params[gslc["occvir"]]
            thetas = params[gslc["backbone"]]
            mix = params[gslc["mixers"]]
            gamma_near_fwd = mix[0]
            gamma_far_fwd = mix[1]
            gamma_near_bwd = mix[2]
            gamma_far_bwd = mix[3]
            gamma_pi = params[gslc["pi"]][0] if self._global_sizes["pi"] > 0 else 0.0
            group_gains = params[gslc["group_gains"]]
            gamma_pair_fwd = params[gslc["pair_fwd"]]
            gamma_pair_bwd = params[gslc["pair_bwd"]]

            # Phases
            for w in range(self.n_qubits):
                qml.RZ(phi=ph[w], wires=w)

            # First half mixers in occ/vir
            self._apply_occvir_half(0.5 * gv[0], 0.5 * gv[1])

            # Backbone exchanges
            if self.N_occ > 0 and self.N_vir > 0:
                self._apply_backbone(thetas)

            # Global pi ring (optional)
            if self.include_pi:
                self._apply_pi_ring(gamma_pi)

            # Group-derived coordinates s_tilde and lambdas per group
            r = self.r_max
            s_tilde = qnp.zeros((self.n_qubits, r))
            lambdas = qnp.zeros((self.G, r))
            for gi in range(self.G):
                gsl = self._group_slices(ell, gi)
                D = self.group_D[gi]
                n = self.group_dims[gi]
                angles = params[gsl["angles"]]
                O = self._orthogonal_from_givens(D, angles)
                r_eff = min(r, D)
                S = O[:, :r_eff]  # D × r_eff
                alpha = params[gsl["alpha"]]
                lam = self._sigmoid(alpha / self.gate_tau)
                lambdas = lambdas.at[gi].set(lam) if hasattr(lambdas, "at") else self._assign_row(lambdas, gi, lam)
                # residuals
                U = params[gsl["U"]]
                if self.d_res > 0:
                    U = qnp.reshape(U, (r, self.d_res))  # r × d_res
                # per-orbital
                bet = params[gsl["beta"]]
                if self.d_res > 0:
                    bet = qnp.reshape(bet, (n, self.d_res))  # n × d_res
                # fill s_tilde for each orbital in group
                idxs = self.groups[gi]
                for li, w in enumerate(idxs):
                    # Start from S row padded to length r to avoid shape mismatch when D < r
                    base_vec = qnp.zeros((r,))
                    if r_eff > 0:
                        row_S = S[li % D, :]
                        if hasattr(base_vec, "at"):
                            base_vec = base_vec.at[:r_eff].set(row_S)
                        else:
                            tmp = qnp.array(base_vec)
                            tmp = tmp.copy()
                            tmp[:r_eff] = row_S
                            base_vec = tmp
                    if self.d_res > 0:
                        base_vec = base_vec + qnp.matmul(U, bet[li, :])
                    s_tilde = s_tilde.at[w].set(base_vec) if hasattr(s_tilde, "at") else self._assign_row(s_tilde, w, base_vec)

            # Near/far forward mixers with group gains
            if self.N_occ > 0 and self.N_vir > 0 and (self.near_count > 0 or self.far_count > 0):
                self._apply_mixer_block(gamma_near_fwd, gamma_far_fwd, group_gains)

            # Forward low-rank pair block
            if self.N_occ > 0 and self.N_vir > 0:
                self._apply_pair_block(s_tilde, lambdas, gamma_pair_fwd)

            # Mirror: pi ring, backward mixers, backward pair block
            if self.include_pi:
                self._apply_pi_ring(gamma_pi)

            if self.N_occ > 0 and self.N_vir > 0 and (self.near_count > 0 or self.far_count > 0):
                self._apply_mixer_block(gamma_near_bwd, gamma_far_bwd, group_gains)

            if self.N_occ > 0 and self.N_vir > 0:
                self._apply_pair_block(s_tilde, lambdas, gamma_pair_bwd)

            # Final occ/vir halves
            self._apply_occvir_half(0.5 * gv[0], 0.5 * gv[1])

    def _assign_row(self, A, i, row):
        qnp = qml.numpy
        B = qnp.array(A)
        B = B.copy()
        B[i, :] = qnp.array(row)
        return B
