from typing import cast, Dict, List, Optional, Tuple
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HExOVBLRCEFinal(BaseVQEAnsatz):
    """HEx-OVB-LR-CE (final) ansatz implementation.

    This ansatz follows the provided design at a structural level, using
    number-of-qubits independent patterns (O(N log N) pairing stages),
    robust defaults, and parameter-efficient Heisenberg and Jastrow-style layers.

    Notes:
        - This implementation does not perform any measurements.
        - Classical ORF0/CE gating is approximated through deterministic pairing
          policies compatible with PennyLane execution.
        - The total number of parameters is computed in __init__.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods)
        L (int | None): number of macro layers. If None, set to 2 + ceil(log2(max(n_vir,1))).
        k_base (int): base degree for ORF0-like preselection per occupied orbital
                       (effective O(N log N) pair count). Default 1.
        use_ce (bool): enable commutator-echo (CE) modules. Default True.
        ce_variant (str): 'symmetric' or 'basic'. Default 'symmetric'.
        include_jastrow (bool): include local Jastrow blocks. Default True.
        include_fft_block (bool): include global fFFT-like diagonal block. Default True.
        include_local_diag (bool): include a second local diagonal block. Default True.
        include_pre_z (bool): include initial per-qubit RZ. Default True.
        include_post_z (bool): include final per-qubit RZ. Default True.
        micro_K (int): number of per-layer micro-phase scalars applied uniformly to all wires.
                       Default 1.
        routing (str): 'fswap' or 'benes' (affects swap scheduling only; both are placeholders).
                       Default 'fswap'.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        k_base: int = 1,
        use_ce: bool = True,
        ce_variant: str = "symmetric",
        include_jastrow: bool = True,
        include_fft_block: bool = True,
        include_local_diag: bool = True,
        include_pre_z: bool = True,
        include_post_z: bool = True,
        micro_K: int = 1,
        routing: str = "fswap",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Derived counts following standard spin-orbital mapping: 2 wires per spatial orbital
        self.n_spatial: int = max(self.n_qubits // 2, 0)
        try:
            n_elec = int(self.hamiltonian.get_electrons())
        except Exception:
            n_elec = 0
        self.n_occ_spatial: int = min(self.n_spatial, max(n_elec // 2, 0))
        self.n_vir: int = max(self.n_spatial - self.n_occ_spatial, 0)

        # Hyperparameters / defaults tuned for accuracy vs cost
        if L is None:
            L = 2 + math.ceil(math.log2(max(self.n_vir, 1)))
        self.L: int = max(1, int(L))
        self.k_base: int = max(0, int(k_base))
        self.use_ce: bool = bool(use_ce)
        self.ce_variant: str = "symmetric" if ce_variant not in ("symmetric", "basic") else ce_variant
        self.include_jastrow: bool = bool(include_jastrow)
        self.include_fft_block: bool = bool(include_fft_block)
        self.include_local_diag: bool = bool(include_local_diag)
        self.include_pre_z: bool = bool(include_pre_z)
        self.include_post_z: bool = bool(include_post_z)
        self.micro_K: int = max(0, int(micro_K))
        self.routing: str = routing if routing in ("fswap", "benes") else "fswap"

        # Precompute structural pairing sets (spatial indices)
        self.on_site_pairs: List[int] = [o for o in range(self.n_spatial) if 2 * o + 1 < self.n_qubits]
        self.ring_edges_even: List[Tuple[int, int]] = self._ring_edges(parity=0)
        self.ring_edges_odd: List[Tuple[int, int]] = self._ring_edges(parity=1)
        self.ce_edges: List[Tuple[int, int]] = list(self.ring_edges_even)
        self.sx_edges: List[Tuple[int, int]] = list(self.ring_edges_even)
        self.ov_butterfly_pairs: List[Tuple[int, int]] = self._ov_butterfly_pairs()
        self.orf0_pairs: List[Tuple[int, int]] = self._orf0_like_pairs()
        self.m1_edges: List[Tuple[int, int]] = list(self.ring_edges_even)
        self.m2_edges: List[Tuple[int, int]] = list(self.ring_edges_odd)

        # Precompute layer edge sets alternating even/odd for coverage on a ring
        self.layer_edges: List[List[Tuple[int, int]]] = [
            (self.ring_edges_even if (ell % 2 == 0) else self.ring_edges_odd) for ell in range(self.L)
        ]

        # Parameter bookkeeping: compute total and create index slices
        idx = 0
        self.slices: Dict[str, Tuple[int, int]] = {}

        if self.include_pre_z:
            self.slices["pre_z"] = (idx, idx + self.n_qubits)
            idx += self.n_qubits

        # ORF0-like preselection Heisenberg angles (one per spatial pair)
        self.slices["orf0"] = (idx, idx + len(self.orf0_pairs))
        idx += len(self.orf0_pairs)

        # OV butterfly Heisenberg angles (one per (o,v) pair)
        self.slices["ov_bfly"] = (idx, idx + len(self.ov_butterfly_pairs))
        idx += len(self.ov_butterfly_pairs)

        # Spin-exchange cross-spin couplings η_{pq}
        self.slices["sx"] = (idx, idx + len(self.sx_edges))
        idx += len(self.sx_edges)

        # CE parameters per pair: ε and ζ per CE edge if enabled
        if self.use_ce:
            self.slices["ce_eps"] = (idx, idx + len(self.ce_edges))
            idx += len(self.ce_edges)
            self.slices["ce_zeta"] = (idx, idx + len(self.ce_edges))
            idx += len(self.ce_edges)
        else:
            self.slices["ce_eps"] = (idx, idx)
            self.slices["ce_zeta"] = (idx, idx)

        # Global fFFT-like diagonal block: φ_k and ψ_k per spatial orbital
        if self.include_fft_block:
            self.slices["fft_phi"] = (idx, idx + self.n_spatial)
            idx += self.n_spatial
            self.slices["fft_psi"] = (idx, idx + self.n_spatial)
            idx += self.n_spatial
        else:
            self.slices["fft_phi"] = (idx, idx)
            self.slices["fft_psi"] = (idx, idx)

        # Local diagonal block: φ_p and ψ_p per spatial orbital
        if self.include_local_diag:
            self.slices["loc_phi"] = (idx, idx + self.n_spatial)
            idx += self.n_spatial
            self.slices["loc_psi"] = (idx, idx + self.n_spatial)
            idx += self.n_spatial
        else:
            self.slices["loc_phi"] = (idx, idx)
            self.slices["loc_psi"] = (idx, idx)

        # Pair entanglers (two perfect matchings)
        self.slices["pe_gamma1"] = (idx, idx + len(self.m1_edges))
        idx += len(self.m1_edges)
        self.slices["pe_gamma2"] = (idx, idx + len(self.m2_edges))
        idx += len(self.m2_edges)

        # Macro layers: per-edge Heisenberg angles + micro phases per layer
        self.layer_slices: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for ell in range(self.L):
            ecount = len(self.layer_edges[ell])
            heis_slice = (idx, idx + ecount)
            idx += ecount
            micro_slice = (idx, idx + self.micro_K)
            idx += self.micro_K
            self.layer_slices.append((heis_slice, micro_slice))

        if self.include_post_z:
            self.slices["post_z"] = (idx, idx + self.n_qubits)
            idx += self.n_qubits
        else:
            self.slices["post_z"] = (idx, idx)

        self.n_params = idx

    # --------------------- helper topology and wiring ---------------------
    def _ring_edges(self, parity: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_spatial <= 1:
            return edges
        for o in range(self.n_spatial):
            if (o % 2) == parity:
                q = (o + 1) % self.n_spatial
                if o != q:
                    edges.append((o, q))
        return edges

    def _ov_butterfly_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_occ_spatial == 0 or self.n_vir == 0:
            return pairs
        r = math.ceil(math.log2(self.n_vir))
        limit = min(self.n_occ_spatial, self.n_vir)
        for t in range(r):
            for o in range(limit):
                v_local = (o ^ (1 << t)) % self.n_vir
                v = self.n_occ_spatial + v_local
                if o != v:
                    pairs.append((o, v))
        return pairs

    def _orf0_like_pairs(self) -> List[Tuple[int, int]]:
        # Deterministic OV-biased selection mimicking ORF0 with O(N log N) size
        pairs: List[Tuple[int, int]] = []
        if self.n_occ_spatial == 0 or self.n_vir == 0 or self.k_base <= 0:
            return pairs
        k_p = self.k_base * max(1, math.ceil(math.log2(max(self.n_spatial, 1))))
        limit = min(self.n_occ_spatial, self.n_vir)
        for o in range(limit):
            # choose k_p closest virtuals in circular sense
            picked = 0
            d = 0
            while picked < k_p and d < self.n_vir:
                v_local = (o + d) % self.n_vir
                v = self.n_occ_spatial + v_local
                if o != v:
                    pairs.append((o, v))
                    picked += 1
                d += 1
        return pairs

    def _w_alpha(self, o: int) -> Optional[int]:
        w = 2 * o
        return w if w < self.n_qubits else None

    def _w_beta(self, o: int) -> Optional[int]:
        w = 2 * o + 1
        return w if w < self.n_qubits else None

    # --------------------- primitive operators ---------------------
    def _apply_heisenberg(self, theta, wa: int, wb: int) -> None:
        qml.IsingXX(phi=theta, wires=[wa, wb])
        qml.IsingYY(phi=theta, wires=[wa, wb])
        qml.IsingZZ(phi=theta, wires=[wa, wb])

    def _apply_heisenberg_spatial(self, theta, o: int, q: int) -> None:
        wa_a = self._w_alpha(o)
        wa_b = self._w_beta(o)
        wb_a = self._w_alpha(q)
        wb_b = self._w_beta(q)
        if wa_a is not None and wb_a is not None:
            self._apply_heisenberg(theta, wa_a, wb_a)
        if wa_b is not None and wb_b is not None:
            self._apply_heisenberg(theta, wa_b, wb_b)

    def _apply_spin_exchange(self, theta, o: int, q: int) -> None:
        # Cross-spin XX+YY between (oα,qβ) and (oβ,qα)
        oa = self._w_alpha(o)
        ob = self._w_beta(o)
        qa = self._w_alpha(q)
        qb = self._w_beta(q)
        if oa is not None and qb is not None:
            qml.IsingXX(phi=theta, wires=[oa, qb])
            qml.IsingYY(phi=theta, wires=[oa, qb])
        if ob is not None and qa is not None:
            qml.IsingXX(phi=theta, wires=[ob, qa])
            qml.IsingYY(phi=theta, wires=[ob, qa])

    def _apply_on_site_J(self, zeta, o: int) -> None:
        # e^{-i zeta Z_{oα}Z_{oβ}}; use IsingZZ(phi=2*zeta)
        oa = self._w_alpha(o)
        ob = self._w_beta(o)
        if oa is not None and ob is not None:
            qml.IsingZZ(phi=2 * zeta, wires=[oa, ob])

    def _apply_ce_block(self, eps, zeta, o: int, q: int) -> None:
        # Two CE variants around H_{oq} and on-site J terms at o and q.
        if self.ce_variant == "symmetric":
            # e^{+i(ε/2)A} e^{+iζ B} e^{+i(ε/2)A} e^{-iζ B}
            self._apply_heisenberg_spatial(eps / 2, o, q)
            self._apply_on_site_J(zeta, o)
            self._apply_on_site_J(zeta, q)
            self._apply_heisenberg_spatial(eps / 2, o, q)
            self._apply_on_site_J(-zeta, o)
            self._apply_on_site_J(-zeta, q)
        else:
            # basic: e^{+iε A} e^{+iζ B} e^{-iε A} e^{-iζ B}
            self._apply_heisenberg_spatial(eps, o, q)
            self._apply_on_site_J(zeta, o)
            self._apply_on_site_J(zeta, q)
            self._apply_heisenberg_spatial(-eps, o, q)
            self._apply_on_site_J(-zeta, o)
            self._apply_on_site_J(-zeta, q)

    def _apply_matching_pe(self, gamma, edges: List[Tuple[int, int]]) -> None:
        # Apply ZZ entanglers across same-spin neighbors for both spins
        for (o, q) in edges:
            oa = self._w_alpha(o)
            qa = self._w_alpha(q)
            ob = self._w_beta(o)
            qb = self._w_beta(q)
            if oa is not None and qa is not None:
                qml.IsingZZ(phi=gamma, wires=[oa, qa])
            if ob is not None and qb is not None:
                qml.IsingZZ(phi=gamma, wires=[ob, qb])

    def _apply_routing_swaps(self, parity: int) -> None:
        # Simple swap skeleton to mimic routing; parity toggles pattern
        # This is depth-limited and device-independent.
        start = parity
        for o in range(start, self.n_spatial - 1, 2):
            oa = self._w_alpha(o)
            qa = self._w_alpha(o + 1)
            ob = self._w_beta(o)
            qb = self._w_beta(o + 1)
            if oa is not None and qa is not None:
                qml.SWAP(wires=[oa, qa])
            if ob is not None and qb is not None:
                qml.SWAP(wires=[ob, qb])

    # --------------------- circuit definition ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEx-OVB-LR-CE final ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape is (n_params,).
        """
        idx = 0

        # Initial per-qubit phases
        if self.include_pre_z:
            s, e = self.slices["pre_z"]
            for w in range(self.n_qubits):
                qml.RZ(phi=params[s + w], wires=w)
            idx = e

        # ORF0-like Heisenberg pairs
        s, e = self.slices["orf0"]
        for k, (o, q) in enumerate(self.orf0_pairs):
            theta = params[s + k]
            self._apply_heisenberg_spatial(theta, o, q)
        idx = e

        # OV butterfly Heisenberg pairs
        s, e = self.slices["ov_bfly"]
        for k, (o, v) in enumerate(self.ov_butterfly_pairs):
            theta = params[s + k]
            self._apply_heisenberg_spatial(theta, o, v)
        idx = e

        # Spin-exchange couplings
        s, e = self.slices["sx"]
        for k, (o, q) in enumerate(self.sx_edges):
            eta = params[s + k]
            self._apply_spin_exchange(eta, o, q)
        idx = e

        # CE modules
        s_eps, e_eps = self.slices["ce_eps"]
        s_ze, e_ze = self.slices["ce_zeta"]
        if self.use_ce and (e_eps - s_eps) == len(self.ce_edges):
            for k, (o, q) in enumerate(self.ce_edges):
                eps = params[s_eps + k]
                ze = params[s_ze + k]
                self._apply_ce_block(eps, ze, o, q)
            idx = e_ze
        else:
            idx = max(idx, e_ze)

        # Global fFFT-like diagonal block
        s_phi, e_phi = self.slices["fft_phi"]
        s_psi, e_psi = self.slices["fft_psi"]
        if self.include_fft_block and (e_phi - s_phi) == self.n_spatial:
            # U_fFFT ≈ H on each wire
            for o in range(self.n_spatial):
                oa = self._w_alpha(o)
                ob = self._w_beta(o)
                if oa is not None:
                    qml.Hadamard(wires=oa)
                if ob is not None:
                    qml.Hadamard(wires=ob)
            # Diagonal e^{-i [φ ZZ + ψ (Z+Z)]}
            for o in range(self.n_spatial):
                phi = params[s_phi + o]
                psi = params[s_psi + o]
                oa = self._w_alpha(o)
                ob = self._w_beta(o)
                if oa is not None:
                    qml.RZ(phi=psi, wires=oa)
                if ob is not None:
                    qml.RZ(phi=psi, wires=ob)
                if oa is not None and ob is not None:
                    qml.IsingZZ(phi=2 * phi, wires=[oa, ob])
            # U_fFFT^† ≈ H again
            for o in range(self.n_spatial):
                oa = self._w_alpha(o)
                ob = self._w_beta(o)
                if oa is not None:
                    qml.Hadamard(wires=oa)
                if ob is not None:
                    qml.Hadamard(wires=ob)
            idx = e_psi
        else:
            idx = max(idx, e_psi)

        # Local diagonal block U_loc e^{-i[...]} U_loc^† (use identity for U_loc)
        s_phi, e_phi = self.slices["loc_phi"]
        s_psi, e_psi = self.slices["loc_psi"]
        if self.include_local_diag and (e_phi - s_phi) == self.n_spatial:
            for o in range(self.n_spatial):
                phi = params[s_phi + o]
                psi = params[s_psi + o]
                oa = self._w_alpha(o)
                ob = self._w_beta(o)
                if oa is not None:
                    qml.RZ(phi=psi, wires=oa)
                if ob is not None:
                    qml.RZ(phi=psi, wires=ob)
                if oa is not None and ob is not None:
                    qml.IsingZZ(phi=2 * phi, wires=[oa, ob])
            idx = e_psi
        else:
            idx = max(idx, e_psi)

        # Pair entanglers on two matchings
        s, e = self.slices["pe_gamma1"]
        if e - s == len(self.m1_edges):
            for k, _ in enumerate(self.m1_edges):
                self._apply_matching_pe(params[s + k], self.m1_edges[k : k + 1])
        idx = e
        s, e = self.slices["pe_gamma2"]
        if e - s == len(self.m2_edges):
            for k, _ in enumerate(self.m2_edges):
                self._apply_matching_pe(params[s + k], self.m2_edges[k : k + 1])
        idx = e

        # L macro layers with routing and micro-phases
        for ell in range(self.L):
            heis_slice, micro_slice = self.layer_slices[ell]
            hs, he = heis_slice
            ms, me = micro_slice
            edges = self.layer_edges[ell]
            for k, (o, q) in enumerate(edges):
                theta = params[hs + k]
                self._apply_heisenberg_spatial(theta, o, q)
            # routing placeholder
            if self.routing in ("fswap", "benes"):
                self._apply_routing_swaps(parity=(ell % 2))
            # micro features: apply K uniform phases across all wires
            for k in range(self.micro_K):
                lam = params[ms + k]
                for w in range(self.n_qubits):
                    qml.RZ(phi=lam, wires=w)
            idx = me

        # Final per-qubit phases
        if self.include_post_z:
            s, e = self.slices["post_z"]
            for w in range(self.n_qubits):
                qml.RZ(phi=params[s + w], wires=w)
            idx = e
        # End of circuit
