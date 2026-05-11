from typing import List, Tuple, Optional, Dict, Set, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DASHP2CHAnsatz(BaseVQEAnsatz):
    """DASH-P2CH: Distance-Adaptive Seniority-Zero HVA with Shared-Matching Geminal Angles.

    - Preserves particle number and spin symmetries (N, S_z, S^2) via spin-tied operations
      and seniority-zero generators.
    - One block structure (echoed): D_z · J · [1/2 Geminal_ring · 1/2 Pair2 · 1/2 CorrHop] ·
      [1/2 CorrHop · 1/2 Pair2 · 1/2 Geminal_ring].
    - Geminal angles are shared per ring matching (even vs odd) to reduce variance and
      over-parameterization.

    Args:
        device (BaseDevice): Quantum device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (active space supported).
        layers (int, optional): Number of echoed blocks. Default 2.
        distance_bins (Optional[List[int]], optional): Ring distance bins D. If None, set to [1,2,3]
            when M >= 6, else [1,2].
        k_pair2 (Optional[int], optional): Degree cap per orbital for sparse pair-doubles.
            If None, set to 3 when M >= 6, else 2.
        echo (bool, optional): Use echoed half-angle ordering. Default True.

    Notes:
        - Spin-orbital wire mapping: spatial p -> (alpha=2p, beta=2p+1).
        - Reference state: paired HF-like determinant with first Ne/2 spatial orbitals filled.
        - Uses only allowed MolecularHamiltonian getters.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        distance_bins: Optional[List[int]] = None,
        k_pair2: Optional[int] = None,
        echo: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core counts from allowed getters
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Spatial orbitals M from active info if available, else from spin orbitals/qubits
        active_orbs: int = self.hamiltonian.get_active_orbitals()
        if active_orbs and active_orbs > 0:
            self.M: int = min(active_orbs, self.n_qubits // 2)
        else:
            spin_orbs: int = self.hamiltonian.get_active_spin_orbitals()
            if not spin_orbs or spin_orbs <= 0:
                spin_orbs = self.hamiltonian.get_spin_orbitals()
            if not spin_orbs or spin_orbs <= 0:
                spin_orbs = self.n_qubits
            self.M = min(spin_orbs // 2, self.n_qubits // 2)

        self.layers: int = max(1, int(layers))
        # Default distance bins: adaptive
        if distance_bins is None:
            default_bins = [1, 2, 3] if self.M >= 6 else [1, 2]
        else:
            default_bins = list(distance_bins)
        self.distance_bins: List[int] = self._sanitize_bins(default_bins, self.M)
        # Default k_pair2: adaptive
        if k_pair2 is None:
            k_val = 3 if self.M >= 6 else 2
        else:
            k_val = int(k_pair2)
        self.k_pair2: int = max(0, k_val)
        self.echo: bool = bool(echo)

        # Precompute ring structures and sparse sets
        self.match_even: List[Tuple[int, int]]
        self.match_odd: List[Tuple[int, int]]
        self.match_even, self.match_odd = self._ring_matchings(self.M)
        self.bin_pairs: Dict[int, List[Tuple[int, int]]] = self._build_bins(self.M, self.distance_bins)
        self.pair2_edges: List[Tuple[int, int]] = self._build_pair2_edges(self.M, self.k_pair2)

        # Parameter accounting per block
        n_phi = self.M
        n_lambda = len(self.distance_bins)
        n_gamma = 2  # shared per matching: (gamma_even, gamma_odd)
        n_theta = len(self.pair2_edges)
        n_kappa = len(self.distance_bins)
        self._sizes_per_block = (n_phi, n_lambda, n_gamma, n_theta, n_kappa)
        params_per_block = sum(self._sizes_per_block)
        self.n_params: int = self.layers * params_per_block

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DASH-P2CH ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length self.n_params.
        """
        # Prepare seniority-zero paired HF reference
        self._prepare_reference_state()

        # Apply echoed blocks
        idx = 0
        n_phi, n_lambda, n_gamma, n_theta, n_kappa = self._sizes_per_block
        for _ in range(self.layers):
            phi = params[idx : idx + n_phi]
            idx += n_phi
            lambdas = params[idx : idx + n_lambda]
            idx += n_lambda
            gamma = params[idx : idx + n_gamma]
            idx += n_gamma
            theta = params[idx : idx + n_theta]
            idx += n_theta
            kappa = params[idx : idx + n_kappa]
            idx += n_kappa

            # Diagonal parts first
            self._apply_Dz(phi)
            self._apply_Jastrow(lambdas)

            # Echoed core with half-angles and specified order
            if self.echo:
                self._apply_geminal_ring(gamma_even=gamma[0], gamma_odd=gamma[1], half=True)
                self._apply_pair2(theta, half=True)
                self._apply_corr_hop(kappa, half=True)

                self._apply_corr_hop(kappa, half=True)
                self._apply_pair2(theta, half=True)
                self._apply_geminal_ring(gamma_even=gamma[0], gamma_odd=gamma[1], half=True)
            else:
                # Non-echoed full-angle ordering
                self._apply_geminal_ring(gamma_even=gamma[0], gamma_odd=gamma[1], half=False)
                self._apply_pair2(theta, half=False)
                self._apply_corr_hop(kappa, half=False)

    # ------------------------ Helper methods ------------------------

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _sanitize_bins(self, bins: List[int], M: int) -> List[int]:
        if M <= 1:
            return []
        max_d = M // 2
        out = sorted({int(d) for d in bins if 1 <= int(d) <= max_d})
        return out

    def _ring_matchings(self, M: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even: List[Tuple[int, int]] = []
        odd: List[Tuple[int, int]] = []
        if M <= 1:
            return even, odd
        # Even matching: (0,1), (2,3), ...
        for p in range(0, M, 2):
            q = (p + 1) % M
            a, b = (p, q) if p < q else (q, p)
            if a != b and (a, b) not in even:
                even.append((a, b))
        # Odd matching: (1,2), (3,4), ..., (M-1,0)
        for p in range(1, M, 2):
            q = (p + 1) % M
            a, b = (p, q) if p < q else (q, p)
            if a != b and (a, b) not in odd:
                odd.append((a, b))
        return even, odd

    def _build_bins(self, M: int, bins: List[int]) -> Dict[int, List[Tuple[int, int]]]:
        pairs: Dict[int, List[Tuple[int, int]]] = {d: [] for d in bins}
        if M <= 1:
            return pairs
        for d in bins:
            seen: Set[Tuple[int, int]] = set()
            for p in range(M):
                q = (p + d) % M
                a, b = (p, q) if p < q else (q, p)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                pairs[d].append((a, b))
                seen.add((a, b))
        return pairs

    def _build_pair2_edges(self, M: int, k: int) -> List[Tuple[int, int]]:
        if M <= 1 or k <= 0:
            return []
        deg = [0] * M
        chosen: Set[Tuple[int, int]] = set()
        target_edges = (k * M) // 2
        # Distance-growing selection
        for d in range(1, (M // 2) + 1):
            for p in range(M):
                q = (p + d) % M
                a, b = (p, q) if p < q else (q, p)
                if a == b or (a, b) in chosen:
                    continue
                if deg[a] < k and deg[b] < k:
                    chosen.add((a, b))
                    deg[a] += 1
                    deg[b] += 1
                    if len(chosen) >= target_edges:
                        return list(chosen)
        return list(chosen)

    def _prepare_reference_state(self) -> None:
        # Active electrons preferred; fallback to total electrons
        nelec = self.hamiltonian.get_active_electrons()
        if not nelec or nelec <= 0:
            nelec = self.hamiltonian.get_electrons()
        if not nelec or nelec < 0:
            nelec = 0
        n_pairs = max(0, min(self.M, nelec // 2))
        for p in range(n_pairs):
            qml.PauliX(wires=self._alpha(p))
            qml.PauliX(wires=self._beta(p))

    # ------------------------ Gate application blocks ------------------------

    def _apply_Dz(self, phi) -> None:
        # e^{-i phi_p (Z_{pα}+Z_{pβ})/2} via two RZ rotations
        for p in range(self.M):
            a = self._alpha(p)
            b = self._beta(p)
            qml.RZ(phi=phi[p], wires=a)
            qml.RZ(phi=phi[p], wires=b)

    def _apply_Jastrow(self, lambdas) -> None:
        # For each bin d, exp[-i λ_d/4 (Zpα+Zpβ)(Zqα+Zqβ)] => four ZZ terms with phi=λ_d/2 in IsingZZ
        for i, d in enumerate(self.distance_bins):
            lam = lambdas[i]
            for (p, q) in self.bin_pairs.get(d, []):
                pa, pb = self._alpha(p), self._beta(p)
                qa, qb = self._alpha(q), self._beta(q)
                qml.IsingZZ(phi=lam / 2.0, wires=[pa, qa])
                qml.IsingZZ(phi=lam / 2.0, wires=[pa, qb])
                qml.IsingZZ(phi=lam / 2.0, wires=[pb, qa])
                qml.IsingZZ(phi=lam / 2.0, wires=[pb, qb])

    def _apply_geminal_ring(self, gamma_even, gamma_odd, half: bool) -> None:
        # Shared-angle geminal exchanges per matching across the ring
        scale = 0.5 if half else 1.0
        ge = gamma_even * scale
        go = gamma_odd * scale
        # Even matching
        for (p, q) in self.match_even:
            pa, qa = self._alpha(p), self._alpha(q)
            pb, qb = self._beta(p), self._beta(q)
            qml.IsingXX(phi=ge, wires=[pa, qa])
            qml.IsingYY(phi=ge, wires=[pa, qa])
            qml.IsingXX(phi=ge, wires=[pb, qb])
            qml.IsingYY(phi=ge, wires=[pb, qb])
        # Odd matching
        for (p, q) in self.match_odd:
            pa, qa = self._alpha(p), self._alpha(q)
            pb, qb = self._beta(p), self._beta(q)
            qml.IsingXX(phi=go, wires=[pa, qa])
            qml.IsingYY(phi=go, wires=[pa, qa])
            qml.IsingXX(phi=go, wires=[pb, qb])
            qml.IsingYY(phi=go, wires=[pb, qb])

    def _apply_pair2(self, theta, half: bool) -> None:
        # Sparse seniority-zero pair-doubles using FermionicDoubleExcitation
        if not self.pair2_edges:
            return
        scale = 0.5 if half else 1.0
        for i, (p, q) in enumerate(self.pair2_edges):
            ang = theta[i] * scale
            qa, qb = self._alpha(q), self._beta(q)
            pa, pb = self._alpha(p), self._beta(p)
            qml.FermionicDoubleExcitation(weight=ang, wires1=[qa, qb], wires2=[pa, pb])

    def _apply_corr_hop(self, kappa, half: bool) -> None:
        # Correlated-hopping: parity-controlled XY per distance bin and spin channel
        scale = 0.5 if half else 1.0
        for i, d in enumerate(self.distance_bins):
            kap = kappa[i] * scale
            for (p, q) in self.bin_pairs.get(d, []):
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                # Alpha channel controlled by beta parity Z_{pβ}Z_{qβ}
                qml.CNOT(wires=[pb, pa])
                qml.CNOT(wires=[qb, pa])
                qml.IsingXX(phi=kap, wires=[pa, qa])
                qml.IsingYY(phi=kap, wires=[pa, qa])
                qml.CNOT(wires=[qb, pa])
                qml.CNOT(wires=[pb, pa])
                # Beta channel controlled by alpha parity Z_{pα}Z_{qα}
                qml.CNOT(wires=[pa, pb])
                qml.CNOT(wires=[qa, pb])
                qml.IsingXX(phi=kap, wires=[pb, qb])
                qml.IsingYY(phi=kap, wires=[pb, qb])
                qml.CNOT(wires=[qa, pb])
                qml.CNOT(wires=[pa, pb])
