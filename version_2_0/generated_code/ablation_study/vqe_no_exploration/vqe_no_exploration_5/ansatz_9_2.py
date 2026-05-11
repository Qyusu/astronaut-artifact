from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JPGExactTwistPTmax(BaseVQEAnsatz):
    """S2-BE-2J-PG-ExactTwistPTmax ansatz (Operational Pair-Qubit + Spectral Truncation).

    Layer structure per formula (hardware-agnostic, diagonal blocks as exact phase gadgets):
      U = Π_ℓ [ MixA · PT(κ) · Π_r exp(-i θ_{1,r} (Σ_p α^{(1)}_{pr} N_p)^2)
                 · PT(-λ κ) · MixB · exp(-i ζ Σ_p (N_p-1)^2)
                 · Π_r exp(-i χ_r (Σ_p α^{cross}_{pr} N_p)(Σ_q α^{cross}_{qr} N_q))
                 · Twist(s) · Π_r exp(-i θ_{2,r} (Σ_p α^{(2)}_{pr} N_p)^2) · Twist(s)^† ] |HF>

    Implementation notes:
      - Seniority-zero preserving mixers and PT use qml.DoubleExcitation on spin-orbital wires
        grouped by spatial orbital pairs (pα, pβ).
      - Diagonal blocks (Jastrow and cross) are compiled exactly into Z, ZZ phase gadgets.
      - Defaults include adaptive compression consistent with the idea (bins, kernel-tying for PT).

    Args:
        device: wrapped device
        hamiltonian: MolecularHamiltonian (accessed only via allowed get_* methods)
        layers: number of repetition blocks (default 2)
        echo_lambda: 0<λ<1 echo scaling for PT inversion (default 0.5)
        r_j1: rank for first Jastrow bank (default set adaptively)
        r_j2: rank for second Jastrow bank (default set adaptively)
        r_cross: rank for cross-quadratic bank (default set adaptively)
        mixer_bins: number of tying bins per matching (default adaptive: max(1, M//20))
        pt_mode: 'per_edge' | 'match_tied' | 'kernel' (default adaptive: 'kernel' if M>=50 else 'match_tied')
        pt_max_range: for kernel mode, include pairs with |p-q|<=pt_max_range (default min(3, M-1) if kernel)
        seed: deterministic seed for sign patterns (default 1)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        echo_lambda: float = 0.5,
        r_j1: Optional[int] = None,
        r_j2: Optional[int] = None,
        r_cross: Optional[int] = None,
        mixer_bins: Optional[int] = None,
        pt_mode: Optional[str] = None,
        pt_max_range: Optional[int] = None,
        seed: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Spatial orbitals count; ignore residual if odd
        self.M = max(0, self.n_qubits // 2)

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.echo_lambda = float(echo_lambda)
        self.seed = int(seed)

        # Adaptive defaults
        # Mixer bins: tie parameters within each matching into B bins
        self.mixer_bins = mixer_bins if isinstance(mixer_bins, int) and mixer_bins > 0 else max(1, self.M // 20)

        # PT mode and range
        if pt_mode not in ("per_edge", "match_tied", "kernel", None):
            pt_mode = None
        self.pt_mode = pt_mode if pt_mode is not None else ("kernel" if self.M >= 50 else "match_tied")
        self.pt_max_range = pt_max_range
        if self.pt_mode == "kernel":
            default_range = max(1, min(3, self.M - 1))
            self.pt_max_range = (
                default_range if (self.pt_max_range is None or self.pt_max_range < 1) else min(self.pt_max_range, max(1, self.M - 1))
            )
        else:
            self.pt_max_range = 1

        # Ranks by size (spectral truncation policy placeholders)
        if r_j1 is None:
            self.r_j1 = min(12 if self.M >= 50 else 8, max(1, self.M))
        else:
            self.r_j1 = max(1, min(int(r_j1), max(1, self.M)))
        if r_j2 is None:
            self.r_j2 = min(12 if self.M >= 50 else 8, max(1, self.M))
        else:
            self.r_j2 = max(1, min(int(r_j2), max(1, self.M)))
        if r_cross is None:
            self.r_cross = 2 if self.M >= 12 else 1 if self.M >= 2 else 0
        else:
            self.r_cross = max(0, min(int(r_cross), max(0, self.M)))

        # Precompute chain adjacency and matchings over spatial orbitals
        self.spatial_edges: List[Tuple[int, int]] = []
        if self.M >= 2:
            self.spatial_edges = [(p, p + 1) for p in range(self.M - 1)]
        self.even_edges: List[Tuple[int, int]] = [e for e in self.spatial_edges if (e[0] % 2) == 0]
        self.odd_edges: List[Tuple[int, int]] = [e for e in self.spatial_edges if (e[0] % 2) == 1]

        # Precompute long-range PT pairs if kernel mode
        self.long_pairs: List[Tuple[int, int, int]] = []  # (p, q, dist)
        if self.M >= 2 and self.pt_mode == "kernel":
            for p in range(self.M):
                for q in range(p + 1, self.M):
                    d = abs(p - q)
                    if 1 <= d <= self.pt_max_range:
                        self.long_pairs.append((p, q, d))

        # Precompute Jastrow/cross coefficient vectors (orthonormal-like)
        self.alpha_j1: List[List[float]] = self._make_bank(self.M, self.r_j1, bank_type="dct")
        self.alpha_j2: List[List[float]] = self._make_bank(self.M, self.r_j2, bank_type="sine")
        self.alpha_cross: List[List[float]] = self._make_cross_bank(self.M, self.r_cross)

        # Parameter count per layer
        B = self.mixer_bins
        n_edges = len(self.spatial_edges)
        pt_params = {
            "per_edge": n_edges,
            "match_tied": 2 if n_edges > 0 else 0,
            "kernel": 2 if self.M >= 2 else 0,
        }[self.pt_mode]
        per_layer = (2 * B) + pt_params + self.r_j1 + (2 * B) + 1 + self.r_cross + 1 + self.r_j2
        self.n_params = self.layers * per_layer

        # Resolve active spin orbitals/electrons for HF preparation
        self._n_spin_orbs = self._resolve_active_spin_orbitals(self.n_qubits)
        self._n_elec = self._resolve_active_electrons(self._n_spin_orbs)

    # -------------------------- utilities --------------------------
    def _resolve_active_spin_orbitals(self, fallback_n: int) -> int:
        n = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n, int) or n <= 0 or n > fallback_n:
            n = fallback_n
        return n

    def _resolve_active_electrons(self, max_spin_orbs: int) -> int:
        ne = self.hamiltonian.get_active_electrons()
        if not isinstance(ne, int) or ne <= 0 or ne > max_spin_orbs:
            ne = self.hamiltonian.get_electrons()
            if not isinstance(ne, int) or ne < 0:
                ne = 0
        return min(ne, max_spin_orbs)

    def _hf_bitstring(self) -> qml.numpy.ndarray:
        occ = [1 if i < self._n_elec else 0 for i in range(self.n_qubits)]
        return qml.numpy.array(occ, dtype=int)

    def _pair_wires(self, p: int) -> Tuple[int, int]:
        return p, p + self.M

    # --------------------- coefficient banks ----------------------
    @staticmethod
    def _dct_vec(M: int, k: int) -> List[float]:
        if M <= 0:
            return []
        import math

        vec = [math.cos(math.pi * (p + 0.5) * k / M) for p in range(M)]
        # Orthonormal scaling
        scale = (1.0 / math.sqrt(M)) if k == 0 else math.sqrt(2.0 / M)
        return [scale * v for v in vec]

    @staticmethod
    def _sine_vec(M: int, k: int) -> List[float]:
        if M <= 0:
            return []
        import math

        vec = [math.sin(math.pi * (p + 0.5) * k / M) for p in range(M)]
        # Normalize to unit L2
        norm = math.sqrt(sum(v * v for v in vec)) if M > 0 else 1.0
        norm = 1.0 if norm == 0.0 else norm
        return [v / norm for v in vec]

    def _make_bank(self, M: int, R: int, bank_type: str) -> List[List[float]]:
        bank: List[List[float]] = []
        if M <= 0 or R <= 0:
            return bank
        for r in range(R):
            k = r if r < M else (r % M)
            if bank_type == "dct":
                bank.append(self._dct_vec(M, k))
            else:
                bank.append(self._sine_vec(M, max(1, k)))
        return bank

    def _make_cross_bank(self, M: int, R: int) -> List[List[float]]:
        out: List[List[float]] = []
        if M <= 0 or R <= 0:
            return out
        import math

        # r=0: alternating sign pattern
        alt = [((-1) ** p) for p in range(M)]
        norm = math.sqrt(sum(v * v for v in alt))
        out.append([v / norm for v in alt])
        for r in range(1, R):
            # additional DCT modes skipping k=0 to diversify
            k = 1 + (r - 1) % max(1, M - 1)
            out.append(self._dct_vec(M, k))
        return out

    # ------------------------- building blocks -------------------------
    def _apply_double_excitation_binned(self, angles_bins: List[float], edges: List[Tuple[int, int]]) -> None:
        if self.M < 2 or len(edges) == 0:
            return
        B = max(1, int(self.mixer_bins))
        n = len(edges)
        # chunk size per bin
        import math

        chunk = max(1, math.ceil(n / B))
        for idx_edge, (p, q) in enumerate(edges):
            bin_id = min(idx_edge // chunk, B - 1)
            ang = angles_bins[min(bin_id, len(angles_bins) - 1)] if len(angles_bins) > 0 else 0.0
            a_p, b_p = self._pair_wires(p)
            a_q, b_q = self._pair_wires(q)
            qml.DoubleExcitation(phi=ang, wires=[a_p, a_q, b_p, b_q])

    def _apply_pt_network(self, mode: str, params_slice: List[float], scale: float = 1.0) -> None:
        if self.M < 2:
            return
        if mode == "per_edge":
            # params per nearest-neighbour edge (in spatial order)
            for ang, (p, q) in zip(params_slice, self.spatial_edges):
                a_p, b_p = self._pair_wires(p)
                a_q, b_q = self._pair_wires(q)
                qml.DoubleExcitation(phi=scale * ang, wires=[a_p, a_q, b_p, b_q])
        elif mode == "match_tied":
            if len(params_slice) < 2:
                return
            k_even, k_odd = params_slice[0], params_slice[1]
            for (p, q) in self.even_edges:
                a_p, b_p = self._pair_wires(p)
                a_q, b_q = self._pair_wires(q)
                qml.DoubleExcitation(phi=scale * k_even, wires=[a_p, a_q, b_p, b_q])
            for (p, q) in self.odd_edges:
                a_p, b_p = self._pair_wires(p)
                a_q, b_q = self._pair_wires(q)
                qml.DoubleExcitation(phi=scale * k_odd, wires=[a_p, a_q, b_p, b_q])
        else:  # kernel
            if len(params_slice) < 2 or len(self.long_pairs) == 0:
                return
            a_amp, a_alpha = params_slice[0], params_slice[1]
            import math

            for (p, q, d) in self.long_pairs:
                ang = scale * a_amp * math.exp(-a_alpha * float(d))
                a_p, b_p = self._pair_wires(p)
                a_q, b_q = self._pair_wires(q)
                qml.DoubleExcitation(phi=ang, wires=[a_p, a_q, b_p, b_q])

    def _apply_twist(self, s: float) -> None:
        for w in range(self.n_qubits):
            qml.RX(phi=s, wires=w)

    def _apply_onsite_curvature(self, zeta: float) -> None:
        # e^{-i zeta Σ_p (N_p-1)^2}; contributes 1/2 ZZ within each spatial orbital
        for p in range(self.M):
            a_p, b_p = self._pair_wires(p)
            # coefficient is (zeta * 1/2) for ZZ; IsingZZ(phi) implements exp(-i phi/2 ZZ)
            qml.IsingZZ(phi=zeta, wires=[a_p, b_p])

    def _apply_quadratic_from_linear(self, alpha: List[float], angle: float, double_factor: bool) -> None:
        # Implements exp(-i angle [ Σ_p alpha_p^2 N_p^2 + f Σ_{p<q} alpha_p alpha_q N_p N_q ])
        # where f = 2 if double_factor else 1.
        if self.M <= 0:
            return
        f = 2.0 if double_factor else 1.0
        # On-site contributions from N_p^2
        for p in range(self.M):
            a_p, b_p = self._pair_wires(p)
            c_self = angle * (alpha[p] * alpha[p])
            # N_p^2 = (3/2) + (1/2) Z_a Z_b - Z_a - Z_b
            # Single-Z terms: coeff = -c_self
            if c_self != 0.0:
                qml.RZ(phi=2.0 * (-c_self), wires=a_p)
                qml.RZ(phi=2.0 * (-c_self), wires=b_p)
                # ZZ within orbital: coeff = + (1/2) c_self
                qml.IsingZZ(phi=2.0 * (0.5 * c_self), wires=[a_p, b_p])
        # Cross contributions from N_p N_q
        for p in range(self.M):
            for q in range(p + 1, self.M):
                a_p_w, b_p_w = self._pair_wires(p)
                a_q_w, b_q_w = self._pair_wires(q)
                c_pair = angle * (f * alpha[p] * alpha[q])
                if c_pair == 0.0:
                    continue
                # N_p N_q = (1/4)(4 - 2(Z_pα+Z_pβ+Z_qα+Z_qβ) + ZZ four terms)
                # Single-Z coeff = - (1/2) c_pair on each involved spin wire
                z_coeff = -0.5 * c_pair
                qml.RZ(phi=2.0 * z_coeff, wires=a_p_w)
                qml.RZ(phi=2.0 * z_coeff, wires=b_p_w)
                qml.RZ(phi=2.0 * z_coeff, wires=a_q_w)
                qml.RZ(phi=2.0 * z_coeff, wires=b_q_w)
                # Four ZZ terms each with coeff = (1/4) c_pair
                zz_coeff = 0.25 * c_pair
                qml.IsingZZ(phi=2.0 * zz_coeff, wires=[a_p_w, a_q_w])
                qml.IsingZZ(phi=2.0 * zz_coeff, wires=[a_p_w, b_q_w])
                qml.IsingZZ(phi=2.0 * zz_coeff, wires=[b_p_w, a_q_w])
                qml.IsingZZ(phi=2.0 * zz_coeff, wires=[b_p_w, b_q_w])

    # --------------------------- circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-PG-ExactTwistPTmax circuit.

        Args:
            params (qml.numpy.ndarray): flat array with shape (n_params,).
        """
        # Prepare HF reference
        hf = self._hf_bitstring()
        if self.n_qubits > 0:
            qml.BasisState(state=hf, wires=range(self.n_qubits))

        B = self.mixer_bins
        n_edges = len(self.spatial_edges)
        idx = 0

        for _ in range(self.layers):
            # MixA: binned per matching
            betaA_even = [params[idx + k] for k in range(B)]
            idx += B
            betaA_odd = [params[idx + k] for k in range(B)]
            idx += B
            self._apply_double_excitation_binned(betaA_even, self.even_edges)
            self._apply_double_excitation_binned(betaA_odd, self.odd_edges)

            # PT forward
            if self.pt_mode == "per_edge":
                kappas = [params[idx + k] for k in range(n_edges)]
                idx += n_edges
                self._apply_pt_network(mode="per_edge", params_slice=kappas, scale=1.0)
            elif self.pt_mode == "match_tied":
                k_even = params[idx]
                k_odd = params[idx + 1]
                idx += 2
                self._apply_pt_network(mode="match_tied", params_slice=[k_even, k_odd], scale=1.0)
            else:  # kernel
                a_amp = params[idx]
                a_alpha = params[idx + 1]
                idx += 2
                self._apply_pt_network(mode="kernel", params_slice=[a_amp, a_alpha], scale=1.0)

            # J1 bank (rank-r exact gadgets)
            for r in range(self.r_j1):
                theta_r = params[idx]
                idx += 1
                self._apply_quadratic_from_linear(self.alpha_j1[r], angle=theta_r, double_factor=True)

            # PT echo with negative lambda
            if self.pt_mode == "per_edge":
                # reuse previous kappas by structure: mirror the same edges with -lambda
                for ang, (p, q) in zip(kappas if n_edges > 0 else [], self.spatial_edges):
                    a_p, b_p = self._pair_wires(p)
                    a_q, b_q = self._pair_wires(q)
                    qml.DoubleExcitation(phi=-self.echo_lambda * ang, wires=[a_p, a_q, b_p, b_q])
            elif self.pt_mode == "match_tied":
                self._apply_pt_network(mode="match_tied", params_slice=[-self.echo_lambda * k_even, -self.echo_lambda * k_odd], scale=1.0)
            else:
                self._apply_pt_network(mode="kernel", params_slice=[-self.echo_lambda * a_amp, a_alpha], scale=1.0)

            # MixB
            betaB_even = [params[idx + k] for k in range(B)]
            idx += B
            betaB_odd = [params[idx + k] for k in range(B)]
            idx += B
            self._apply_double_excitation_binned(betaB_even, self.even_edges)
            self._apply_double_excitation_binned(betaB_odd, self.odd_edges)

            # On-site curvature
            zeta = params[idx]
            idx += 1
            self._apply_onsite_curvature(zeta=zeta)

            # Cross bank (rank-Rc exact gadgets)
            for r in range(self.r_cross):
                chi_r = params[idx]
                idx += 1
                self._apply_quadratic_from_linear(self.alpha_cross[r], angle=chi_r, double_factor=False)

            # Twist, J2, inverse twist
            s = params[idx]
            idx += 1
            self._apply_twist(s=s)
            for r in range(self.r_j2):
                theta2_r = params[idx]
                idx += 1
                self._apply_quadratic_from_linear(self.alpha_j2[r], angle=theta2_r, double_factor=True)
            self._apply_twist(s=-s)

        return
