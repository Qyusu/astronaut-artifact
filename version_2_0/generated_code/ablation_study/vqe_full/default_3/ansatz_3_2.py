from typing import cast, List, Tuple, Optional, Dict, Sequence

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DTOpsu2PairXv3(BaseVQEAnsatz):
    """DT‑OPSU2‑PairX (v3): Distance‑Tied SU(2) with optional circulant Sx booster and ZZZ entangler.

    Structure (right-to-left): |phi_HF> -> U_ZZZ(tau3) -> exp(-i sum_{d} sum_p kappa_{p,d} Sx_{p,p+d}) ->
      L_main layers of [ for (p,q) in O*: e^{-i theta^alpha Sx_{pq}} e^{-i theta^beta Sz_{pq}} e^{-i theta^gamma Sx_{pq}}; per-orbital phases RZ(phi) ].

    Angle tying across pairs uses a compact Fourier basis over ring distance x = d/(M/2):
      f_theta(d) = sum_{k=0}^{n_basis-1} c_k^theta b_k(x), with L2-normalized c^theta.
      theta_{pq}^{theta_type,(ell)} = s_{theta_type}^{(ell)} * f_theta(d(p,q)) + residual_{pq}^{theta_type,(ell)} (if enabled).

    Implementation notes:
    - Sx_{pq} realized with DoubleExcitation on wires [pα, pβ, qα, qβ].
    - Sz_{pq} phase realized via single-qubit RZ: {-β/2 on p*, +β/2 on q*}.
    - Circulant Sx booster uses distance set circ_distances with low-rank (u,v) corrections disabled by default (rank_R=0).
    - Optional ring ZZZ entangler uses a single shared parameter tau3.
    - Optional single-qubit depolarizing noise can be applied after pair blocks and circulant gates for shot/noise studies.

    Hyperparameters have safe defaults and are independent of number of qubits. Trainable params are provided via `params`.

    Args:
        device (BaseDevice): target device wrapper.
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used).
        L_main (int, optional): number of main SU(2) layers. Defaults to 2.
        n_basis (int, optional): number of Fourier basis functions (cosine-only). Defaults to 3.
        share_spin_phase (bool, optional): if True, one phase per spatial orbital per layer; else per spin orbital. Defaults to True.
        main_distances (Optional[Sequence[int]], optional): distances used to form O*. If None, uses dyadic distances [1,2,4,...]. Defaults to None.
        circulant_enable (bool, optional): include circulant Sx booster layer. Defaults to True.
        circ_distances (Optional[Sequence[int]], optional): distances for circulant layer. If None, equals main_distances (or dyadic). Defaults to None.
        rank_R (int, optional): low-rank correction rank for circulant kappas. Defaults to 0.
        kappa_scale (float, optional): global scale for circulant kappas. Defaults to 1.0.
        enable_zzz (bool, optional): include ring ZZZ entangler with parameter tau3. Defaults to True.
        residuals_enabled (bool, optional): enable deterministic residual angles on a top fraction of edges. Defaults to False.
        residual_top_fraction (float, optional): fraction of edges to activate if residuals enabled. Defaults to 0.20.
        max_residual_edges (Optional[int], optional): cap on residual edges. If None, uncapped. Defaults to None.
        noise_p_depol1q (float, optional): single-qubit depolarizing probability applied after entangling blocks (0 disables). Defaults to 0.0.
        gauge_epsilon (float, optional): epsilon to stabilize L2 gauge normalization of basis coefficients. Defaults to 1e-12.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 2,
        n_basis: int = 3,
        share_spin_phase: bool = True,
        main_distances: Optional[Sequence[int]] = None,
        circulant_enable: bool = True,
        circ_distances: Optional[Sequence[int]] = None,
        rank_R: int = 0,
        kappa_scale: float = 1.0,
        enable_zzz: bool = True,
        residuals_enabled: bool = False,
        residual_top_fraction: float = 0.20,
        max_residual_edges: Optional[int] = None,
        noise_p_depol1q: float = 0.0,
        gauge_epsilon: float = 1e-12,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        # spatial orbitals (must be consistent with available qubits to avoid addressing non-existent wires)
        self.M: int = max(0, min(self.n_qubits, spin_orbitals) // 2)

        # Hyperparameters
        self.L_main: int = max(0, int(L_main))
        self.n_basis: int = max(1, int(n_basis))
        self.share_spin_phase: bool = bool(share_spin_phase)
        self.circulant_enable: bool = bool(circulant_enable)
        self.rank_R: int = max(0, int(rank_R)) if circulant_enable else 0
        self.kappa_scale: float = float(kappa_scale)
        self.enable_zzz: bool = bool(enable_zzz)
        self.residuals_enabled: bool = bool(residuals_enabled)
        self.residual_top_fraction: float = float(residual_top_fraction)
        self.max_residual_edges: Optional[int] = int(max_residual_edges) if max_residual_edges is not None else None
        self.noise_p_depol1q: float = float(noise_p_depol1q)
        self.gauge_epsilon: float = float(gauge_epsilon)

        # Distance sets
        def _dyadic_distances(m: int) -> List[int]:
            out: List[int] = []
            d = 1
            cap = max(1, m // 2)
            while d <= cap:
                out.append(d)
                d *= 2
            # ensure unique and within (0, m)
            out = sorted({dd for dd in out if 0 < dd < m})
            return out

        if main_distances is None:
            self.main_distances: List[int] = _dyadic_distances(self.M)
        else:
            self.main_distances = sorted({int(abs(d)) for d in main_distances if 0 < int(abs(d)) < self.M})

        if circ_distances is None:
            self.circ_distances: List[int] = list(self.main_distances)
        else:
            self.circ_distances = sorted({int(abs(d)) for d in circ_distances if 0 < int(abs(d)) < self.M})

        # Build pair set O* on a ring with unique unordered pairs for all main distances
        self.pairs: List[Tuple[int, int]] = self._build_ring_pairs(self.M, self.main_distances)
        self.K: int = len(self.pairs)

        # Residual selection (deterministic): choose smallest distances first, then by ascending p
        if self.residuals_enabled and self.K > 0:
            candidate_indices = list(range(self.K))
            def _pair_key(idx: int) -> Tuple[int, int, int]:
                p, q = self.pairs[idx]
                d = self._ring_distance(self.M, p, q)
                return (d, p, q)
            candidate_indices.sort(key=_pair_key)
            n_res = int(round(self.residual_top_fraction * self.K))
            if self.max_residual_edges is not None:
                n_res = min(n_res, int(self.max_residual_edges))
            self.residual_indices: List[int] = candidate_indices[: max(0, n_res)]
        else:
            self.residual_indices = []
        self.n_residual_edges: int = len(self.residual_indices)
        self._residual_lookup: Dict[int, int] = {idx: j for j, idx in enumerate(self.residual_indices)}

        # Per-layer phase counts
        self.phase_per_layer: int = (self.M if self.share_spin_phase else 2 * self.M)

        # Parameter counting and offsets
        # Basis coefficients (global): 3 * n_basis
        basis_coeff_count = 3 * self.n_basis
        # Layer scales: 3 per layer
        scales_count = 3 * self.L_main
        # Per-layer phases
        phases_count = self.L_main * self.phase_per_layer
        # Residuals: per layer, for 3 angle types across selected edges
        residuals_count = self.L_main * 3 * self.n_residual_edges
        # Circulant params
        if self.circulant_enable and len(self.circ_distances) > 0:
            base_kappa = len(self.circ_distances)
            u_count = self.rank_R * self.M
            v_count = self.rank_R * base_kappa
            circ_count = base_kappa + u_count + v_count
        else:
            circ_count = 0
        # ZZZ ring parameter
        zzz_count = 1 if (self.enable_zzz and self.n_qubits >= 3) else 0

        # Offsets
        self._off_basis = 0
        self._off_scales = self._off_basis + basis_coeff_count
        self._off_phases = self._off_scales + scales_count
        self._off_residuals = self._off_phases + phases_count
        self._off_circ = self._off_residuals + residuals_count
        self._off_tau3 = self._off_circ + circ_count

        # Total params
        self.n_params: int = (
            basis_coeff_count + scales_count + phases_count + residuals_count + circ_count + zzz_count
        )

    # ---------------- helpers ----------------
    @staticmethod
    def _ring_distance(M: int, p: int, q: int) -> int:
        if M <= 0:
            return 0
        d = abs(p - q)
        return min(d, M - d)

    @staticmethod
    def _build_ring_pairs(M: int, distances: Sequence[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if M <= 1:
            return pairs
        dset = sorted({int(abs(d)) for d in distances if 0 < int(abs(d)) < M})
        for d in dset:
            for p in range(M):
                q = (p + d) % M
                if p < q:
                    pairs.append((p, q))
        return pairs

    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    # Index helpers
    def _idx_basis_block(self, theta_type: int) -> Tuple[int, int]:
        # theta_type in {0: alpha, 1: beta, 2: gamma}
        start = self._off_basis + theta_type * self.n_basis
        end = start + self.n_basis
        return start, end

    def _idx_scale(self, ell: int, theta_type: int) -> int:
        return self._off_scales + ell * 3 + theta_type

    def _idx_phase(self, ell: int, idx: int) -> int:
        return self._off_phases + ell * self.phase_per_layer + idx

    def _idx_residual(self, ell: int, theta_type: int, res_local_idx: int) -> int:
        return self._off_residuals + ell * (3 * self.n_residual_edges) + theta_type * self.n_residual_edges + res_local_idx

    def _circ_offsets(self) -> Tuple[int, int, int]:
        # returns offsets of base_kappa, u, v segments within circulant block
        base_kappa = len(self.circ_distances) if (self.circulant_enable and len(self.circ_distances) > 0) else 0
        off_base = self._off_circ
        off_u = off_base + base_kappa
        off_v = off_u + self.rank_R * self.M
        return off_base, off_u, off_v

    # Basis functions (cosine Fourier, distance-symmetric)
    def _basis_eval(self, x: float) -> List[float]:
        # x in [0,1]
        vals = [1.0]
        for k in range(1, self.n_basis):
            vals.append(qml.numpy.cos(2.0 * qml.numpy.pi * k * x))
        return vals

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the DT‑OPSU2‑PairX (v3) circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # Prepare Hartree-Fock |phi_HF>
        n_e = int(self.hamiltonian.get_electrons())
        fill = max(0, min(n_e, self.n_qubits))
        occ = [1] * fill + [0] * (self.n_qubits - fill)
        qml.BasisState(occ, wires=range(self.n_qubits))

        # Optional ZZZ ring entangler
        if self.enable_zzz and self.n_qubits >= 3 and self._off_tau3 < self.n_params:
            tau3 = params[self._off_tau3]
            n_terms = self.n_qubits
            if n_terms > 0:
                theta_each = tau3 / float(n_terms)
                for i in range(self.n_qubits):
                    w = [i, (i + 1) % self.n_qubits, (i + 2) % self.n_qubits]
                    qml.PauliRot(theta=theta_each, pauli_word="ZZZ", wires=w)

        # Circulant Sx booster
        if self.circulant_enable and len(self.circ_distances) > 0 and self.M >= 2:
            off_base, off_u, off_v = self._circ_offsets()
            for d_idx, d in enumerate(self.circ_distances):
                for p in range(self.M):
                    q_idx = (p + d) % self.M
                    if p < q_idx:
                        kappa_pd = params[off_base + d_idx]
                        # low-rank corrections if enabled
                        for r in range(self.rank_R):
                            u_idx = off_u + r * self.M + p
                            v_idx = off_v + r * len(self.circ_distances) + d_idx
                            kappa_pd = kappa_pd + params[u_idx] * params[v_idx]
                        kappa_pd = self.kappa_scale * kappa_pd
                        pa = self._alpha_wire(p)
                        pb = self._beta_wire(p)
                        qa = self._alpha_wire(q_idx)
                        qb = self._beta_wire(q_idx)
                        qml.DoubleExcitation(phi=kappa_pd, wires=[pa, pb, qa, qb])
                        if self.noise_p_depol1q > 0.0:
                            for w in (pa, pb, qa, qb):
                                qml.DepolarizingChannel(p=self.noise_p_depol1q, wires=w)

        # Precompute basis coefficients (normalized per theta_type)
        # theta_type: 0->alpha, 1->beta, 2->gamma
        coeffs: List[qml.numpy.ndarray] = []
        for ttype in range(3):
            s, e = self._idx_basis_block(theta_type=ttype)
            c_raw = params[s:e]
            norm = qml.numpy.sqrt(qml.numpy.sum(c_raw * c_raw))
            denom = qml.numpy.maximum(self.gauge_epsilon, norm)
            coeffs.append(c_raw / denom)

        # Main layers
        for ell in range(self.L_main):
            # scales per theta_type
            s_alpha = params[self._idx_scale(ell=ell, theta_type=0)]
            s_beta = params[self._idx_scale(ell=ell, theta_type=1)]
            s_gamma = params[self._idx_scale(ell=ell, theta_type=2)]

            for pair_idx, (p, q) in enumerate(self.pairs):
                d = self._ring_distance(self.M, p, q)
                # normalize distance to x in [0,1] with cap M/2
                denom = max(1, self.M // 2)
                x = float(d) / float(denom)
                bvals = self._basis_eval(x)
                # base angles from basis + scales
                theta_a = s_alpha * qml.numpy.dot(coeffs[0], qml.numpy.array(bvals))
                theta_b = s_beta * qml.numpy.dot(coeffs[1], qml.numpy.array(bvals))
                theta_g = s_gamma * qml.numpy.dot(coeffs[2], qml.numpy.array(bvals))
                # residuals if active on this edge
                if self.n_residual_edges > 0 and pair_idx in self._residual_lookup:
                    rloc = self._residual_lookup[pair_idx]
                    theta_a = theta_a + params[self._idx_residual(ell=ell, theta_type=0, res_local_idx=rloc)]
                    theta_b = theta_b + params[self._idx_residual(ell=ell, theta_type=1, res_local_idx=rloc)]
                    theta_g = theta_g + params[self._idx_residual(ell=ell, theta_type=2, res_local_idx=rloc)]

                pa = self._alpha_wire(p)
                pb = self._beta_wire(p)
                qa = self._alpha_wire(q)
                qb = self._beta_wire(q)

                # e^{-i theta_a Sx}
                qml.DoubleExcitation(phi=theta_a, wires=[pa, pb, qa, qb])
                # e^{-i theta_b Sz}
                qml.RZ(phi=-theta_b / 2.0, wires=pa)
                qml.RZ(phi=-theta_b / 2.0, wires=pb)
                qml.RZ(phi=theta_b / 2.0, wires=qa)
                qml.RZ(phi=theta_b / 2.0, wires=qb)
                # e^{-i theta_g Sx}
                qml.DoubleExcitation(phi=theta_g, wires=[pa, pb, qa, qb])

                if self.noise_p_depol1q > 0.0:
                    for w in (pa, pb, qa, qb):
                        qml.DepolarizingChannel(p=self.noise_p_depol1q, wires=w)

            # Per-layer phases
            if self.share_spin_phase:
                for p in range(self.M):
                    phi_p = params[self._idx_phase(ell=ell, idx=p)]
                    qml.RZ(phi=phi_p, wires=self._alpha_wire(p))
                    qml.RZ(phi=phi_p, wires=self._beta_wire(p))
            else:
                for s in range(self.n_qubits):
                    phi_s = params[self._idx_phase(ell=ell, idx=s)]
                    qml.RZ(phi=phi_s, wires=s)

        return None
