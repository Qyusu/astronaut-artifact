from typing import cast, List, Tuple, Optional, Sequence

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OPSU2PairXv3(BaseVQEAnsatz):
    """OPSU2‑PairX v3 ansatz: Promotion-smoothed SU(2) pair rotations with
    circulant Sx corrections and three-body Z entanglers.

    The circuit structure (right-to-left application):
      |phi_HF> --U_ZZZ(tau)--> --circulant pair Sx exp(-i kappa_{p,d} Sx_{p,p+d})-->
                    -- L_main layers of [E_{pq}(alpha) e^{-i beta Sz_{pq}} E_{pq}(gamma) and per-orbital RZ phases] --

    Implementation notes:
    - Pair rotations and exact SU(2) two-level blocks use qml.DoubleExcitation on
      wires [p_alpha, p_beta, q_alpha, q_beta].
    - Sz_{pq} phases are implemented via single-qubit RZ gates derived from JW mapping.
    - Circulant Sx uses kappa_{p,d} = kappa_d + sum_r u_p^{(r)} v_d^{(r)} with rank R.
    - U_ZZZ(tau) is implemented as a ring of length-n_qubits ZZZ PauliRot gates
      with angle tau / n_zzz_terms for shot/stability consistency.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (ONLY its get_* methods are used)
        L_main (int, optional): number of main SU(2) layers. Defaults to 2.
        distances (Optional[Sequence[int]], optional): list of spatial distances d used for pairs (p, p+d).
            If None, defaults to [1, 2] when M >= 3, [1] when M == 2, else [].
        rank_R (int, optional): low-rank correction rank R for circulant kappas. Defaults to 1.
        share_spin_phase (bool, optional): if True, per-layer phase phi is shared between alpha/beta of a spatial orbital
            (1 parameter per orbital per layer). If False, a separate phase per spin-orbital per layer. Defaults to True.
        mode (str, optional): operational mode flag ("balanced", "fidelity-first", "hardware-minimal"). Defaults to "balanced".
        use_zzz (bool, optional): include global ZZZ entangler layer with parameter tau. Defaults to True.
        promotion_t (float, optional): smoothing factor in [0,1] applied to main-layer SU(2) angles (alpha, beta, gamma).
            Defaults to 1.0.
        kappa_scale (float, optional): scale factor applied to circulant kappa angles. Defaults to 1.0.

    Example:
        ansatz = OPSU2PairXv3(device, hamiltonian)
        # params should be a flat array of length ansatz.n_params
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 2,
        distances: Optional[Sequence[int]] = None,
        rank_R: int = 1,
        share_spin_phase: bool = True,
        mode: str = "balanced",
        use_zzz: bool = True,
        promotion_t: float = 1.0,
        kappa_scale: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Resolve device wires (to avoid WireError when device labels differ or count mismatches)
        self._dev_wires_list: List = self._resolve_device_wires()
        self._n_dev_wires: int = len(self._dev_wires_list)

        # System sizes
        # Use Hamiltonian metadata but align with available device wires to avoid out-of-range wire access
        ham_n_qubits = int(self.hamiltonian.get_n_qubits())
        self.n_qubits: int = ham_n_qubits if self._n_dev_wires == 0 else min(ham_n_qubits, self._n_dev_wires)
        spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        # Spatial orbitals count (assume even spin-orbitals); also ensure consistency with n_qubits/device
        self.M: int = max(0, min(spin_orbitals // 2, self.n_qubits // 2))

        # Hyperparameters
        self.L_main: int = max(0, int(L_main))
        self.share_spin_phase: bool = bool(share_spin_phase)
        self.mode: str = str(mode)
        self.use_zzz: bool = bool(use_zzz)
        self.promotion_t: float = float(promotion_t)
        self.kappa_scale: float = float(kappa_scale)

        # Default distances if not provided
        if distances is None:
            if self.M >= 3:
                self.distances: List[int] = [1, 2]
            elif self.M == 2:
                self.distances = [1]
            else:
                self.distances = []
        else:
            # sanitize distances: unique, positive, < M
            dset = {int(abs(d)) for d in distances if int(abs(d)) > 0}
            self.distances = sorted([d for d in dset if d < self.M])

        # Low-rank rank R (cap non-negative and not larger than M for stability)
        self.rank_R: int = max(0, min(int(rank_R), self.M))

        # Precompute pair list O* for main layers based on distances
        self.pairs: List[Tuple[int, int]] = []  # (p, q) with q = p + d
        for d in self.distances:
            for p in range(0, max(0, self.M - d)):
                self.pairs.append((p, p + d))
        self.K: int = len(self.pairs)

        # Parameter counting
        # Per-layer: 3 params per pair (alpha, beta, gamma) + phases
        phase_count_per_layer = (self.M if self.share_spin_phase else 2 * self.M)
        self._per_layer_params: int = 3 * self.K + phase_count_per_layer
        total_main_params = self.L_main * self._per_layer_params

        # Circulant kappas: base kappas per distance + low-rank u(M) and v(|D|)
        base_kappa_count = len(self.distances)
        u_count = self.rank_R * self.M
        v_count = self.rank_R * len(self.distances)
        self._circ_counts = (base_kappa_count, u_count, v_count)
        total_circ_params = base_kappa_count + u_count + v_count

        # ZZZ entangler parameter count
        zzz_params = 1 if (self.use_zzz and self.n_qubits >= 3) else 0

        # Offsets
        self._offset_main = 0
        self._offset_circ = total_main_params
        self._offset_tau = self._offset_circ + total_circ_params

        # Total trainable parameters
        self.n_params: int = total_main_params + total_circ_params + zzz_params

    # ------- wire helpers -------
    def _alpha_wire(self, p: int):
        return self._wire_label(2 * p)

    def _beta_wire(self, p: int):
        return self._wire_label(2 * p + 1)

    def _wire_label(self, idx: int):
        # Map logical wire index to actual device wire label (if available)
        if self._n_dev_wires:
            return self._dev_wires_list[idx]
        return idx

    # ------- device wires resolver -------
    def _resolve_device_wires(self) -> List:
        # Try common attributes to access the underlying PennyLane device wires
        candidates = []
        for attr in ("wires", "device", "qml_device", "_device", "dev"):
            obj = getattr(self.device, attr, None)
            if obj is None:
                continue
            wires = getattr(obj, "wires", None)
            if wires is not None:
                try:
                    return list(wires)
                except Exception:
                    pass
            # sometimes BaseDevice may expose the qml device as attribute `.device.device`
            sub = getattr(obj, "device", None)
            if sub is not None and getattr(sub, "wires", None) is not None:
                try:
                    return list(sub.wires)
                except Exception:
                    pass
        # Fallback: empty -> will default to integer labels
        return []

    # ------- indexing helpers -------
    def _idx_main_triple(self, layer: int, pair_idx: int, which: str) -> int:
        # which in {"alpha", "beta", "gamma"}
        base = self._offset_main + layer * self._per_layer_params
        triple_base = base + 3 * pair_idx
        if which == "alpha":
            return triple_base
        elif which == "beta":
            return triple_base + 1
        elif which == "gamma":
            return triple_base + 2
        else:
            raise ValueError("which must be one of {'alpha','beta','gamma'}")

    def _idx_main_phase(self, layer: int, p_or_so: int) -> int:
        # If share_spin_phase=True: p_or_so is spatial orbital index p in [0,M)
        # else: p_or_so is spin-orbital index s in [0,n_qubits)
        base = self._offset_main + layer * self._per_layer_params
        phase_offset = base + 3 * self.K
        return phase_offset + p_or_so

    def _circ_indices(self) -> Tuple[int, int, int]:
        # returns offsets to start of (base_kappa, u, v) segments
        base_kappa_count, u_count, _v_count = self._circ_counts
        off_base = self._offset_circ
        off_u = off_base + base_kappa_count
        off_v = off_u + u_count
        return off_base, off_u, off_v

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OPSU2‑PairX v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
            The order is determined by __init__ (see implementation). Do not modify `params`.
        """
        # Prepare Hartree-Fock reference state |phi_HF>
        n_e = int(self.hamiltonian.get_electrons())
        occ = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        fill = int(qml.numpy.clip(n_e, a_min=0, a_max=self.n_qubits))
        if fill > 0:
            occ = qml.numpy.array([1] * fill + [0] * (self.n_qubits - fill), dtype=int)
        qml.BasisState(state=occ, wires=[self._wire_label(i) for i in range(self.n_qubits)])

        # U_ZZZ(tau): ring of ZZZ rotations sharing a single tau parameter
        zzz_has_param = (self.use_zzz and self.n_qubits >= 3 and self.n_params > self._offset_tau)
        if zzz_has_param:
            tau = params[self._offset_tau]
            n_terms = self.n_qubits  # use ring with wrap-around
            if n_terms > 0:
                theta_each = tau / float(n_terms)
                for i in range(self.n_qubits):
                    w = [self._wire_label(i), self._wire_label((i + 1) % self.n_qubits), self._wire_label((i + 2) % self.n_qubits)]
                    qml.PauliRot(theta=theta_each, pauli_word="ZZZ", wires=w)

        # Circulant exp(-i kappa_{p,d} Sx_{p,p+d}) via DoubleExcitation with angle ~ 2*kappa
        base_off, u_off, v_off = self._circ_indices()
        if len(self.distances) > 0:
            for d_idx, d in enumerate(self.distances):
                for p in range(0, max(0, self.M - d)):
                    # kappa_{p,d} = kappa_d + sum_r u_p^{(r)} v_d^{(r)}
                    kappa_pd = params[base_off + d_idx]
                    for r in range(self.rank_R):
                        u_idx = u_off + r * self.M + p
                        v_idx = v_off + r * len(self.distances) + d_idx
                        kappa_pd = kappa_pd + params[u_idx] * params[v_idx]
                    kappa_pd = self.kappa_scale * kappa_pd
                    angle = 2.0 * kappa_pd  # map to DoubleExcitation parameterization
                    pa = self._alpha_wire(p)
                    pb = self._beta_wire(p)
                    qa = self._alpha_wire(p + d)
                    qb = self._beta_wire(p + d)
                    qml.DoubleExcitation(phi=angle, wires=[pa, pb, qa, qb])

        # Main SU(2) layers with promotion smoothing factor applied
        for ell in range(self.L_main):
            # Pairwise SU(2): E(alpha) e^{-i beta Sz} E(gamma)
            for k, (p, q) in enumerate(self.pairs):
                # angles with smoothing factor
                alpha = self.promotion_t * params[self._idx_main_triple(layer=ell, pair_idx=k, which="alpha")]
                beta = self.promotion_t * params[self._idx_main_triple(layer=ell, pair_idx=k, which="beta")]
                gamma = self.promotion_t * params[self._idx_main_triple(layer=ell, pair_idx=k, which="gamma")]

                pa = self._alpha_wire(p)
                pb = self._beta_wire(p)
                qa = self._alpha_wire(q)
                qb = self._beta_wire(q)

                # Exact two-level logical rotations via DoubleExcitation
                qml.DoubleExcitation(phi=alpha, wires=[pa, pb, qa, qb])

                # Sz_{pq} = 0.5(n_pα + n_pβ - n_qα - n_qβ)
                # e^{-i beta Sz} -> product of RZ with angles {-beta/2 on p*, +beta/2 on q*}
                qml.RZ(phi=-beta / 2.0, wires=pa)
                qml.RZ(phi=-beta / 2.0, wires=pb)
                qml.RZ(phi=beta / 2.0, wires=qa)
                qml.RZ(phi=beta / 2.0, wires=qb)

                qml.DoubleExcitation(phi=gamma, wires=[pa, pb, qa, qb])

            # Per-orbital or per-spin-orbital Z phases within the layer
            if self.share_spin_phase:
                for p in range(self.M):
                    phi_p = params[self._idx_main_phase(layer=ell, p_or_so=p)]
                    qml.RZ(phi=phi_p, wires=self._alpha_wire(p))
                    qml.RZ(phi=phi_p, wires=self._beta_wire(p))
            else:
                for s in range(self.n_qubits):
                    phi_s = params[self._idx_main_phase(layer=ell, p_or_so=s)]
                    qml.RZ(phi=phi_s, wires=self._wire_label(s))

        # No measurements here; measurement is handled externally.
        return None
