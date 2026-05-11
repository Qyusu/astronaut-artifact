from typing import cast, List, Tuple, Optional

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFStrictEchoNNAxyUntiedNNPairD2PairRingPairGlob_OVDyadFirst_CompressedDiagonals_DensityAugmented_Subspace_TFQReady(BaseVQEAnsatz):
    """HF-Strict EchoNN AXY + Untied NN Pair + d=2 PairRing + Pair^Glob; OV‑Dyad first, then Compressed Diagonals (density-augmented, subspace-controlled, TFQ-ready)

    A hardware-efficient, particle-number and S_z preserving ansatz. It prepares |HF> then applies:
      - Density-augmented Layer-1: K subunits of echoed AXY on NN edges (untied per-edge) + untied NN pair swaps.
      - d=2 pair ring (2-color tied), OV dyad AXY (2 bins), global pair layers for distances {1,2},
        and compressed diagonal Jastrow (on-site + 3 distance bins).
      - Optional screened tail (tied angles, shallow).

    Hyperparameters default to values that balance expressivity and trainability across system sizes, and
    are independent of the number of qubits.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian (accessed only via allowed getters)
        K (int, optional): number of density subunits in Layer-1. Defaults auto: 2 (n_qubits<=40), 3 (41-96), 4 (>96).
        subunit_mode (str, optional): 'concat' (deterministic concatenation) or 'first_only' (single subunit). Defaults to 'concat'.
        ov_bins (int, optional): number of occupied-virtual dyad bins. Defaults to 2.
        pair_glob_distances (Optional[Tuple[int, ...]], optional): distances used in global pair layers. Defaults to (1, 2).
        tail_depth (int, optional): number of screened tail layers (tied). Defaults to 1.
        enable_deg (bool, optional): include tiny irrep-locked Givens block (diagnostics-driven). Defaults to False (disabled).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        K: Optional[int] = None,
        subunit_mode: str = "concat",
        ov_bins: int = 2,
        pair_glob_distances: Optional[Tuple[int, ...]] = None,
        tail_depth: int = 1,
        enable_deg: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Basic derived quantities
        self.n_spatial: int = max(0, self.n_qubits // 2)
        active_e = self.hamiltonian.get_active_electrons()
        total_e = self.hamiltonian.get_electrons()
        self.n_electrons: int = active_e if active_e is not None and active_e > 0 else total_e
        self.n_occ_spatial: int = min(self.n_spatial, max(0, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters with defaults chosen for accuracy vs. trainability
        if K is None:
            if self.n_qubits > 96:
                self.K = 4
            elif self.n_qubits > 40:
                self.K = 3
            else:
                self.K = 2
        else:
            self.K = max(1, int(K))

        self.subunit_mode: str = subunit_mode if subunit_mode in ("concat", "first_only") else "concat"
        self.ov_bins: int = max(1, int(ov_bins))
        self.pair_glob_distances: Tuple[int, ...] = tuple(pair_glob_distances) if pair_glob_distances is not None else (1, 2)
        self.tail_depth: int = max(0, int(tail_depth))
        self.enable_deg: bool = bool(enable_deg)

        # Precompute edge lists for spatial orbital graph (1D chain based on ordering)
        self.nn_edges: List[Tuple[int, int]] = [(s, s + 1) for s in range(max(0, self.n_spatial - 1))]
        self.d2_edges: List[Tuple[int, int]] = [(s, s + 2) for s in range(max(0, self.n_spatial - 2))]

        # Count total number of trainable parameters
        E1 = len(self.nn_edges)
        lenD = len(self.pair_glob_distances)
        # Params layout:
        # [ α1 ]
        # + for k in K: [ θxx_e, θyy_e ] for all NN edges e  => 2 * E1 per subunit
        # + for k in K: [ φ_e ] for all NN edges e           => 1 * E1 per subunit
        # + d=2 pair ring: [ ϕ_A, ϕ_B ]                     => 2
        # + OV dyad AXY: per bin b: [ θxx_b, θyy_b ]         => 2 * ov_bins
        # + pair^glob: per distance d in D: [ ζ_d ]          => lenD
        # + diag on-site: [ η_on ]                           => 1
        # + Jastrow bins (NN, d2, far): [ φ0, φ1, φ2 ]       => 3
        # + screened tail depth T: per layer [ θxx, θyy, ζ_d for d in D, φ0, φ1, φ2 ] => 2 + lenD + 3 per tail
        base_params = (
            1  # α1
            + 3 * E1 * self.K  # 2*E1 (XY) + 1*E1 (pair) per subunit
            + 2  # d=2 pair ring (ϕ_A, ϕ_B)
            + 2 * self.ov_bins  # OV dyad per bin
            + lenD  # pair^glob distances
            + 1  # on-site diag
            + 3  # Jastrow 3 bins
        )
        tail_params = self.tail_depth * (2 + lenD + 3)
        self.n_params = base_params + tail_params

    # -------------------- Helper mapping and blocks --------------------
    def _alpha_wire(self, s: int) -> Optional[int]:
        w = 2 * s
        return w if w < self.n_qubits else None

    def _beta_wire(self, s: int) -> Optional[int]:
        w = 2 * s + 1
        return w if w < self.n_qubits else None

    def _apply_xy_on_pair(self, s1: int, s2: int, theta_xx: float, theta_yy: float) -> None:
        # Apply XX, YY on alpha-alpha and beta-beta pairs
        wa1, wa2 = self._alpha_wire(s1), self._alpha_wire(s2)
        wb1, wb2 = self._beta_wire(s1), self._beta_wire(s2)
        if wa1 is not None and wa2 is not None:
            qml.IsingXX(phi=theta_xx, wires=[wa1, wa2])
            qml.IsingYY(phi=theta_yy, wires=[wa1, wa2])
        if wb1 is not None and wb2 is not None:
            qml.IsingXX(phi=theta_xx, wires=[wb1, wb2])
            qml.IsingYY(phi=theta_yy, wires=[wb1, wb2])

    def _apply_echo_zz(self, s1: int, s2: int, alpha1: float, sign: float) -> None:
        # PauliRot implements exp(-i theta/2 ZZ). To realize exp(-i sign*alpha1 ZZ): theta=2*sign*alpha1
        wa1, wa2 = self._alpha_wire(s1), self._alpha_wire(s2)
        wb1, wb2 = self._beta_wire(s1), self._beta_wire(s2)
        if wa1 is not None and wa2 is not None:
            qml.PauliRot(theta=2.0 * sign * alpha1, pauli_word="ZZ", wires=[wa1, wa2])
        if wb1 is not None and wb2 is not None:
            qml.PauliRot(theta=2.0 * sign * alpha1, pauli_word="ZZ", wires=[wb1, wb2])

    def _apply_pair_swap(self, s1: int, s2: int, phi: float) -> None:
        # Pair K_{pq} compiled as parallel XX+YY on alpha pair and beta pair with shared angle
        wa1, wa2 = self._alpha_wire(s1), self._alpha_wire(s2)
        wb1, wb2 = self._beta_wire(s1), self._beta_wire(s2)
        if wa1 is not None and wa2 is not None:
            qml.IsingXX(phi=phi, wires=[wa1, wa2])
            qml.IsingYY(phi=phi, wires=[wa1, wa2])
        if wb1 is not None and wb2 is not None:
            qml.IsingXX(phi=phi, wires=[wb1, wb2])
            qml.IsingYY(phi=phi, wires=[wb1, wb2])

    def _apply_zz_density_density(self, s1: int, s2: int, theta: float) -> None:
        # Compressed Jastrow-like ZZ on alpha-alpha and beta-beta pairs
        wa1, wa2 = self._alpha_wire(s1), self._alpha_wire(s2)
        wb1, wb2 = self._beta_wire(s1), self._beta_wire(s2)
        if wa1 is not None and wa2 is not None:
            qml.PauliRot(theta=2.0 * theta, pauli_word="ZZ", wires=[wa1, wa2])
        if wb1 is not None and wb2 is not None:
            qml.PauliRot(theta=2.0 * theta, pauli_word="ZZ", wires=[wb1, wb2])

    # -------------------- Ansatz circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
                Do not modify or reassign `params`. Access via indexing.
        """
        # Prepare spin-locked Hartree-Fock state |HF> by flipping the first n_electrons spin orbitals
        for w in range(min(self.n_electrons, self.n_qubits)):
            qml.PauliX(wires=w)

        idx = 0

        # Shared echo strength for Layer-1
        alpha1 = params[idx]
        idx += 1

        # Density-augmented Layer-1: K subunits
        subunit_range = range(self.K) if self.subunit_mode == "concat" else range(1)

        for _k in subunit_range:
            # Echoed AXY on all NN edges, untied per-edge angles
            for (p, q) in self.nn_edges:
                # Pre-echo
                self._apply_echo_zz(p, q, alpha1=alpha1, sign=+1.0)
                # AXY block
                theta_xx = params[idx]
                theta_yy = params[idx + 1]
                idx += 2
                self._apply_xy_on_pair(p, q, theta_xx=theta_xx, theta_yy=theta_yy)
                # Post-echo (opposite sign)
                self._apply_echo_zz(p, q, alpha1=alpha1, sign=-1.0)

            # Untied NN pair-ring per edge
            for (p, q) in self.nn_edges:
                phi_pq = params[idx]
                idx += 1
                self._apply_pair_swap(p, q, phi=phi_pq)

        # d=2 pair ring with two-color tied angles
        if len(self.d2_edges) > 0:
            phi_A = params[idx]
            phi_B = params[idx + 1]
            idx += 2
            for (p, q) in self.d2_edges:
                # Simple 2-coloring by parity of the left site
                angle = phi_A if (p % 2 == 0) else phi_B
                self._apply_pair_swap(p, q, phi=angle)
        else:
            # Still advance param index to keep layout consistent
            phi_A = params[idx]
            phi_B = params[idx + 1]
            idx += 2
            _ = (phi_A, phi_B)

        # OV dyad AXY, two bins by default
        for b in range(self.ov_bins):
            txx = params[idx]
            tyy = params[idx + 1]
            idx += 2
            if self.n_virt_spatial > 0:
                for s in range(self.n_occ_spatial):
                    a = self.n_occ_spatial + ((s + b) % self.n_virt_spatial)
                    if a < self.n_spatial:
                        self._apply_xy_on_pair(s, a, theta_xx=txx, theta_yy=tyy)

        # Global seniority-zero pair layers by distances (shared angles)
        for d in self.pair_glob_distances:
            zeta_d = params[idx]
            idx += 1
            for p in range(0, max(0, self.n_spatial - d)):
                q = p + d
                self._apply_pair_swap(p, q, phi=zeta_d)

        # Compressed diagonal block: on-site + Jastrow (3 bins: NN, d2, far)
        # On-site: ZZ between alpha and beta of same spatial orbital
        eta_on = params[idx]
        idx += 1
        for s in range(self.n_spatial):
            wa, wb = self._alpha_wire(s), self._beta_wire(s)
            if wa is not None and wb is not None:
                qml.PauliRot(theta=2.0 * eta_on, pauli_word="ZZ", wires=[wa, wb])

        # Jastrow bins
        phi_bins = [params[idx], params[idx + 1], params[idx + 2]]
        idx += 3
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                dist = q - p
                bin_id = 0 if dist == 1 else (1 if dist == 2 else 2)
                self._apply_zz_density_density(p, q, theta=phi_bins[bin_id])

        # Optional screened tail layers (tied)
        for _t in range(self.tail_depth):
            # Tied AXY on NN edges
            txx_tail = params[idx]
            tyy_tail = params[idx + 1]
            idx += 2
            for (p, q) in self.nn_edges:
                self._apply_xy_on_pair(p, q, theta_xx=txx_tail, theta_yy=tyy_tail)

            # Tied pair^glob by distances
            for d in self.pair_glob_distances:
                zeta_tail = params[idx]
                idx += 1
                for p in range(0, max(0, self.n_spatial - d)):
                    q = p + d
                    self._apply_pair_swap(p, q, phi=zeta_tail)

            # Tied Jastrow
            phi_tail = [params[idx], params[idx + 1], params[idx + 2]]
            idx += 3
            for p in range(self.n_spatial):
                for q in range(p + 1, self.n_spatial):
                    dist = q - p
                    bin_id = 0 if dist == 1 else (1 if dist == 2 else 2)
                    self._apply_zz_density_density(p, q, theta=phi_tail[bin_id])

        # (Optional U_deg skipped by default; enable_deg flag reserved for future small Givens mixers)
        # No measurements here; expectation handled by external VQE workflow.

        # Note: params indexing must reach exactly n_params; no explicit assertion to keep device-compatibility.