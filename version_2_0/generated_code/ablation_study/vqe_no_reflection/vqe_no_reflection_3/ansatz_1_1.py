from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class PGSCirculantAnsatz(BaseVQEAnsatz):
    """PGS-Circulant: Spin‑Paired GOSPEL with Projected Screening and a Delocalizing Circulant Mixer.

    Hardware-efficient, number-preserving ansatz with spin-paired XY/ZZ two-local generators,
    optional intra-orbital ZZ stabilizers, per-qubit Z phases, and a delocalizing circulant
    XY booster using logarithmic-distance chords. All parameters are real angles.

    The operator selection is graph-based and independent of the device size; it automatically
    adapts to the number of qubits from the Hamiltonian.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        alpha_g (float, optional): operator budget scale; targets ~ceil(alpha_g * M) spatial pairs.
            Default 1.25.
        tau_pg (float, optional): projected-gradient screening threshold proxy (kept for API
            compatibility; not explicitly used since only structure is available). Default 0.10.
        L_main (Optional[int], optional): number of main layers. If None, set to 2 for M<=8,
            otherwise 3. Default None.
        degree_cap (Optional[int], optional): maximum allowed degree per spatial orbital in the
            selected operator graph. If None, defaults to 3. Default None.
        include_intra_zz (Optional[bool], optional): include intra-orbital ZZ stabilizers per layer.
            If None, enabled when M<=12 else disabled. Default None.
        phase_layer (bool, optional): include per-qubit Z phases in each main layer. Default True.
        circulant (bool, optional): include a final delocalizing circulant XY layer. Default True.
        include_d3 (bool, optional): include distance d=3 in circulant set in addition to powers of 2.
            Useful for irregular geometries. Default False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        alpha_g: float = 1.25,
        tau_pg: float = 0.10,
        L_main: Optional[int] = None,
        degree_cap: Optional[int] = None,
        include_intra_zz: Optional[bool] = None,
        phase_layer: bool = True,
        circulant: bool = True,
        include_d3: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Treat n_qubits as number of spin orbitals (active space). Require even.
        if self.n_qubits % 2 != 0:
            # If odd due to model specifics, drop the extra qubit from pairing logic but still usable.
            # We keep M=floor(n_qubits/2) and ignore the last qubit in pairing constructs.
            pass
        self.M: int = self.n_qubits // 2  # number of spatial orbitals

        # Hyperparameters and defaults
        self.alpha_g: float = float(alpha_g)
        self.tau_pg: float = float(tau_pg)
        self.degree_cap: int = int(3 if degree_cap is None else degree_cap)
        self.phase_layer: bool = bool(phase_layer)
        self.circulant: bool = bool(circulant)
        self.include_d3: bool = bool(include_d3)

        # Main-layer count default heuristic (proxy for explained-gradient ratio)
        if L_main is None:
            self.L_main: int = 2 if self.M <= 8 else 3
        else:
            self.L_main: int = int(L_main)

        # Intra-orbital ZZ stabilizers default heuristic (proxy for spin stress)
        if include_intra_zz is None:
            self.include_intra_zz: bool = self.M <= 12
        else:
            self.include_intra_zz: bool = bool(include_intra_zz)

        # Spatial-to-spin wire mapping: for spatial p: (p_alpha, p_beta) = (2p, 2p+1)
        self.alpha_wire = lambda p: 2 * p
        self.beta_wire = lambda p: 2 * p + 1

        # Build operator sets: selected spatial pairs for XY/ZZ using ring-distance heuristic
        self.xy_edges: List[Tuple[int, int]] = self._select_spatial_pairs()
        # Use same set for ZZ (interleaved Jastrow on same edges)
        self.zz_edges: List[Tuple[int, int]] = list(self.xy_edges)

        # Circulant distances D = {1,2,4,... <= floor(M/2)} (+ optional d=3)
        self.circ_distances: List[int] = []
        if self.circulant and self.M >= 2:
            max_d = self.M // 2
            d = 1
            while d <= max_d:
                self.circ_distances.append(d)
                d *= 2
            if self.include_d3 and 3 <= max_d and 3 not in self.circ_distances:
                self.circ_distances.append(3)
            self.circ_distances.sort()

        # Count parameters
        n_xy = len(self.xy_edges)
        n_zz = len(self.zz_edges)
        n_intra = self.M if self.include_intra_zz else 0
        n_phase = 2 * self.M if self.phase_layer else 0
        self.layer_size: int = n_xy + n_zz + n_intra + n_phase
        self.n_params: int = self.L_main * self.layer_size + len(self.circ_distances)

    # ------------------------------
    # Internal helpers
    # ------------------------------
    def _select_spatial_pairs(self) -> List[Tuple[int, int]]:
        """Greedy selection of spatial-orbital pairs under a degree cap using ring distances.

        The candidate list is ordered by ascending chord distance on a ring: 1, 2, 4, 8, ... then
        remaining distances; selection stops at K = ceil(alpha_g * M) while respecting degree_cap.
        """
        M = self.M
        if M <= 1:
            return []

        # Build ordered distance list with logarithmic priority
        max_d = M // 2
        prioritized: List[int] = []
        d = 1
        while d <= max_d:
            prioritized.append(d)
            d *= 2
        # Optionally interleave d=3 early if requested
        if self.include_d3 and 3 <= max_d and 3 not in prioritized:
            prioritized.insert(1 if len(prioritized) > 1 else 0, 3)
        # Append any remaining distances not yet included
        for d in range(1, max_d + 1):
            if d not in prioritized:
                prioritized.append(d)

        # Candidate edges by distance in both directions (using p<q unique pairs)
        candidates: List[Tuple[int, int]] = []
        for d in prioritized:
            for p in range(M):
                q = (p + d) % M
                if p < q:
                    candidates.append((p, q))

        # Greedy selection with degree cap and budget
        K = min(len(candidates), math.ceil(self.alpha_g * max(M, 1)))
        deg = [0] * M
        selected: List[Tuple[int, int]] = []
        for (p, q) in candidates:
            if len(selected) >= K:
                break
            if deg[p] >= self.degree_cap or deg[q] >= self.degree_cap:
                continue
            selected.append((p, q))
            deg[p] += 1
            deg[q] += 1

        # Fallback: ensure at least nearest-neighbor coverage if selection is empty
        if not selected and M >= 2:
            for p in range(M - 1):
                selected.append((p, p + 1))
                if len(selected) >= K:
                    break

        return selected

    def _prepare_hf_reference(self) -> None:
        """Prepare a closed-shell HF reference by populating the lowest spin orbitals.

        Uses active electrons if available; falls back to total electrons. Occupation is mapped
        to wires as (2p -> alpha, 2p+1 -> beta) per spatial orbital p.
        """
        # Determine electron count
        n_elec = 0
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = 0

        n_elec = max(0, min(n_elec, self.n_qubits))
        # Closed shell when possible: fill doubly up to n_elec//2 spatial orbitals
        n_pairs = n_elec // 2
        leftover = n_elec % 2

        # Apply X on occupied spin-orbital wires
        for p in range(min(n_pairs, self.M)):
            qml.X(wires=self.alpha_wire(p))
            if 2 * p + 1 < self.n_qubits:
                qml.X(wires=self.beta_wire(p))
        if leftover == 1 and n_pairs < self.M:
            qml.X(wires=self.alpha_wire(n_pairs))

    # ------------------------------
    # Circuit
    # ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PGS-Circulant ansatz circuit.

        Parameter ordering:
            For each main layer ℓ = 0..L_main-1:
              - XY angles for each (p,q) in self.xy_edges in listed order
              - ZZ angles for each (p,q) in self.zz_edges in listed order
              - (optional) Intra-orbital ZZ for p=0..M-1
              - (optional) RZ phases for each qubit in order [0..n_qubits-1]
            After main layers:
              - Circulant angles kappa_d for d in self.circ_distances in ascending order
        """
        # Prepare HF reference state
        self._prepare_hf_reference()

        idx = 0
        M = self.M

        # Main layers
        for _ in range(self.L_main):
            # Spin-paired XY on selected spatial edges
            for (p, q) in self.xy_edges:
                theta = params[idx]
                idx += 1
                # IsingXY(phi) = exp(i * phi/4 * (XX+YY)); need exp(-i * theta * 1/2 * (XX+YY))
                # => phi = -2 * theta
                phi_xy = -2.0 * theta
                # alpha channel
                aw = self.alpha_wire(p)
                bw = self.alpha_wire(q)
                if aw < self.n_qubits and bw < self.n_qubits:
                    qml.IsingXY(phi=phi_xy, wires=(aw, bw))
                # beta channel
                aw = self.beta_wire(p)
                bw = self.beta_wire(q)
                if aw < self.n_qubits and bw < self.n_qubits:
                    qml.IsingXY(phi=phi_xy, wires=(aw, bw))

            # Spin-paired ZZ on same edges (Jastrow)
            for (p, q) in self.zz_edges:
                zeta = params[idx]
                idx += 1
                # IsingZZ(phi) = exp(-i * phi/2 * (Z⊗Z)); desired exp(-i * zeta/2 * (Z⊗Z)) => phi=zeta
                phi_zz = zeta
                # alpha channel
                aw = self.alpha_wire(p)
                bw = self.alpha_wire(q)
                if aw < self.n_qubits and bw < self.n_qubits:
                    qml.IsingZZ(phi=phi_zz, wires=(aw, bw))
                # beta channel
                aw = self.beta_wire(p)
                bw = self.beta_wire(q)
                if aw < self.n_qubits and bw < self.n_qubits:
                    qml.IsingZZ(phi=phi_zz, wires=(aw, bw))

            # Optional intra-orbital ZZ stabilizers per spatial orbital
            if self.include_intra_zz and M > 0:
                for p in range(M):
                    eta = params[idx]
                    idx += 1
                    aw = self.alpha_wire(p)
                    bw = self.beta_wire(p)
                    if aw < self.n_qubits and bw < self.n_qubits:
                        qml.IsingZZ(phi=eta, wires=(aw, bw))

            # Optional per-qubit Z phases
            if self.phase_layer and self.n_qubits > 0:
                for w in range(self.n_qubits):
                    phi = params[idx]
                    idx += 1
                    qml.RZ(phi=phi, wires=w)

        # Delocalizing circulant booster (shared angles per distance, spin-paired)
        if len(self.circ_distances) > 0 and M > 1:
            for d in self.circ_distances:
                kappa = params[idx]
                idx += 1
                phi_xy = -2.0 * kappa
                # Two-color schedule to avoid wire conflicts
                for color in (0, 1):
                    start = color
                    for p in range(start, M, 2):
                        q = (p + d) % M
                        if p == q:
                            continue
                        # alpha
                        aw = self.alpha_wire(p)
                        bw = self.alpha_wire(q)
                        if aw < self.n_qubits and bw < self.n_qubits:
                            qml.IsingXY(phi=phi_xy, wires=(aw, bw))
                        # beta
                        aw = self.beta_wire(p)
                        bw = self.beta_wire(q)
                        if aw < self.n_qubits and bw < self.n_qubits:
                            qml.IsingXY(phi=phi_xy, wires=(aw, bw))

        # Ensure parameter indexing consumed matches expectation in debugging scenarios
        # (No measurement added as per requirements.)
        return
