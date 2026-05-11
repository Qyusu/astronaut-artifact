from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARAJGGIRK2PalUT(BaseVQEAnsatz):
    """SAGA‑RAJ‑GG‑IR‑K2‑Pal‑UT (Spin‑Preserving, Compiled‑Checked, Measurement‑Aware).

    Sparse, O(N) per-layer ansatz with spin-preserving spatial exchanges and occupation Jastrow pairs.
    Spatial orbital s maps to interleaved spin wires (alpha=2s, beta=2s+1). Operations are applied
    atomically on α/β channels to preserve total spin.

    Defaults target high accuracy at moderate depth while remaining independent of the number of qubits.

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian descriptor (only get_* methods are used)
        n_layers (int, optional): number of palindromic layers. Default: 4
        pair_span (int, optional): include extra exchange edges (p, p+span) in addition to chain. Default: 2
        echo (bool, optional): include independent echo (reverse) exchange block per layer. Default: True
        hf_init (bool, optional): prepare Hartree–Fock reference state. Default: True
        jastrow_per_layer (int | None, optional): number of spatial Jastrow pairs per layer (T).
            If None, set to max(1, S//2). Default: None
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 4,
        pair_span: int = 2,
        echo: bool = True,
        hf_init: bool = True,
        jastrow_per_layer: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (strictly via allowed API)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        electrons_total = int(self.hamiltonian.get_electrons())

        # Spatial orbitals and closed-shell partition
        self.S = max(0, self.n_qubits // 2)  # number of spatial orbitals
        self.n_occ_sp = max(0, min(self.S, electrons_total // 2))
        self.n_vir_sp = max(0, self.S - self.n_occ_sp)

        # Hyperparameters
        self.n_layers = max(1, int(n_layers))
        self.pair_span = max(0, int(pair_span))
        self.echo = bool(echo)
        self.hf_init = bool(hf_init)

        # Build sparse spatial pair sets (O(S))
        self._chain_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.S - 1))]
        span_pairs: List[Tuple[int, int]] = (
            [(p, p + self.pair_span) for p in range(max(0, self.S - self.pair_span))] if self.pair_span > 1 else []
        )
        # Deduplicate while preserving order
        seen = set()
        self._exchange_pairs: List[Tuple[int, int]] = []
        for pr in self._chain_pairs + span_pairs:
            if pr not in seen:
                self._exchange_pairs.append(pr)
                seen.add(pr)

        # Jastrow pairs per layer (subset of chain pairs, rotated per layer)
        if self.S <= 1:
            base_T = 0
        else:
            base_T = self.S // 2
        self.T = max(1, min(len(self._chain_pairs), jastrow_per_layer if jastrow_per_layer is not None else base_T))

        # Occupied/virtual chain edges
        self._occ_edges: List[Tuple[int, int]] = (
            [(i, i + 1) for i in range(max(0, self.n_occ_sp - 1))] if self.n_occ_sp >= 2 else []
        )
        self._vir_edges: List[Tuple[int, int]] = (
            [(j, j + 1) for j in range(self.n_occ_sp, max(self.n_occ_sp, self.S - 1))]
            if self.n_vir_sp >= 2
            else []
        )

        # Parameter count per layer:
        # - phases per spatial orbital (applied to α and β with same angle): S
        # - shared occ+vir mixer angles: 2
        # - forward exchanges: len(exchange_pairs)
        # - Jastrow micro-pairs: T
        # - echo exchanges (independent): +len(exchange_pairs) if echo
        ecount = len(self._exchange_pairs)
        self._per_layer = self.S + 2 + ecount + self.T + (ecount if self.echo else 0)
        self.n_params = self.n_layers * self._per_layer

        # HF reference state bitstring on spin-orbital wires (interleaved α/β)
        if self.hf_init and self.n_qubits > 0:
            occ_bits = [1 if w < electrons_total else 0 for w in range(self.n_qubits)]
            self._hf = tuple(int(b) for b in occ_bits)
        else:
            self._hf = tuple(0 for _ in range(self.n_qubits))

    # ---------------- internal helpers ----------------
    def _ab(self, s: int) -> Tuple[int, int | None]:
        """Return (alpha, beta) wires for spatial index s (beta may be None if out of range)."""
        a = 2 * s
        b = 2 * s + 1
        if a >= self.n_qubits:
            return a, None
        return a, b if b < self.n_qubits else None

    def _apply_xy_spatial(self, phi: float, p: int, q: int) -> None:
        a_p, b_p = self._ab(p)
        a_q, b_q = self._ab(q)
        if a_p < self.n_qubits and a_q < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[a_p, a_q])
        if b_p is not None and b_q is not None:
            qml.IsingXY(phi=phi, wires=[b_p, b_q])

    def _apply_jastrow_spatial(self, lam: float, p: int, q: int) -> None:
        a_p, b_p = self._ab(p)
        a_q, b_q = self._ab(q)
        if a_p < self.n_qubits and a_q < self.n_qubits:
            qml.IsingZZ(phi=lam, wires=[a_p, a_q])
        if a_p < self.n_qubits and b_q is not None:
            qml.IsingZZ(phi=lam, wires=[a_p, b_q])
        if b_p is not None and a_q < self.n_qubits:
            qml.IsingZZ(phi=lam, wires=[b_p, a_q])
        if b_p is not None and b_q is not None:
            qml.IsingZZ(phi=lam, wires=[b_p, b_q])

    # ---------------- circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the SAGA‑RAJ‑GG‑IR‑K2‑Pal‑UT circuit (no measurements).

        Args:
            params (qml.numpy.ndarray): flat array of shape (n_params,)
        """
        idx = 0
        n_qubits = self.n_qubits
        S = self.S

        # Reference state
        if self.hf_init and n_qubits > 0:
            qml.BasisState(state=qml.numpy.array(self._hf, dtype=int), wires=range(n_qubits))

        e_pairs = self._exchange_pairs
        E = len(e_pairs)

        for l in range(self.n_layers):
            # 1) Phases per spatial orbital (identical on α/β)
            for s in range(S):
                angle = params[idx]
                idx += 1
                a_s, b_s = self._ab(s)
                if a_s < n_qubits:
                    qml.RZ(phi=angle, wires=a_s)
                if b_s is not None:
                    qml.RZ(phi=angle, wires=b_s)

            # 2) Shared OCC/VIR mixer halves at layer start
            occ_angle = params[idx]
            idx += 1
            vir_angle = params[idx]
            idx += 1
            for (i, j) in self._occ_edges:
                self._apply_xy_spatial(phi=occ_angle, p=i, q=j)
            for (i, j) in self._vir_edges:
                self._apply_xy_spatial(phi=vir_angle, p=i, q=j)

            # 3) Forward exchange block (sparse O(S))
            for k in range(E):
                theta = params[idx]
                idx += 1
                p, q = e_pairs[k]
                self._apply_xy_spatial(phi=theta, p=p, q=q)

            # 4) Micro‑Jastrow pairs (rotating window over chain)
            if self.T > 0 and len(self._chain_pairs) > 0:
                start = (l * (self.T % max(1, len(self._chain_pairs)))) % max(1, len(self._chain_pairs))
                # Gather T pairs cyclically from chain
                for t in range(self.T):
                    lam = params[idx]
                    idx += 1
                    pr = self._chain_pairs[(start + t) % len(self._chain_pairs)]
                    self._apply_jastrow_spatial(lam=lam, p=pr[0], q=pr[1])
            else:
                # If no Jastrow pairs, skip T parameters (T may be 0)
                for _ in range(self.T):
                    _ = params[idx]
                    idx += 1

            # 5) Echo exchange (independent) if enabled
            if self.echo:
                for k in range(E):
                    theta_b = params[idx]
                    idx += 1
                    p, q = e_pairs[k]
                    self._apply_xy_spatial(phi=theta_b, p=p, q=q)

            # 6) Palindromic close with VIR then OCC mixers (reuse the same angles)
            for (i, j) in self._vir_edges:
                self._apply_xy_spatial(phi=vir_angle, p=i, q=j)
            for (i, j) in self._occ_edges:
                self._apply_xy_spatial(phi=occ_angle, p=i, q=j)

        return None
