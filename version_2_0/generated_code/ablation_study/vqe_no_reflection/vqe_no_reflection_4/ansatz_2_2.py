from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class IEPE_SP(BaseVQEAnsatz):
    """Interleaved Echoed Pair-Exchange with Smooth Per-Orbital Profiles and Weighted Bridges (iEPE-SP).

    Structure per macro-layer (ell):
      U_B(phi^(ell)) * J(lambda) * Upair-X(kappa^(ell), eta) * Ubridge-SP(gamma, delta) * U_A(theta^(ell)) * J(lambda)

    Key features:
      - Spin-restricted exchange layers with fSWAP reach
      - Shared Jastrow parameters across echoes/layers
      - CAS pair-hopping using smooth per-orbital profiles (eta_shell * kappa_P^(ell) * sqrt(w_hat_PQ))
      - Per-CAS-orbital bridges to the environment with smoothly weighted angles
      - RHF seed plus small, deterministic geminal seeding

    Hyperparameters default to robust values and automatic selections that are system-size agnostic.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (restricted interface)
        L (int, optional): number of echoed macro-layers. Defaults to 3.
        BJ (int, optional): number of distance bins for the shared Jastrow. Defaults to 3.
        kbridge (int, optional): number of environment neighbors per CAS orbital for bridges. Defaults to 3.
        pair_shells (int, optional): number of CAS neighbor shells used in pair hopping (1..3 typical). Defaults to 2.
        seed_geminal (bool, optional): apply small deterministic pair seeding. Defaults to True.
        cas_orbitals (Optional[List[int]], optional): explicit CAS spatial-orbital indices; if None, chosen automatically. Defaults to None.
        sigma (Optional[float], optional): distance-decay scale for weights; if None, set from system size. Defaults to None.
        beta (float, optional): mixing weight for the exponential distance term in weights (effective as overall scale here). Defaults to 0.3.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        kbridge: int = 3,
        pair_shells: int = 2,
        seed_geminal: bool = True,
        cas_orbitals: Optional[List[int]] = None,
        sigma: Optional[float] = None,
        beta: float = 0.3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        self.n_qubits: int = spin_orbs
        self.m_spatial: int = self.hamiltonian.get_molecular_orbitals()
        self.nelec: int = self.hamiltonian.get_electrons()

        # Ensure consistency with available wires on the device
        dev_n_wires = None
        try:
            # Probe several possible wrappers to obtain the underlying PennyLane device
            candidates = [
                getattr(self, "device", None),
                getattr(self.device, "device", None) if hasattr(self, "device") else None,
                getattr(self.device, "qml_device", None) if hasattr(self, "device") else None,
            ]
            for cand in candidates:
                if cand is None:
                    continue
                # Prefer explicit num_wires property if available
                if hasattr(cand, "num_wires"):
                    try:
                        dev_n_wires = int(getattr(cand, "num_wires"))
                        break
                    except Exception:
                        pass
                # Fallback to wires attribute
                dev_wires_attr = getattr(cand, "wires", None)
                if dev_wires_attr is not None:
                    try:
                        dev_n_wires = len(dev_wires_attr)
                        break
                    except TypeError:
                        try:
                            dev_n_wires = int(dev_wires_attr)
                            break
                        except Exception:
                            pass
        except Exception:
            dev_n_wires = None

        if dev_n_wires is not None and self.n_qubits > dev_n_wires:
            self.n_qubits = dev_n_wires
        if self.n_qubits != 2 * self.m_spatial:
            self.m_spatial = self.n_qubits // 2

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.BJ: int = max(1, int(BJ))
        self.kbridge: int = max(0, int(kbridge))
        self.pair_shells: int = max(0, int(pair_shells))
        self.seed_geminal: bool = bool(seed_geminal)
        self.beta: float = float(beta)

        # Interleaved spin wire indexing
        self._alpha = lambda P: 2 * P
        self._beta = lambda P: 2 * P + 1

        # Auto CAS selection centered around HOMO-LUMO boundary
        if cas_orbitals is None:
            m = self.m_spatial
            n_alpha = self.nelec // 2
            homo = max(0, min(m - 1, n_alpha - 1))
            # even-sized window; floor 4, cap at m/2
            target = min(max(4, (m // 3) // 2 * 2), max(2, (m // 2) // 2 * 2))
            half = max(1, target // 2)
            start = max(0, homo - half + 1)
            end = min(m, start + 2 * half)
            if (end - start) % 2 == 1:
                if end < m:
                    end += 1
                elif start > 0:
                    start -= 1
            if end - start < 4 and m >= 4:
                pad = 4 - (end - start)
                take_left = min(start, pad // 2)
                take_right = min(m - end, pad - take_left)
                start -= take_left
                end += take_right
            self.cas_orbitals: List[int] = list(range(start, end))
        else:
            cleaned = sorted({int(p) for p in cas_orbitals if 0 <= int(p) < self.m_spatial})
            if len(cleaned) % 2 == 1 and len(cleaned) > 1:
                cleaned = cleaned[:-1]
            self.cas_orbitals = cleaned

        self.m_cas: int = len(self.cas_orbitals)
        self.cas_index_map: Dict[int, int] = {P: i for i, P in enumerate(self.cas_orbitals)}

        # Environment orbitals
        all_spatial = list(range(self.m_spatial))
        self.env_orbitals: List[int] = [p for p in all_spatial if p not in self.cas_orbitals]

        # Distance-decay scale for weights
        if sigma is None:
            # Smooth decay over ~m/4 spacing; keep >= 1.0
            self.sigma: float = max(1.0, self.m_spatial / 4.0)
        else:
            self.sigma = max(1e-6, float(sigma))

        # Precompute per-orbital normalized weights w_hat[R][S] using only chain distances
        self.w_hat: Dict[int, Dict[int, float]] = {R: {} for R in all_spatial}
        for R in all_spatial:
            raw: Dict[int, float] = {}
            for S in all_spatial:
                if S == R:
                    continue
                d = abs(R - S)
                # Only distance-based component is available; beta acts as a scale (absorbed by normalization)
                val = math.exp(-float(d) / self.sigma)
                raw[S] = max(0.0, val)
            Z = sum(raw.values())
            if Z <= 0:
                for S in raw:
                    self.w_hat[R][S] = 0.0
            else:
                for S, v in raw.items():
                    self.w_hat[R][S] = v / Z

        # Also precompute sqrt weights for scaling of angles
        self.sqrt_w_hat: Dict[int, Dict[int, float]] = {R: {} for R in all_spatial}
        for R in all_spatial:
            for S, w in self.w_hat[R].items():
                self.sqrt_w_hat[R][S] = math.sqrt(max(0.0, w))

        # Bridge neighbors: for each CAS orbital P choose top-k env by w_hat[P][Q]
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        if self.kbridge > 0 and self.m_cas > 0 and len(self.env_orbitals) > 0:
            for P in self.cas_orbitals:
                candidates = [(Q, self.w_hat[P].get(Q, 0.0)) for Q in self.env_orbitals]
                candidates.sort(key=lambda t: (-t[1], abs(t[0] - P), t[0]))
                chosen = candidates[: min(self.kbridge, len(candidates))]
                # Re-normalize chosen weights to keep relative scaling consistent
                s = sum(w for (_, w) in chosen)
                if s > 0:
                    self.bridge_neighbors[P] = [(Q, w / s) for (Q, w) in chosen]
                else:
                    self.bridge_neighbors[P] = [(Q, 1.0 / len(chosen)) for (Q, _) in chosen] if chosen else []
        else:
            for P in self.cas_orbitals:
                self.bridge_neighbors[P] = []

        # CAS pair shells by chain distance within CAS set
        self.max_shell: int = max(0, int(self.pair_shells))
        self.shell_pairs: Dict[int, List[Tuple[int, int]]] = {}
        if self.m_cas > 1 and self.max_shell > 0:
            cas_set = set(self.cas_orbitals)
            for s in range(1, self.max_shell + 1):
                pairs: List[Tuple[int, int]] = []
                for P in self.cas_orbitals:
                    Q = P + s
                    if Q in cas_set:
                        pairs.append((P, Q))
                self.shell_pairs[s] = pairs

        # Exchange scheduling over adjacent spatial pairs
        self.adjacent_pairs: List[Tuple[int, int]] = [(P, P + 1) for P in range(self.m_spatial - 1)]
        self.even_pairs: List[Tuple[int, int]] = [(P, P + 1) for P in range(0, self.m_spatial - 1, 2)]
        self.odd_pairs: List[Tuple[int, int]] = [(P, P + 1) for P in range(1, self.m_spatial - 1, 2)]

        # Parameter count
        n_adj = max(0, self.m_spatial - 1)
        base = self.BJ + 2 * self.m_cas + self.pair_shells  # J bins + (gamma, delta) per CAS + global eta per shell
        per_layer = n_adj + self.m_cas + n_adj  # theta_A + kappa^(ell) per CAS + phi_B
        self.n_params = base + self.L * per_layer

        # Jastrow bin function over chain distance
        self._bin = lambda d: min(self.BJ - 1, max(0, d - 1))

    def _apply_rhf_seed(self) -> None:
        # RHF determinant in interleaved JW ordering
        n_alpha = self.nelec // 2
        n_beta = self.nelec - n_alpha
        for P in range(min(n_alpha, self.m_spatial)):
            qml.PauliX(wires=self._alpha(P))
        for P in range(min(n_beta, self.m_spatial)):
            qml.PauliX(wires=self._beta(P))

    def _apply_geminal_seed(self) -> None:
        if not self.seed_geminal or self.m_spatial < 2:
            return
        n_alpha = self.nelec // 2
        homo = max(0, min(self.m_spatial - 1, n_alpha - 1))
        lumo = min(self.m_spatial - 1, homo + 1)
        pairs: List[Tuple[int, int]] = []
        for dp in [0, 1]:
            P = max(0, homo - dp)
            Q = min(self.m_spatial - 1, lumo + dp)
            if P < Q:
                pairs.append((P, Q))
        used = set()
        for (P, Q) in pairs:
            if (P, Q) in used:
                continue
            used.add((P, Q))
            wires = [self._alpha(P), self._beta(P), self._alpha(Q), self._beta(Q)]
            qml.DoubleExcitation(0.05, wires=wires)

    def _apply_fswap_network(self, kind: str = "even") -> None:
        start = 0 if kind == "even" else 1
        for i in range(start, self.n_qubits - 1, 2):
            qml.FermionicSWAP(0.0, wires=[i, i + 1])

    def _apply_exchange_layer(self, angles: List[float], fswap_kind: str = "even") -> None:
        # Two matchings with fSWAP in between; spin-restricted
        idx = 0
        for (P, Q) in self.even_pairs:
            if idx >= len(angles):
                break
            phi = angles[idx]
            idx += 1
            qml.SingleExcitation(phi, wires=[self._alpha(P), self._alpha(Q)])
            qml.SingleExcitation(phi, wires=[self._beta(P), self._beta(Q)])
        self._apply_fswap_network(kind=fswap_kind)
        for (P, Q) in self.odd_pairs:
            if idx >= len(angles):
                break
            phi = angles[idx]
            idx += 1
            qml.SingleExcitation(phi, wires=[self._alpha(P), self._alpha(Q)])
            qml.SingleExcitation(phi, wires=[self._beta(P), self._beta(Q)])

    def _apply_jastrow(self, lambdas: List[float]) -> None:
        m = self.m_spatial
        for P in range(m - 1):
            for Q in range(P + 1, m):
                d = Q - P
                b = self._bin(d)
                lam = lambdas[b]
                aP, bP = self._alpha(P), self._beta(P)
                aQ, bQ = self._alpha(Q), self._beta(Q)
                qml.IsingZZ(lam, wires=[aP, aQ])
                qml.IsingZZ(lam, wires=[bP, bQ])
                qml.IsingZZ(lam, wires=[aP, bQ])
                qml.IsingZZ(lam, wires=[bP, aQ])

    def _apply_pair_x(self, etas: List[float], kappa_layer: List[float]) -> None:
        if self.max_shell == 0 or self.m_cas == 0:
            return
        for s in range(1, self.max_shell + 1):
            if s - 1 >= len(etas):
                break
            eta_s = etas[s - 1]
            for (P, Q) in self.shell_pairs.get(s, []):
                idxP = self.cas_index_map[P]
                kappaP = kappa_layer[idxP] if idxP < len(kappa_layer) else 0.0
                scal = eta_s * kappaP * self.sqrt_w_hat[P].get(Q, 0.0)
                if scal == 0.0:
                    continue
                wires = [self._alpha(P), self._beta(P), self._alpha(Q), self._beta(Q)]
                qml.DoubleExcitation(scal, wires=wires)

    def _apply_bridges(self, gammas: List[float], deltas: List[float]) -> None:
        for idxP, P in enumerate(self.cas_orbitals):
            gammaP = gammas[idxP] if idxP < len(gammas) else 0.0
            deltaP = deltas[idxP] if idxP < len(deltas) else 0.0
            neigh = self.bridge_neighbors.get(P, [])
            if not neigh:
                continue
            for (Q, w_norm) in neigh:
                scale = math.sqrt(max(0.0, w_norm))
                # Exchange bridge, spin-restricted
                if gammaP != 0.0:
                    qml.SingleExcitation(gammaP * scale, wires=[self._alpha(P), self._alpha(Q)])
                    qml.SingleExcitation(gammaP * scale, wires=[self._beta(P), self._beta(Q)])
                # Density bridge as spin-summed ZZ over all spin pairs
                if deltaP != 0.0:
                    aP, bP = self._alpha(P), self._beta(P)
                    aQ, bQ = self._alpha(Q), self._beta(Q)
                    phiZZ = deltaP * scale
                    qml.IsingZZ(phiZZ, wires=[aP, aQ])
                    qml.IsingZZ(phiZZ, wires=[bP, bQ])
                    qml.IsingZZ(phiZZ, wires=[aP, bQ])
                    qml.IsingZZ(phiZZ, wires=[bP, aQ])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the iEPE-SP ansatz.

        Parameter layout (flat vector):
          - lambdas (BJ)
          - gamma per CAS orbital (m_cas)
          - delta per CAS orbital (m_cas)
          - eta per shell (pair_shells) [shared across layers]
          - for each layer ell in [0..L-1]:
              * exchange-A angles theta (m_spatial-1)
              * kappa per CAS orbital (m_cas)
              * exchange-B angles phi (m_spatial-1)
        """
        # Seed state
        self._apply_rhf_seed()
        self._apply_geminal_seed()

        m = self.m_spatial
        n_adj = max(0, m - 1)
        offset = 0

        # Shared Jastrow lambdas
        lambdas = [params[offset + i] for i in range(self.BJ)]
        offset += self.BJ

        # Bridges (layer-independent)
        gammas = [params[offset + i] for i in range(self.m_cas)]
        offset += self.m_cas
        deltas = [params[offset + i] for i in range(self.m_cas)]
        offset += self.m_cas

        # Global shell angles for pair hopping
        etas = [params[offset + i] for i in range(self.pair_shells)]
        offset += self.pair_shells

        # Macro-layers
        for ell in range(self.L):
            # Exchange B (first in interleaved order), fSWAP with odd pattern
            phi_B = [params[offset + i] for i in range(n_adj)]
            offset += n_adj
            self._apply_exchange_layer(angles=phi_B, fswap_kind="odd")

            # Shared Jastrow
            self._apply_jastrow(lambdas=lambdas)

            # Pair-X inside CAS: use per-layer kappa and global etas
            kappa_layer = [params[offset + i] for i in range(self.m_cas)]
            offset += self.m_cas
            self._apply_pair_x(etas=etas, kappa_layer=kappa_layer)

            # Bridges (layer-independent)
            self._apply_bridges(gammas=gammas, deltas=deltas)

            # Exchange A (second), fSWAP with even pattern
            theta_A = [params[offset + i] for i in range(n_adj)]
            offset += n_adj
            self._apply_exchange_layer(angles=theta_A, fswap_kind="even")

            # Shared Jastrow again (echo)
            self._apply_jastrow(lambdas=lambdas)
