from typing import List, Tuple, Optional, Dict, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2BE2JCRUKickerTwist(BaseVQEAnsatz):
    r"""S2-BE-2J-CRU-KickerTwist ansatz (final variant with PT echo, paired-Givens mixers, Jastrow, kicker, and twist).

    Design summary (unitary order per layer):
        U_mixA -> Kicker (PT-epsilon echo with J1) -> PT(kappa) -> Jastrow_1 (m ranks)
        -> PT(-lambda_echo * kappa) -> U_mixB -> exp(-i zeta * sum_p (N_p-1)^2)
        -> U_twist(s) -> Jastrow_2 (m ranks) -> U_twist^\dagger(s)

    - Particle-number-preserving mixers (SingleExcitation) on structured pairings
    - PT gates as DoubleExcitation on (p,q) spatial-orbital pairs (range-limited)
    - Jastrow blocks implement exp(-i theta (sum_p u_p N_p)^2) compiled to Z and ZZ gates (direct-ZZ)
    - Kicker implements a small PT-J1 PT^{-1} J1^{-1} echo to add curvature

    Args:
        device: Backend device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int, optional): Number of repeating layers L. Default: 2
        ranks (int, optional): Number of Jastrow rank vectors per block m. Default: 2
        u_vectors (Optional[np.ndarray], optional): Shape (ranks, M_spatial). If None, sensible defaults are built
            from HF occupancy (see _default_u_vectors). Default: None
        pt_range (int, optional): Spatial-orbital range for PT edges (Δ <= pt_range). Default: 1 (nearest neighbors)
        lambda_echo (float, optional): Echo attenuation for PT(-lambda_echo*kappa). Default: 0.5
        use_kicker (bool, optional): Whether to include the PT–J1 kicker block. Default: True
        jastrow_mode (str, optional): 'auto'|'direct_zz'. Default: 'auto' (currently maps to 'direct_zz')
        pair_threshold (float, optional): Magnitude threshold for ZZ coupling inclusion in Jastrow compilation. Default: 1e-6
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        ranks: int = 2,
        u_vectors: Optional[np.ndarray] = None,
        pt_range: int = 1,
        lambda_echo: float = 0.5,
        use_kicker: bool = True,
        jastrow_mode: str = "auto",
        pair_threshold: float = 1e-6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # problem sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbitals: int = int(self.hamiltonian.get_spin_orbitals()) if hasattr(self.hamiltonian, "get_spin_orbitals") else self.n_qubits
        # use the provided API only; fall back safely if identical
        if self.n_spin_orbitals != self.n_qubits:
            # ensure compatibility if the device qubits equals active spin orbitals count
            self.n_qubits = self.n_spin_orbitals
        # additionally, cap by available device wires to avoid WireError
        dev_wires: Optional[int] = None

        def _extract_num_wires(obj: object) -> Optional[int]:
            if obj is None:
                return None
            # try common attributes/properties first
            for name in ("num_wires", "num_qubits"):
                try:
                    val = getattr(obj, name)
                    if callable(val):
                        val = val()
                    if val is not None:
                        return int(val)
                except Exception:
                    pass
            # try wires container
            try:
                wires = getattr(obj, "wires")
                return int(len(wires))
            except Exception:
                pass
            # last resort: method name variant
            try:
                fn = getattr(obj, "get_num_qubits")
                return int(fn())
            except Exception:
                pass
            return None

        # check the wrapper and possible nested device handles
        for candidate in (
            self.device,
            getattr(self.device, "device", None),
            getattr(self.device, "_device", None),
            getattr(self.device, "pl_device", None),
            getattr(self.device, "qml_device", None),
            getattr(self.device, "qdevice", None),
        ):
            dev_wires = _extract_num_wires(candidate)
            if dev_wires is not None:
                # also cache the candidate for wires extraction below
                _wires_src = candidate
                break
        else:
            _wires_src = self.device

        if dev_wires is not None and self.n_qubits > dev_wires:
            self.n_qubits = dev_wires
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # derive the concrete device wire labels to avoid out-of-range errors on devices
        self.wire_labels: List = []
        try:
            dev_wires_obj = getattr(_wires_src, "wires", None)
            if dev_wires_obj is not None:
                labels = list(dev_wires_obj)
                self.wire_labels = labels[: self.n_qubits]
        except Exception:
            self.wire_labels = []
        if not self.wire_labels:
            self.wire_labels = list(range(self.n_qubits))

        # hyperparameters
        self.layers: int = int(max(1, layers))
        self.ranks: int = int(max(1, ranks))
        self.pt_range: int = int(max(0, min(pt_range, max(0, self.n_spatial - 1))))
        self.lambda_echo: float = float(lambda_echo)
        self.use_kicker: bool = bool(use_kicker)
        self.jastrow_mode: str = jastrow_mode
        self.pair_threshold: float = float(pair_threshold)

        # Build default u-vectors if not supplied
        self.u_vectors: np.ndarray = self._init_u_vectors(u_vectors)

        # Precompute wire pairings
        self.mixA_pairs: List[Tuple[int, int]] = self._build_mixA_pairs()
        self.mixB_pairs: Dict[str, List[Tuple[int, int]]] = self._build_mixB_pairs()
        self.pt_pairs: List[Tuple[int, int]] = self._build_pt_pairs()

        # Parameter layout per layer
        self._per_layer_counts = self._count_params_per_layer()
        self.n_params: int = self.layers * self._per_layer_counts["total"]

    def _init_u_vectors(self, u_vectors: Optional[np.ndarray]) -> np.ndarray:
        M = self.n_spatial
        if u_vectors is not None:
            arr = np.array(u_vectors, dtype=float)
            if arr.ndim == 1:
                arr = np.tile(arr, (self.ranks, 1))
            if arr.shape[0] != self.ranks:
                # adjust by tiling or truncating
                if arr.shape[0] < self.ranks:
                    reps = int(np.ceil(self.ranks / arr.shape[0]))
                    arr = np.tile(arr, (reps, 1))[: self.ranks]
                else:
                    arr = arr[: self.ranks]
            if arr.shape[1] != M:
                # reshape by interpolation or padding to match M
                vecs = []
                for k in range(self.ranks):
                    v = np.array(arr[k], dtype=float)
                    if v.size == 0:
                        v = np.ones(M)
                    else:
                        # simple repeat/crop
                        if v.size < M:
                            reps = int(np.ceil(M / v.size))
                            v = np.tile(v, reps)[:M]
                        else:
                            v = v[:M]
                    vecs.append(v)
                arr = np.vstack(vecs)
        else:
            # Deterministic, accuracy-oriented defaults
            # u1: uniform (emphasizes overall density fluctuations)
            u1 = np.ones(M, dtype=float)
            # u2: HF occupancy deviation (occupied -> +1, virtual -> -1, singly -> 0)
            n_el = int(self.hamiltonian.get_electrons())
            doubly = min(M, n_el // 2)
            singly = 1 if (n_el % 2 == 1 and doubly < M) else 0
            u2 = np.empty(M, dtype=float)
            if M > 0:
                u2[:doubly] = 1.0
                if singly == 1:
                    u2[doubly] = 0.0
                u2[doubly + singly :] = -1.0
            else:
                u2 = np.ones(0, dtype=float)
            base = [u1]
            if self.ranks >= 2:
                base.append(u2)
            # additional ranks alternate between uniform and sign-flipped patterns
            for k in range(2, self.ranks):
                if k % 2 == 0:
                    base.append(np.cos(np.linspace(0, np.pi, M)))
                else:
                    base.append(-u2)
            arr = np.vstack(base[: self.ranks])
        # Normalize each u-vector to L2 ~ sqrt(M) to keep angles moderate
        for k in range(arr.shape[0]):
            norm = float(np.linalg.norm(arr[k]))
            if norm > 0:
                arr[k] = arr[k] * (np.sqrt(M) / norm)
        return arr

    def _build_mixA_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            a = 2 * p
            b = a + 1
            if b < self.n_qubits:
                pairs.append((a, b))
        return pairs

    def _build_mixB_pairs(self) -> Dict[str, List[Tuple[int, int]]]:
        # Two bricks per spin channel (alpha wires even, beta wires odd) on spatial adjacency
        brick_a_0: List[Tuple[int, int]] = []  # alpha, even p
        brick_a_1: List[Tuple[int, int]] = []  # alpha, odd p
        brick_b_0: List[Tuple[int, int]] = []  # beta, even p
        brick_b_1: List[Tuple[int, int]] = []  # beta, odd p
        for p in range(self.n_spatial - 1):
            qa0 = 2 * p
            qa1 = 2 * (p + 1)
            qb0 = qa0 + 1
            qb1 = qa1 + 1
            if qa1 < self.n_qubits:
                if p % 2 == 0:
                    brick_a_0.append((qa0, qa1))
                else:
                    brick_a_1.append((qa0, qa1))
            if qb1 < self.n_qubits:
                if p % 2 == 0:
                    brick_b_0.append((qb0, qb1))
                else:
                    brick_b_1.append((qb0, qb1))
        return {
            "a0": brick_a_0,
            "a1": brick_a_1,
            "b0": brick_b_0,
            "b1": brick_b_1,
        }

    def _build_pt_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.pt_range <= 0:
            return pairs
        for d in range(1, self.pt_range + 1):
            for p in range(self.n_spatial - d):
                q = p + d
                pairs.append((p, q))
        return pairs

    def _count_params_per_layer(self) -> Dict[str, int]:
        mixA = len(self.mixA_pairs)
        mixB = sum(len(v) for v in self.mixB_pairs.values())
        pt = len(self.pt_pairs)
        # kicker epsilon
        kicker = 1 if self.use_kicker else 0
        # zeta and twist s each 1 per layer
        zeta = 1
        twist = 1
        # Jastrow left+right
        j1 = self.ranks
        j2 = self.ranks
        total = mixA + kicker + pt + j1 + pt + mixB + zeta + twist + j2  # note: second pt for echo uses same params (no new params)
        # But echo reuses PT params; so only one pt block consumes parameters per layer
        # Correcting: Only first PT consumes 'pt' params; echo uses scaled reuse. So:
        total = mixA + kicker + pt + j1 + mixB + zeta + twist + j2
        return {
            "mixA": mixA,
            "kicker": kicker,
            "pt": pt,
            "j1": j1,
            "mixB": mixB,
            "zeta": zeta,
            "twist": twist,
            "j2": j2,
            "total": total,
        }

    def _hf_state(self) -> np.ndarray:
        n_el = int(self.hamiltonian.get_electrons())
        state = np.zeros(self.n_qubits, dtype=int)
        fill = min(self.n_qubits, n_el)
        if fill > 0:
            state[:fill] = 1
        return state

    def _apply_mixerA(self, betas: List[float]) -> None:
        for (theta, (i, j)) in zip(betas, self.mixA_pairs):
            qml.SingleExcitation(phi=theta, wires=[self.wire_labels[i], self.wire_labels[j]])

    def _apply_mixerB(self, betas: List[float]) -> None:
        idx = 0
        for key in ("a0", "a1", "b0", "b1"):
            pairs = self.mixB_pairs[key]
            for (i, j) in pairs:
                qml.SingleExcitation(phi=betas[idx], wires=[self.wire_labels[i], self.wire_labels[j]])
                idx += 1

    def _apply_pt(self, kappas: List[float], scale: float = 1.0) -> None:
        # Apply DoubleExcitation on (p,q) for both spins (alpha/beta aligned)
        # wires: [pα, qα, pβ, qβ] -> indices [2p, 2q, 2p+1, 2q+1]
        for amp, (p, q) in zip(kappas, self.pt_pairs):
            a = 2 * p
            b = 2 * q
            if b >= self.n_qubits:
                continue
            w = [a, b, a + 1, b + 1]
            if max(w) < self.n_qubits:
                qml.DoubleExcitation(
                    phi=scale * amp,
                    wires=[
                        self.wire_labels[a],
                        self.wire_labels[b],
                        self.wire_labels[a + 1],
                        self.wire_labels[b + 1],
                    ],
                )

    def _apply_kicker(self, eps: float) -> None:
        if eps == 0.0 or (len(self.pt_pairs) == 0 and self.n_spatial == 0):
            return
        # PT(+eps)
        if len(self.pt_pairs) > 0:
            self._apply_pt(kappas=[eps] * len(self.pt_pairs), scale=1.0)
        # e^{-i eps D(u1)}
        self._apply_jastrow_direct(theta=-eps, u_vec=self.u_vectors[0])
        # PT(-eps)
        if len(self.pt_pairs) > 0:
            self._apply_pt(kappas=[-eps] * len(self.pt_pairs), scale=1.0)
        # e^{+i eps D(u1)}
        self._apply_jastrow_direct(theta=+eps, u_vec=self.u_vectors[0])

    def _apply_penalty_zeta(self, zeta: float) -> None:
        # exp(-i zeta * (N_p-1)^2) = global_phase * exp(-i (zeta/2) Z_{pα} Z_{pβ})
        # Implement with IsingZZ(phi=zeta) since IsingZZ applies exp(-i phi/2 Z Z)
        for p in range(self.n_spatial):
            a = 2 * p
            b = a + 1
            if b < self.n_qubits:
                qml.IsingZZ(phi=zeta, wires=[self.wire_labels[a], self.wire_labels[b]])

    def _apply_twist(self, s: float) -> None:
        # Local basis twist; small RY on all qubits
        for q in range(self.n_qubits):
            qml.RY(phi=s, wires=self.wire_labels[q])

    def _apply_twist_dagger(self, s: float) -> None:
        for q in range(self.n_qubits):
            qml.RY(phi=-s, wires=self.wire_labels[q])

    def _apply_jastrow_direct(self, theta: float, u_vec: np.ndarray) -> None:
        # Compile D = (sum_p u_p N_p)^2 -> sum_i c_i Z_i + sum_{i<j} c_{ij} Z_i Z_j (global phase ignored)
        # c_i = -U_total * u_s for any qubit i in spatial orbital s
        # c_{ij} = 0.5 * u_s * u_t for i in s, j in t (including intra s!=t and intra s==t with i!=j)
        if self.n_qubits == 0 or self.n_spatial == 0:
            return
        u = np.array(u_vec, dtype=float).reshape(-1)
        M = min(self.n_spatial, u.size)
        u = u[:M]
        U_total = float(np.sum(u))
        # Single-Z terms
        for s in range(M):
            cZ = -U_total * float(u[s])
            a = 2 * s
            if a < self.n_qubits:
                qml.RZ(phi=2.0 * theta * cZ, wires=self.wire_labels[a])
            if a + 1 < self.n_qubits:
                qml.RZ(phi=2.0 * theta * cZ, wires=self.wire_labels[a + 1])
        # ZZ terms: intra-orbital
        for s in range(M):
            a = 2 * s
            b = a + 1
            if b < self.n_qubits:
                cZZ = 0.5 * float(u[s]) * float(u[s])
                if abs(cZZ) > self.pair_threshold:
                    qml.IsingZZ(phi=2.0 * theta * cZZ, wires=[self.wire_labels[a], self.wire_labels[b]])
        # ZZ terms: inter-orbital
        for s in range(M):
            for t in range(s + 1, M):
                cZZ = 0.5 * float(u[s]) * float(u[t])
                if abs(cZZ) <= self.pair_threshold:
                    continue
                i0, i1 = 2 * s, 2 * s + 1
                j0, j1 = 2 * t, 2 * t + 1
                pairs = []
                if j0 < self.n_qubits and i0 < self.n_qubits:
                    pairs.append((i0, j0))
                if j1 < self.n_qubits and i0 < self.n_qubits:
                    pairs.append((i0, j1))
                if j0 < self.n_qubits and i1 < self.n_qubits:
                    pairs.append((i1, j0))
                if j1 < self.n_qubits and i1 < self.n_qubits:
                    pairs.append((i1, j1))
                for (i, j) in pairs:
                    qml.IsingZZ(phi=2.0 * theta * cZZ, wires=[self.wire_labels[i], self.wire_labels[j]])

    def _apply_jastrow(self, theta: float, u_vec: np.ndarray) -> None:
        # Currently only direct-zz is implemented; 'auto' selects it
        self._apply_jastrow_direct(theta=theta, u_vec=u_vec)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-CRU-KickerTwist ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,)
                Ordering per layer:
                    [mixA | (kicker?) | PT(kappa) | Jastrow_1 (m) | mixB | zeta | twist | Jastrow_2 (m)]
        """
        # Prepare Hartree-Fock reference in JW mapping
        hf = self._hf_state()
        if hf.size > 0:
            qml.BasisState(state=hf, wires=self.wire_labels)

        # Parameter pointer
        idx = 0
        counts = self._per_layer_counts
        for _layer in range(self.layers):
            # Mixer A
            n_mixA = counts["mixA"]
            if n_mixA > 0:
                betasA = [float(params[idx + k]) for k in range(n_mixA)]
                self._apply_mixerA(betas=betasA)
                idx += n_mixA

            # Kicker
            if counts["kicker"] == 1 and self.use_kicker:
                eps = float(params[idx])
                idx += 1
                self._apply_kicker(eps=eps)

            # PT main (store kappas for later echo)
            n_pt = counts["pt"]
            kappas_layer: List[float] = []
            if n_pt > 0:
                kappas_layer = [float(params[idx + k]) for k in range(n_pt)]
                self._apply_pt(kappas=kappas_layer, scale=1.0)
                idx += n_pt

            # Jastrow block 1 (m ranks)
            for k in range(self.ranks):
                th = float(params[idx])
                idx += 1
                self._apply_jastrow(theta=th, u_vec=self.u_vectors[k])

            # PT echo reuse (no new params)
            if n_pt > 0:
                self._apply_pt(kappas=kappas_layer, scale=-self.lambda_echo)

            # Mixer B
            n_mixB = counts["mixB"]
            if n_mixB > 0:
                betasB = [float(params[idx + k]) for k in range(n_mixB)]
                self._apply_mixerB(betas=betasB)
                idx += n_mixB

            # Penalty zeta
            zeta = float(params[idx])
            idx += 1
            self._apply_penalty_zeta(zeta=zeta)

            # Twist, then Jastrow block 2, then untwist
            s = float(params[idx])
            idx += 1
            self._apply_twist(s=s)
            for k in range(self.ranks):
                th = float(params[idx])
                idx += 1
                self._apply_jastrow(theta=th, u_vec=self.u_vectors[k])
            self._apply_twist_dagger(s=s)

        # All done; no measurements here per requirements
