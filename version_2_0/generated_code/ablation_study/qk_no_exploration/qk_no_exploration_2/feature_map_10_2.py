import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Dict, List, Tuple, Optional


class TriAxisEPEv11BandNormInterleavePlusFeatureMap(BaseFeatureMap):
    """TriAxis‑EPE v11‑BandNorm‑Interleave+ feature map.

    Deterministic, linear-in-x embedding with tri-axial single-qubit rotations and
    echoed palindromic ZZ entanglers. Includes canonical mode truncation (N_canon)
    and axis-specific spectral interleaving. Works with any number of qubits.

    Args:
        n_qubits (int): number of qubits (physical)
        depth (int, optional): number of EPE sublayers. Defaults to 6.
        alpha (float, optional): echo weighting in [0,1] for echoed ZZ. Defaults to 0.6.
        use_entanglers (bool, optional): whether to apply ZZ entanglers. Defaults to True.
        N_canon (Optional[int], optional): number of canonical logical modes (≤80) to use.
            If None, set to min(n_qubits, 32). Defaults to None.
        shift (Optional[int], optional): active-set shift coprime to n_qubits. If None, chosen automatically.
            Defaults to None.
        theta_cap (float, optional): deterministic global cap for angles used by scaling. Defaults to math.pi.
        beta (float, optional): frequency exponent; kept for completeness (default 1.0). Defaults to 1.0.
    """

    # fixed constants for the 80-dim compressed input
    _N_FEATURES: int = 80
    # wraps (coprime to 80) for axis-dependent coverage/interleaving
    _WRAP_Z: int = 37
    _WRAP_X: int = 29
    _WRAP_Y: int = 17

    def __init__(
        self,
        n_qubits: int,
        depth: int = 6,
        alpha: float = 0.6,
        use_entanglers: bool = True,
        N_canon: Optional[int] = None,
        shift: Optional[int] = None,
        theta_cap: float = math.pi,
        beta: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(depth)
        self.alpha: float = float(alpha)
        self.use_entanglers: bool = bool(use_entanglers)
        self.theta_cap: float = float(theta_cap)
        self.beta: float = float(beta)

        # choose canonical logical dimension
        if N_canon is None:
            self.N_canon: int = int(min(self.n_qubits, 32))
        else:
            self.N_canon: int = int(max(1, min(self._N_FEATURES, N_canon)))

        # choose an active-set shift coprime to n_qubits
        self.shift: int = self._choose_coprime_shift(self.n_qubits) if shift is None else int(shift)
        if math.gcd(self.shift, self.n_qubits) != 1:
            self.shift = self._choose_coprime_shift(self.n_qubits)

        # active size per sublayer (use all available physical qubits but not exceeding N_canon)
        self.S_active: int = int(min(self.n_qubits, self.N_canon))

        # axis projection matrices (orthonormal and deterministic)
        self.B_Z = self._orthonormal_dct(self._N_FEATURES)  # C-axis
        self.B_X = np.eye(self._N_FEATURES)                 # U-axis
        self.B_Y = self._orthonormal_dst(self._N_FEATURES)  # V-axis

        # canonical index order (spectral interleave) and truncation to N_canon
        base_order = self._spectral_interleave_order(self._N_FEATURES)
        self.canon_indices = np.array(base_order[: self.N_canon], dtype=int)

        # deterministic floors for p99 (no dataset provided); keep as ones to preserve linearity
        self.p99_Z = np.ones(self._N_FEATURES, dtype=float)
        self.p99_X = np.ones(self._N_FEATURES, dtype=float)
        self.p99_Y = np.ones(self._N_FEATURES, dtype=float)

        # frequency scalings (normalized) kept at 1.0
        self.fhat_Z = 1.0
        self.fhat_X = 1.0
        self.fhat_Y = 1.0

        # compute L1 norms per row and canonical restricted maxima
        l1_Z = self._row_l1_norms(self.B_Z)
        l1_X = self._row_l1_norms(self.B_X)
        l1_Y = self._row_l1_norms(self.B_Y)
        self._maxl1_Z = float(np.max(l1_Z[self.canon_indices]))
        self._maxl1_X = float(np.max(l1_X[self.canon_indices]))
        self._maxl1_Y = float(np.max(l1_Y[self.canon_indices]))

        # single-qubit global linear scales (guarantee |theta| <= theta_cap for all x in [0,1]^80)
        self.Lambda_Z = self.theta_cap / (self.fhat_Z ** self.beta * max(self._maxl1_Z, 1e-12))
        self.Lambda_X = self.theta_cap / (self.fhat_X ** self.beta * max(self._maxl1_X, 1e-12))
        self.Lambda_Y = self.theta_cap / (self.fhat_Y ** self.beta * max(self._maxl1_Y, 1e-12))

        # two-body global amplitude (conservative worst-case among families)
        gmax_zx = self._maxl1_Z + self._maxl1_X
        gmax_yz = self._maxl1_Y + self._maxl1_Z
        self.Theta_ZZ = self.theta_cap / max(max(gmax_zx, gmax_yz), 1e-12)

        # generator pair selection per active size (simple, deterministic preference)
        self.generators: Tuple[int, int] = self._select_generators(self.S_active)

    # ===================== Public API =====================
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the TriAxis‑EPE v11‑BandNorm‑Interleave+ feature map circuit.
        No measurements are applied.

        Args:
            x (np.ndarray): input data shape is (80,), values expected in [0,1].
        """
        x_vec = np.asarray(x, dtype=float).reshape(self._N_FEATURES)

        # standardized linear coordinates s^{B}_k(x) = (row_k(B) @ x) / p99_floor[k]
        sZ_full = (self.B_Z @ x_vec) / self.p99_Z
        sX_full = (self.B_X @ x_vec) / self.p99_X
        sY_full = (self.B_Y @ x_vec) / self.p99_Y

        for t in range(self.depth):
            active = self._active_qubits(t=t, S=self.S_active)
            g_main, g_echo = self.generators

            # echoed matching and main matching (Cayley-based with deterministic odd-cycle handling)
            M_echo = self._matching_from_generator(S=self.S_active, g=g_echo, shift=(t + 1) % max(self.S_active, 1))
            M_main = self._matching_from_generator(S=self.S_active, g=g_main, shift=t % max(self.S_active, 1))

            # first echoed ZZ block
            if self.use_entanglers and self.S_active >= 2:
                for (u, v) in M_echo:
                    iL = self._canon_coord_index(axis='Y', t=t, local=u)
                    iR = self._canon_coord_index(axis='Z', t=t, local=v)
                    theta_pair = self.Theta_ZZ * (sY_full[iL] + sZ_full[iR])
                    qml.IsingZZ(phi=-self.alpha * float(theta_pair), wires=[active[u], active[v]])

            # single-qubit tri-axial rotations
            for local in range(self.S_active):
                idxZ = self._canon_coord_index(axis='Z', t=t, local=local)
                idxX = self._canon_coord_index(axis='X', t=t, local=local)
                idxY = self._canon_coord_index(axis='Y', t=t, local=local)

                thetaZ = self.Lambda_Z * (self.fhat_Z ** self.beta) * sZ_full[idxZ]
                thetaX = self.Lambda_X * (self.fhat_X ** self.beta) * sX_full[idxX]
                thetaY = self.Lambda_Y * (self.fhat_Y ** self.beta) * sY_full[idxY]

                wire = active[local]
                qml.RZ(phi=float(thetaZ), wires=wire)
                qml.RX(phi=float(thetaX), wires=wire)
                qml.RY(phi=float(thetaY), wires=wire)

            # main ZZ block
            if self.use_entanglers and self.S_active >= 2:
                for (u, v) in M_main:
                    iL = self._canon_coord_index(axis='Z', t=t, local=u)
                    iR = self._canon_coord_index(axis='X', t=t, local=v)
                    theta_pair = self.Theta_ZZ * (sZ_full[iL] + sX_full[iR])
                    qml.IsingZZ(phi=float(theta_pair), wires=[active[u], active[v]])

            # second single-qubit block (palindromic echo)
            for local in range(self.S_active):
                idxZ = self._canon_coord_index(axis='Z', t=t, local=local)
                idxX = self._canon_coord_index(axis='X', t=t, local=local)
                idxY = self._canon_coord_index(axis='Y', t=t, local=local)

                thetaZ = self.Lambda_Z * (self.fhat_Z ** self.beta) * sZ_full[idxZ]
                thetaX = self.Lambda_X * (self.fhat_X ** self.beta) * sX_full[idxX]
                thetaY = self.Lambda_Y * (self.fhat_Y ** self.beta) * sY_full[idxY]

                wire = active[local]
                qml.RZ(phi=float(thetaZ), wires=wire)
                qml.RX(phi=float(thetaX), wires=wire)
                qml.RY(phi=float(thetaY), wires=wire)

    # ===================== Helpers =====================
    def _choose_coprime_shift(self, n: int) -> int:
        for cand in (3, 5, 7, 1, 9, 11):
            if math.gcd(cand, n) == 1:
                return cand
        for cand in range(1, max(2, n)):
            if math.gcd(cand, n) == 1:
                return cand
        return 1

    def _active_qubits(self, t: int, S: int) -> List[int]:
        return [int((t * self.shift + r) % self.n_qubits) for r in range(S)]

    def _canon_coord_index(self, axis: str, t: int, local: int) -> int:
        # map local qubit index to canonical coordinate index with axis-specific wrap and interleave
        if axis == 'Z':
            wrap = self._WRAP_Z
        elif axis == 'X':
            wrap = self._WRAP_X
        else:
            wrap = self._WRAP_Y
        pos = (t * wrap + local) % self.N_canon
        return int(self.canon_indices[pos])

    def _row_l1_norms(self, B: np.ndarray) -> np.ndarray:
        return np.sum(np.abs(B), axis=1)

    def _orthonormal_dct(self, N: int) -> np.ndarray:
        # DCT-II orthonormal matrix: rows k, cols n
        n = np.arange(N, dtype=float)[None, :]
        k = np.arange(N, dtype=float)[:, None]
        M = np.cos(np.pi / N * (n + 0.5) * k)
        M[0, :] /= np.sqrt(N)
        M[1:, :] *= np.sqrt(2.0 / N)
        return M

    def _orthonormal_dst(self, N: int) -> np.ndarray:
        # DST-II orthonormal matrix: rows k, cols n
        n = np.arange(N, dtype=float)[None, :]
        k = (np.arange(N, dtype=float) + 1.0)[:, None]
        M = np.sin(np.pi / N * (n + 0.5) * k)
        M *= np.sqrt(2.0 / N)
        return M

    def _spectral_interleave_order(self, N: int) -> List[int]:
        # Low-to-high with even-odd interleave to improve coverage
        evens = list(range(0, N, 2))
        odds = list(range(1, N, 2))
        out: List[int] = []
        i = j = 0
        while i < len(evens) or j < len(odds):
            if i < len(evens):
                out.append(evens[i])
                i += 1
            if j < len(odds):
                out.append(odds[j])
                j += 1
        return out

    def _select_generators(self, S: int) -> Tuple[int, int]:
        if S <= 1:
            return (1, 1)
        candidates = [g for g in range(1, S) if math.gcd(g, S) == 1]
        preferred = [3, 5, 7, 9, 11, 1]
        chosen: List[int] = []
        for p in preferred:
            if p in candidates and p not in chosen:
                chosen.append(p)
            if len(chosen) == 2:
                break
        idx = 0
        while len(chosen) < 2 and idx < len(candidates):
            if candidates[idx] not in chosen:
                chosen.append(candidates[idx])
            idx += 1
        if len(chosen) == 1:
            chosen.append(chosen[0])
        return (chosen[0], chosen[1])

    def _matching_from_generator(self, S: int, g: int, shift: int) -> List[Tuple[int, int]]:
        if S < 2:
            return []
        visited = [False] * S
        cycles: List[List[int]] = []
        for start in range(S):
            if visited[start]:
                continue
            cur = start
            cyc = []
            while not visited[cur]:
                visited[cur] = True
                cyc.append(cur)
                cur = (cur + g) % S
            cycles.append(cyc)

        edges: List[Tuple[int, int]] = []
        leftovers: List[int] = []
        for cyc in cycles:
            L = len(cyc)
            for i in range(0, L - 1, 2):
                edges.append((cyc[i], cyc[i + 1]))
            if L % 2 == 1:
                leftovers.append(cyc[-1])

        leftovers.sort()
        used = set([u for e in edges for u in e])
        for i in range(0, len(leftovers) - 1, 2):
            u, v = leftovers[i], leftovers[i + 1]
            if u not in used and v not in used:
                edges.append((u, v))
                used.add(u)
                used.add(v)

        if len(leftovers) % 2 == 1:
            u_last = leftovers[-1]
            for adj in [(u_last, (u_last + 1) % S), (u_last, (u_last - 1) % S)]:
                if adj[0] not in used and adj[1] not in used:
                    edges.append(adj)
                    used.add(adj[0])
                    used.add(adj[1])
                    break

        # shift labels deterministically per sublayer
        shifted = [((u + shift) % S, (v + shift) % S) for (u, v) in edges]

        # ensure disjoint endpoints (greedy)
        final_edges: List[Tuple[int, int]] = []
        seen = set()
        for (u, v) in shifted:
            if u in seen or v in seen:
                continue
            final_edges.append((u, v))
            seen.add(u)
            seen.add(v)
        # greedy completion if possible
        rem = [i for i in range(S) if i not in seen]
        for i in range(0, len(rem) - 1, 2):
            final_edges.append((rem[i], rem[i + 1]))
        return final_edges
