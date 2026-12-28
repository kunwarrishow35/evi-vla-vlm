"""Training-free relational message passing, gap-safe Viterbi decoding & StateBridge repair."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

STANCES = ["supports", "contradicts", "not_visible"]
INCIDENT_TYPES = [
    "pedestrian_vehicle_conflict",
    "no_incident",
    "collision",
    "near_miss",
]
JOINT_STATES: list[tuple[str, str]] = [
    ("contradicts", "no_incident"),
    ("not_visible", "no_incident"),
    ("not_visible", "pedestrian_vehicle_conflict"),
    ("supports", "pedestrian_vehicle_conflict"),
    ("supports", "collision"),
    ("supports", "near_miss"),
]
STATE_TO_IDX = {st: i for i, st in enumerate(JOINT_STATES)}


class SemanticRefiner:
    """Empirical relational + gap-safe Viterbi temporal refiner fit strictly on train.jsonl."""

    def __init__(self, smoothing: float = 0.5) -> None:
        self.smoothing = smoothing
        self.n_states = len(JOINT_STATES)
        self.phase_priors: dict[int, np.ndarray] = {}
        self.trans_matrix = np.full((self.n_states, self.n_states), 1.0 / self.n_states)
        self.rel_probs: dict[tuple[bool, bool], np.ndarray] = {}
        self.fitted = False

    def fit_from_jsonl(self, train_jsonl: Path) -> "SemanticRefiner":
        """Estimate transition & relational probabilities strictly from training data."""
        phase_counts = {p: np.full(self.n_states, self.smoothing) for p in range(5)}
        trans_counts = np.full((self.n_states, self.n_states), self.smoothing)
        rel_counts = {
            (hp, hv): np.full(self.n_states, self.smoothing)
            for hp in (False, True)
            for hv in (False, True)
        }
        by_sc_cam: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)

        with open(train_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                s = json.loads(line)
                g = json.loads(s["messages"][-1]["content"])
                pair = (g["stance"], g["incident_type"])
                if pair not in STATE_TO_IDX:
                    continue
                idx = STATE_TO_IDX[pair]
                pid = int(s["phase_id"])
                if pid in phase_counts:
                    phase_counts[pid][idx] += 1.0
                objs = g.get("objects", [])
                hp = any(o.get("class") == "pedestrian" for o in objs)
                hv = any(o.get("class") == "vehicle" for o in objs)
                rel_counts[(hp, hv)][idx] += 1.0
                by_sc_cam[(s["scenario_id"], s["camera_id"])][pid] = idx

        for pid, cnt in phase_counts.items():
            self.phase_priors[pid] = cnt / cnt.sum()

        for _, ph_map in by_sc_cam.items():
            for pid in range(4):
                if pid in ph_map and (pid + 1) in ph_map:
                    trans_counts[ph_map[pid], ph_map[pid + 1]] += 1.0
        self.trans_matrix = trans_counts / trans_counts.sum(axis=1, keepdims=True)

        for k, cnt in rel_counts.items():
            self.rel_probs[k] = cnt / cnt.sum()

        self.fitted = True
        return self

    def _emission_log_probs(
        self,
        pred_stance: str,
        pred_type: str,
        objects: list[dict[str, Any]],
        phase_id: int | None = None,
        stance_probs: dict[str, float] | None = None,
        type_probs: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Combine VLM likelihoods, relational object compatibility, and phase prior."""
        hp = any(o.get("class") == "pedestrian" for o in objects)
        hv = any(o.get("class") == "vehicle" for o in objects)
        rel_p = self.rel_probs.get((hp, hv), np.full(self.n_states, 1.0 / self.n_states))
        ph_p = self.phase_priors.get(phase_id, np.full(self.n_states, 1.0 / self.n_states)) if phase_id is not None else np.full(self.n_states, 1.0 / self.n_states)

        scores = np.zeros(self.n_states, dtype=np.float64)
        for i, (st, it) in enumerate(JOINT_STATES):
            if stance_probs and st in stance_probs:
                p_st = max(stance_probs[st], 1e-4)
            else:
                p_st = 0.65 if st == pred_stance else 0.175
            if type_probs and it in type_probs:
                p_it = max(type_probs[it], 1e-4)
            else:
                p_it = 0.55 if it == pred_type else 0.15
            # Combine VLM signal with relational & phase priors in log space
            scores[i] = (
                math.log(p_st)
                + math.log(p_it)
                + 0.75 * math.log(max(rel_p[i], 1e-6))
                + 0.85 * math.log(max(ph_p[i], 1e-6))
            )
        return scores

    def _viterbi_sequence(
        self, phases: list[int], emissions: list[np.ndarray]
    ) -> list[tuple[str, str]]:
        """Gap-safe Viterbi decoding using T^delta_phi across arbitrary observed phases."""
        n = len(phases)
        if n == 0:
            return []
        if n == 1:
            return [JOINT_STATES[int(np.argmax(emissions[0]))]]

        dp = np.zeros((n, self.n_states), dtype=np.float64)
        back = np.zeros((n, self.n_states), dtype=np.int64)
        dp[0] = emissions[0]

        for t in range(1, n):
            delta = max(1, phases[t] - phases[t - 1])
            t_mat = np.linalg.matrix_power(self.trans_matrix, delta)
            log_t = np.log(np.clip(t_mat, 1e-8, 1.0))
            for curr in range(self.n_states):
                cand = dp[t - 1] + log_t[:, curr]
                best_prev = int(np.argmax(cand))
                dp[t, curr] = cand[best_prev] + emissions[t][curr]
                back[t, curr] = best_prev

        path = [0] * n
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(n - 2, -1, -1):
            path[t] = int(back[t + 1, path[t + 1]])
        return [JOINT_STATES[idx] for idx in path]

    @staticmethod
    def _parse_phase_id(incident_id: str) -> int | None:
        if "_phase_" in incident_id:
            tail = incident_id.rsplit("_phase_", 1)[-1]
            if tail.isdigit():
                return int(tail)
        return None

    @staticmethod
    def _parse_scenario_id(incident_id: str) -> str:
        return incident_id.rsplit("_phase_", 1)[0] if "_phase_" in incident_id else incident_id

    def refine_records(self, raw_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply relational + gap-safe Viterbi + StateBridge fact-lock repair."""
        assert self.fitted, "Call fit_from_jsonl(train_jsonl) before refine_records()."
        cloned = json.loads(json.dumps(raw_results))

        # Group by (scenario_id, camera_id) for temporal Viterbi decoding
        seq_groups: dict[tuple[str, str], list[tuple[int, int, dict[str, Any]]]] = defaultdict(list)
        for idx, item in enumerate(cloned):
            if not item.get("valid") or not item.get("record"):
                continue
            rec = item["record"]
            pid = self._parse_phase_id(rec["incident_id"])
            sc_id = self._parse_scenario_id(rec["incident_id"])
            cam_id = rec["camera_id"]
            if pid is not None:
                seq_groups[(sc_id, cam_id)].append((pid, idx, item))

        for _, group in seq_groups.items():
            group.sort(key=lambda x: x[0])
            phases = [x[0] for x in group]
            emissions = []
            for pid, _, item in group:
                rec = item["record"]
                emissions.append(
                    self._emission_log_probs(
                        pred_stance=rec["stance"],
                        pred_type=rec["incident_type"],
                        objects=rec.get("objects", []),
                        phase_id=pid,
                        stance_probs=item.get("stance_probs"),
                        type_probs=item.get("incident_type_probs"),
                    )
                )
            decoded = self._viterbi_sequence(phases, emissions)
            for (_, _, item), (new_st, new_it) in zip(group, decoded):
                item["record"]["stance"] = new_st
                item["record"]["incident_type"] = new_it

        # Multi-camera consensus on incident_type per (scenario_id, phase_id)
        sc_ph_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in cloned:
            if item.get("valid") and item.get("record"):
                sc_ph_groups[item["record"]["incident_id"]].append(item)

        for _, items in sc_ph_groups.items():
            if len(items) > 1:
                votes = Counter(it["record"]["incident_type"] for it in items)
                consensus_type = votes.most_common(1)[0][0]
                for it in items:
                    it["record"]["incident_type"] = consensus_type

        # StateBridge fact-locked intra-clip consistency repair
        # Note: Do NOT overwrite observation text with a rigid boilerplate template;
        # only strip stray whitespace/dangling punctuation. Pass-2 handles grounded generation in v3.
        for item in cloned:
            if not item.get("valid") or not item.get("record"):
                continue
            rec = item["record"]
            if rec["stance"] == "not_visible":
                rec["objects"] = []
            elif rec["stance"] == "contradicts":
                rec["incident_type"] = "no_incident"
            obs = (rec.get("observation") or "").strip()
            if obs and obs[-1] in {",", ";", ":"}:
                obs = obs[:-1].rstrip() + "."
            rec["observation"] = obs

        return cloned
