"""Evaluate a gradient-boosted tree model saved by xgboost as JSON, in pure Python.

Training needs xgboost (fvmm.train); running the model does not. fvmm.train checks on a sample that this
evaluator and xgboost agree (float32 thresholds, missing values follow the default branch).
"""
from __future__ import annotations

import json
import struct
from typing import Dict, List, Optional


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


class Trees:
    """An xgboost JSON model (booster.save_model('x.json')); regression with reg:squarederror only."""

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as fh:
            m = json.load(fh)
        learner = m["learner"]
        self.names: List[str] = learner["feature_names"]
        bs = learner["learner_model_param"]["base_score"]
        self.base = float(bs.strip("[]")) if isinstance(bs, str) else float(bs)
        self.trees = []
        for t in learner["gradient_booster"]["model"]["trees"]:
            self.trees.append((t["left_children"], t["right_children"], t["split_indices"],
                               [_f32(float(x)) for x in t["split_conditions"]], t["default_left"]))
        self.meta = m.get("fvmm", {})

    def predict(self, f: Dict[str, Optional[float]]) -> float:
        x = [f.get(n) for n in self.names]
        x = [None if v is None or v != v else _f32(float(v)) for v in x]
        out = self.base
        for left, right, idx, cond, dflt in self.trees:
            i = 0
            while left[i] != -1:
                v = x[idx[i]]
                if v is None:
                    i = left[i] if dflt[i] else right[i]
                else:
                    i = left[i] if v < cond[i] else right[i]
            out += cond[i]
        return out
