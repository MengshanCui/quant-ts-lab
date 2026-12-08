"""Supervised full-date ranking targets; see Qlib attribution in notices.

This is a label transformation, never a feature or an inference-time step.
The caller must supply the complete eligible cross section for each date/role.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

def rank_complete_dates(frame, *, complete_date_groups=False):
    """Complete date/role cross sections only; never a minibatch transform.

    Original raw returns/up labels remain untouched. Qlib-normalized values are
    retained in native_rank_score, including degenerate days; score_target is
    UNKNOWN for <2 known names or no distinct return values, while BCE survives.
    """
    if complete_date_groups is not True:
        raise ValueError("Ranking requires complete supervised candidate sets per date")
    required = {"record_id", "role", "signal_date", "actual_gross", "label_known", "up_label"}
    if not required <= set(frame.columns) or frame.record_id.duplicated().any():
        raise ValueError("Unique record IDs and complete ranking fields required")
    out = frame.copy()
    if not set(out.role.unique()) <= {"train", "val_model", "val_policy", "val_calibration"}:
        raise PermissionError("No final-test rank labels")
    known = out.label_known.eq(True)
    raw = pd.to_numeric(out.actual_gross, errors="coerce")
    if not np.isfinite(raw[known]).all():
        raise ValueError("Known ranking returns must be finite")
    if not np.array_equal(out.loc[known,"up_label"].to_numpy(), (raw[known]>0).astype(int).to_numpy()):
        raise ValueError("Direction target must follow raw gross return, not rank sign")
    out["native_rank_score"] = np.nan;out["y_score"] = np.nan
    out["score_known"] = False;out["score_status"] = "RAW_OUTCOME_UNKNOWN"
    coverage=[]
    for (role,day), group in out.groupby(["role","signal_date"],sort=True):
        ids=group.index[group.label_known.eq(True)];values=raw.loc[ids]
        n=len(ids);distinct=int(values.nunique())
        native=3.46*(values.rank(method="average")/n-.5) if n else pd.Series(dtype=float)
        out.loc[ids,"native_rank_score"]=native
        status="KNOWN_COMPLETE_DATE_RANK" if n>=2 and distinct>=2 else "NO_RELATIVE_ORDER"
        if n and status=="KNOWN_COMPLETE_DATE_RANK":
            out.loc[ids,"y_score"]=native;out.loc[ids,"score_known"]=True
        out.loc[ids,"score_status"]=status
        coverage.append({"role":role,"signal_date":day,"candidate_count":len(group),
                         "mature_known_count":n,"distinct_returns":distinct,
                         "score_known_count":n if status=="KNOWN_COMPLETE_DATE_RANK" else 0,
                         "status":status if n else "NO_KNOWN_LABELS"})
    return out,pd.DataFrame(coverage)
