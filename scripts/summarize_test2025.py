from pathlib import Path
import numpy as np
import pandas as pd


def append_test2025_summary(P: dict):
    res_dir = Path(P["res"])
    ev = pd.read_csv(res_dir / "event_list_used.csv")
    test_ev = ev[ev["include_test"].fillna(False).astype(bool)].copy()
    if test_ev.empty:
        return

    pred = pd.read_csv(res_dir / "lgbm_event_predictions.csv.gz")
    em = pd.read_csv(res_dir / "event_metrics.csv")

    if "event_id" in em.columns:
        em["_eid"] = em["event_id"]
    elif "wid" in em.columns:
        em["_eid"] = em["wid"]
    else:
        em["_eid"] = em["unique_id"].astype(str).str.lstrip("E").astype(test_ev["event_id"].dtype)

    origin_map = pred.groupby("event_id")["date"].min().astype(str).str[:10].to_dict()
    test_ids = set(test_ev["event_id"])

    # 4a. 2025년 테스트 구간 적중률 및 오차 요약
    p25 = pred[pred["event_id"].isin(test_ids)].merge(
        test_ev[["event_id", "label"]].drop_duplicates(), on="event_id", how="left"
    )
    p25["in80"] = ((p25["y"] >= p25["lo80"]) & (p25["y"] <= p25["hi80"])).astype(float)
    p25["in95"] = ((p25["y"] >= p25["lo95"]) & (p25["y"] <= p25["hi95"])).astype(float)
    p25["abs_err"] = (p25["y"] - p25["yhat"]).abs()
    p25["diff"] = p25["y"] - p25["yhat"]
    p25["width95_rel"] = (p25["hi95"] - p25["lo95"]) / p25["yhat"].clip(lower=1.0)

    def _agg_cal(df_sub, scope_name):
        y_sum = df_sub["y"].sum()
        return {
            "scope": scope_name,
            "n_rows": int(len(df_sub)),
            "wape": round(df_sub["abs_err"].sum() / y_sum, 4) if y_sum > 0 else np.nan,
            "bias": round(df_sub["diff"].sum() / y_sum, 4) if y_sum > 0 else np.nan,
            "cover80": round(df_sub["in80"].mean(), 4),
            "cover95": round(df_sub["in95"].mean(), 4),
            "interval_width95": round(df_sub["width95_rel"].mean(), 4),
        }

    cal_rows = [
        _agg_cal(p25[p25["phase"] == "event"], "event (특보 중)"),
        _agg_cal(p25[p25["phase"] == "recovery"], "recovery (회복 구간)"),
        _agg_cal(p25, "all (전체 구간)"),
    ]
    for lbl, g in p25[p25["phase"] == "recovery"].groupby("label"):
        cal_rows.append(_agg_cal(g, f"recovery | {lbl}"))
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(res_dir / "calibration_test2025.csv", index=False, encoding="utf-8-sig")

    # 4b. 2025년 테스트 특보별 충격·회복 및 적중률 요약
    em25 = em[em["_eid"].isin(test_ids)].copy()
    if "label" not in em25.columns:
        em25 = em25.merge(
            test_ev[["event_id", "label"]].drop_duplicates(),
            left_on="_eid", right_on="event_id", how="left"
        )
    em25["origin_day"] = em25["_eid"].map(origin_map)

    rng = np.random.default_rng(42)
    sum_rows = []
    for lbl, g in em25.groupby("label"):
        days = g["origin_day"].dropna().unique()
        if len(days) > 1 and "cum_pct" in g.columns:
            day_groups = [grp["cum_pct"].values for _, grp in g.groupby("origin_day")]
            boot_means = [
                np.mean(np.concatenate([day_groups[i] for i in rng.integers(0, len(day_groups), size=len(day_groups))]))
                for _ in range(1000)
            ]
            ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
        else:
            ci_lo = ci_hi = g["cum_pct"].mean() if "cum_pct" in g.columns else np.nan

        p_ev = p25[(p25["label"] == lbl) & (p25["phase"] == "event")]
        p_rec = p25[(p25["label"] == lbl) & (p25["phase"] == "recovery")]
        rec_valid = g.loc[g["shock"] == 1, "rec_hours"].dropna() if {"shock", "rec_hours"}.issubset(g.columns) else pd.Series(dtype=float)
        cens = g.loc[g["shock"] == 1, "rec_censored"].mean() if {"shock", "rec_censored"}.issubset(g.columns) and (g["shock"] == 1).any() else np.nan

        sum_rows.append({
            "label": lbl,
            "n_station_events": int(g["_eid"].nunique()),
            "n_unique_origin_days": int(len(days)),
            "shock_rate": round(g["shock"].mean(), 3) if "shock" in g.columns else np.nan,
            "cum_pct_mean": round(g["cum_pct"].mean(), 3) if "cum_pct" in g.columns else np.nan,
            "cum_pct_ci_lo": round(ci_lo, 3),
            "cum_pct_ci_hi": round(ci_hi, 3),
            "daily_net_pct_mean": round(g["daily_net_pct"].mean(), 3) if "daily_net_pct" in g.columns else np.nan,
            "shift_ratio_median": round(g["shift_ratio"].median(), 3) if "shift_ratio" in g.columns else np.nan,
            "rec_hours_median": round(rec_valid.median(), 1) if len(rec_valid) > 0 else np.nan,
            "rec_censored_rate": round(cens, 3) if pd.notna(cens) else np.nan,
            "cover80_event": round(p_ev["in80"].mean(), 3),
            "cover95_event": round(p_ev["in95"].mean(), 3),
            "cover80_rec": round(p_rec["in80"].mean(), 3) if len(p_rec) > 0 else np.nan,
            "cover95_rec": round(p_rec["in95"].mean(), 3) if len(p_rec) > 0 else np.nan,
        })
    sum25_df = pd.DataFrame(sum_rows)
    sum25_df.to_csv(res_dir / "event_summary_test2025.csv", index=False, encoding="utf-8-sig")

    sum_path = res_dir / "summary.txt"
    base_text = sum_path.read_text(encoding="utf-8") if sum_path.exists() else ""
    marker = "\n================================================================================\n4. 2025년 테스트(Test)"
    if marker in base_text:
        base_text = base_text.split(marker)[0]

    extra = (
        f"{marker} 예측구간 적중률 및 충격·회복 요약\n\n"
        f"4a. 2025년 테스트 구간별 예측 정확도 및 구간 적중률 (Calibration)\n"
        f"{cal_df.to_string(index=False)}\n\n"
        f"4b. 2025년 테스트 이벤트 유형별 충격·회복 및 적중률 (include_test)\n"
        f"{sum25_df.to_string(index=False)}\n"
    )
    sum_path.write_text(base_text.rstrip() + "\n" + extra, encoding="utf-8")
