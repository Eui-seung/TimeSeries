from pathlib import Path
import inspect
import json
import time
import sys
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tide_counterfactual as tc

ROOT = Path(__file__).resolve().parents[1]
NB = tc.NB


def get_lgbm_paths():
    p = dict(
        tide_cache=ROOT / "data" / "interim" / "tide",
        tide_res=ROOT / "results" / "tide",
        res=ROOT / "results" / "lgbm",
        fig=ROOT / "figures" / "lgbm",
        cache=ROOT / "data" / "interim" / "lgbm",
    )
    for v in p.values():
        v.mkdir(parents=True, exist_ok=True)
    return p


def add_leakage_free_lags(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = panel.sort_values(["station", "ds"]).reset_index(drop=True)
    df["y_clean"] = np.where(df["available_mask"] == 1, df["y"], np.nan)

    lag_steps = [14 * NB, 21 * NB, 28 * NB]
    lag_cols = []
    g = df.groupby("station")["y_clean"]
    for step in lag_steps:
        col = f"lag_{step}"
        df[col] = g.shift(step).astype(np.float32)
        lag_cols.append(col)

    df["lag_mean_2_4w"] = df[lag_cols].mean(axis=1).astype(np.float32)
    df["lag_std_2_4w"] = df[lag_cols].std(axis=1).astype(np.float32)
    lag_cols += ["lag_mean_2_4w", "lag_std_2_4w"]

    for c in ["station", "group", "type_kr"]:
        df[c] = df[c].astype("category")
    return df, lag_cols


def train_quantile_models(df: pd.DataFrame, feature_cols: list[str], cfg: dict):
    train_mask = (df["date"] <= pd.Timestamp(cfg["train_end"])) & (df["available_mask"] == 1)
    valid_mask = (
        (df["date"] >= pd.Timestamp(cfg["valid_start"]))
        & (df["date"] <= pd.Timestamp(cfg["valid_end"]))
        & (df["available_mask"] == 1)
    )

    X_tr, y_tr = df.loc[train_mask, feature_cols], df.loc[train_mask, "y"]
    X_va, y_va = df.loc[valid_mask, feature_cols], df.loc[valid_mask, "y"]
    print(f"학습 시작 -> Train: {len(X_tr):,}행 | Valid: {len(X_va):,}행", flush=True)

    quantiles = {"lo95": 0.025, "lo80": 0.10, "yhat": 0.50, "hi80": 0.90, "hi95": 0.975}
    models = {}
    for name, alpha in quantiles.items():
        t0 = time.time()
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=1500,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        models[name] = model
        print(f"  [{name} (q={alpha})] 완료 (best_iter={model.best_iteration_}, {time.time()-t0:.1f}초)", flush=True)
    return models


def predict_lgbm_windows(models: dict, windows: pd.DataFrame, df: pd.DataFrame,
                         feature_cols: list[str], cfg: dict, T: int, kind: str) -> pd.DataFrame:
    H = tc.horizon(cfg)
    stations = sorted(df["station"].cat.categories)
    sidx = {s: i for i, s in enumerate(stations)}

    idx_list, meta_rows = [], []
    for r in windows.itertuples():
        base = sidx[r.station] * T
        end_ds = min(T, r.origin_ds + H)
        length = end_ds - r.origin_ds
        idx_list.append(base + np.arange(r.origin_ds, end_ds))
        meta_rows.append(pd.DataFrame({
            "unique_id": r.key,
            "wid": r.wid,
            "station": r.station,
            "origin_ds": r.origin_ds,
            "L": r.event_steps_used,
            "step": np.arange(length),
        }))

    all_idx = np.concatenate(idx_list)
    pred = pd.concat(meta_rows, ignore_index=True)
    if "C" in windows.columns:
        pred = pred.merge(windows[["wid", "C"]], on="wid", how="left")
    elif kind == "placebo":
        pred["C"] = pred["L"]

    pred["ds"] = df["ds"].values[all_idx]
    pred["date"] = df["date"].values[all_idx]
    pred["time_bin"] = df["time_bin"].values[all_idx]
    pred["y"] = df["total"].values[all_idx].astype(float)
    pred["phase"] = np.where(pred["step"] < pred["L"], "event", "recovery")
    pred["kind"] = kind

    X_pred = df.iloc[all_idx][feature_cols]
    for name, model in models.items():
        pred[name] = np.expm1(model.predict(X_pred))

    q_arr = np.sort(pred[["lo95", "lo80", "yhat", "hi80", "hi95"]].values, axis=1)
    pred[["lo95", "lo80", "yhat", "hi80", "hi95"]] = q_arr
    pred["median_seed_sd"] = 0.0
    return pred


def main(use_test: bool = False):
    P = get_lgbm_paths()
    cfg = dict(tc.DEFAULT_CFG)
    meta = json.loads((P["tide_cache"] / "meta.json").read_text(encoding="utf-8"))
    panel = pd.read_parquet(P["tide_cache"] / "panel.parquet")

    df, lag_cols = add_leakage_free_lags(panel)
    feature_cols = ["station", "group", "type_kr"] + meta["futr_exog"] + lag_cols

    ckpt_path = P["cache"] / "lgbm_models.pkl"
    if ckpt_path.exists():
        models = joblib.load(ckpt_path)
        print("저장된 모델 체크포인트 로드 완료", flush=True)
    else:
        models = train_quantile_models(df, feature_cols, cfg)
        joblib.dump(models, ckpt_path)

    ev = pd.read_csv(P["tide_res"] / "event_list_used.csv")
    ev.to_csv(P["res"] / "event_list_used.csv", index=False, encoding="utf-8-sig")
    sel = ev["include_main"] | (ev["include_test"] & use_test)
    evw = ev[sel].copy().rename(columns={"event_id": "wid"})
    evw["key"] = "E" + evw["wid"].astype(str)

    pe = predict_lgbm_windows(models, evw, df, feature_cols, cfg, meta["T"], "event")
    pe.to_parquet(P["cache"] / "pred_events.parquet", index=False)

    shared_cols = ["station", "wid", "date", "time_bin", "step", "phase", "y", "yhat", "lo80", "hi80", "lo95", "hi95"]
    pe[shared_cols].rename(columns={"wid": "event_id"}).to_csv(
        P["res"] / "lgbm_event_predictions.csv.gz", index=False, encoding="utf-8-sig"
    )

    if (P["res"] / "placebo_list.csv").exists():
        pl = pd.read_csv(P["res"] / "placebo_list.csv")
    elif (P["tide_res"] / "placebo_list.csv").exists():
        pl = pd.read_csv(P["tide_res"] / "placebo_list.csv")
    else:
        sig = inspect.signature(tc.make_placebo)
        avail = {"panel": panel, "ev": ev, "events": ev, "cfg": cfg, "meta": meta, "rng": np.random.default_rng(2024)}
        pl = tc.make_placebo(**{k: avail[k] for k in sig.parameters if k in avail})
    pl.to_csv(P["res"] / "placebo_list.csv", index=False, encoding="utf-8-sig")
    plw = pl.copy().rename(columns={"placebo_id": "wid"})
    plw["key"] = "P" + plw["wid"].astype(str)

    pp = predict_lgbm_windows(models, plw, df, feature_cols, cfg, meta["T"], "placebo")
    pp.to_parquet(P["cache"] / "pred_placebo.parquet", index=False)

    tc.stage_evaluate(cfg, P)
    from summarize_test2025 import append_test2025_summary; append_test2025_summary(P)
    pd.DataFrame(columns=["seed", "step", "kind", "loss"]).to_csv(P["res"] / "training_curves.csv", index=False)
    tc.stage_plot(cfg, P)


if __name__ == "__main__":
    main(use_test=True)
