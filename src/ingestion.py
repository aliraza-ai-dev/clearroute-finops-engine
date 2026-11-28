#yeh src folder mai yeh aik file banay ga 
import numpy as np
import pandas as pd


def load_and_enrich_logs(filepath: str = "data/processed/payment_logs.parquet") -> pd.DataFrame: # we simply make 
    #a reusable function for loading logs and simply provide a parquet file and function returns a data frame
    """
    Load payment logs from Parquet, validate schema, and compute
    settled vs. lost revenue columns.
    """
    df = pd.read_parquet(filepath) # simply read  parquet data file

    required_cols = { #we created a required column on which we will work 
        "tx_id", "timestamp", "day", "gateway", "card_network",
        "currency", "is_cross_border", "amount_usd", "is_approved", "processing_fee_usd"
    }
    missing = required_cols - set(df.columns) # then check that if all columns are available aor nor 
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}") # if missing then it will show this message

    # Vectorized revenue split: settled revenue vs. failed authorization loss
    #we use a where clause like if in excel that if that transcation approve then amount in $ return else 0 
    df["approved_volume_usd"] = np.where(df["is_approved"] == 1, df["amount_usd"], 0.0) 
    #same again check for declined volume usd 
    df["declined_volume_usd"] = np.where(df["is_approved"] == 0, df["amount_usd"], 0.0)
    return df # this functioon simply returned us a dataframe of  our required columns  so we can use it again


def compute_gateway_scorecard(df: pd.DataFrame) -> pd.DataFrame: # we created a function for report card of every gateway
    """
    Compute executive KPI scorecard by Payment Gateway including
    Approval Rate (%) and Effective Fee Rate in Basis Points (bps).
    """
    summary = (
        df.groupby("gateway", as_index=False)
        .agg(
            total_tx=("tx_id", "count"),
            approved_tx=("is_approved", "sum"),
            total_volume_usd=("amount_usd", "sum"),
            approved_volume_usd=("approved_volume_usd", "sum"),
            declined_volume_usd=("declined_volume_usd", "sum"),
            total_fees_usd=("processing_fee_usd", "sum"),
        )
    )

    summary["approval_rate_pct"] = (summary["approved_tx"] / summary["total_tx"] * 100).round(2)
    summary["effective_fee_bps"] = (
        (summary["total_fees_usd"] / summary["approved_volume_usd"]) * 10_000
    ).round(1)

    return summary.sort_values("total_volume_usd", ascending=False).reset_index(drop=True)


def compute_corridor_matrix(df: pd.DataFrame) -> pd.DataFrame: # to calculate crossborder transcations
    """
    Break down Approval Rate (%) and Effective Fee (bps) across
    Gateway x Corridor (Domestic USD vs. Cross-Border FX).
    """
    corridor = (
        df.groupby(["gateway", "is_cross_border"], as_index=False)
        .agg(
            tx_count=("tx_id", "count"),
            approval_rate=("is_approved", "mean"),
            approved_vol_usd=("approved_volume_usd", "sum"),
            declined_vol_usd=("declined_volume_usd", "sum"),
            total_fees_usd=("processing_fee_usd", "sum"),
        )
    )
    corridor["corridor_type"] = np.where(corridor["is_cross_border"] == 1, "Cross-Border", "Domestic")
    corridor["approval_rate_pct"] = (corridor["approval_rate"] * 100).round(2)
    corridor["effective_fee_bps"] = (
        (corridor["total_fees_usd"] / corridor["approved_vol_usd"]) * 10_000
    ).round(1)

    return corridor[
        ["gateway", "corridor_type", "tx_count", "approval_rate_pct", "effective_fee_bps", "declined_vol_usd"]
    ].sort_values(["corridor_type", "effective_fee_bps"]).reset_index(drop=True)
