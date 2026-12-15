import pandas as pd
import numpy as np

def create_features(df):
    df = df.copy()
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1,12,24,48,np.inf],
        labels=[
            "New",
            "Developing",
            "Established",
            "Long-term"
        ]
    )

    service_columns = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    df["TotalServices"] = (
        df[service_columns] == "Yes"
    ).sum(axis=1)

    df["AverageMonthlyCharge"] = (
        df["TotalCharges"] / 
        df["tenure"].replace(0,np.nan)
    ).fillna(df["MonthlyCharges"])

    df["ChargeDifference"] = (
        df["MonthlyCharges"] -
        df["AverageMonthlyCharge"]
    )

    return df