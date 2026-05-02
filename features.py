import numpy as np
import pandas as pd

def add_features(df):
    """
    Adds engineered features like engagement rate, intensity and price ratios.
    """
    df = df.copy()
    df["engagement_rate"] = (df["active_days"] / 30.0).clip(0,1)
    df["usage_per_login"] = (df["monthly_usage_hours"] / (df["login_count"]+1e-3))
    df["support_intensity"] = df["support_tickets"] + 3*df["sla_breaches"]
    df["email_ctr"] = (df["email_clicks"] / (df["email_opens"]+1e-3))
    df["price_to_tenure"] = df["billing_amount"] / (df["tenure_months"]+1e-3)
    return df
