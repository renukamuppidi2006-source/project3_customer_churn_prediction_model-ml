from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

NUM = ["billing_amount","last_payment_days_ago","tenure_months","monthly_usage_hours",
       "active_days","login_count","avg_session_min","device_count","add_on_count",
       "support_tickets","sla_breaches","promotions_redeemed","email_opens",
       "email_clicks","last_campaign_days_ago","nps_score",
       "engagement_rate","usage_per_login","support_intensity","email_ctr","price_to_tenure"]

CAT = ["plan_tier","region","is_autopay","is_discounted","has_family_bundle"]

num = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler())
])

cat = Pipeline([
    ("imp", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

pre = ColumnTransformer([
    ("num", num, NUM), 
    ("cat", cat, CAT)
])
