import pandas as pd
import numpy as np
import uuid
import datetime

def generate_synthetic_churn_data(num_customers=5000):
    np.random.seed(42)
    
    data = []
    tiers = ["Basic", "Pro", "Enterprise"]
    regions = ["NA", "EU", "APAC"]
    
    for _ in range(num_customers):
        customer_id = str(uuid.uuid4())
        cycle_start = datetime.date(2025, 1, 1)
        cycle_end = datetime.date(2025, 1, 31)
        
        tier = np.random.choice(tiers, p=[0.5, 0.4, 0.1])
        region = np.random.choice(regions)
        
        # Base stats
        tenure_months = np.random.randint(1, 48)
        billing_amount = {"Basic": 10.0, "Pro": 30.0, "Enterprise": 100.0}[tier]
        
        # Engagement
        active_days = np.random.randint(0, 31)
        login_count = active_days * np.random.randint(1, 4) if active_days > 0 else 0
        monthly_usage_hours = login_count * np.random.uniform(0.5, 2.0)
        avg_session_min = np.random.uniform(5.0, 60.0) if login_count > 0 else 0
        
        # Payment & Settings
        last_payment_days_ago = np.random.randint(1, 40)
        is_autopay = np.random.choice([True, False], p=[0.7, 0.3])
        is_discounted = np.random.choice([True, False], p=[0.2, 0.8])
        has_family_bundle = np.random.choice([True, False], p=[0.15, 0.85])
        
        # Issues
        support_tickets = np.random.poisson(0.5)
        sla_breaches = np.random.poisson(0.1) if support_tickets > 0 else 0
        
        # CRM
        email_opens = np.random.randint(0, 10)
        email_clicks = np.random.randint(0, email_opens + 1)
        last_campaign_days_ago = np.random.randint(1, 60)
        promotions_redeemed = np.random.randint(0, 3)
        nps_score = np.random.randint(1, 11) if np.random.random() > 0.5 else np.nan
        
        # Target Generation (Churn Logic)
        churn_prob = 0.05  # Base churn
        
        if not is_autopay: churn_prob += 0.1
        if active_days < 5: churn_prob += 0.2
        if support_tickets > 2: churn_prob += 0.15
        if sla_breaches > 0: churn_prob += 0.2
        if not np.isnan(nps_score) and nps_score <= 6: churn_prob += 0.1
        if tier == "Enterprise": churn_prob -= 0.1
        if tenure_months > 24: churn_prob -= 0.1
        
        churn_prob = max(0, min(1, churn_prob))
        churned_next_cycle = int(np.random.random() < churn_prob)
        
        device_count = np.random.randint(1, 5)
        add_on_count = np.random.randint(0, 4)
        
        data.append({
            "customer_id": customer_id,
            "cycle_start": cycle_start.isoformat(),
            "cycle_end": cycle_end.isoformat(),
            "billing_amount": billing_amount,
            "last_payment_days_ago": last_payment_days_ago,
            "plan_tier": tier,
            "tenure_months": tenure_months,
            "monthly_usage_hours": monthly_usage_hours,
            "active_days": active_days,
            "login_count": login_count,
            "avg_session_min": avg_session_min,
            "device_count": device_count,
            "add_on_count": add_on_count,
            "support_tickets": support_tickets,
            "sla_breaches": sla_breaches,
            "promotions_redeemed": promotions_redeemed,
            "email_opens": email_opens,
            "email_clicks": email_clicks,
            "last_campaign_days_ago": last_campaign_days_ago,
            "nps_score": nps_score,
            "region": region,
            "is_autopay": is_autopay,
            "is_discounted": is_discounted,
            "has_family_bundle": has_family_bundle,
            "churned_next_cycle": churned_next_cycle
        })
        
    df = pd.DataFrame(data)
    df.to_csv("data/churn_frame.csv", index=False)
    print(f"Generated {num_customers} synthetic records. Saved to data/churn_frame.csv")

if __name__ == "__main__":
    generate_synthetic_churn_data()
