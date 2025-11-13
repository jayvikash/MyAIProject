import os
import pandas as pd
from faker import Faker
import random

fake = Faker()

SERVICES = ["Customer-Service", "Product-Service", "Order-Service"]
CROSS_INCIDENTS = 10

def generate_incident(service):
    issue = fake.sentence(nb_words=10)
    impact = random.choice(["High", "Medium", "Low"])
    status = random.choice(["Open", "Resolved", "Investigating"])
    return {
        "service": service,
        "incident": issue,
        "impact": impact,
        "status": status
    }

def generate_synthetic_data():
    all_data = []
    for service in SERVICES:
        for _ in range(50):
            all_data.append(generate_incident(service))
    for _ in range(CROSS_INCIDENTS):
        all_data.append(generate_incident("Multi-Service"))
    df = pd.DataFrame(all_data)
    os.makedirs("data/incidents", exist_ok=True)
    df.to_csv("data/incidents/incidents.csv", index=False)
    return df

if __name__ == "__main__":
    df = generate_synthetic_data()
    print("✅ Generated synthetic incident dataset!")
