import pandas as pd
import requests
from urllib.parse import urlparse

# === Step 1: Load Dataset ===
df = pd.read_csv("/Users/aditi/Desktop/265 project/Raw_data/postings_5000.csv")  # Make sure this file is in the same folder
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# === Step 2: Define Ghost Job Detection Function ===
def is_valid_application_url(row):
    url = row['application_url']
    company = row['company_name']

    if pd.isna(url):
        return 0  # Ghost job if URL is missing
    
    try:
        response = requests.head(url, timeout=5, allow_redirects=True)
        if response.status_code != 200:
            return 0  # Ghost job if URL is broken

        parsed_url = urlparse(url)
        domain = parsed_url.netloc.lower()
        company_key = company.lower().split()[0]

        return int(company_key in domain)  # 1 = legit, 0 = ghost
    except:
        return 0  # Ghost job if any error occurs

# === Step 3: Apply to Dataset ===
df['is_ghost_job'] = df.apply(is_valid_application_url, axis=1)

# === Step 4: Save Output ===
df.to_csv("postings_labeled_with_ghosts.csv", index=False)
print("✅ Saved labeled dataset as: postings_labeled_with_ghosts.csv")
