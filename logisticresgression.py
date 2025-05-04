import pandas as pd
from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

# Step 1: Load Data
df = pd.read_csv("/Users/aditi/Desktop/265 project/Raw_data/postings_5000_clean.csv")

# Step 2: Feature Engineering
df['missing_url'] = df['application_url'].isna().astype(int)
df['desc_length'] = df['description'].fillna('').apply(len)

# Step 3: Create the Label
def is_ghost_job(row):
    if pd.isna(row['application_url']):
        return 1
    try:
        domain = urlparse(row['application_url']).netloc.lower()
        company_key = row['company_name'].lower().split()[0]
        return int(company_key not in domain)
    except:
        return 1

df['is_ghost_job'] = df.apply(is_ghost_job, axis=1)

# Step 4: Prepare Data
numeric_features = df[['missing_url', 'desc_length']].values
y = df['is_ghost_job']

# Step 5: TF-IDF (Unigrams + Bigrams, 500 features)
tfidf = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
desc_tfidf = tfidf.fit_transform(df['description'])

# Step 6: Combine All Features
X = hstack([numeric_features, desc_tfidf])

# Step 7: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 8: Train Logistic Regression with Balanced Class Weights
model = LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)

# Step 9: Evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))