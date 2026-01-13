
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_classification_models(X, y):
    lr = LogisticRegression(max_iter=1000)
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    lr.fit(X, y)
    rf.fit(X, y)
    return lr, rf
