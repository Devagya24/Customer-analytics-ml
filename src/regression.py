
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def train_regression_models(X, y):
    lr = LinearRegression()
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    lr.fit(X, y)
    rf.fit(X, y)
    return lr, rf
