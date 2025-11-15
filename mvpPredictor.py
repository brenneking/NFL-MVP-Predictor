import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, make_scorer, f1_score
from sklearn.linear_model import LogisticRegression
import numpy as np
from imblearn.over_sampling import SMOTE

MVP_THRESHOLD = 0.7

def _clip_numeric_columns(df, min_val=-1e9, max_val=1e9):
    """Private helper function to clip numeric columns."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].clip(min_val, max_val)
    return df

def train_model():
    """Train the MVP prediction model and return the trained model and scaler."""
    df = pd.read_csv("player_data_with_mvp_2000-2023.csv")
    df.fillna(0, inplace=True)

    df = _clip_numeric_columns(df)

    X = df.drop(columns=["is_mvp", "player_id", "season_type", "season"])
    y = df["is_mvp"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=17)

    # Need to normalize the data so that outliers don't skew the model
    scaler = StandardScaler()
    # fit will compute the mean and std of X_train which is stored for all future transformations
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Since most seasons have only 1 MVP, the dataset is highly imbalanced.
    # We will use SMOTE to oversample the minority class in the training set.
    # This creates synthetic rows of the minority class.
    smote = SMOTE(random_state=17)
    smote.fit_resample(X_train, y_train)

    model = LogisticRegression(random_state=17)
    params = {
        'class_weight': [None, 'balanced', {0:1,1:3}, {0: 1, 1: 100}, {0: 1, 1: 50}]
    }
    # A way to find the best params for the model
    grid = GridSearchCV(
        estimator=model,
        param_grid=params,
        scoring=make_scorer(f1_score, pos_label=1),
        cv=5
    )
    grid.fit(X_train, y_train)

    model = grid.best_estimator_

    return model, scaler, X_test, y_test

def test_model(model, X_test, y_test):
    """Evaluate model on test data and print statistics."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred_custom = (y_proba >= MVP_THRESHOLD).astype(int)
    print(f"Custom threshold={MVP_THRESHOLD}")
    print(classification_report(y_test, y_pred_custom))

def predict_2024(scaler, model):
    df_2024.fillna(0, inplace=True)

    df_2024 = _clip_numeric_columns(df_2024)

    X_2024 = df_2024.drop(columns=["player_id", "season_type", "season"])

    X_data_2024 = scaler.transform(X_2024)

    y_proba_2024 = model.predict_proba(X_data_2024)[:, 1]

    y_pred_custom = (y_proba_2024 >= MVP_THRESHOLD).astype(int)

    df_2024['is_mvp'] = y_pred_custom
    df_2024['mvp_probability'] = y_proba_2024

    df_2024.to_csv('mvp_pred_2024.csv', index=False)

    df_2024_sorted = df_2024.sort_values(by="mvp_probability", ascending=False)

    top_5 = df_2024_sorted.head(5)
    print("\n2024 MVP Predictions:")
    print(top_5[["player_id", "mvp_probability"]])

model, scaler, X_test, y_test = train_model()
test_model(model, X_test, y_test)
predict_2024(scaler, model)