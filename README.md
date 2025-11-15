# NFL MVP Predictor

A machine learning project that predicts NFL MVP candidates based on player statistics.

## Overview

This project demonstrates fundamental machine learning principles through the development of a binary classification model that predicts whether a player will win the NFL MVP award. The model is trained on historical player performance data (2000-2023) and generates predictions for the current season.

## Key Learning Outcomes

This project was built to understand and implement core machine learning concepts:

### Data Preprocessing & Scaling
- **StandardScaler**: Normalizing features to have mean=0 and standard deviation=1
- **Numeric Clipping**: Handling outliers by bounding values within a reasonable range
- **Feature Engineering**: Selecting relevant features and dropping non-predictive columns

### Handling Imbalanced Data
- **SMOTE (Synthetic Minority Over-Sampling Technique)**: Creating synthetic MVP samples to balance the highly imbalanced dataset
- Understanding the problem: Most seasons have only 1 MVP winner while thousands of players don't win
- Why synthetic samples are better than duplication for preventing overfitting

### Model Training & Tuning
- **GridSearchCV**: Automated hyperparameter optimization
- **Cross-Validation**: Evaluating model performance with K-fold validation
- **Class Weights**: Penalizing mistakes on minority class (MVP) predictions differently
- **Logistic Regression**: Binary classification model

### Evaluation Metrics
- **F1 Score**: Balanced metric for imbalanced datasets
- **Classification Report**: Precision, Recall, and F1-Score analysis
- Understanding why accuracy is misleading with imbalanced data

## Dataset

The training dataset (`player_data_with_mvp_2000-2023.csv`) contains NFL player statistics from 2000 to 2023 with the following important notes:

### Data Sources
- **Player Statistics**: Retrieved using the `nfl_data_py` library, which provides comprehensive NFL player performance data
- **MVP Labels**: The `is_mvp` column was **manually altered** to indicate who won the MVP award each year

**⚠️ Data Labeling**: This means:
- Player statistics were sourced from `nfl_data_py` (a comprehensive NFL data library)
- The MVP awards were manually verified/adjusted based on historical records
- Each row represents a player-season combination
- Only one player per season has `is_mvp=1` (the actual MVP winner)
- All other players have `is_mvp=0`

The prediction dataset (`new_player_data_2024.csv`) contains current season player statistics (also from `nfl_data_py`) without MVP labels, which the model predicts.

## Project Structure

```
mvpPredictor.py           # Main model training and prediction script
player_data_with_mvp_2000-2023.csv    # Historical training data
new_player_data_2024.csv             # Current season data for predictions
mvp_pred_2024.csv                    # Generated predictions output
.gitignore                           # Excludes CSV files from version control
```

## Usage

Run the main script to train the model and generate 2024 MVP predictions:

```bash
python mvpPredictor.py
```

This will:
1. **Train** the model on historical data (2000-2023)
2. **Test** the model on held-out test data and print performance metrics
3. **Predict** MVP candidates for 2024 and save results to `mvp_pred_2024.csv`

## Configuration

Key parameters can be adjusted at the top of the script:

```python
MVP_THRESHOLD = 0.7  # Probability threshold for MVP prediction (0-1)
```

Lower threshold = more aggressive predictions
Higher threshold = more conservative predictions

## Model Performance

The model is evaluated using:
- **Precision**: Of the players predicted as MVP, how many actually were?
- **Recall**: Of all actual MVPs, how many did the model identify?
- **F1-Score**: Harmonic mean balancing precision and recall

Performance metrics are printed when the script runs.

## Future Improvements

- Experiment with different models (Random Forest, Gradient Boosting)
- Explore additional features or feature engineering
- Tune the MVP_THRESHOLD based on desired precision/recall tradeoff
- Implement cross-validation for more robust evaluation
- Store trained model/scaler for production predictions without retraining

## Technical Stack

- **pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning models and preprocessing
- **imbalanced-learn**: SMOTE for handling imbalanced data
- **nfl_data_py**: Fetching NFL player information (for name mapping)
- **numpy**: Numerical computations

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
