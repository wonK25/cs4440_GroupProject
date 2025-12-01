import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

def main():
    # ---------------------------------------------------------
    # 1. Load Data
    # ---------------------------------------------------------
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        data_dir = os.path.join(project_root, 'final_dataset')

        path_trends = os.path.join(data_dir, 'google_trends_long.csv')
        path_visitors = os.path.join(data_dir, 'nps_visitors.csv')
        path_weather = os.path.join(data_dir, 'weather_monthly.csv')

        print(f"Loading data from: {data_dir}")

        trends = pd.read_csv(path_trends)
        visitors = pd.read_csv(path_visitors)
        weather = pd.read_csv(path_weather)

    except FileNotFoundError:
        print(f"Error: Files not found in {data_dir}. Please check the folder structure.")
        return

    # ---------------------------------------------------------
    # 2. Data Preprocessing
    # ---------------------------------------------------------
    print("Preprocessing data...")

    trends['date'] = pd.to_datetime(trends['date'])
    visitors['date'] = pd.to_datetime(visitors['date'])
    weather['date'] = pd.to_datetime(weather['date'])

    # Merge datasets
    # Changed to 'left' merge to ensure we don't lose rows (parks/dates) 
    # just because weather or trends data is missing for that specific entry.
    df = pd.merge(visitors, weather, on=['park', 'date'], how='left')
    df = pd.merge(df, trends, on=['park', 'date'], how='left')
    
    # Handle missing values (NaNs) resulting from the left merge
    # Fill NaNs with the mean of each column to prevent errors during model training
    df = df.fillna(df.mean(numeric_only=True))
    
    # If there are still NaNs (e.g., if a whole column was empty), fill with 0
    df = df.fillna(0)
    # Feature Engineering
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month

    # One-Hot Encoding
    df_encoded = pd.get_dummies(df, columns=['park'], drop_first=True)

    # ---------------------------------------------------------
    # 3. Split Data (Time-Series Split)
    # ---------------------------------------------------------
    train_data = df_encoded[df_encoded['year'] < 2024]
    test_data = df_encoded[df_encoded['year'] == 2024]

    print(f"\nTraining Samples (2014-2023): {len(train_data)}")
    print(f"Testing Samples (2024): {len(test_data)}")

    target = 'visitors'
    features = [col for col in df_encoded.columns if col not in ['visitors', 'date', 'year']]

    X_train = train_data[features]
    y_train = train_data[target]

    X_test = test_data[features]
    y_test = test_data[target]

    # ---------------------------------------------------------
    # 4. Model Training
    # ---------------------------------------------------------
    # Initialize the Random Forest Regressor
    # n_jobs=-1 : Uses all available CPU cores to speed up training (Parallel processing)
    # verbose=2 : Prints log messages so you can see the training progress
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=2)

    # Fit the model to the training data
    model.fit(X_train, y_train)

    # ---------------------------------------------------------
    # 5. Prediction & Evaluation (Detailed by Park)
    # ---------------------------------------------------------
    predictions = model.predict(X_test)

    # Overall Performance
    rmse_total = np.sqrt(mean_squared_error(y_test, predictions))
    r2_total = r2_score(y_test, predictions)

    print("=" * 50)
    print(f"[Overall 2024 Forecast Performance]")
    print(f"Total RMSE: {rmse_total:.0f}")
    print(f"Total R2 Score: {r2_total:.2f}")
    print("=" * 50)

    # *** NEW: Calculate Performance Per Park ***
    print("\n[Performance by Park]")

    # Recover Park Names for Evaluation
    test_analysis = test_data.copy()
    test_analysis['Predicted'] = predictions
    test_analysis['Actual'] = y_test
    # We need to map back the park names from the original dataframe
    # Using the index to match rows
    test_analysis['park_name'] = df.loc[test_analysis.index, 'park']

    park_list = test_analysis['park_name'].unique()

    for park in park_list:
        park_data = test_analysis[test_analysis['park_name'] == park]

        rmse_park = np.sqrt(mean_squared_error(park_data['Actual'], park_data['Predicted']))
        r2_park = r2_score(park_data['Actual'], park_data['Predicted'])

        print(f" - {park:15s} | RMSE: {rmse_park:6.0f} | R2: {r2_park:.2f}")

    # Feature Importance
    feature_importance = pd.DataFrame({
        'Feature': features,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    print("\n[Top 5 Most Influential Features]")
    print(feature_importance.head(5))

    # ---------------------------------------------------------
    # 6. Visualization
    # ---------------------------------------------------------
    plt.figure(figsize=(14, 8))

    for park in park_list:
        subset = test_analysis[test_analysis['park_name'] == park].sort_values('date')
        # Retrieve date from original df
        dates = df.loc[subset.index, 'date']

        plt.plot(dates, subset['Actual'], label=f'{park} (Actual)', linestyle='-', marker='o', alpha=0.7)
        plt.plot(dates, subset['Predicted'], label=f'{park} (Predicted)', linestyle='--', marker='x')

    plt.title('2024 Visitor Forecast by Park: Actual vs Predicted')
    plt.xlabel('Date')
    plt.ylabel('Number of Visitors')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(project_root, '2024_forecast_result_by_park.png')
    plt.savefig(save_path)
    print(f"\nResult plot saved as '{save_path}'")
    plt.show()

if __name__ == "__main__":
    main()