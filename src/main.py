import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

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

    # Standardize Park Names (Remove spaces to match visitors data)
    weather['park'] = weather['park'].str.replace(' ', '')
    trends['park'] = trends['park'].str.replace(' ', '')

    trends['date'] = pd.to_datetime(trends['date'])
    visitors['date'] = pd.to_datetime(visitors['date'])
    weather['date'] = pd.to_datetime(weather['date'])

    # Merge datasets
    df = pd.merge(visitors, weather, on=['park', 'date'], how='inner')
    df = pd.merge(df, trends, on=['park', 'date'], how='inner')
    
    # Handle missing values
    df = df.fillna(df.mean(numeric_only=True))
    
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

    # Min-Max Normalization
    print("Applying Min-Max Normalization...")
    scaler = MinMaxScaler()

    X_train = train_data[features]
    X_train_scaled = scaler.fit_transform(X_train)
    
    X_test = test_data[features]
    X_test_scaled = scaler.transform(X_test)

    y_train = train_data[target]
    y_test = test_data[target]

    # ---------------------------------------------------------
    # 4. Model Training
    # ---------------------------------------------------------
    # Initialize Random Forest Regressor
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=2)

    # Train with scaled data
    model.fit(X_train_scaled, y_train)

    # ---------------------------------------------------------
    # 5. Prediction & Evaluation
    # ---------------------------------------------------------
    # Predict with scaled data
    predictions = model.predict(X_test_scaled)

    # Overall Performance
    rmse_total = np.sqrt(mean_squared_error(y_test, predictions))
    r2_total = r2_score(y_test, predictions)

    print("=" * 50)
    print(f"[Overall 2024 Forecast Performance]")
    print(f"Total RMSE: {rmse_total:.0f}")
    print(f"Total R2 Score: {r2_total:.2f}")
    print("=" * 50)

    # Performance Per Park
    print("\n[Performance by Park]")

    test_analysis = test_data.copy()
    test_analysis['Predicted'] = predictions
    test_analysis['Actual'] = y_test
    # Recover Park Names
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

    
    # This ensures consistent colors (Blue, Orange, Green, Red, Purple...)
    colors = plt.cm.tab10.colors

    for i, park in enumerate(park_list):
        subset = test_analysis[test_analysis['park_name'] == park].sort_values('date')
        dates = df.loc[subset.index, 'date']

        # Cycle through standard colors using modulo operator
        color = colors[i % len(colors)]

        plt.plot(dates, subset['Actual'], label=f'{park} (Actual)', 
                 color=color, linestyle='-', marker='o', alpha=0.6)
        plt.plot(dates, subset['Predicted'], label=f'{park} (Predicted)', 
                 color=color, linestyle='--', marker='x')

    plt.title('2024 Visitor Forecast by Park: Actual vs Predicted')
    plt.xlabel('Date')
    plt.ylabel('Number of Visitors')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(project_root, '2024_forecast_result_by_park.png')
    plt.savefig(save_path)
    print(f"\nResult plot saved as '{save_path}'")
    plt.show()

if __name__ == "__main__":
    main()
