import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

def generate_weather_data(city_name, start_year, end_year):
    """
    Simulates fetching historical daily weather data for a city.
    For a real project, this would be replaced with API calls or
    loading a pre-existing dataset.

    Args:
        city_name (str): The name of the city.
        start_year (int): The starting year for data.
        end_year (int): The ending year for data.

    Returns:
        pd.DataFrame: A DataFrame with simulated daily weather data.
    """
    print(f"Simulating weather data generation for {city_name} from {start_year} to {end_year}...")
    
    all_weather_data = []
    current_date = datetime(start_year, 1, 1)
    end_date = datetime(end_year + 1, 1, 1)

    while current_date < end_date:
        # Simulate realistic weather patterns for Delhi
        month = current_date.month
        
        # Base temperature varies with month (e.g., hot summers, cool winters)
        base_temp = 25
        if 4 <= month <= 6: # Hot season
            base_temp = 35 + np.random.normal(0, 3)
        elif 7 <= month <= 9: # Monsoon season, hot and humid
            base_temp = 30 + np.random.normal(0, 2)
        elif 10 <= month <= 11: # Post-monsoon, pleasant
            base_temp = 25 + np.random.normal(0, 2)
        elif month == 12 or month == 1: # Cold season
            base_temp = 15 + np.random.normal(0, 3)
        
        # Simulate rainfall (high in monsoon months)
        rainfall = 0
        if 7 <= month <= 9 and np.random.rand() > 0.6:
            rainfall = np.random.rand() * 50

        # Simulate wind speed
        wind_speed = 5 + np.random.rand() * 5

        # Simulate humidity (high in monsoon)
        humidity = 50
        if 7 <= month <= 9:
            humidity = 75 + np.random.normal(0, 10)

        daily_data = {
            'Date': current_date,
            'Temperature_C': round(base_temp + np.random.randn() * 2, 2),
            'Humidity_percent': round(humidity, 2),
            'Wind_Speed_kmh': round(wind_speed * 3.6, 2),
            'Rainfall_mm': round(rainfall, 2),
            'City': city_name
        }
        all_weather_data.append(daily_data)
        current_date += timedelta(days=1)
    
    print("Data generation complete.")
    return pd.DataFrame(all_weather_data)

def clean_and_aggregate_data(df):
    """
    Cleans the raw DataFrame and aggregates it into monthly and yearly summaries.

    Args:
        df (pd.DataFrame): The raw DataFrame.

    Returns:
        tuple: A tuple containing the cleaned DataFrame and the aggregated DataFrames.
    """
    # Step 1: Data Cleaning and Preprocessing
    print("\n--- Phase 2: Data Cleaning & Preprocessing ---")
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)

    # Handle missing values (simulated data has none, but good practice)
    if df.isnull().any().any():
        print("Missing values detected. Using forward fill and interpolation...")
        df.fillna(method='ffill', inplace=True)
        df.interpolate(method='time', inplace=True)
    else:
        print("No missing values to handle.")

    # Create time-based features
    df['Year'] = df.index.year
    df['Month'] = df.index.month
    df['Day'] = df.index.day
    df['MonthName'] = df.index.strftime('%b')

    # Step 2: Data Aggregation
    print("\n--- Phase 3: Data Aggregation ---")
    
    # Yearly Averages (for temperature) and Sums (for rainfall)
    yearly_avg = df.groupby('Year').agg(
        Avg_Temperature_C=('Temperature_C', 'mean'),
        Total_Rainfall_mm=('Rainfall_mm', 'sum')
    ).reset_index()
    print("Yearly Averages and Totals:\n", yearly_avg.head())

    # Monthly Averages for heatmap
    monthly_avg = df.groupby(['Year', 'Month']).agg(
        Avg_Temperature_C=('Temperature_C', 'mean'),
        Total_Rainfall_mm=('Rainfall_mm', 'sum')
    ).reset_index()
    
    return df, yearly_avg, monthly_avg

def analyze_and_visualize(df, yearly_avg, monthly_avg):
    """
    Analyzes data, detects anomalies, and generates visualizations.

    Args:
        df (pd.DataFrame): The daily data DataFrame.
        yearly_avg (pd.DataFrame): The yearly aggregated data.
        monthly_avg (pd.DataFrame): The monthly aggregated data.
    """
    print("\n--- Phase 4: Time Series & Anomaly Analysis ---")
    
    # Anomaly Detection for Temperature
    # Calculate Z-score for temperature based on the entire dataset's mean and std
    df['Temp_Zscore'] = (df['Temperature_C'] - df['Temperature_C'].mean()) / df['Temperature_C'].std()
    # Define an anomaly as a data point with a Z-score greater than 2.5
    anomalies = df[np.abs(df['Temp_Zscore']) > 2.5]
    
    print(f"Detected {len(anomalies)} temperature anomalies.")
    if not anomalies.empty:
        print("Sample of extreme temperature events:")
        print(anomalies[['Temperature_C', 'Rainfall_mm']].sort_values(by='Temperature_C', ascending=False).head())

    print("\n--- Phase 5: Visualization ---")

    # 1. Line Chart for Temperature Trends
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=yearly_avg, x='Year', y='Avg_Temperature_C', marker='o', color='teal', linewidth=2)
    plt.title(f'Annual Average Temperature Trend in {df["City"].iloc[0]} (2010-2023)')
    plt.xlabel('Year')
    plt.ylabel('Average Temperature (°C)')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.show()

    # 2. Bar Chart for Total Rainfall
    plt.figure(figsize=(12, 6))
    sns.barplot(data=yearly_avg, x='Year', y='Total_Rainfall_mm', color='skyblue')
    plt.title(f'Total Annual Rainfall in {df["City"].iloc[0]} (2010-2023)')
    plt.xlabel('Year')
    plt.ylabel('Total Rainfall (mm)')
    plt.xticks(rotation=45)
    plt.show()

    # 3. Heatmap for Seasonal Temperature Patterns
    # Reshape the monthly data for the heatmap
    monthly_avg_pivot = monthly_avg.pivot_table(index='Month', columns='Year', values='Avg_Temperature_C')
    plt.figure(figsize=(14, 8))
    sns.heatmap(monthly_avg_pivot, cmap='coolwarm', annot=True, fmt=".1f", linewidths=.5, cbar_kws={'label': 'Average Temperature (°C)'})
    plt.title(f'Average Monthly Temperature in {df["City"].iloc[0]} (Heatmap)')
    plt.xlabel('Year')
    plt.ylabel('Month')
    plt.yticks(ticks=np.arange(12) + 0.5, labels=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], rotation=0)
    plt.show()

    # 4. Scatter Plot with Anomalies
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Temperature_C'], color='lightgray', zorder=1)
    plt.scatter(anomalies.index, anomalies['Temperature_C'], color='red', s=50, zorder=2)
    plt.title(f'Daily Temperature and Anomalies in {df["City"].iloc[0]}')
    plt.xlabel('Date')
    plt.ylabel('Temperature (°C)')
    plt.legend(['Daily Temperature', 'Anomalous Days'])
    plt.show()

def main():
    """Main function to run the entire analysis pipeline."""
    # Project Configuration
    city_name = "Delhi"
    start_year = 2010
    end_year = 2023
    
    # Phase 1: Data Acquisition (Simulated)
    raw_data_df = generate_weather_data(city_name, start_year, end_year)
    
    # Phases 2 & 3: Cleaning and Aggregation
    cleaned_df, yearly_data, monthly_data = clean_and_aggregate_data(raw_data_df)
    
    # Phases 4 & 5: Analysis and Visualization
    analyze_and_visualize(cleaned_df, yearly_data, monthly_data)
    
    print("\n--- Project Completed Successfully ---")

if __name__ == "__main__":
    main()
