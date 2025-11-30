import pandas as pd
from pathlib import Path
import os


data_path = "../Dataset"

months = ["JAN","FEB","MAR","APR","MAY","JUN",
          "JUL","AUG","SEP","OCT","NOV","DEC"]


# Mapping each CSV file to its park name
parks = {
    "DeathValley": "DeathValleyNP.csv",
    "JoshuaTree": "JoshuaTreeNP.csv",
    "Redwood": "RedwoodNP.csv",
    "Sequoia": "SequoiaNP.csv",
    "Yosemite": "YosemiteNP.csv",
}

rows = []

for park, file in parks.items():
    df = pd.read_csv(os.path.join(data_path, file))

    for i, r in df.iterrows():
        year = int(r["Year"])
        for m in months:
            value = str(r[m]).replace(",","")
            if value == "" or value.lower() == "na":
                continue
            visitors = int(value)

            rows.append([park, year, m, visitors])

# Creating DataFrame
long_df = pd.DataFrame(rows, columns =["Park","Year","Month","Visitors"])

# Month to number
monthToNum = {m: i+1 for i, m in enumerate(months)}
long_df["monthToNum"] = long_df["Month"].map(monthToNum)


# Creating Date
long_df["Date"] = pd.to_datetime({
"year":long_df["Year"],
"month": long_df["monthToNum"],
"day":1
})


# Sorting
long_df = long_df.sort_values(["Park", "Date"]).reset_index(drop=True)

# Keep only park | date | visitors and rename columns
long_df["date"] = long_df["Date"].dt.strftime("%Y-%m")
visitors_final = long_df[["Park", "date", "Visitors"]].copy()
visitors_final.columns = ["park", "date", "visitors"]

# Saving the print
visitors_final.to_csv("../final_dataset/nps_visitors.csv", index=False)

print("Saved nps_visitors_long.csv")


#-------------------------------------------------------------
# Google trends: convert the files into one long-form dataset
#-------------------------------------------------------------

# Mapping each CSV file to its park name

googleTrend_files = {
    "GoogleYosemiteNP.csv": "Yosemite",
    "GoogleSequoiaNP.csv": "Sequoia",
    "GoogleRedwoodNP.csv": "Redwood",
    "GoogleDeathValleyNP.csv": "DeathValley",
    "GoogleJoshuaTreeNP.csv": "JoshuaTree"
}

googleTrend_dfs = []

for file, park in googleTrend_files.items():
    # Read directly from the Dataset folder
    path = os.path.join("../Dataset", file)

    # Load CSV
    df = pd.read_csv(path, header=None, names=["month", "trend"], encoding="utf-8")

    # Convert month (YYYY-MM) -> date (YYYY-MM)
    df["date"] = pd.to_datetime(df["month"]).dt.strftime("%Y-%m")

    # Keep only date & trend and add park name
    df = df[["date", "trend"]]
    

    # add park name
    df["park"] = park

    # Keep only park | date | trend 
    df = df[["park", "date", "trend"]] 

    googleTrend_dfs.append(df)

# combine everything
googleTrend_all = pd.concat(googleTrend_dfs, ignore_index= True)

# Saving the print
googleTrend_all.to_csv("../final_dataset/google_trends_long.csv", index=False)

print("Saved Google Trends long-form dataset")


#-------------------------------------------------------------
# Weather data: convert the daily data to monthly data
#-------------------------------------------------------------

def preprocess_noaa_monthly(path, park):
    # read the csv
    df = pd.read_csv(path, skiprows=1)

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors= "coerce",
        format="%m/%d/%Y"
    ).fillna(pd.to_datetime(df["Date"], errors="coerce"))

    
    # convert date -> YYYY-MM
    df["date"] = df["Date"].dt.to_period("M").astype(str)

    # park name
    df["park"] = park

    # Create TAVG manually since it's missing in all NOAA files
    df["TAVG (Degrees Fahrenheit)"] = (
        df["TMAX (Degrees Fahrenheit)"] + df["TMIN (Degrees Fahrenheit)"]
    ) / 2

    # aggregate daily weather -> monthly 
    monthly = df.groupby(["park", "date"], as_index= False).agg({
        "TAVG (Degrees Fahrenheit)": "mean",
        "TMAX (Degrees Fahrenheit)": "mean",
        "TMIN (Degrees Fahrenheit)": "mean",
        "PRCP (Inches)": "sum",   
    })

    # rename columns to shorter 
    monthly = monthly.rename(columns = {
        "TAVG (Degrees Fahrenheit)": "tavg_f",
        "TMAX (Degrees Fahrenheit)": "tmax_f",
        "TMIN (Degrees Fahrenheit)": "tmin_f",
        "PRCP (Inches)": "rain_in",   
    })

    # round decimals
    decimal = ["tavg_f", "tmax_f", "tmin_f", "prcp_in" ]
    monthly[decimal] = monthly[decimal].round(4)

    return monthly

#-------------------------------------------------------------
# Weather data: convert all NOAA daily CSVs into one long-form
#-------------------------------------------------------------

# mapping NOAA weather files
weather_files = {
    "Joshua Tree": "../Dataset/noaaJoshuaTree.csv",
    "Redwood": "../Dataset/noaaRedwood.csv",
    "Sequoia": "../Dataset/noaaSequoia_Visalia.csv",   # Sequoia uses Visalia weather
    "Yosemite": "../Dataset/noaaYosemite.csv",
    "Death Valley": "../Dataset/noaaDeathValley.csv",
}

weather_monthly_all = []

# process each park's weather and add to list
for park, path in weather_files.items():

    # convert daily -> monthly 
    monthly_df = preprocess_noaa_monthly(path, park)

    # one list
    weather_monthly_all.append(monthly_df)

# combine all parks into one long-form dataset
weather_final = pd.concat(weather_monthly_all, ignore_index= True)

# save final weather file
weather_final.to_csv("../final_dataset/weather_monthly.csv", index= False)
print("Saved weather_monthly.csv")
    