from pathlib import Path
import pandas as pd

# Dictionary used to rename and standardise columns
column_mapping = {
    "datetime": [
        "Date/Time",
        "TimeStamp",
        "Date",
        "Time"
    ],
    # "pm10_avg":[
        # "average PM10"
    # ],
    "pm10_ug_m3": [
        "PM10 particles (mg/m3)",
        "PM10 particles (ug/m^3)",
        "PM10",
        "PM10 particles (Âµg/m^3)",
        "PM10 particles (µg/m^3)"
    ]
}

# Dictionary used to assign the measurement type based on keywords in the filename
measure_map = {
    "air_quality": ["air", "dust"],
    "noise": "noise", 
    "vibration": "vibration"
}

def read_table_from_sheet(excel_file, sheet_name):
    """
    Read sheet and find where the actual table starts.
    """
    raw = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)
    
    header_row = 0 # Assign this as default
    
    for idx, row in raw.iterrows():
        # Look for date or time keywords
        if any(("date" in str(value).lower()) or ("time" in str(value).lower()) for value in row.values): 
            header_row = idx
            break
            
    df = raw.iloc[header_row+1:].copy()
    df.columns = raw.iloc[header_row]
    df["monitor_ref"] = sheet_name

    return df



def standardise_columns(df):
    """
    Rename columns into a consistent format.
    """
    rename_dict = {}

    for standard_name, alternatives in column_mapping.items():
        for col in df.columns:
            col_clean = str(col).strip().lower() # Cleans column name by converting to string, removing whitespace and converting to lowercase

            # Standardises the column if keywords match, by adding old/new names to a rename dictionary
            if any(alt.lower() in col_clean for alt in alternatives):
                rename_dict[col] = standard_name

    # Rename columns using dictionary
    return df.rename(columns=rename_dict)

def get_measure_type(filename):
    """
    Find the first matching keyword to suggest the type of measure i.e. air quality, noise or vibration
    """
    filename = str(filename).lower()

    for measure_type, keywords in measure_map.items():
        if any(keyword in filename for keyword in keywords):
            return measure_type

    return None # If no keywords match


def extract_excel_to_csv(
    input_file,
    output_folder,
    sheet_name
):
    """
    Reads an Excel file and saves it as CSV.
    """

    input_file = Path(input_file)
    output_folder = Path(output_folder)

    # df = pd.read_excel(input_file, sheet_name=sheet_name)

    df = read_table_from_sheet(input_file, sheet_name)

    # Clean any column whitespace
    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    # Standardise names
    df = standardise_columns(df)

    # Create the new column
    df["measure_type"] = get_measure_type(input_file)

    # If any columns are completely empty, delete them
    # df = df.dropna(axis=1, how="all")

    n_duplicates = df.duplicated().sum()

    if n_duplicates > 0:
        print(f"Found {n_duplicates} duplicate row(s). Removing duplicates...")
        df = df.drop_duplicates()

    # Create the output folder and any missing folders above it in case it does not exist
    output_folder.mkdir(parents=True, exist_ok=True)

    # Name the new file according to input file name and current sheet name
    output_file = output_folder / f"{input_file.stem}_{sheet_name}.csv"

    df.to_csv(output_file,index=False)

    return output_file