from pathlib import Path
import pandas as pd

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

measure_map = {
    "air_quality": ["air", "dust"],
    "noise": "noise", 
    "vibration": "vibration"
}

def read_table_from_sheet(excel_file, sheet_name):
    """Read sheet and find where the actual table starts."""
    raw = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)

    header_row = 0
    
    for idx, row in raw.iterrows():
        # print(values_lower)
        # if ("date" in values_lower) or ("time" in values_lower):
        #     header_row = idx
        #     print(header_row)
        #     break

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
            col_clean = str(col).strip().lower()

            if any(alt.lower() in col_clean for alt in alternatives):
                rename_dict[col] = standard_name

    return df.rename(columns=rename_dict)

# Function to find the first matching keyword
def get_measure_type(filename):
    filename = str(filename).lower()

    for measure_type, keywords in measure_map.items():
        if any(keyword in filename for keyword in keywords):
            return measure_type

    return None  # or "unknown"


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

    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / f"{input_file.stem}_{sheet_name}.csv"

    df.to_csv(output_file,index=False)

    return output_file