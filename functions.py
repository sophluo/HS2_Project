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
    "noise": ["noise"], 
    "vibration": ["vibration"]
}


# def read_table_from_sheet(excel_file, sheet_name):
#     """
#     Read sheet and find where the actual table starts.
#     """
#     raw = pd.read_excel(excel_file, sheet_name=sheet_name, header=None)
    
#     header_row = 0


#     # Early exit loop (only check up to 50 rows for efficiency)
#     for idx, row in raw.iterrows():
#         if idx > 50:  # Assume header is in first 50 rows
#             break
#         if any(("date" in str(value).lower()) or ("time" in str(value).lower()) for value in row.values): 
#             header_row = idx
#             break

    
    
#     # Use the raw dataframe instead of re-reading
#     df = raw.iloc[header_row+1:].copy()
#     df.columns = raw.iloc[header_row]
#     df["monitor_ref"] = sheet_name
    
#     return df





def read_table_from_sheet(excel_file, sheet_name):
    """
    Read sheet and find where the actual table starts.
    Assumes the header row is the first row with most/all cells populated.
    """
    raw = pd.read_excel(
        excel_file,
        sheet_name=sheet_name,
        header=None
    )

    fill_rates = raw.notna().mean(axis=1)

    matches = fill_rates[fill_rates >= 0.5]

    header_row = matches.index[0] if len(matches) else 0

    df = raw.iloc[header_row + 1:].copy()
    df.columns = raw.iloc[header_row]

    df["monitor_ref"] = sheet_name

    return df




def standardise_columns(df):
    """
    Rename columns into a consistent format.
    """
    rename_dict = {}


    
    for standard_name, alternatives in column_mapping.items():
            # Pre-compile lowercase alternatives once
            alt_lower = [alt.lower() for alt in alternatives]
            
            for col in df.columns:
                col_clean = str(col).strip().lower()
                
                if any(alt in col_clean for alt in alt_lower):
                    rename_dict[col] = standard_name
    
    

    # Rename columns using dictionary
    df = df.rename(columns=rename_dict)

    return df




# Added a simple in-memory cache keyed by the ExcelFile object's identity,
# so metadata is only read once per workbook instead of once per sheet.
_metadata_cache = {}

def get_measure_type(excel_file, sheet_name):
    """
    Find the first matching keyword in the metadata sheet (sheet 0) 
    to determine the type of measure (air quality, noise, or vibration).
    """
    key = id(excel_file) 

    if key not in _metadata_cache:
        try:
            metadata = pd.read_excel(excel_file, sheet_name=0, header=None, nrows=10)
            metadata_text = " ".join(metadata.astype(str).values.flatten()).lower()
        except Exception as e:
            print(f"Warning: Could not read metadata from {excel_file}: {e}")
            metadata_text = ""
        _metadata_cache[key] = metadata_text 

    metadata_text = _metadata_cache[key] 

    for measure_type, keywords in measure_map.items():
        if any(keyword in metadata_text for keyword in keywords):
            return measure_type

    return None




def extract_excel_to_csv(
    input_file,
    output_folder,
    sheet_name,
    xls=None  # Optional pre-opened ExcelFile, avoids re-reading the file from disk
):
    """
    Reads an Excel file and saves it as CSV.
    """

    input_file = Path(input_file)
    output_folder = Path(output_folder)

    excel_source = xls if xls is not None else input_file  

    df = read_table_from_sheet(excel_source, sheet_name)

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
    )

    # Remove duplicate columns (keep first occurrence)
    df = df.loc[:, ~df.columns.duplicated(keep='first')]

    df = standardise_columns(df)

    df["measure_type"] = get_measure_type(excel_source, sheet_name)  

    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    
    if removed:
        print(f"Removed {removed} duplicates from {sheet_name}")

    output_folder.mkdir(parents=True, exist_ok=True)
    output_file = output_folder / f"{input_file.stem}_{sheet_name}.csv"
    df.to_csv(output_file, index=False)

    return output_file




# def extract_excel_to_csv(
#     input_file,
#     output_folder,
#     sheet_name
# ):
#     """
#     Reads an Excel file and saves it as CSV.
#     """

#     input_file = Path(input_file)
#     output_folder = Path(output_folder)

#     # df = pd.read_excel(input_file, sheet_name=sheet_name)

#     df = read_table_from_sheet(input_file, sheet_name)

#     # Clean any column whitespace
#     df.columns = (
#         df.columns
#         .astype(str)
#         .str.strip()
#     )

#     # Remove duplicate columns (identical content) before standardising
#     df = df.loc[:, ~df.T.duplicated(keep='first')]
    
    
#     # Standardise names
#     df = standardise_columns(df)

#     # Create the new column
#     df["measure_type"] = get_measure_type(input_file, sheet_name)

#     # If any columns are completely empty, delete them
#     # df = df.dropna(axis=1, how="all")

#     n_duplicates = df.duplicated().sum()

#     if n_duplicates > 0:
#         print(f"Found {n_duplicates} duplicate row(s). Removing duplicates...")
#         df = df.drop_duplicates()

#     # Create the output folder and any missing folders above it in case it does not exist
#     output_folder.mkdir(parents=True, exist_ok=True)

#     # Name the new file according to input file name and current sheet name
#     output_file = output_folder / f"{input_file.stem}_{sheet_name}.csv"

#     df.to_csv(output_file,index=False)

#     return output_file