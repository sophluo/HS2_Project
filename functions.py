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


    df = standardise_columns(df)

    # Remove duplicate columns (keep first occurrence)
    df = df.loc[:, ~df.columns.duplicated(keep='first')]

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


from pathlib import Path
import pandas as pd


def combine_monthly_files(
    input_folder,
    output_folder,                    # EDITED: replaced output_file
    timestamp_column="datetime"
):

    input_folder = Path(input_folder)
    output_folder = Path(output_folder)   # EDITED

    output_folder.mkdir(              # EDITED: ensure output folder exists
        parents=True,
        exist_ok=True
    )

    csv_files = list(input_folder.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            "No CSV files found"
        )

    dataframes = []


    for file in csv_files:
        df = pd.read_csv(file)

        # Check monitor reference exists
        if "monitor_ref" not in df.columns:
            raise ValueError(
                f"{file.name} missing monitor_ref"
            )



        # Remove leading/trailing whitespace from monitor_ref
        df["monitor_ref"] = (
            df["monitor_ref"]
            .astype(str)
            .str.strip()
        )
        
        

        # Track origin for auditing
        df["source_file"] = file.name

        dataframes.append(df)

    combined = pd.concat(
        dataframes,
        ignore_index=True,
        sort=False
    )

    # Standardise timestamp
    combined[timestamp_column] = pd.to_datetime(
        combined[timestamp_column],
        errors="coerce"
    )

    # Remove invalid dates
    combined = combined.dropna(
        subset=[timestamp_column]
    )

    # Sort by monitor then time
    combined = combined.sort_values(
        [
            "monitor_ref",
            timestamp_column
        ]
    )

    # Remove duplicate measurements
    duplicate_keys = [
        "monitor_ref",
        timestamp_column,
        "measure_type"
    ]

    existing_keys = [
        x for x in duplicate_keys
        if x in combined.columns
    ]

    combined = combined.drop_duplicates(
        subset=existing_keys,
        keep="first"
    )

    written_files = []                 # Track updated monitor files

    # Replace single CSV output with one file per monitor
    for monitor, new_df in combined.groupby("monitor_ref"):
        output_file = output_folder / f"{monitor}.csv"

        # Load existing monitor file if present
        if output_file.exists():
            existing_df = pd.read_csv(
                output_file
            )

            monitor_df = pd.concat(
                [
                    existing_df,
                    new_df
                ],
                ignore_index=True,
                sort=False
            )

        else:
            monitor_df = new_df

        # Reapply timestamp cleaning after merging
        monitor_df[timestamp_column] = pd.to_datetime(
            monitor_df[timestamp_column],
            errors="coerce"
        )

        monitor_df = monitor_df.dropna(
            subset=[timestamp_column]
        )

        # Sort monitor data
        monitor_df = monitor_df.sort_values(
            timestamp_column
        )

        # Remove duplicates across old + new data
        monitor_df = monitor_df.drop_duplicates(
            subset=existing_keys,
            keep="first"
        )

        # Rewrite the monitor file safely
        monitor_df.to_csv(
            output_file,
            index=False
        )

        written_files.append(
            output_file
        )

    return written_files               