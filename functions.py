from pathlib import Path
import pandas as pd
import re 

# Dictionary used to rename and standardise columns
column_mapping = {
    # "datetime": [
    #     "Date/Time",
    #     "TimeStamp",
    #     "Date",
    #     "Time",
    #     "Day"
    # ],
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



# EDITED: Added regex patterns for common datetime formats
DATETIME_PATTERNS = [
    r'^\d{4}-\d{2}-\d{2}\s\d{2}:\d{2}:\d{2}$',      # YYYY-MM-DD HH:MM:SS
    r'^\d{2}/\d{2}/\d{4}\s\d{2}:\d{2}:\d{2}$',      # DD/MM/YYYY HH:MM:SS
    r'^\d{4}/\d{2}/\d{2}\s\d{2}:\d{2}:\d{2}$',      # YYYY/MM/DD HH:MM:SS
    r'^\d{1,2}\s[A-Za-z]{3,9}\s\d{4}\s\d{2}:\d{2}:\d{2}$',  # D Month YYYY HH:MM:SS
]

# Detect datetime format in column values
def is_datetime_column(series, threshold=0.8):
    """
    Check if a pandas Series contains datetime-formatted values.
    Returns True if > threshold of non-null values match common datetime patterns.
    """
    if series.empty:
        return False
    
    # Get non-null values
    non_null_series = series.dropna()
    
    if len(non_null_series) == 0:
        return False
    
    # Count matches against all datetime patterns
    matches = 0
    for value in non_null_series:
        value_str = str(value).strip()
        if any(re.match(pattern, value_str) for pattern in DATETIME_PATTERNS):
            matches += 1
    
    # Calculate match rate
    match_rate = matches / len(non_null_series)
    
    return match_rate >= threshold


def read_table_from_sheet(excel_file, sheet_name):
    """
    Find the header row by scoring each row:
    - + points for containing common column‑header keywords (timestamp, pm10, avg, etc.)
    - + bonus if the first cell looks like a time/date header
    - - points for containing metadata markers (monitor ref, location, updated, etc.)
    
    This avoids false positives from stray annotations.
    """
    raw = pd.read_excel(
        excel_file,
        sheet_name=sheet_name,
        header=None
    )

    # Keywords that indicate this row is a data table header
    data_terms = [
        "timestamp", "datetime", "date", "time",
        "pm10", "pm2.5", "particles",
        "noise", "vibration",
        "average", "avg", "max", "min", "limit", "alarm",
        "ug/m3", "µg/m³", "db", "frequency"
    ]

    # Metadata markers that often appear in annotation rows at the top
    metadata_markers = [
        "monitor ref", "location", "updated", "modified",
        "created", "prepared by", "sheet", "version"
    ]

    header_row = None

    # Check the first 30 rows (metadata rarely exceeds that)
    for i in range(min(30, len(raw))):
        row = raw.iloc[i]
        # Get all non‑empty cells as a single lowercase string
        cells = [str(v).strip().lower() for v in row if pd.notna(v)]
        cell_text = " ".join(cells)

        # Count data terms
        data_score = sum(1 for term in data_terms if term in cell_text)

        # Penalise metadata markers
        meta_penalty = sum(1 for marker in metadata_markers if marker in cell_text)

        # Bonus if the first non‑empty cell clearly indicates a time/date column
        first_cell = cells[0] if cells else ""
        time_bonus = 3 if any(t in first_cell for t in ["timestamp", "datetime", "date/time"]) else 0

        total_score = data_score - meta_penalty + time_bonus

        # If the score is high enough, we are confident this is the header
        if total_score >= 3:
            header_row = i
            break

    # Fallback: if no row scored high enough, use the old fill‑rate method
    if header_row is None:
        fill_rates = raw.notna().mean(axis=1)
        matches = fill_rates[fill_rates >= 0.5]
        header_row = matches.index[0] if len(matches) else 0

    # Build the dataframe from the row after the header
    df = raw.iloc[header_row + 1:].copy()
    df.columns = raw.iloc[header_row]

    df["monitor_ref"] = sheet_name
    return df



def standardise_columns(df):
    """
    Rename columns into a consistent format.
    """
    rename_dict = {}

    # First pass - detect and rename datetime columns by format pattern
    for col in df.columns:
        if is_datetime_column(df[col]):
            rename_dict[col] = "datetime"
            break  # Only rename the first detected datetime column

    
    for standard_name, alternatives in column_mapping.items():
            # Pre-compile lowercase alternatives once
            alt_lower = [alt.lower() for alt in alternatives]
            
            for col in df.columns:

                 # Skip if already renamed as datetime
                if col in rename_dict:
                    continue
                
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

    # # Remove duplicate columns by content
    # df = df.T.drop_duplicates().T

    # # # Remove duplicate columns (keep first occurrence)
    # # df = df.loc[:, ~df.columns.duplicated(keep='first')]



    df["measure_type"] = get_measure_type(excel_source, sheet_name)  


    before = len(df)
    duplicate_indexes = df[df.duplicated()].index
    df = df.drop_duplicates()
    removed = before - len(df)
    
    if removed:
        print(f"Removed {removed} duplicates from {sheet_name}. Indexes {duplicate_indexes.tolist()}")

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