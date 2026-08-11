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
    "pm10_ug_m3": [
        "PM10 particles (mg/m3)",
        "PM10 particles (ug/m^3)",
        "PM10",
        "PM10 particles (Âµg/m^3)",
        "PM10 particles (µg/m^3)"
    ],
    
    "noise_leq": [
        "LpAeq,T",
        "LAeq"
    ],
    "noise_lmax": [
        "LpAF,Max",
        "LAmax"
    ],
    "noise_l90": [
        "LpA90,T",
        "LA90"
    ],
    "noise_lmin": [
        "LAmin"
    ],
    "noise_l10": [
        "LA10"
    ],
    "ppv_x": [
        "PPV (X-Axis)",
        "PPV (X)"
    ],
    "ppv_y": [
        "PPV (Y-Axis)",
        "PPV (Y)"
    ],
    "ppv_z": [
        "PPV (Z-Axis)",
        "PPV (Z)"
    ]
}

# Dictionary used to assign the measurement type based on keywords in the filename
measure_map = {
    "air_quality": ["air", "dust"],
    "noise/vibration": ["noise", "vibration"]
    # "vibration": ["vibration"]
}


# Regex patterns for common datetime formats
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
    
    df = df.iloc[:, :15]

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
import os

def combine_monthly_files(source_folder, output_folder, date_column="datetime"):
    """
    Read CSV files grouped by monitor reference and write/append to new CSV files.
    
    Args:
        source_folder: Path to folder containing original CSV files
        output_folder: Path to folder where grouped CSVs will be saved
    """

    # Create output folder if it doesn't exist
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Clear any existing CSV files in the output folder
    for existing_file in output_path.glob('*.csv'):
        existing_file.unlink()
        print(f"Cleared: {existing_file.name}")
    
    # Create output folder if it doesn't exist
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Loop through all CSV files in source folder
    for csv_file in Path(source_folder).glob('*.csv'):
        # Extract monitor ref (part after last underscore)
        name_without_ext = csv_file.stem
        monitor_ref = name_without_ext.split('_')[-1].strip()
        
        # Define the output filename
        output_filename = f"{monitor_ref}.csv"
        output_path = Path(output_folder) / output_filename
        
        # Read the current CSV file
        df = pd.read_csv(csv_file)
        df["source_file"] = csv_file.stem
        
        if output_path.exists():
            existing_columns = pd.read_csv(output_path, nrows=0).columns.tolist()
        
            # Align the incoming dataframe to the existing output structure
            df = df.reindex(columns=existing_columns)
        
            df.to_csv(output_path, mode="a", header=False, index=False)
        else:
            df.to_csv(output_path, index=False)    

        if "measure_type" in df.columns:
            invalid_measure_types = ~df["measure_type"].isin(
                ["air_quality", "noise/vibration"]
            )
        
            if invalid_measure_types.any():
                print(
                    f"WARNING: {csv_file.name} contains "
                    f"{invalid_measure_types.sum()} invalid measure_type values"
                )
            
    for csv_file in Path(output_folder).glob('*.csv'):
        try:
            # Read the CSV file
            df = pd.read_csv(csv_file)

            if date_column not in df.columns:
                print(f"⚠ Column '{date_column}' not found in {csv_file.name}. Skipping.")
                continue
            
            # Convert to datetime and sort
            df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
            df = df.sort_values(by=date_column)
            
            # Write back to file
            df.to_csv(csv_file, index=False)
            print(f"✓ Sorted {csv_file.name} by {date_column}")
            
        except Exception as e:
            print(f"✗ Error sorting {csv_file.name}: {str(e)}")


# CHECK
# Gap detection and per-monitor completeness auditing
 
def infer_expected_frequency(df, timestamp_column="datetime", fallback_freq="h"):
    """
    Infer the sampling interval of a monitor from its own data, rather than
    assuming every monitor is hourly. Uses the most common gap between
    consecutive, sorted, de-duplicated timestamps.
 
    Returns a pandas Timedelta.
    """
    timestamps = (
        pd.to_datetime(df[timestamp_column], errors="coerce")
        .dropna()
        .drop_duplicates()
        .sort_values()
    )
 
    if len(timestamps) < 2:
        return pd.Timedelta(fallback_freq)
 
    diffs = timestamps.diff().dropna()
 
    if diffs.empty:
        return pd.Timedelta(fallback_freq)
 
    # Most frequent gap = the "normal" sampling interval.
    return diffs.mode().iloc[0]
 
 
def detect_gaps(df, timestamp_column="datetime", freq=None, min_gap_periods=1):
    """
    Find contiguous missing periods in a monitor's time series.
 
    Parameters
    ----------
    df : DataFrame for a single monitor (one measure_type ideally).
    timestamp_column : name of the datetime column.
    freq : expected sampling interval as a pandas offset/Timedelta.
        If None, it is inferred from the data via infer_expected_frequency().
    min_gap_periods : minimum number of consecutive missing timestamps
        required to report a gap (use >1 to ignore single dropped readings).
 
    Returns
    -------
    DataFrame with columns: gap_start, gap_end, n_missing_periods, duration
    One row per contiguous missing block. Empty DataFrame if no gaps found.
    """
    timestamps = (
        pd.to_datetime(df[timestamp_column], errors="coerce")
        .dropna()
        .drop_duplicates()
        .sort_values()
    )
 
    if len(timestamps) < 2:
        return pd.DataFrame(
            columns=["gap_start", "gap_end", "n_missing_periods", "duration"]
        )
 
    if freq is None:
        freq = infer_expected_frequency(df, timestamp_column)
 
    full_index = pd.date_range(
        start=timestamps.min(),
        end=timestamps.max(),
        freq=freq
    )
 
    missing = full_index.difference(timestamps)
 
    if missing.empty:
        return pd.DataFrame(
            columns=["gap_start", "gap_end", "n_missing_periods", "duration"]
        )
 
    # Group consecutive missing timestamps into blocks
    missing = missing.sort_values()
    gaps = []
    block_start = missing[0]
    prev = missing[0]
 
    for ts in missing[1:]:
        if ts - prev == freq:
            # still inside the same contiguous block
            prev = ts
            continue
        # block ended - record it
        gaps.append((block_start, prev))
        block_start = ts
        prev = ts
 
    gaps.append((block_start, prev))  # final block
 
    records = []
    for start, end in gaps:
        n_periods = int(round((end - start) / freq)) + 1
        if n_periods < min_gap_periods:
            continue
        records.append({
            "gap_start": start,
            "gap_end": end,
            "n_missing_periods": n_periods,
            "duration": end - start + freq
        })
 
    return pd.DataFrame(records)
 
 
def audit_monitor_completeness(
    input_folder,
    output_folder=None,
    timestamp_column="datetime",
    min_gap_periods=1
):
    """
    Build a structured completeness audit across every per-monitor CSV in
    `input_folder` (i.e. the output of combine_monthly_files).
 
    For each monitor file, this computes:
      - measure_type
      - inferred sampling frequency
      - expected vs actual row counts, and missing/extra %
      - duplicate row count
      - number of gaps and the longest gap duration
 
    Also writes a long-format gap detail table (one row per gap, per
    monitor) alongside the summary, so individual missing periods can be
    inspected directly.
 
    Parameters
    ----------
    input_folder : folder containing one CSV per monitor.
    output_folder : where to write audit_summary.csv and gap_details.csv.
        Defaults to input_folder if not given.
    timestamp_column : name of the datetime column.
    min_gap_periods : passed through to detect_gaps().
 
    Returns
    -------
    (summary_df, gap_details_df)
    """
    input_folder = Path(input_folder)
    output_folder = Path(output_folder) if output_folder else input_folder
    output_folder.mkdir(parents=True, exist_ok=True)
 
    summary_rows = []
    gap_detail_rows = []
 
    for file in sorted(input_folder.glob("*.csv")):
        monitor_ref = file.stem
 
        try:
            df = pd.read_csv(file, low_memory=False)
        except Exception as e:
            print(f"Warning: Could not read {file.name}: {e}")
            continue
 
        if timestamp_column not in df.columns:
            print(f"Warning: {file.name} has no '{timestamp_column}' column, skipping")
            continue
 
        df[timestamp_column] = pd.to_datetime(df[timestamp_column], errors="coerce")
        df = df.dropna(subset=[timestamp_column])
 
        if df.empty:
            print(f"Warning: {file.name} has no valid timestamps, skipping")
            continue
 
        measure_type = (
            df["measure_type"].mode().iloc[0]
            if "measure_type" in df.columns and not df["measure_type"].mode().empty
            else None
        )
 
        freq = infer_expected_frequency(df, timestamp_column)
 
        expected_index = pd.date_range(
            start=df[timestamp_column].min(),
            end=df[timestamp_column].max(),
            freq=freq
        )

        period_start = pd.Timestamp("2025-02-01 00:00:00")
        period_end = pd.Timestamp("2026-03-01 00:00:00")
    
        expected_index_12_months = pd.date_range(
            start=period_start,
            end=period_end,
            freq=freq,
            inclusive="left"
        )
    
        df_12_months = df[
            (df[timestamp_column] >= period_start) &
            (df[timestamp_column] < period_end)
        ]
    
        expected_rows = len(expected_index)
        expected_rows_12_months = len(expected_index_12_months)
        actual_rows = df[timestamp_column].nunique()
        actual_rows_12_months = df_12_months[timestamp_column].nunique()
 
        missing_rows = max(expected_rows - actual_rows, 0)
        missing_rows_12_months = max(expected_rows_12_months - actual_rows_12_months, 0)
        extra_rows = max(actual_rows - expected_rows, 0)
        missing_pct = (missing_rows / expected_rows * 100) if expected_rows else 0
        missing_pct_12_months = (missing_rows_12_months / expected_rows_12_months * 100 if expected_rows_12_months else 0)
        extra_pct = (extra_rows / expected_rows * 100) if expected_rows else 0
        extra_rows_12_months = max(actual_rows_12_months - expected_rows_12_months, 0)
        
        extra_pct_12_months = (extra_rows_12_months / expected_rows_12_months * 100 if expected_rows_12_months else 0)
        
        duplicate_count = int(df.duplicated().sum())
 
        gaps = detect_gaps(
            df,
            timestamp_column=timestamp_column,
            freq=freq,
            min_gap_periods=min_gap_periods
        )
 
        for _, gap in gaps.iterrows():
            gap_detail_rows.append({
                "monitor_ref": monitor_ref,
                "measure_type": measure_type,
                **gap.to_dict()
            })
 
        summary_rows.append({
            "monitor_ref": monitor_ref,
            "measure_type": measure_type,
            "inferred_freq": freq,
            "date_range_start": df[timestamp_column].min(),
            "date_range_end": df[timestamp_column].max(),
            "expected_rows": expected_rows,
            "expected_rows_12_months": expected_rows_12_months,
            "actual_rows": actual_rows,
            "actual_rows_12_months": actual_rows_12_months,
            "missing_rows": missing_rows,
            "missing_rows_12_months": missing_rows_12_months,
            "missing_pct": round(missing_pct, 2),
            "missing_pct_12_months": round(missing_pct_12_months, 2),
            "extra_rows": extra_rows,
            "extra_rows_12_months": extra_rows_12_months,
            "extra_pct": round(extra_pct, 2),
            "extra_pct_12_months": round(extra_pct_12_months, 2),
            "duplicate_count": duplicate_count,
            "n_gaps": len(gaps),
            "longest_gap": gaps["duration"].max() if not gaps.empty else pd.Timedelta(0),
        })
    
 
    summary_df = pd.DataFrame(summary_rows).sort_values("missing_pct", ascending=False)
    gap_details_df = pd.DataFrame(gap_detail_rows)
 
    summary_df.to_csv(output_folder / "audit_summary.csv", index=False)
    gap_details_df.to_csv(output_folder / "gap_details.csv", index=False)
 
    print(f"Audited {len(summary_df)} monitors.")
    print(f"  - {(summary_df['missing_pct'] > 10).sum()} monitors have >10% missing rows")
    print(f"  - {(summary_df['duplicate_count'] > 0).sum()} monitors have duplicate rows")
    print(f"  - {(summary_df['n_gaps'] > 0).sum()} monitors have at least one gap")
    print(f"Written: {output_folder / 'audit_summary.csv'}")
    print(f"Written: {output_folder / 'gap_details.csv'}")
 
    return summary_df, gap_details_df


# ---------------------------------------------------------------------------
# Abnormal value detection
# ---------------------------------------------------------------------------
physical_limits = {
    "pm10_ug_m3": (0, 2000),
    "noise_leq": (0, 150),
    "noise_lmax": (0, 160),
    "noise_l90": (0, 150),
    "noise_lmin": (0, 150),
    "noise_l10": (0, 150),
    "PPV": (0, 50),
}

def audit_abnormal_values(input_folder, output_folder=None):
    """
    For each monitor CSV, flag rows where:
      - values fall outside physical_limits
      - values are beyond 1.5 * IQR (statistical outlier)

    Writes:
      - abnormal_summary.csv  : per-monitor counts
      - abnormal_details.csv  : every flagged row with reason(s)
    """
    input_folder = Path(input_folder)
    output_folder = Path(output_folder) if output_folder else input_folder
    output_folder.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    all_flagged = []

    for file in sorted(input_folder.glob("*.csv")):
        monitor = file.stem

        try:
            df = pd.read_csv(file, low_memory=False)
        except Exception as e:
            print(f"Skipping {file.name}: {e}")
            continue

        # Must have a datetime column
        if "datetime" not in df.columns:
            continue
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.dropna(subset=["datetime"])
        if df.empty:
            continue

        # Which columns to check? Only those in physical_limits that actually exist
        check_cols = [c for c in df.columns if c in physical_limits and pd.api.types.is_numeric_dtype(df[c])]
        if not check_cols:
            continue

        # ---- 1) Physical outliers ----
        phys_mask = pd.Series(False, index=df.index)
        for col in check_cols:
            lower, upper = physical_limits[col]
            phys_mask |= (df[col] < lower) | (df[col] > upper)

        # ---- 2) Statistical outliers (IQR) ----
        stat_mask = pd.Series(False, index=df.index)
        for col in check_cols:
            series = df[col].dropna()
            if len(series) < 4:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            stat_mask |= (df[col] < lower) | (df[col] > upper)

        # Combine
        any_flag = phys_mask | stat_mask
        n_phys = phys_mask.sum()
        n_stat = stat_mask.sum()

        summary_rows.append({
            "monitor": monitor,
            "rows": len(df),
            "physical_outliers": n_phys,
            "statistical_outliers": n_stat,
            "total_flagged": any_flag.sum(),
            "flag_percent": round(any_flag.sum() / len(df) * 100, 2)
        })

        # Save details for this monitor
        if any_flag.sum() > 0:
            flagged = df[any_flag].copy()
            flagged["monitor"] = monitor
            flagged["flag_physical"] = phys_mask[any_flag]
            flagged["flag_statistical"] = stat_mask[any_flag]
            all_flagged.append(flagged)

    # Write summary
    summary_df = pd.DataFrame(summary_rows).sort_values("flag_percent", ascending=False)
    summary_df.to_csv(output_folder / "abnormal_summary.csv", index=False)

    # Write details
    if all_flagged:
        detail_df = pd.concat(all_flagged, ignore_index=True)
        detail_df.to_csv(output_folder / "abnormal_details.csv", index=False)
        print(f"Flagged {len(detail_df)} rows across {len(summary_df)} monitors.")
    else:
        print("No abnormal values found.")

    print(f"Output in: {output_folder}")
    return summary_df