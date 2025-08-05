
import pandas as pd

# Load the dataset
file_path = 'J2_VIIRS_C2_USA_contiguous_and_Hawaii_7d.csv'
df = pd.read_csv(file_path)

print(df['satellite'].unique())

# Drop the 'version' column
df.drop(columns=['version'], inplace=True)
# Drop the 'satellite' column
df.drop(columns=['satellite'], inplace=True)

# Convert acquisition date from string to datetime
df['acq_date'] = pd.to_datetime(df['acq_date'], format='%Y-%m-%d')

# Ensure acq_time is zero-padded and convert to HH:MM
df['acq_time'] = df['acq_time'].astype(str).str.zfill(4)
df['acq_datetime'] = pd.to_datetime(
    df['acq_date'].dt.strftime('%Y-%m-%d') + ' ' +
    df['acq_time'].str[:2] + ':' + df['acq_time'].str[2:],
    format='%Y-%m-%d %H:%M'
)

# Drop the original date/time columns (optional)
df.drop(columns=['acq_date', 'acq_time'], inplace=True)

# Convert numeric columns (if not already)
numeric_cols = ['latitude', 'longitude', 'bright_ti4', 'scan', 'track', 'bright_ti5', 'frp']
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

# Convert 'confidence' to lowercase/categorical if needed
df['confidence'] = df['confidence'].astype('category')

# Reorder columns for readability
cols = ['latitude', 'longitude', 'bright_ti4', 'bright_ti5', 'frp',
        'scan', 'track', 'confidence', 'daynight', 'acq_datetime']
df = df[cols]

# Save preprocessed CSV
output_path = 'viirs_preprocessed.csv'
df.to_csv(output_path, index=False)

print(f"Preprocessed data saved to: {output_path}")