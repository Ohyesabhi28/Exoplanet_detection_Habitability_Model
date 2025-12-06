import pandas as pd

# Load main dataset
main_df = pd.read_csv('PHL-EC.csv')
# Load synthetic data
synth_df = pd.read_csv('synthetic_habitable_planets.csv')

# Add missing columns to synthetic data
for col in main_df.columns:
    if col not in synth_df.columns:
        synth_df[col] = ''  # or use np.nan for numeric columns
# Reorder columns to match main dataset
synth_df = synth_df[main_df.columns]

# Append synthetic data to main dataset
combined_df = pd.concat([main_df, synth_df], ignore_index=True)

# Save back to CSV
combined_df.to_csv('PHL-EC.csv', index=False)
print('Synthetic data appended to PHL-EC.csv.') 
