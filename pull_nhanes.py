import pandas as pd
import requests
from io import BytesIO
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error

def preprocess_nhanes(df, missing_thresh=0.5, variance_thresh=1e-5):
    """
    Preprocess NHANES dataset:
    - Drop columns with too much missing data
    - Convert strings to numeric (coerce errors to NaN)
    - Drop columns with near-zero variance
    - Move 'RIDAGEYR' to the rightmost column

    Parameters:
        df (pd.DataFrame): Merged NHANES dataset
        missing_thresh (float): Max allowed fraction of missing data
        variance_thresh (float): Minimum variance threshold for a column to be kept

    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    df = df.copy()

    # 1. Remove columns with > missing_thresh missing data
    df = df.loc[:, df.isnull().mean() <= missing_thresh]

    # 2. Convert all columns to numeric (coerce strings to NaN)
    df = df.apply(pd.to_numeric, errors='coerce')

    # 3. Drop columns with low variance (near-constant)
    numeric_cols = df.select_dtypes(include=[np.number])
    variances = numeric_cols.var()
    cols_to_keep = variances[variances >= variance_thresh].index
    df = df[cols_to_keep]

    # 4. Move 'RIDAGEYR' to the last column (if it exists)
    if 'RIDAGEYR' in df.columns:
        ridage = df.pop('RIDAGEYR')
        df['RIDAGEYR'] = ridage  # move to end

    return df

def impute_missing_values(df, n_neighbors=5):
    """
    Imputes missing values in a DataFrame using KNN imputation.

    Parameters:
        df (pd.DataFrame): Input DataFrame with missing values.
        n_neighbors (int): Number of neighbors to use for imputation.

    Returns:
        pd.DataFrame: DataFrame with imputed values.
    """
    imputer = KNNImputer(n_neighbors=n_neighbors)
    imputed_array = imputer.fit_transform(df)
    imputed_df = pd.DataFrame(imputed_array, columns=df.columns, index=df.index)
    return imputed_df

def find_optimal_k_for_imputation(df, k_values=range(2, 11), sample_frac=0.2, random_state=42):
    """
    Finds the best k for KNN imputation based on lowest reconstruction error.

    Parameters:
        df (pd.DataFrame): DataFrame with missing values.
        k_values (iterable): List or range of k values to try.
        sample_frac (float): Fraction of observed entries to hide for validation.
        random_state (int): Random seed for reproducibility.

    Returns:
        int: Optimal k value.
    """
    np.random.seed(random_state)
    df = df.copy()

    # Keep only rows with no missing values to sample from
    complete_rows = df.dropna()
    if len(complete_rows) < 10:
        raise ValueError("Not enough complete rows to evaluate k")

    # Sample rows to simulate missingness
    sample = complete_rows.sample(frac=sample_frac, random_state=random_state)
    mask = sample.notnull()
    
    errors = {}
    for k in k_values:
        corrupted = sample.copy()
        
        # Randomly mask 10% of observed values in each column
        for col in corrupted.columns:
            observed_idx = corrupted[col].dropna().index
            if len(observed_idx) < 2:
                continue
            mask_count = max(1, int(0.1 * len(observed_idx)))
            mask_idx = np.random.choice(observed_idx, mask_count, replace=False)
            corrupted.loc[mask_idx, col] = np.nan

        imputer = KNNImputer(n_neighbors=k)
        imputed = imputer.fit_transform(corrupted)
        imputed_df = pd.DataFrame(imputed, columns=corrupted.columns, index=corrupted.index)

        mse = mean_squared_error(sample[mask], imputed_df[mask])
        errors[k] = mse

    best_k = min(errors, key=errors.get)
    print(f"Optimal k found: {best_k} with MSE: {errors[best_k]:.4f}")
    return best_k

# Your dataset list
datasets = {
    "DEMO_I":   "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.xpt",
    "BP": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPX_J.xpt",
    "Body" : "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.xpt",
    "Albumin" : "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/ALB_CR_J.xpt",
    "Alb & Creatinine": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/ALB_CR_J.xpt",
    "Alpha1": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/SSAGP_J.xpt",
    "Cholesterol" : "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TCHOL_J.xpt",
    'Triglycerides': "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TRIGLY_J.xpt",
    "Arsenic": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/UTAS_J.xpt",
    "Chromium": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/UCM_J.xpt",
    "Nicotinine": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/UCOT_J.xpt",
    "Glycohemoglobin": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/GHB_J.xpt",
    "Reactive protein": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/HSCRP_J.xpt",
    "Insulin": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/INS_J.xpt",
    "Iron": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/FETIB_J.xpt",
    "Lead": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/PBCD_J.xpt",
    "Glucose": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/GLU_J.xpt",
    "Vitamin D": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/VID_J.xpt"
}

# Download and load each dataset into a dictionary
dataframes = {}
for name, url in datasets.items():
    print(f"Loading {name}...")
    response = requests.get(url)
    response.raise_for_status()
    df = pd.read_sas(BytesIO(response.content), format='xport', encoding='utf-8')
    dataframes[name] = df

# Merge all dataframes on SEQN (participant ID)
merged_df = dataframes["DEMO_I"]
merged_df = merged_df[['SEQN', 'RIAGENDR', 'RIDRETH1', 'RIDAGEYR']]
for name, df in dataframes.items():
    if name != "DEMO_I":
        merged_df = pd.merge(merged_df, df, on="SEQN", how="left")

print(f"\nFinal shape: {merged_df.shape}")
print(merged_df.head())
merged_df.to_csv('merged_2017_NHANES.csv')

# preprocess
# cleaned_df = preprocess_nhanes(merged_df)
# Find best k
# optimal_k = find_optimal_k_for_imputation(cleaned_df)
# impute
# imputed_df = impute_missing_values(cleaned_df)
# imputed_df.to_csv('2017_cleaned_imputed.csv')
print()