import pandas as pd

# Read the Excel file
xlsx_file = 'POS Tag list.xlsx'
df = pd.read_excel(xlsx_file)

# Display structure
print("Columns:", df.columns.tolist())
print("\nFirst 10 rows:")
print(df.head(10))
print("\nShape:", df.shape)
print("\nData types:")
print(df.dtypes)
