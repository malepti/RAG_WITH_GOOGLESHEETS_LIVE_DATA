# test_read_sheets.py
import os
import gspread
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

SPREADSHEET_ID = os.getenv("SPREADSHEET_ID")

# Authenticate with service account
gc = gspread.service_account(filename=os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))

# Open the spreadsheet by ID
sh = gc.open_by_key(SPREADSHEET_ID)

# Select the "RAG_Live_Data" sheet
worksheet = sh.worksheet("Sheet1")

# Fetch all rows
rows = worksheet.get_all_records()

# Print them
print("Fetched rows from RAG_Live_Data:")
for row in rows:
    print(row)
