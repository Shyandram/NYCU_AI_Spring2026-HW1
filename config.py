# CWA (Central Weather Administration) API key
CWA_API_KEY = "YOUR_CWA_API_KEY_HERE"

# YouBike 2.0 public real-time feed (no auth required)
# Source: Taipei City open data (Azure blob, publicly accessible)
YOUBIKE_URL = "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json"

# CWA weather station closest to Taipei (大安 auto station)
CWA_STATION_ID = "466920"  # 臺北 (Taipei) weather station

# Collection settings
POLL_INTERVAL_SEC = 300    # Poll every 5 minutes
OUTPUT_CSV = "data/youbike_records.csv"
WEATHER_CSV = "data/weather_records.csv"
