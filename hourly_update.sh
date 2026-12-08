#!/bin/bash
cd /home/arnodt95/Sigenergy

echo "--- $(date) ---"

# Fetch missing dates from API
python3 fetch_data.py

# Wait 6 minutes to respect the 5-minute API rate limit
echo "Waiting 360s before push_readings to avoid rate limit..."
sleep 360

# Push latest readings to SFTP
python3 push_readings.py

# Push updated Excel to GitHub
git add MIL_Battery_readings_EMS.xlsx
git commit -m "Auto update EMS data - $(date +%Y-%m-%d\ %H:%M)"
git push

echo "--- Done ---"
