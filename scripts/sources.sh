#!/bin/bash
set -eu
mkdir -p raw logs
cd raw
curl -fsSL --retry 3 https://physionet.org/static/published-projects/hbedb/human-balance-evaluation-database-1.0.0.zip -o hbedb.zip
curl -fsSL --retry 3 https://physionet.org/files/hbedb/1.0.0/BDSinfo.xlsx -o BDSinfo.xlsx
curl -fsSL --retry 3 https://api.figshare.com/v2/articles/4525082/versions/1 -o pds.json
curl -fsSL --retry 3 https://ndownloader.figshare.com/files/7669567 -o PDSinfo.txt
cd ..
"${PYTHON:-python3}" scripts/fetch.py >logs/pds.log 2>&1
"${PYTHON:-python3}" scripts/retry.py
