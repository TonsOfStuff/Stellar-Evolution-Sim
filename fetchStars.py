import os 
from io import StringIO

import pandas as pd
import requests

URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
QUERY = """
select hostname, sy_dist, st_teff, st_rad, st_mass, st_met,
       st_lum, st_logg, st_age
from pscomppars
where st_mass is not null
  and st_met  is not null
  and st_teff is not null
  and st_rad  is not null
"""

res = requests.get(URL, params={"query": QUERY, "format": "csv"}, timeout=60)
res.raise_for_status()
df = pd.read_csv(StringIO(res.text))

#One row per planet, so drop duplicate parent stars
df = df.drop_duplicates(subset="hostname").reset_index(drop=True)

os.makedirs("data", exist_ok=True)
df.to_csv("data/starsRaw.csv", index=False)

print(f"Saved {len(df)} stars")
print(df.head())
print(df.describe())