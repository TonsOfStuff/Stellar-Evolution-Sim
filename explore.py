import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/starsRaw.csv")

SIGMA = 5.670374e-8      # W m^-2 K^-4
R_SUN = 6.957e8          # m
L_SUN = 3.828e26         # W

df["L_calc"] = 4 * np.pi * (df.st_rad * R_SUN) ** 2 * SIGMA * df.st_teff ** 4 / L_SUN
df["logL_calc"] = np.log10(df.L_calc)

# Compare with catalogued log10(L) where available
both = df.dropna(subset=["st_lum"])
print("Median |logL_calc - st_lum|:", (both.logL_calc - both.st_lum).abs().median())

# HR diagram
fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(df.st_teff, df.logL_calc, c=df.st_met, s=6, cmap="viridis")
ax.invert_xaxis()                      # HR convention: hot stars on the left
ax.set_xlabel("Effective temperature (K)")
ax.set_ylabel("log10 L / L_sun")
plt.colorbar(sc, label="[Fe/H]")
plt.show()