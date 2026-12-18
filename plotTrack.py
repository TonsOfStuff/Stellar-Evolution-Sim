"""
mist_grid.py  --  interpolate MIST evolutionary tracks in initial mass
and label every point of the track with the evolutionary phase (branch).

Why interpolation works:
    Every MIST track is sampled at "Equivalent Evolutionary Points" (EEPs),
    so row i of every file is the same physical stage of life. Blending two
    neighbouring-mass tracks row by row therefore blends like with like.

Usage:
    python mist_grid.py 0.93            # phase table + plots for 0.93 Msun
    python mist_grid.py 0.93 4.57       # also report the star's state at 4.57 Gyr
"""

# ----------------------------------------------------------------------------
# IMPORTS: libraries we borrow code from
# ----------------------------------------------------------------------------
import glob                      # finds files by pattern, e.g. "*.track.eep"
import re                        # regular expressions: pulls the mass out of a filename
import sys                       # gives access to command-line arguments (0.93, 4.57)
from pathlib import Path         # clean, cross-platform handling of file paths

import numpy as np               # fast math on arrays of numbers
import pandas as pd              # tables (DataFrames) for the track data
import matplotlib.pyplot as plt  # plotting

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
# The columns we actually need out of the ~70 in each MIST file.
COLS = ["star_age", "star_mass", "log_L", "log_Teff", "log_R", "phase"]

# MIST stores the evolutionary phase as a number. This translates it to words.
# (-1, 0, 2, 3, 4, 5, 6, 9 are the codes MIST documents for its tracks.)
PHASE_NAMES = {
    -1: "Pre-main sequence",          # star still contracting, hydrogen not yet burning
     0: "Main sequence",              # hydrogen burning in the core (most of life)
     2: "Subgiant / Red giant branch",# core hydrogen gone, shell burning, star swells
     3: "Core helium burning",        # helium ignited in the core (horizontal branch / red clump)
     4: "Early AGB",                  # core helium gone, two burning shells
     5: "Thermally pulsing AGB",      # unstable shell flashes, heavy mass loss
     6: "Post-AGB",                   # envelope ejected, core heading toward white dwarf
     9: "Wolf-Rayet",                 # very massive stars stripped of their hydrogen
}

# One colour per phase so plots are readable. Unknown codes fall back to black.
PHASE_COLORS = {
    -1: "tab:purple", 0: "tab:blue", 2: "tab:red", 3: "tab:orange",
     4: "tab:green", 5: "tab:olive", 6: "tab:cyan", 9: "tab:pink",
}


def phase_name(code):
    """Turn a numeric phase code into words; flag codes we don't recognise."""
    return PHASE_NAMES.get(int(code), f"Phase {int(code)} (unrecognised)")


def _mass_from_name(path):
    """'00100M.track.eep' -> 1.00 Msun ;  '30000M.track.eep' -> 300 Msun."""
    m = re.fullmatch(r"(\d+)M\.track\.eep", Path(path).name)  # match the whole filename
    if not m:                                                  # not a track file -> ignore
        return None
    digits = m.group(1)                                        # e.g. "00100"
    # Grid files use mass x 100 (5 digits). Web-interpolator files use mass x 10000 (7 digits).
    return int(digits) / (10000 if len(digits) >= 7 else 100)


def phase_runs(phase_values):
    """
    Split a phase column into consecutive stretches.
    Example: [0,0,0,2,2,3] -> [(0, 0, 2), (2, 3, 4), (3, 5, 5)]
    Each tuple is (phase code, first row index, last row index).
    """
    runs = []                                  # collected stretches
    start = 0                                  # row where the current stretch began
    for i in range(1, len(phase_values) + 1):  # walk through every row (+1 to flush the end)
        # a stretch ends at the last row, or wherever the phase code changes
        if i == len(phase_values) or phase_values[i] != phase_values[start]:
            runs.append((int(phase_values[start]), start, i - 1))
            start = i                          # the next stretch starts here
    return runs


# ----------------------------------------------------------------------------
# THE GRID
# ----------------------------------------------------------------------------
class MistGrid:
    """All tracks at ONE metallicity, with interpolation in initial mass."""

    def __init__(self, folder="eeps"):
        self.paths = {}                                        # mass -> file path
        for p in glob.glob(f"{folder}/**/*.track.eep", recursive=True):  # search subfolders too
            mass = _mass_from_name(p)                          # read the mass from the filename
            if mass is not None:
                self.paths[mass] = p                           # remember where this mass lives
        if not self.paths:                                     # nothing found -> stop with a clear message
            raise FileNotFoundError(f"No *.track.eep files under {folder}")
        self.masses = np.array(sorted(self.paths))             # sorted list of available masses
        self._cache = {}                                       # loaded tracks are stored here

    def _load(self, mass):
        """Read one track file into a table (only once; later calls reuse it)."""
        if mass not in self._cache:                            # not loaded yet?
            p = self.paths[mass]
            with open(p) as f:                                 # open the file as text
                # the LAST comment line (starts with '#') holds the column names
                header = [line for line in f if line.startswith("#")][-1]
            names = header.lstrip("#").split()                 # split the names apart
            self._cache[mass] = pd.read_csv(
                p,
                comment="#",         # skip all header lines
                sep=r"\s+",          # columns are separated by whitespace
                names=names,         # label the columns using the header we found
                header=None,         # the file has no normal header row
                usecols=COLS,        # only keep the columns we need (saves memory)
            )
        return self._cache[mass]

    def track(self, mass, exclude=()):
        """Build a full track for ANY initial mass by blending its two grid neighbours."""
        # list of grid masses we're allowed to use ('exclude' is for the self-test)
        ms = np.array([m for m in self.masses if m not in exclude])
        if not ms[0] <= mass <= ms[-1]:                        # refuse to extrapolate
            raise ValueError(f"mass {mass} outside grid range {ms[0]}-{ms[-1]} Msun")

        j = int(np.searchsorted(ms, mass))                     # index of first grid mass >= requested
        hi = ms[j]                                             # the grid mass just above (or equal)
        if np.isclose(hi, mass, atol=1e-9):                    # requested mass IS a grid mass
            lo, w = hi, 0.0                                    # no blending needed
        else:
            lo = ms[j - 1]                                     # the grid mass just below
            # w = how far we are from lo to hi (0 = at lo, 1 = at hi), measured in log(mass)
            w = (np.log10(mass) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))

        A, B = self._load(lo), self._load(hi)                  # the two neighbouring tracks
        n = min(len(A), len(B))                                # tracks end at different rows; keep the common part
        A, B = A.iloc[:n], B.iloc[:n]                          # trim both to the same length

        def blend(col, log=False):
            """Weighted average of one column between the two tracks."""
            a, b = A[col].values, B[col].values                # the column as plain arrays
            if log:                                            # ages span many powers of ten,
                a = np.log10(np.clip(a, 1, None))              # so blend their logarithms instead
                b = np.log10(np.clip(b, 1, None))
            return (1 - w) * a + w * b                         # w=0 -> all A, w=1 -> all B

        out = pd.DataFrame({
            "star_age": 10 ** blend("star_age", log=True),     # age in years
            "star_mass": blend("star_mass"),                   # current mass (drops with mass loss)
            "log_L": blend("log_L"),                           # log10 luminosity / Lsun
            "log_Teff": blend("log_Teff"),                     # log10 surface temperature (K)
            "log_R": blend("log_R"),                           # log10 radius / Rsun
            # phase is a category, not a number, so blending makes no sense:
            # copy it from whichever neighbour is closer in mass
            "phase": (B if w > 0.5 else A)["phase"].values,
        })
        out["star_age"] = np.maximum.accumulate(out.star_age.values)  # guarantee age never goes backwards
        out["age_Gyr"] = out.star_age / 1e9                    # age in billions of years (easier to read)
        out["L"] = 10 ** out.log_L                             # luminosity in solar units
        out["R"] = 10 ** out.log_R                             # radius in solar units
        out["Teff"] = 10 ** out.log_Teff                       # temperature in kelvin
        out["phase_name"] = out.phase.map(phase_name)          # human-readable branch name per row
        return out

    def state_at(self, mass, age_gyr):
        """What does a star of this initial mass look like at this age?"""
        t = self.track(mass)                                   # get (or build) its track
        if not t.age_Gyr.iloc[0] <= age_gyr <= t.age_Gyr.iloc[-1]:    # age must lie on the track
            raise ValueError(f"age {age_gyr} Gyr outside track "
                             f"(0 - {t.age_Gyr.iloc[-1]:.2f} Gyr)")

        def at(col):                                           # interpolate one column at this age
            return float(np.interp(age_gyr, t.age_Gyr, t[col]))

        row = int(np.searchsorted(t.age_Gyr.values, age_gyr).clip(0, len(t) - 1))  # nearest row
        return dict(
            L=10 ** at("log_L"),                               # luminosity (Lsun)
            R=10 ** at("log_R"),                               # radius (Rsun)
            Teff=10 ** at("log_Teff"),                         # temperature (K)
            mass_now=at("star_mass"),                          # mass at this age (Msun)
            phase=phase_name(t.phase.iloc[row]),               # which branch it's on
        )

    def phase_table(self, mass):
        """One row per evolutionary phase: when it starts/ends and how L, Teff, R change."""
        t = self.track(mass)
        rows = []
        for code, a, b in phase_runs(t.phase.values):          # each consecutive stretch of one phase
            seg = t.iloc[a:b + 1]                              # the track rows in that stretch
            rows.append({
                "phase": phase_name(code),
                "starts (Gyr)": seg.age_Gyr.iloc[0],
                "ends (Gyr)": seg.age_Gyr.iloc[-1],
                "duration (Myr)": (seg.age_Gyr.iloc[-1] - seg.age_Gyr.iloc[0]) * 1000,
                "L start->end (Lsun)": f"{seg.L.iloc[0]:.3g} -> {seg.L.iloc[-1]:.3g}",
                "R start->end (Rsun)": f"{seg.R.iloc[0]:.3g} -> {seg.R.iloc[-1]:.3g}",
                "Teff start->end (K)": f"{seg.Teff.iloc[0]:.0f} -> {seg.Teff.iloc[-1]:.0f}",
            })
        return pd.DataFrame(rows)

    def validate(self, mass):
        """Self-test: delete a real grid track, rebuild it from neighbours, compare."""
        m = self.masses[np.argmin(np.abs(self.masses - mass))]  # grid mass closest to the request
        true = self._load(m)                                   # the real MIST track
        est = self.track(m, exclude=(m,))                      # our rebuilt version without it
        n = min(len(true), len(est))                           # compare over the common length
        for c in ("log_L", "log_Teff", "log_R"):
            d = np.abs(true[c].values[:n] - est[c].values[:n]) # absolute difference, row by row
            print(f"  {c:9s} median |diff| = {np.median(d):.4f} dex, max = {d.max():.3f} dex")
        return m


# ----------------------------------------------------------------------------
# RUN FROM THE COMMAND LINE:  python mist_grid.py 0.93 4.57
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    mass = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0    # 1st argument: initial mass
    age = float(sys.argv[2]) if len(sys.argv) > 2 else None    # 2nd argument (optional): age in Gyr

    grid = MistGrid()                                          # load the grid index
    print(f"Grid: {len(grid.masses)} masses, {grid.masses[0]} - {grid.masses[-1]} Msun")

    print("\nSelf-test (rebuild a real track from its neighbours):")
    grid.validate(mass)

    t = grid.track(mass)                                       # the track we actually care about
    print(f"\nTrack for {mass} Msun, {len(t)} points, ends at {t.age_Gyr.iloc[-1]:.2f} Gyr")

    # Warn if the file contains phase codes this script has no name for
    unknown = sorted(set(int(p) for p in t.phase) - set(PHASE_NAMES))
    if unknown:
        print(f"NOTE: unrecognised phase codes in this file: {unknown}")

    print("\nEvolutionary phases:")
    print(grid.phase_table(mass).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if age is not None:                                        # report the state at the chosen age
        s = grid.state_at(mass, age)
        print(f"\nAt {age} Gyr: L={s['L']:.3f} Lsun, R={s['R']:.3f} Rsun, "
              f"Teff={s['Teff']:.0f} K, mass={s['mass_now']:.3f} Msun")
        print(f"             branch: {s['phase']}")

    # ---------------- PLOTS ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))      # two side-by-side panels

    # LEFT: HR diagram. Grey line = full path, coloured dots = which phase each point is in.
    ax1.plot(t.Teff, t.log_L, color="lightgray", lw=1, zorder=1)
    for code in sorted(set(int(p) for p in t.phase)):          # one colour group per phase present
        seg = t[t.phase == code]
        ax1.scatter(seg.Teff, seg.log_L, s=8, zorder=2,
                    color=PHASE_COLORS.get(code, "black"), label=phase_name(code))
    if age is not None:
        ax1.plot(s["Teff"], np.log10(s["L"]), "k*", ms=18, zorder=3, label=f"Age {age} Gyr")
    ax1.invert_xaxis()                                         # HR convention: hot on the left
    ax1.set_xlabel("Teff (K)")
    ax1.set_ylabel("log10 L / Lsun")
    ax1.set_title(f"{mass} Msun: HR diagram by phase")
    ax1.legend(fontsize=8)

    # RIGHT: luminosity and radius against age, with each phase shaded as a coloured band.
    ax2.plot(t.age_Gyr, t.log_L, label="log L")
    ax2.plot(t.age_Gyr, t.log_R, label="log R")
    for code, a, b in phase_runs(t.phase.values):              # shade each stretch of one phase
        ax2.axvspan(t.age_Gyr.iloc[a], t.age_Gyr.iloc[b], alpha=0.15,
                    color=PHASE_COLORS.get(code, "black"))
    if age is not None:
        ax2.axvline(age, color="k", ls=":")                    # marks the chosen age
    ax2.set_xlabel("Age (Gyr)")
    ax2.set_title("Luminosity and radius (shading = phase)")
    ax2.legend()

    plt.tight_layout()
    plt.show()