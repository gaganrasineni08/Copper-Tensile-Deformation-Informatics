# Multi-Scale Materials Informatics Pipeline for Copper Tensile Deformation

This repository contains a fully automated computational framework designed to simulate, analyze, and predict the mechanical failure of an FCC Copper crystal lattice under varying thermal extremes.

## Technical Framework
* **Molecular Dynamics Engine:** LAMMPS (utilizing NPT ensembles and a 1 fs timestep)
* **Interatomic Potential:** NIST-validated Mishin EAM Copper Potential (`Cu01.eam.alloy`)
* **Visual Analytics:** OVITO (Dislocation Extraction Algorithm [DXA] & Virial Stress Mapping)
* **Data Processing:** Python (`plot_stress_strain.py`, numpy + matplotlib) for the curves, elastic modulus and yield peaks; the original master graph was made in Excel

## Project Workflow & Methodology
1. **Simulation Execution:** Applied a uniform tensile deformation rate of 10^9 s^-1 along the Z-axis of a pristine FCC Copper lattice.
2. **Parametric Thermal Sweep:** Conducted identical mechanical loading profiles across a strictly controlled temperature gradient: **300K (Ambient)**, **600K (Intermediate)**, and **900K (Extreme)**.
3. **Atomic Defect Tracking:** Implemented a Dislocation Extraction Algorithm (DXA) in OVITO to strip away structurally perfect FCC atoms, successfully isolating Shockley partial dislocations and tracking stacking fault trends.
4. **Macroscopic Engineering Graphs:** Extracted automated text dumps to plot True Stress (`-pzz`, in GPa) vs. Engineering Strain curves, highlighting the onset of structural yield limits (see [Re-running and plotting](#re-running-and-plotting)).

### Note on the strain column in `stress_strain_*K.txt`
The committed data files were written by an earlier version of `in.cu_tensile.txt` that defined `L0` as an equal-style variable, which LAMMPS re-evaluates on every use, so the first (strain) column is always ~0. The script now freezes `L0` at the start of deformation. For the existing files the strain can be recovered from the row number: rows are printed every 100 steps of 1 fs at `erate 0.01` ps^-1, so the engineering strain of data row *n* (counting from 0) is `0.001 * n`, reaching 0.25 at the last row. Re-running the script produces the correct strain column directly.

## Re-running and plotting
Run the script once per temperature (the output files are named after `T`):

```
lmp -var T 300 -in in.cu_tensile.txt
lmp -var T 600 -in in.cu_tensile.txt
lmp -var T 900 -in in.cu_tensile.txt
```

Then `python plot_stress_strain.py` (install its dependencies with `pip install -r requirements.txt`) plots every `stress_strain_*K.txt` in the folder to `stress_strain.png` and prints, for each curve, the elastic (Young's) modulus from a straight-line fit over the first 2% strain, the first yield peak, and the energy absorbed up to that peak (the area under the curve, in GJ/m^3). It rebuilds the strain from the row number for the older files described above. `-o curves.pdf` (or `.svg`, `.jpg`, ...) saves the plot in another format; a name with no extension gets `.png`, a folder such as `-o results/` gets `stress_strain.png` inside it, and one matplotlib cannot write, such as `-o curves.txt`, is refused before any file is read. Add `--csv summary.csv` to also save that table as a CSV (a name with no extension, such as `--csv summary`, gets `.csv`, and a folder such as `--csv results/` gets `summary.csv` inside it), and `--no-plot` to skip the image (and matplotlib) when only the numbers are needed; an `-o` given with `--no-plot` is ignored, with a note saying so. A file named more than once (for example `stress_strain_*K.txt stress_strain_300K.txt`) is analysed only once, a wildcard such as `stress_strain_*K.txt` is expanded by the script itself (cmd and PowerShell on Windows pass it through unexpanded), and a missing file is reported and skipped like an empty file, and so is one with a line that is not numbers (a header without `#`, or a last row cut short when a run was killed), with the file named in the message. A file saved with a UTF-8 byte-order mark (Windows Notepad, or PowerShell's `Set-Content -Encoding utf8`) is read normally, and a path with non-ASCII letters prints with `\u` escapes in the table when Windows output is redirected to a file or pipe (the CSV keeps the real name). A folder given as an argument stands for the `stress_strain_*K.txt` files in it, so `python plot_stress_strain.py runs/` analyses a folder of runs without changing into it; a folder with none of those files is reported and skipped. A lower-case `k` (`stress_strain_300k.txt`, as in the OVITO snapshot names) is picked up too, both in the current folder and in a folder argument. The yield peak is the highest stress before the curve first falls more than 1 GPa below its running maximum; `--drop-gpa` changes that threshold (much smaller values, such as 0.1, pick up thermal noise in the elastic part). A curve that never falls that far (for example a run stopped before yield) is flagged "no yield drop found" in the table, drawn with a hollow marker in the plot instead of a filled one, and gets `yielded = False` in the CSV, since its "peak" is only the highest stress reached. The CSV also has `max_stress_GPa`, the highest stress anywhere on the curve: 9.46, 8.01 and 6.37 GPa at 300, 600 and 900 K, above the yield peak at 600 K and 900 K because those curves climb again after about 0.17 strain. `--csv` or `-o` naming one of the input data files is refused, so a slip cannot overwrite a simulation run, and so is giving `--csv` and `-o` the same name, which would save the plot over the CSV. `--fit-strain` changes the modulus fit window (default 0.02); a window holding fewer than three data rows leaves the modulus blank. A window that reaches the yield peak (for example `--fit-strain 0.1` at 900 K, which yields at 0.092) takes in plastic flow, so the table marks that row and the CSV gives it `fit_past_peak = True`. On the committed data it gives:

| Temperature | Elastic modulus (GPa) | Yield peak (GPa) | Strain at peak | Energy to peak (GJ/m^3) |
|---|---|---|---|---|
| 300 K | 70.2 | 9.46 | 0.121 | 0.569 |
| 600 K | 57.2 | 7.45 | 0.115 | 0.439 |
| 900 K | 50.1 | 5.07 | 0.092 | 0.228 |

`python -m pytest test_plot_stress_strain.py` (or `python test_plot_stress_strain.py`) checks the strain rebuild, the modulus fit, the yield-peak pick and the values in this table, and also the input handling (empty, missing, unreadable and repeated files, nan/inf rows, folder arguments, lower-case `k` names), the option checks (`--drop-gpa`, `--fit-strain`, `--no-plot`), the CSV columns, and the `-o`/`--csv` name rules that keep a run from overwriting its own data. GitHub Actions (`.github/workflows/tests.yml`) lints the Python files with `ruff check .`, runs these tests and the plot script on every push, and keeps the plot as a `stress-strain-plot` artifact on the run page.

## Key Insights & Scientific Conclusions
* **Thermal Softening Verifications:** The quantitative data proves a stark reduction in maximum yield strength as the environment shifts from 300K to 900K.
* **Mechanism Identification:** Visually verified that elevated thermal energy acts as a direct kinetic catalyst, drastically lowering the energy barrier required for dislocation nucleation and forcing the crystal lattice to fail at significantly lower structural loads.

## Visual & Quantitative Analytics

### Microscopic Defect Evolution (OVITO Parametric Thermal Sweep)

#### 300K — Ambient Temperature (High Lattice Stability)
![OVITO 300K Analysis](ovito_snapshot(300k).jpg)

#### 600K — Intermediate Temperature (Early Defect Nucleation)
![OVITO 600K Analysis](ovito_snapshot(600k).jpg)

#### 900K — Extreme Temperature (Rapid Structural Breakdown)
![OVITO 900K Analysis](ovito_snapshot(900k).jpg)

### Macroscopic Stress-Strain Relationship (Excel Master Graph)
Made in Excel from the original data files, whose strain column was ~0 (see the note above). `python plot_stress_strain.py` redraws the curves with the rebuilt strain.

![Excel Stress Strain Graph](master_graph.png)
