"""Plot the stress-strain curves and report the elastic modulus and first yield peak at each temperature.

Usage:
    python plot_stress_strain.py                 # all stress_strain_*K.txt here
    python plot_stress_strain.py -o curves.png stress_strain_300K.txt ...
    python plot_stress_strain.py runs/           # all stress_strain_*K.txt in runs/
    python plot_stress_strain.py "runs/*_300K.txt"   # wildcards work in cmd/PowerShell too
    python plot_stress_strain.py --csv summary.csv   # also save the table
    python plot_stress_strain.py --csv results/      # -> results/summary.csv
    python plot_stress_strain.py --drop-gpa 0.5      # stricter yield-drop threshold
    python plot_stress_strain.py --fit-strain 0.01   # fit E over the first 1% only
    python plot_stress_strain.py --no-plot --csv summary.csv  # table only

The table and CSV give, per curve, the elastic modulus, the first yield
peak and the strain at it, and the energy absorbed up to that peak. A curve
that never drops more than --drop-gpa below its maximum has not yielded; it
is flagged, and its "peak" is just the highest stress reached (drawn as a
hollow marker in the plot instead of a filled one). The CSV also
has the highest stress anywhere on the curve (max_stress_GPa), which is
above the yield peak when the curve climbs again after yielding. If
--fit-strain is at or past a curve's yield peak, the modulus fit takes in
plastic flow, so that row is marked in the table and has
fit_past_peak = True in the CSV. An --csv or -o name that
is one of the input files is refused, so a slip such as
`--csv stress_strain_300K.txt` cannot overwrite a simulation run, and so
is one --csv name that is also the -o name (the plot would replace the CSV).

Files written by the old version of in.cu_tensile.txt have a strain column
that is ~0 on every row (see the README). For those the strain is rebuilt
from the row number: one row every 100 steps of 1 fs at erate 0.01 ps^-1,
i.e. 0.001 strain per row.
"""
import argparse
import csv
import glob
import os
import re
import sys
import warnings

import numpy as np

STRAIN_PER_ROW = 0.001  # 100 steps * 0.001 ps * 0.01 ps^-1
# Data files to pick up when no files are named, or inside a folder argument.
# temperature() reads a lower-case k too (stress_strain_300k.txt, as in the
# OVITO snapshot names), so the search takes both; before, such a file was
# analysed when named on the command line but silently left out otherwise.
DATA_GLOB = "stress_strain_*[Kk].txt"


def load(path):
    """Return (strain, stress_GPa, rebuilt) for one fix-print file.

    Rows whose strain or stress is nan/inf (LAMMPS prints these once a run
    blows up) are dropped, so they cannot poison the running maximum or the
    modulus fit. Raises ValueError for a file with no usable data rows or
    fewer than two columns, e.g. the header-only file left behind when a
    LAMMPS run is stopped early, for a file that is missing or cannot be
    read (a mistyped name, a folder), and for one with a non-numeric line or
    a row cut short, always naming the file, so main() reports and skips it like an
    empty file instead of stopping the whole run with a traceback."""
    if os.path.isdir(path):
        raise ValueError(f"{path}: is a folder, not a data file")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # numpy's "Empty input file"
            # utf-8-sig skips the byte-order mark that Windows Notepad and
            # PowerShell's `Set-Content -Encoding utf8` put at the start of a
            # file. Before, numpy read it as part of the first value, so a
            # data file edited or re-saved that way was skipped as "not a
            # strain/stress table" (and its leading "# ..." line was not
            # seen as a comment).
            data = np.loadtxt(path, comments="#", ndmin=2, encoding="utf-8-sig")
    except FileNotFoundError as e:
        raise ValueError(f"{path}: file not found") from e
    except OSError as e:
        raise ValueError(f"{path}: cannot be read ({e.strerror or e})") from e
    except ValueError as e:
        # A text line without a leading # (e.g. a hand-written
        # "strain stress" header) or a last row cut short when a run was
        # killed mid-write. numpy's message names only the row and column,
        # so add the file: before, main() printed "skipped could not
        # convert string 'Step' to float64 ..." with no hint of which file.
        raise ValueError(f"{path}: not a strain/stress table ({e})") from e
    if data.shape[0] == 0 or data.shape[1] < 2:
        raise ValueError(f"{path}: no strain/stress rows found")
    finite = np.isfinite(data[:, 0]) & np.isfinite(data[:, 1])
    if not finite.any():
        raise ValueError(f"{path}: no strain/stress rows found (all nan/inf)")
    if not finite.all():
        print(f"{path}: dropped {np.count_nonzero(~finite)} nan/inf row(s)",
              file=sys.stderr)
    strain, stress = data[finite, 0], data[finite, 1]
    rebuilt = bool(np.all(np.abs(strain) < 1e-9)) and len(strain) > 1
    if rebuilt:
        # Use each kept row's position in the file, not in the filtered
        # array: a nan row in the middle must not shift every later row's
        # strain back by one step.
        strain = STRAIN_PER_ROW * np.nonzero(finite)[0]
    return strain, stress, rebuilt


def first_yield(stress, drop_gpa=1.0):
    """Index of the first yield peak: the highest stress before the curve first
    falls more than drop_gpa below its running maximum. Later re-loading peaks
    (the 600 K and 900 K curves climb again after 0.17 strain) are ignored."""
    running = np.maximum.accumulate(stress)
    dropped = np.nonzero(stress < running - drop_gpa)[0]
    end = dropped[0] if len(dropped) else len(stress)
    return int(np.argmax(stress[:end]))


def has_yielded(stress, drop_gpa=1.0):
    """True when the stress falls more than drop_gpa below its running maximum
    somewhere, i.e. the curve really yields. When it does not (a run stopped
    early, or a large --drop-gpa), first_yield() just returns the curve
    maximum, which is not a yield point and is flagged in the output."""
    running = np.maximum.accumulate(stress)
    return bool(np.any(stress < running - drop_gpa))


def elastic_modulus(strain, stress, max_strain=0.02):
    """Young's modulus in GPa: slope of a straight-line fit to the points with
    strain <= max_strain (the linear elastic part, well before the yield peak).
    Returns None when fewer than three points fall in that range, or when
    they all share one strain value (a stuck strain column): a slope cannot
    be fitted to those, and numpy would return a meaningless number or
    raise LinAlgError instead."""
    mask = (strain >= 0) & (strain <= max_strain)
    if np.count_nonzero(mask) < 3 or np.ptp(strain[mask]) == 0:
        return None
    return float(np.polyfit(strain[mask], stress[mask], 1)[0])


def energy_to_peak(strain, stress, peak):
    """Strain energy density absorbed up to index peak, in GJ/m^3 (GPa times
    strain): the trapezoid-rule area under the curve from the first point to
    the yield peak. It sums the elastic energy stored before yielding and is
    a simple way to compare how much work each temperature takes to yield."""
    if peak < 1:
        return 0.0
    s, p = strain[: peak + 1], stress[: peak + 1]
    return float(np.sum(np.diff(s) * (p[1:] + p[:-1]) / 2))


def temperature(path):
    """Temperature in K from the file name, e.g. stress_strain_600K.txt -> 600.
    Only the base name is looked at, so a folder such as runs/300K_old/ does
    not hide the real temperature, and the last NNNK in the name wins. A
    lower-case k counts too (stress_strain_300k.txt, as in the OVITO
    snapshot names), but only right after the digits and not inside a
    longer word, so run_12kpts.txt has no temperature."""
    found = re.findall(r"(\d+)[Kk](?![A-Za-z])", os.path.basename(path))
    return int(found[-1]) if found else None


def _make_parent_dir(path):
    """Create the folder an output file goes into, e.g. results/ for
    -o results/curves.png, so a fresh folder does not end the run with a
    FileNotFoundError after every curve has already been analysed."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _expand_folders(paths):
    """Replace each folder in paths by the stress_strain_*K.txt files in it,
    in name order, so `python plot_stress_strain.py runs/` works like running
    it inside runs/. Before, a folder was only reported as "is a folder" and
    skipped. A folder with no such files is reported and left out."""
    out = []
    for p in paths:
        if not os.path.isdir(p):
            out.append(p)
            continue
        found = sorted(glob.glob(os.path.join(glob.escape(p), DATA_GLOB)))
        if not found:
            print(f"skipped {p}: folder has no stress_strain_*K.txt files",
                  file=sys.stderr)
        out.extend(found)
    return out


def _expand_patterns(paths):
    """Expand wildcard arguments such as stress_strain_*K.txt, in name order.

    A Unix shell does this before Python starts, but the Windows shells (cmd
    and PowerShell) pass the pattern through as it is, so there the usage
    example `python plot_stress_strain.py stress_strain_*K.txt` was skipped
    as "file not found". An argument that is an existing file or folder is
    kept as it is, even if its name has a * or ? in it, and a pattern that
    matches nothing is kept too, so load() still reports it by name."""
    out = []
    for p in paths:
        if os.path.exists(p) or not glob.has_magic(p):
            out.append(p)
            continue
        found = sorted(glob.glob(p))
        out.extend(found if found else [p])
    return out


def _unique(paths):
    """Drop repeated input files, e.g. the 300 K file in
    `stress_strain_*K.txt stress_strain_300K.txt` or `./a.txt a.txt`, so a
    curve is not plotted twice and does not get two rows in the table and
    CSV. Paths count as the same file when they resolve to the same real
    path; the first spelling given is kept."""
    seen = set()
    out = []
    for p in paths:
        key = os.path.realpath(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _legend_labels(files):
    """Legend label for each file: "300 K" from the name, or the file path
    when the name has no temperature or another file has the same one (two
    runs at 300 K from different folders would otherwise both read "300 K"
    and could not be told apart in the plot)."""
    temps = [temperature(f) for f in files]
    return {
        f: f"{t} K" if t is not None and temps.count(t) == 1 else f
        for f, t in zip(files, temps)
    }


def _check_image_name(path, supported):
    """Return the image file name to save to, or raise ValueError.

    A name with no extension gets ".png" added: matplotlib saves such a name
    as PNG with ".png" appended anyway, so this keeps the "saved ..." message
    true. An extension matplotlib cannot write (e.g. -o curves.txt, or
    -o summary.csv by mistake) is rejected here, before any file is read,
    instead of ending the run with a traceback after the analysis.

    A folder (-o results/, or the name of an existing folder) gets the
    default name stress_strain.png inside it. Before, -o results/ became
    "results/.png", a hidden file, and -o results (an existing folder) made
    savefig fail with IsADirectoryError after the analysis had run."""
    if path.endswith(("/", os.sep)) or os.path.isdir(path):
        return os.path.join(path, "stress_strain.png")
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    if not ext:
        return path + ".png"
    if ext not in supported:
        raise ValueError(
            f"cannot save the plot as .{ext}; use one of: "
            + ", ".join(sorted(supported))
        )
    return path


def _safe_stdout():
    """Let the table print file names the console cannot encode.

    On Windows, output that is redirected or piped (`> table.txt`,
    `| findstr 300`) uses the locale code page, usually cp1252, so a path
    with a non-ASCII folder name (Hindi or Telugu letters, say) in the file
    column ended the run with UnicodeEncodeError halfway through the table.
    Such
    characters are now written as \\u escapes instead, as Python already
    does on stderr; the CSV keeps the real name (it is always UTF-8)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")


def main():
    _safe_stdout()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help="data files or folders (a folder "
                    "stands for its stress_strain_*K.txt files); "
                    "default: stress_strain_*K.txt here")
    ap.add_argument("-o", "--out", help="output image; the extension picks the format (.png, .pdf, .svg, "
             "...), a name with none gets .png, and a folder gets "
             "stress_strain.png inside it (default: stress_strain.png)")
    ap.add_argument("--csv", help="also write the printed table to this CSV file "
                    "(a name with no extension gets .csv, and a folder "
                    "gets summary.csv inside it)")
    ap.add_argument(
        "--drop-gpa", type=float, default=1.0,
        help="how far (GPa) the stress must fall below its running maximum "
             "to count as yielding (default 1.0)",
    )
    ap.add_argument(
        "--fit-strain", type=float, default=0.02,
        help="fit the elastic modulus over strain 0..this value "
             "(default 0.02, i.e. the first 2%%)",
    )
    ap.add_argument(
        "--no-plot", action="store_true",
        help="only print the table (and write --csv); do not draw or save "
             "the image, so matplotlib is not needed",
    )
    args = ap.parse_args()
    # float() accepts "nan" and "inf", and nan <= 0 is False, so check for
    # finite values too: --drop-gpa nan made every curve "not yielded" and
    # --fit-strain inf fitted the modulus over the whole curve, both silently.
    if not np.isfinite(args.drop_gpa) or args.drop_gpa <= 0:
        ap.error("--drop-gpa must be a number greater than 0")
    if not np.isfinite(args.fit_strain) or args.fit_strain <= 0:
        ap.error("--fit-strain must be a number greater than 0")

    if args.files:
        files = _unique(_expand_folders(_expand_patterns(args.files)))
    else:
        files = glob.glob(DATA_GLOB)
    files.sort(key=lambda f: (temperature(f) is None, temperature(f) or 0, f))
    if not files:
        ap.error("no stress_strain_*K.txt files found")
    if args.csv and (args.csv.endswith(("/", os.sep)) or os.path.isdir(args.csv)):
        # Like -o, a folder gets a default file name inside it. Before,
        # --csv results/ ended the run with IsADirectoryError after every
        # curve had been analysed.
        args.csv = os.path.join(args.csv, "summary.csv")
    elif args.csv and not os.path.splitext(args.csv)[1]:
        # Like -o, a bare name gets the extension added: --csv summary used
        # to write a file called just "summary", which Excel and the file
        # manager do not open as a table.
        args.csv += ".csv"
    inputs = {os.path.realpath(f) for f in files}
    if args.csv and os.path.realpath(args.csv) in inputs:
        ap.error(f"--csv {args.csv} is one of the input files; "
                 "writing the table there would overwrite its data")

    if args.no_plot and args.out is not None:
        # Say so rather than leave the user looking for an image that was
        # never drawn.
        print(f"note: -o/--out {args.out} is ignored with --no-plot; "
              "no image is saved", file=sys.stderr)
    if args.out is None:
        args.out = "stress_strain.png"

    ax = None
    if not args.no_plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        try:
            args.out = _check_image_name(
                args.out, fig.canvas.get_supported_filetypes())
        except ValueError as e:
            ap.error(f"-o/--out: {e}")
        if os.path.realpath(args.out) in inputs:
            ap.error(f"-o/--out {args.out} is one of the input files")
        if args.csv and os.path.realpath(args.csv) == os.path.realpath(args.out):
            ap.error(f"--csv and -o/--out both name {args.out}; the plot "
                     "would be saved over the CSV table")
    # Widen the file column to the longest name, so a path such as
    # runs/300K_old/stress_strain_300K.txt does not push its numbers out
    # of line with the header and the other rows.
    loaded = []
    for f in files:
        try:
            loaded.append((f, *load(f)))
        except ValueError as e:
            print(f"skipped {e}", file=sys.stderr)
    if not loaded:
        # Stop before the table header: when every file was skipped, the
        # header used to be printed with no rows under it, which read as if
        # the analysis had run and found nothing.
        ap.error("none of the files had any data rows")
    fw = max(26, max(len(f) for f, *_ in loaded) + 2)
    print(f"{'file':<{fw}}{'E (GPa)':>9}{'yield peak (GPa)':>18}{'at strain':>11}"
          f"{'W (GJ/m3)':>11}")
    # Label from the files that loaded: a skipped (empty or missing) second
    # 300 K file must not turn the remaining 300 K curve's "300 K" label
    # into its full path.
    labels = _legend_labels([f for f, *_ in loaded])
    rows = []
    for f, strain, stress, rebuilt in loaded:
        i = first_yield(stress, args.drop_gpa)
        e = elastic_modulus(strain, stress, args.fit_strain)
        w = energy_to_peak(strain, stress, i)
        yielded = has_yielded(stress, args.drop_gpa)
        t = temperature(f)
        fit_past_peak = yielded and e is not None and strain[i] <= args.fit_strain
        rows.append({
            "file": f,
            "temperature_K": t if t is not None else "",
            "elastic_modulus_GPa": round(e, 2) if e is not None else "",
            "yield_peak_GPa": round(float(stress[i]), 4),
            "strain_at_peak": round(float(strain[i]), 4),
            "energy_to_peak_GJ_per_m3": round(w, 4),
            "strain_rebuilt": rebuilt,
            "yielded": yielded,
            "max_stress_GPa": round(float(np.max(stress)), 4),
            "fit_past_peak": fit_past_peak,
        })
        e_txt = f"{e:>9.1f}" if e is not None else f"{'-':>9}"
        note = "  (strain rebuilt from row number)" if rebuilt else ""
        if not yielded:
            note += "  (no yield drop found: peak is the curve maximum)"
        elif fit_past_peak:
            note += "  (modulus fit window reaches past the yield peak)"
        print(f"{f:<{fw}}{e_txt}{stress[i]:>18.3f}{strain[i]:>11.3f}{w:>11.3f}{note}")
        if ax is not None:
            (line,) = ax.plot(strain, stress, lw=1.2, label=labels[f])
            # A curve with no yield drop gets a hollow marker: its "peak" is
            # only the highest stress reached, as the table note says, and a
            # filled dot would read as a yield point in the plot.
            ax.plot(strain[i], stress[i], "o", ms=4, color=line.get_color(),
                    mfc=line.get_color() if yielded else "none")

    if args.csv:
        _make_parent_dir(args.csv)
        # Always UTF-8: the file column holds the paths as given, and on
        # Windows the default code page (cp1252) cannot encode names such
        # as runs/तापमान/..., which ended the run with UnicodeEncodeError
        # after every curve had been analysed.
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"saved {args.csv}")

    if ax is None:
        return
    ax.set_xlabel("Engineering strain")
    ax.set_ylabel("Stress (GPa)")
    ax.set_title("Cu tensile test, erate 0.01 ps$^{-1}$")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _make_parent_dir(args.out)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
