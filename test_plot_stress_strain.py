"""Checks for plot_stress_strain.py. Run with `python -m pytest` or `python test_plot_stress_strain.py`."""
import contextlib
import csv
import io
import os
import sys
import tempfile

import numpy as np
import pytest

from plot_stress_strain import (
    STRAIN_PER_ROW,
    _check_image_name,
    _legend_labels,
    elastic_modulus,
    energy_to_peak,
    first_yield,
    has_yielded,
    load,
    main,
    temperature,
)


def _write(rows):
    fd, path = tempfile.mkstemp(suffix="_300K.txt")
    with os.fdopen(fd, "w") as f:
        f.write("# Fix print output for fix def_print\n")
        for s, p in rows:
            f.write(f"{s} {p}\n")
    return path


def test_load_rebuilds_all_zero_strain():
    path = _write([(0, 0.1), (1e-16, 0.2), (-5e-16, 0.3)])
    try:
        strain, stress, rebuilt = load(path)
    finally:
        os.remove(path)
    assert rebuilt
    assert np.allclose(strain, [0, STRAIN_PER_ROW, 2 * STRAIN_PER_ROW])
    assert np.allclose(stress, [0.1, 0.2, 0.3])


def test_load_keeps_real_strain():
    path = _write([(0, 0.1), (0.002, 0.2), (0.004, 0.3)])
    try:
        strain, _, rebuilt = load(path)
    finally:
        os.remove(path)
    assert not rebuilt
    assert np.allclose(strain, [0, 0.002, 0.004])


def test_load_rejects_header_only_file():
    # A run stopped before the first fix print leaves just the header line.
    path = _write([])
    try:
        with pytest.raises(ValueError, match="no strain/stress rows"):
            load(path)
    finally:
        os.remove(path)


def test_load_rejects_single_column():
    fd, path = tempfile.mkstemp(suffix="_300K.txt")
    with os.fdopen(fd, "w") as f:
        f.write("0.1\n0.2\n")
    try:
        with pytest.raises(ValueError):
            load(path)
    finally:
        os.remove(path)


def test_load_drops_nan_rows():
    # A run that blew up prints "nan" for -pzz; those rows must not reach
    # first_yield, where one nan would turn the running maximum into nan.
    path = _write([(0, 0.1), (0.002, 0.5), (0.004, "nan"), (0.006, "inf")])
    try:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            strain, stress, rebuilt = load(path)
    finally:
        os.remove(path)
    assert not rebuilt
    assert np.allclose(strain, [0, 0.002])
    assert np.allclose(stress, [0.1, 0.5])
    assert "dropped 2" in err.getvalue()
    assert first_yield(stress) == 1


def test_load_rebuilt_strain_skips_over_a_nan_row():
    # Old files have a ~0 strain column, so strain comes from the row
    # number. A nan row in the middle is dropped, but the rows after it keep
    # the strain of their place in the file.
    path = _write([(0, 0.1), (0, 0.2), (0, "nan"), (0, 0.4)])
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            strain, stress, rebuilt = load(path)
    finally:
        os.remove(path)
    assert rebuilt
    assert np.allclose(strain, [0, STRAIN_PER_ROW, 3 * STRAIN_PER_ROW])
    assert np.allclose(stress, [0.1, 0.2, 0.4])


def test_load_rejects_all_nan_file():
    path = _write([("nan", "nan"), ("nan", "nan")])
    try:
        with pytest.raises(ValueError, match="all nan"):
            load(path)
    finally:
        os.remove(path)


def test_main_skips_empty_file():
    # An empty file next to good ones is reported and skipped, not a crash.
    here = os.path.dirname(os.path.abspath(__file__))
    good = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "stress_strain_600K.txt")
        with open(empty, "w") as f:
            f.write("# Fix print output for fix def_print\n")
        out = os.path.join(tmp, "curves.png")
        err = io.StringIO()
        argv = sys.argv
        sys.argv = ["plot", "-o", out, good, empty]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                main()
        finally:
            sys.argv = argv
        assert "skipped" in err.getvalue() and "600K" in err.getvalue()
        assert os.path.exists(out)


def test_load_rejects_missing_file_and_folder():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(ValueError, match="no_such_300K.txt"):
            load(os.path.join(tmp, "no_such_300K.txt"))
        with pytest.raises(ValueError, match="folder"):
            load(tmp)


def test_load_names_the_file_for_unreadable_rows():
    # A header line without "#" and a last row cut short (a run killed
    # mid-write) both make numpy raise; the error must say which file.
    with tempfile.TemporaryDirectory() as tmp:
        header = os.path.join(tmp, "stress_strain_300K.txt")
        with open(header, "w") as f:
            f.write("strain stress\n0.000 0.1\n0.001 0.2\n")
        cut = os.path.join(tmp, "stress_strain_600K.txt")
        with open(cut, "w") as f:
            f.write("# Fix print output\n0.000 0.1\n0.001 0.2\n0.002\n")
        for path in (header, cut):
            with pytest.raises(ValueError, match="not a strain/stress table") as e:
                load(path)
            assert path in str(e.value)


def test_load_reads_files_with_a_utf8_byte_order_mark():
    # Notepad and PowerShell's Set-Content -Encoding utf8 start the file with
    # a BOM; it must not turn the comment line or the first value into junk.
    with tempfile.TemporaryDirectory() as tmp:
        commented = os.path.join(tmp, "stress_strain_300K.txt")
        with open(commented, "w", encoding="utf-8-sig") as f:
            f.write("# Fix print output\n0 0.1\n0 0.2\n0 0.3\n")
        bare = os.path.join(tmp, "stress_strain_600K.txt")
        with open(bare, "w", encoding="utf-8-sig") as f:
            f.write("0.000 0.1\n0.001 0.2\n0.002 0.3\n")
        strain, stress, rebuilt = load(commented)
        assert rebuilt and list(stress) == [0.1, 0.2, 0.3]
        strain, stress, rebuilt = load(bare)
        assert not rebuilt and list(strain) == [0.0, 0.001, 0.002]


def test_main_prints_no_table_header_when_every_file_is_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "stress_strain_600K.txt")
        with open(empty, "w") as f:
            f.write("# Fix print output for fix def_print\n")
        out, err = io.StringIO(), io.StringIO()
        argv = sys.argv
        sys.argv = ["plot", "--no-plot", empty, os.path.join(tmp, "gone.txt")]
        try:
            with contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err), pytest.raises(SystemExit):
                main()
        finally:
            sys.argv = argv
    assert out.getvalue() == ""
    assert "none of the files had any data rows" in err.getvalue()
    assert "gone.txt: file not found" in err.getvalue()


def test_main_skips_missing_file():
    # A mistyped name is reported and skipped; the good curve is still analysed.
    here = os.path.dirname(os.path.abspath(__file__))
    good = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        missing = os.path.join(tmp, "stress_strain_60OK.txt")
        out_csv = os.path.join(tmp, "summary.csv")
        err = io.StringIO()
        argv = sys.argv
        sys.argv = ["plot", "-o", os.path.join(tmp, "c.png"), "--csv", out_csv, good, missing]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                main()
        finally:
            sys.argv = argv
        with open(out_csv, newline="") as f:
            rows = list(csv.DictReader(f))
    assert "skipped" in err.getvalue() and "60OK" in err.getvalue()
    assert [r["temperature_K"] for r in rows] == ["300"]


def test_main_writes_summary_csv():
    here = os.path.dirname(os.path.abspath(__file__))
    files = [os.path.join(here, f"stress_strain_{t}K.txt") for t in (900, 300, 600)]
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = os.path.join(tmp, "summary.csv")
        argv = sys.argv
        sys.argv = ["plot", "-o", os.path.join(tmp, "curves.png"), "--csv", out_csv, *files]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                main()
        finally:
            sys.argv = argv
        with open(out_csv, newline="") as f:
            rows = list(csv.DictReader(f))
    assert [r["temperature_K"] for r in rows] == ["300", "600", "900"]
    assert list(rows[0]) == [
        "file", "temperature_K", "elastic_modulus_GPa",
        "yield_peak_GPa", "strain_at_peak", "energy_to_peak_GJ_per_m3",
        "strain_rebuilt", "yielded", "max_stress_GPa", "fit_past_peak",
    ]
    assert [r["fit_past_peak"] for r in rows] == ["False", "False", "False"]
    assert [r["yielded"] for r in rows] == ["True", "True", "True"]
    assert [round(float(r["elastic_modulus_GPa"]), 1) for r in rows] == [70.2, 57.2, 50.1]
    assert [round(float(r["yield_peak_GPa"]), 2) for r in rows] == [9.46, 7.45, 5.07]
    assert [round(float(r["energy_to_peak_GJ_per_m3"]), 3) for r in rows] == [0.569, 0.439, 0.228]
    # 600 K and 900 K climb again after yielding, above their first peak.
    assert [round(float(r["max_stress_GPa"]), 2) for r in rows] == [9.46, 8.01, 6.37]


def test_main_writes_csv_as_utf8_for_non_ascii_paths():
    # Stand in for a Windows code page that cannot encode the folder name:
    # the CSV must still be written, as UTF-8, whatever the locale says.
    import builtins

    real_open = builtins.open

    def cp1252_open(file, mode="r", *a, **kw):
        if "w" in mode and "b" not in mode and kw.get("encoding") is None:
            kw["encoding"] = "cp1252"
        return real_open(file, mode, *a, **kw)

    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        runs = os.path.join(tmp, "\u0924\u093e\u092a")  # Devanagari folder name
        os.mkdir(runs)
        data = os.path.join(runs, "stress_strain_300K.txt")
        with open(os.path.join(here, "stress_strain_300K.txt")) as src, \
                open(data, "w") as dst:
            dst.write(src.read())
        out_csv = os.path.join(tmp, "summary.csv")
        builtins.open = cp1252_open
        try:
            _run_main("--no-plot", "--csv", out_csv, data)
        finally:
            builtins.open = real_open
        with open(out_csv, newline="", encoding="utf-8") as f:
            (row,) = list(csv.DictReader(f))
    assert row["file"] == data and row["temperature_K"] == "300"


def test_main_prints_non_ascii_paths_on_a_cp1252_stdout():
    # Stand in for Windows output redirected to a file or pipe, which uses
    # the cp1252 code page: the table must still print, with the folder
    # name escaped, instead of raising UnicodeEncodeError mid-table.
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        runs = os.path.join(tmp, "\u0924\u093e\u092a")  # Devanagari folder name
        os.mkdir(runs)
        data = os.path.join(runs, "stress_strain_300K.txt")
        with open(os.path.join(here, "stress_strain_300K.txt")) as src, \
                open(data, "w") as dst:
            dst.write(src.read())
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="cp1252")
        argv = sys.argv
        sys.argv = ["plot", "--no-plot", data]
        try:
            with contextlib.redirect_stdout(out):
                main()
        finally:
            sys.argv = argv
        out.flush()
        text = raw.getvalue().decode("cp1252")
    assert "\\u0924\\u093e\\u092a" in text
    assert "9.456" in text  # the 300 K yield peak still printed


def _run_main(*args):
    argv = sys.argv
    sys.argv = ["plot", *args]
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main()
    finally:
        sys.argv = argv


def test_main_drop_gpa_option():
    # With a huge threshold the curve never "drops", so the 600 K pick moves
    # from the first yield peak (7.45 GPa) to the later re-loading peak.
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_600K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = os.path.join(tmp, "summary.csv")
        _run_main("-o", os.path.join(tmp, "c.png"), "--csv", out_csv,
                  "--drop-gpa", "100", data)
        with open(out_csv, newline="") as f:
            (row,) = list(csv.DictReader(f))
    assert round(float(row["yield_peak_GPa"]), 2) == 8.01
    assert round(float(row["strain_at_peak"]), 3) == 0.232
    assert row["yielded"] == "False"


def test_main_creates_missing_output_folders():
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        out_png = os.path.join(tmp, "results", "plots", "curves.png")
        out_csv = os.path.join(tmp, "results", "tables", "summary.csv")
        _run_main("-o", out_png, "--csv", out_csv, data)
        assert os.path.exists(out_png)
        assert os.path.exists(out_csv)


def test_main_skips_repeated_files():
    # The same file named twice (once through a different spelling) gives one row.
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    again = os.path.join(here, ".", "stress_strain_300K.txt")
    other = os.path.join(here, "stress_strain_600K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = os.path.join(tmp, "summary.csv")
        _run_main("-o", os.path.join(tmp, "c.png"), "--csv", out_csv,
                  data, other, again)
        with open(out_csv, newline="") as f:
            rows = list(csv.DictReader(f))
    assert [r["temperature_K"] for r in rows] == ["300", "600"]
    assert rows[0]["file"] == data


def test_main_rejects_non_positive_drop_gpa():
    with pytest.raises(SystemExit):
        _run_main("--drop-gpa", "0")


def test_main_fit_strain_option():
    # A narrower fit window changes the 300 K modulus; too narrow a window
    # (fewer than three points) leaves the CSV cell empty instead of crashing.
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = os.path.join(tmp, "summary.csv")
        _run_main("-o", os.path.join(tmp, "c.png"), "--csv", out_csv,
                  "--fit-strain", "0.01", data)
        with open(out_csv, newline="") as f:
            (row,) = list(csv.DictReader(f))
        strain, stress, _ = load(data)
        assert float(row["elastic_modulus_GPa"]) == pytest.approx(
            elastic_modulus(strain, stress, 0.01), abs=0.01)
        _run_main("-o", os.path.join(tmp, "c.png"), "--csv", out_csv,
                  "--fit-strain", "0.0015", data)
        with open(out_csv, newline="") as f:
            (row,) = list(csv.DictReader(f))
        assert row["elastic_modulus_GPa"] == ""


def test_main_flags_a_fit_window_past_the_yield_peak():
    # The 900 K yield peak is at 0.092 strain: a 0.1 fit window takes in
    # plastic flow and is marked, the default 0.02 window is not.
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_900K.txt")
    note = "modulus fit window reaches past the yield peak"
    for fit, flagged in (("0.1", True), ("0.02", False)):
        out = io.StringIO()
        argv = sys.argv
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = os.path.join(tmp, "summary.csv")
            sys.argv = ["plot", "--no-plot", "--fit-strain", fit,
                        "--csv", out_csv, data]
            try:
                with contextlib.redirect_stdout(out):
                    main()
            finally:
                sys.argv = argv
            with open(out_csv, newline="") as f:
                (row,) = list(csv.DictReader(f))
        assert (note in out.getvalue()) is flagged
        # The CSV carries the same mark, so a table read back from it does
        # not lose the warning.
        assert row["fit_past_peak"] == str(flagged)


def test_main_no_plot_writes_only_the_csv():
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        out_png = os.path.join(tmp, "c.png")
        out_csv = os.path.join(tmp, "summary.csv")
        _run_main("--no-plot", "-o", out_png, "--csv", out_csv, data)
        assert not os.path.exists(out_png)
        with open(out_csv, newline="") as f:
            (row,) = list(csv.DictReader(f))
    assert row["temperature_K"] == "300"


def test_main_table_columns_line_up_with_long_file_names():
    # A long path used to run into the E column, so its numbers no longer
    # sat under the header.
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        folder = os.path.join(tmp, "runs", "300K_old_equilibration")
        os.makedirs(folder)
        long_name = os.path.join(folder, "stress_strain_300K.txt")
        with open(os.path.join(here, "stress_strain_300K.txt")) as src, \
                open(long_name, "w") as dst:
            dst.write(src.read())
        short = os.path.join(here, "stress_strain_600K.txt")
        out = io.StringIO()
        argv = sys.argv
        sys.argv = ["plot", "--no-plot", long_name, short]
        try:
            with contextlib.redirect_stdout(out):
                main()
        finally:
            sys.argv = argv
    header, *rows = out.getvalue().splitlines()
    assert len(rows) == 2
    e_end = header.index("E (GPa)") + len("E (GPa)")
    for row in rows:
        # Each row's modulus ends exactly where the header's E column ends.
        assert row[e_end - 1] != " " and row[e_end] == " "
        assert row[:e_end].split()[-1].replace(".", "").isdigit()


def test_main_no_plot_notes_an_ignored_output_name():
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    for extra, noted in ((["-o", "curves.png"], True), ([], False)):
        err = io.StringIO()
        argv = sys.argv
        sys.argv = ["plot", "--no-plot", *extra, data]
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(err):
                main()
        finally:
            sys.argv = argv
        assert ("ignored with --no-plot" in err.getvalue()) is noted


def test_check_image_name():
    supported = {"png": "", "pdf": "", "svg": ""}
    assert _check_image_name("curves.png", supported) == "curves.png"
    assert _check_image_name("out/Curves.PDF", supported) == "out/Curves.PDF"
    assert _check_image_name("curves", supported) == "curves.png"
    with pytest.raises(ValueError, match=r"\.txt"):
        _check_image_name("curves.txt", supported)
    assert _check_image_name("results/", supported) == os.path.join(
        "results/", "stress_strain.png")


def test_main_saves_into_an_output_folder():
    # -o results/ used to save a hidden "results/.png", and -o naming an
    # existing folder crashed in savefig after the analysis.
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        _run_main("-o", tmp, data)
        assert os.listdir(tmp) == ["stress_strain.png"]
        new = os.path.join(tmp, "results") + os.sep
        _run_main("-o", new, data)
        assert os.listdir(new) == ["stress_strain.png"]


def test_main_rejects_unsupported_image_format_before_writing():
    # -o curves.txt used to crash in savefig after the CSV had been written.
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        out_csv = os.path.join(tmp, "summary.csv")
        with pytest.raises(SystemExit):
            _run_main("-o", os.path.join(tmp, "c.txt"), "--csv", out_csv, data)
        assert os.listdir(tmp) == []


def test_main_refuses_to_overwrite_an_input_file():
    # --csv pointed at a data file used to replace the simulation output
    # with the summary table.
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "stress_strain_300K.txt")
        with open(data, "w") as f:
            f.write("# Fix print output\n0 0.0\n0.001 0.07\n0.002 0.14\n")
        with open(data) as f:
            before = f.read()
        with pytest.raises(SystemExit):
            _run_main("--no-plot", "--csv", data, data)
        with pytest.raises(SystemExit):
            _run_main("--no-plot", "--csv",
                      os.path.join(tmp, ".", "stress_strain_300K.txt"), data)
        with open(data) as f:
            assert f.read() == before
        assert os.listdir(tmp) == ["stress_strain_300K.txt"]


def test_main_refuses_csv_and_plot_with_the_same_name():
    # --csv out.svg -o out.svg used to write the table and then save the
    # plot over it, so the CSV was silently lost.
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.svg")
        with pytest.raises(SystemExit):
            _run_main("-o", out, "--csv", out, data)
        # A bare name gets .png for -o and .csv for --csv, so they no
        # longer clash.
        bare = os.path.join(tmp, "summary")
        _run_main("-o", bare, "--csv", bare, data)
        assert sorted(os.listdir(tmp)) == ["summary.csv", "summary.png"]
        # With --no-plot nothing is drawn, so the same name is fine.
        _run_main("--no-plot", "-o", out, "--csv", out, data)
        with open(out, newline="") as f:
            assert next(csv.reader(f))[0] == "file"


def test_main_saves_the_csv_into_a_folder():
    # --csv <folder> used to fail with IsADirectoryError after the analysis.
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        _run_main("--no-plot", "--csv", tmp, data)
        new = os.path.join(tmp, "results") + os.sep
        _run_main("--no-plot", "--csv", new, data)
        assert sorted(os.listdir(tmp)) == ["results", "summary.csv"]
        for path in (os.path.join(tmp, "summary.csv"),
                     os.path.join(new, "summary.csv")):
            with open(path, newline="") as f:
                assert next(csv.reader(f))[0] == "file"


def test_main_adds_png_to_a_bare_output_name():
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        _run_main("-o", os.path.join(tmp, "curves"), data)
        assert os.listdir(tmp) == ["curves.png"]


def test_main_adds_csv_to_a_bare_csv_name():
    # --csv summary used to write a file named just "summary".
    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        _run_main("--no-plot", "--csv", os.path.join(tmp, "summary"), data)
        # A name that already has an extension is kept as it is.
        _run_main("--no-plot", "--csv", os.path.join(tmp, "table.tsv"), data)
        assert sorted(os.listdir(tmp)) == ["summary.csv", "table.tsv"]
        with open(os.path.join(tmp, "summary.csv"), newline="") as f:
            assert next(csv.reader(f))[0] == "file"


def test_main_rejects_non_positive_fit_strain():
    with pytest.raises(SystemExit):
        _run_main("--fit-strain", "-0.01")


def test_main_rejects_nan_and_inf_options():
    # float() parses these, and nan slipped past the "> 0" check.
    for opt in ("--drop-gpa", "--fit-strain"):
        for bad in ("nan", "inf", "-inf"):
            with pytest.raises(SystemExit):
                _run_main(opt, bad)


def test_first_yield_ignores_later_reloading_peak():
    # Rises to 9, drops to 3, then climbs to 10: the yield is the first peak.
    stress = np.array([0, 3, 6, 9, 8.5, 5, 3, 6, 10])
    assert first_yield(stress) == 3


def test_first_yield_without_a_drop_is_the_maximum():
    assert first_yield(np.array([0.0, 1.0, 2.0, 1.5])) == 2


def test_has_yielded():
    assert has_yielded(np.array([0.0, 3.0, 1.5, 2.0]))
    assert not has_yielded(np.array([0.0, 3.0, 2.5, 2.8]))
    assert has_yielded(np.array([0.0, 3.0, 2.5, 2.8]), drop_gpa=0.4)
    assert not has_yielded(np.array([0.0, 1.0, 2.0]))


def test_elastic_modulus_of_a_straight_line():
    strain = np.linspace(0, 0.05, 51)
    stress = 70.0 * strain
    stress[strain > 0.02] = 0.0  # past the fit window, must not count
    assert elastic_modulus(strain, stress) == pytest.approx(70.0)


def test_energy_to_peak_of_a_straight_line():
    # Linear elastic loading to 0.1 strain at 50 GPa: area = 0.5 * 0.1 * 5 = 0.25.
    strain = np.linspace(0, 0.1, 11)
    stress = 50 * strain
    assert energy_to_peak(strain, stress, 10) == pytest.approx(0.25)
    assert energy_to_peak(strain, stress, 0) == 0.0


def test_elastic_modulus_needs_three_points():
    assert elastic_modulus(np.array([0.0, 0.01]), np.array([0.0, 0.7])) is None


def test_elastic_modulus_needs_varying_strain():
    # A strain column stuck at one value gives no slope to fit: numpy either
    # returns garbage (non-zero value) or raises LinAlgError (all zeros).
    assert elastic_modulus(np.full(4, 0.01), np.array([1.0, 2.0, 3.0, 4.0])) is None
    assert elastic_modulus(np.zeros(4), np.array([1.0, 2.0, 3.0, 4.0])) is None


def test_committed_data_elastic_modulus():
    here = os.path.dirname(os.path.abspath(__file__))
    expected = {300: 70.2, 600: 57.2, 900: 50.1}  # table in the README
    for t, gpa in expected.items():
        strain, stress, _ = load(os.path.join(here, f"stress_strain_{t}K.txt"))
        assert abs(elastic_modulus(strain, stress) - gpa) < 0.1, t


def test_temperature_from_name():
    assert temperature("stress_strain_600K.txt") == 600
    assert temperature("curves.txt") is None


def test_legend_labels():
    files = ["stress_strain_600K.txt", "a/stress_strain_300K.txt",
             "b/stress_strain_300K.txt", "notes.txt"]
    assert _legend_labels(files) == {
        "stress_strain_600K.txt": "600 K",
        "a/stress_strain_300K.txt": "a/stress_strain_300K.txt",
        "b/stress_strain_300K.txt": "b/stress_strain_300K.txt",
        "notes.txt": "notes.txt",
    }


def test_temperature_lower_case_k():
    assert temperature("stress_strain_300k.txt") == 300
    assert temperature("cu_0k.txt") == 0
    # "k" starting a longer word is not a temperature
    assert temperature("run_12kpts.txt") is None


def test_temperature_ignores_the_folder():
    path = os.path.join("runs", "300K_old", "stress_strain_600K.txt")
    assert temperature(path) == 600
    assert temperature(os.path.join("900K", "curves.txt")) is None


def test_committed_data_yield_peaks():
    here = os.path.dirname(os.path.abspath(__file__))
    expected = {300: 9.46, 600: 7.45, 900: 5.07}  # table in the README
    for t, gpa in expected.items():
        _, stress, _ = load(os.path.join(here, f"stress_strain_{t}K.txt"))
        assert abs(stress[first_yield(stress)] - gpa) < 0.01, t


def test_main_reads_a_folder_argument():
    # A folder stands for the stress_strain_*K.txt files in it; other files
    # there are left alone.
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        runs = os.path.join(tmp, "runs")
        os.makedirs(runs)
        for t in (900, 300):
            with open(os.path.join(here, f"stress_strain_{t}K.txt")) as src, \
                    open(os.path.join(runs, f"stress_strain_{t}K.txt"), "w") as dst:
                dst.write(src.read())
        with open(os.path.join(runs, "notes.txt"), "w") as f:
            f.write("not data\n")
        out_csv = os.path.join(tmp, "summary.csv")
        _run_main("--no-plot", "--csv", out_csv, runs)
        with open(out_csv, newline="") as f:
            rows = list(csv.DictReader(f))
    assert [r["temperature_K"] for r in rows] == ["300", "900"]
    assert [round(float(r["yield_peak_GPa"]), 2) for r in rows] == [9.46, 5.07]


def test_main_reads_lower_case_k_files_from_a_folder():
    # stress_strain_600k.txt has a temperature (temperature() takes a lower-case
    # k), so a folder argument must pick it up along with the upper-case names.
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        for t, name in ((300, "stress_strain_300K.txt"), (600, "stress_strain_600k.txt")):
            with open(os.path.join(here, f"stress_strain_{t}K.txt")) as src, \
                    open(os.path.join(tmp, name), "w") as dst:
                dst.write(src.read())
        out_csv = os.path.join(tmp, "out", "summary.csv")
        _run_main("--no-plot", "--csv", out_csv, tmp)
        with open(out_csv, newline="") as f:
            rows = list(csv.DictReader(f))
    assert [r["temperature_K"] for r in rows] == ["300", "600"]
    assert [round(float(r["yield_peak_GPa"]), 2) for r in rows] == [9.46, 7.45]


def test_main_reports_a_folder_with_no_data_files():
    with tempfile.TemporaryDirectory() as tmp:
        argv = sys.argv
        sys.argv = ["plot", "--no-plot", tmp]
        err = io.StringIO()
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(err), pytest.raises(SystemExit):
                main()
        finally:
            sys.argv = argv
    assert "folder has no stress_strain_*K.txt files" in err.getvalue()


def test_main_legend_ignores_skipped_files():
    # A second 300 K file that turns out to be empty is skipped, so the one
    # 300 K curve left keeps its short "300 K" label instead of its path.
    import matplotlib.pyplot as plt

    here = os.path.dirname(os.path.abspath(__file__))
    good = os.path.join(here, "stress_strain_300K.txt")
    with tempfile.TemporaryDirectory() as tmp:
        empty = os.path.join(tmp, "stress_strain_300K.txt")
        with open(empty, "w") as f:
            f.write("# Fix print output for fix def_print\n")
        plt.close("all")
        _run_main("-o", os.path.join(tmp, "c.png"), good, empty)
        fig = plt.gcf()
        texts = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        plt.close(fig)
    assert texts == ["300 K"]


def test_main_hollow_marker_when_not_yielded():
    # 300 K yields with the default threshold (filled dot); with --drop-gpa
    # 100 it never drops that far, so its "peak" is drawn hollow.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    here = os.path.dirname(os.path.abspath(__file__))
    data = os.path.join(here, "stress_strain_300K.txt")
    faces = []
    with tempfile.TemporaryDirectory() as tmp:
        for extra in ([], ["--drop-gpa", "100"]):
            plt.close("all")
            _run_main("-o", os.path.join(tmp, "c.png"), *extra, data)
            marker = plt.gcf().axes[0].get_lines()[1]
            faces.append(marker.get_markerfacecolor())
            plt.close("all")
    assert faces[0] != "none"
    assert faces[1] == "none"


def test_main_default_glob_finds_both_k_cases():
    # With no file arguments main() searches the current folder. It must
    # pick up a lower-case k file next to the usual upper-case K ones, and
    # leave out files that are not stress_strain_*K.txt.
    import shutil

    here = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(os.path.join(here, "stress_strain_300K.txt"), tmp)
        shutil.copy(os.path.join(here, "stress_strain_900K.txt"),
                    os.path.join(tmp, "stress_strain_600k.txt"))
        shutil.copy(os.path.join(here, "stress_strain_900K.txt"),
                    os.path.join(tmp, "other_900K.txt"))
        os.chdir(tmp)
        try:
            _run_main("--no-plot", "--csv", "summary.csv")
            with open("summary.csv", newline="") as f:
                rows = list(csv.DictReader(f))
        finally:
            os.chdir(cwd)
    assert [r["file"] for r in rows] == [
        "stress_strain_300K.txt", "stress_strain_600k.txt"]
    assert [r["temperature_K"] for r in rows] == ["300", "600"]


def test_main_expands_a_wildcard_argument():
    # cmd and PowerShell do not expand stress_strain_*K.txt, so main() must:
    # the pattern stands for the matching files, and one matching nothing
    # is still reported by name and skipped.
    import shutil

    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp:
        for t in (900, 300):
            shutil.copy(os.path.join(here, f"stress_strain_{t}K.txt"), tmp)
        out_csv = os.path.join(tmp, "out", "summary.csv")
        argv = sys.argv
        sys.argv = ["plot", "--no-plot", "--csv", out_csv,
                    os.path.join(tmp, "stress_strain_*K.txt"),
                    os.path.join(tmp, "nothing_*.txt")]
        err = io.StringIO()
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(err):
                main()
        finally:
            sys.argv = argv
        with open(out_csv, newline="") as f:
            rows = list(csv.DictReader(f))
    assert [r["temperature_K"] for r in rows] == ["300", "900"]
    assert "nothing_*.txt: file not found" in err.getvalue()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
