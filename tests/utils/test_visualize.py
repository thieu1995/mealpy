import ntpath
from types import SimpleNamespace

import pytest

from mealpy.utils.visualize import linechart


@pytest.mark.parametrize("folder", ["José", "R&D", "a+b, c#", "图表", "nested/deep"])
@pytest.mark.parametrize("as_path", [True, False])
def test_chart_is_saved_in_the_requested_folder(tmp_path, folder, as_path):
    filename = tmp_path / folder / "chart"
    linechart.export_convergence_chart([3, 2, 1], filename=filename if as_path else str(filename), verbose=False)
    assert {path.name for path in (tmp_path / folder).iterdir()} == {"chart.png", "chart.pdf"}


def test_charts_with_non_ascii_names_do_not_overwrite_each_other(tmp_path):
    for name in ["收敛", "多样性"]:
        linechart.export_convergence_chart([3, 2, 1], filename=f"{tmp_path}/{name}", exts=(".png",), verbose=False)
    assert {path.name for path in tmp_path.iterdir()} == {"收敛.png", "多样性.png"}


def test_special_characters_are_removed_from_file_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    linechart.export_convergence_chart([3, 2, 1], filename="F1: a*b,(c)#1", exts=(".png",), verbose=False)
    linechart.export_convergence_chart([3, 2, 1], filename="run 10:30/chart", exts=(".png",), verbose=False)
    assert (tmp_path / "F1 ab(c)1.png").is_file()
    assert (tmp_path / "run 1030" / "chart.png").is_file()


def test_windows_drive_is_kept(monkeypatch):
    monkeypatch.setattr(linechart, "os", SimpleNamespace(path=ntpath, fspath=str))
    clean = linechart.__dict__["__clean_filename__"]
    assert clean("C:\\out\\run 10:30\\a:b") == "C:\\out\\run 1030\\ab"
    assert clean("C:/out/chart") == "C:/out\\chart"
    assert clean("hello/chart") == "hello\\chart"
