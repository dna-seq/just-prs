"""An installed prs-ui has no rxconfig.py beside it; the launcher must still give Reflex one."""

import shutil
from pathlib import Path

from prs_ui import cli

PACKAGE = Path(cli.__file__).resolve().parent
CHECKOUT = PACKAGE.parent


def test_a_checkout_runs_where_it_is(tmp_path: Path) -> None:
    assert cli._reflex_app_dir(PACKAGE, tmp_path / "app") == CHECKOUT
    assert not (tmp_path / "app").exists()


def test_an_install_gets_an_app_folder_with_config_and_assets(tmp_path: Path) -> None:
    """Lay the package out as a wheel installs it: site-packages/prs_ui, nothing beside it."""
    site = tmp_path / "site-packages"
    installed = site / "prs_ui"
    shutil.copytree(PACKAGE, installed, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(CHECKOUT / "assets", installed / "assets")
    (installed / "_reflex").mkdir()
    shutil.copyfile(CHECKOUT / "rxconfig.py", installed / "_reflex" / "rxconfig.py")

    app = cli._reflex_app_dir(installed, tmp_path / "app")
    assert app == tmp_path / "app"
    assert (app / "rxconfig.py").read_text() == (CHECKOUT / "rxconfig.py").read_text()
    assert sorted(p.name for p in (app / "assets").iterdir()) == sorted(p.name for p in (CHECKOUT / "assets").iterdir())
    assert not (site / "rxconfig.py").exists() and not (site / ".web").exists()

    (app / "rxconfig.py").write_text("stale")
    cli._reflex_app_dir(installed, app)
    assert (app / "rxconfig.py").read_text() == (CHECKOUT / "rxconfig.py").read_text()


def test_the_wheel_ships_the_config() -> None:
    text = (CHECKOUT / "pyproject.toml").read_text()
    assert '"rxconfig.py" = "prs_ui/_reflex/rxconfig.py"' in text
