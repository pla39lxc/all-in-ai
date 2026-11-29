import typer
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fs_cli.commands import drive, dir, file
app = typer.Typer()

app.add_typer(drive.app, name="drive")
app.add_typer(dir.app, name="dir")
app.add_typer(file.app, name="file")


if __name__ == "__main__":
    app()