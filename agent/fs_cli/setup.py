from setuptools import setup, find_packages

setup(
    name="fs-cli",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "typer",
        "requests"
    ],
    entry_points={
        "console_scripts": [
            "fs=fs_cli.main:app"
        ]
    }
)