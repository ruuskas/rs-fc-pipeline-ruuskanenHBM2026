"""Utility functions for managing files."""

import os
import shutil


def clear_directory(dir_path: str):
    """Recursively remove files and folders in a directory."""
    for f in os.listdir(dir_path):
        file_path = os.path.join(dir_path, f)
        try:
            if os.path.isfile(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(e)


def check_exists(path: str, overwrite: bool):
    """Check if a file exists."""
    if os.path.exists(path) and not overwrite:
        raise RuntimeError(f'File {path} exists. To overwrite, set overwrite=True.')
