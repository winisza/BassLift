"""Testy nie dotykają prawdziwej biblioteki utworów (server.py tworzy ją przy imporcie)."""
import atexit
import os
import shutil
import tempfile

if "BASSLIFT_LIBRARY_DIR" not in os.environ:
    os.environ["BASSLIFT_LIBRARY_DIR"] = tempfile.mkdtemp(prefix="basslift_test_library_")
    atexit.register(shutil.rmtree, os.environ["BASSLIFT_LIBRARY_DIR"], True)
