"""PyInstaller entry for the standalone autovj.app (GUI + --run-cli router)."""

import sys

from autovj.gui import main

if __name__ == "__main__":
    sys.exit(main())
