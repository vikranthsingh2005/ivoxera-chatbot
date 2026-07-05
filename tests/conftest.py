"""Test bootstrap: disable session persistence so test runs never write
test sessions into the production SQLite store (data/sessions.db).

Must run before config.py is imported, which is why this lives in conftest
rather than inside individual test modules.
"""

import os

os.environ["SESSION_DB_FILE"] = ""
