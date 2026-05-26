"""Allow ``python -m mcp_slow_server`` to boot the SSE server cleanly.

A dedicated ``__main__`` module avoids the ``RuntimeWarning`` that Python
emits when a package whose ``__init__`` already imports a submodule is
invoked via ``python -m package.submodule``. The reproducer scripts in
later steps prefer this form so their stderr stays empty unless the
server itself complains.
"""

from __future__ import annotations

from mcp_slow_server.server import main

if __name__ == "__main__":
    main()
