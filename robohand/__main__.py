"""Start Camera Studio, or browser replay on a Linux server without a display."""
import os
import sys

if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    from .replay.web import main
else:
    from .ui.studio import main

main()
