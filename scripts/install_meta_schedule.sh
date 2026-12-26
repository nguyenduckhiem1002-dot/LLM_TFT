#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLIST_SRC="$ROOT_DIR/scripts/launchd/com.llmtft.meta.plist"
PLIST_DST="$HOME/Library/LaunchAgents/com.llmtft.meta.plist"

mkdir -p "$HOME/Library/LaunchAgents" "$ROOT_DIR/.runtime/meta"
"$ROOT_DIR/.venv/bin/python" - "$PLIST_SRC" "$PLIST_DST" "$ROOT_DIR" <<'PYTHON'
import plistlib
import sys
from pathlib import Path

src, dst, root = sys.argv[1:]
job = plistlib.loads(Path(src).read_bytes())
for key in ("WorkingDirectory", "StandardOutPath", "StandardErrorPath"):
    job[key] = job[key].replace("__PROJECT_ROOT__", root)
job["ProgramArguments"][0] = str(Path(root) / ".venv/bin/python")
Path(dst).write_bytes(plistlib.dumps(job))
PYTHON
launchctl unload "$PLIST_DST" 2>/dev/null || true
launchctl load "$PLIST_DST"
echo "Installed and loaded $PLIST_DST (runs every 6h)."
