"""Render / install the launchd agent that runs the daily forward job.

uv run scripts/fwd_launchd.py [--print | --install | --uninstall]
"""

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

from volj.gate import REPO_ROOT

LABEL = "com.jepaoptions.fwd"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
PMSET = "sudo pmset repeat wakeorpoweron MTWRF 12:35:00"


def render_plist(uv: str, repo: Path) -> str:
    repo = Path(repo)
    args = "".join(f"\n    <string>{escape(a)}</string>" for a in
                   (uv, "run", "--frozen", "scripts/fwd.py", "--stage", "run"))
    days = "".join(f"\n    <dict><key>Weekday</key><integer>{d}</integer>"
                   f"<key>Hour</key><integer>12</integer><key>Minute</key><integer>40</integer></dict>"
                   for d in range(1, 6))
    log = escape(str(repo / "outputs" / "fwd" / "launchd.log"))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array>{args}
  </array>
  <key>WorkingDirectory</key><string>{escape(str(repo))}</string>
  <key>StartCalendarInterval</key>
  <array>{days}
  </array>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict>
</plist>
"""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--install", action="store_true")
    g.add_argument("--uninstall", action="store_true")
    g.add_argument("--print", action="store_true", dest="show")
    args = ap.parse_args(argv)
    uv = shutil.which("uv") or ""
    if not uv:
        raise RuntimeError("uv not found on PATH")
    uv = str(Path(uv).resolve())
    domain = f"gui/{os.getuid()}"
    if args.install:
        (REPO_ROOT / "outputs" / "fwd").mkdir(parents=True, exist_ok=True)
        PLIST.parent.mkdir(parents=True, exist_ok=True)
        PLIST.write_text(render_plist(uv, REPO_ROOT))
        try:  # reinstall: drop any loaded copy first; failure just means it was not loaded
            subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], check=False)
        except Exception:
            pass
        subprocess.run(["launchctl", "bootstrap", domain, str(PLIST)], check=True)
        print(f"installed {PLIST}")
    elif args.uninstall:
        subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], check=False)
        PLIST.unlink(missing_ok=True)
        print(f"removed {PLIST}")
    else:
        print(render_plist(uv, REPO_ROOT))
    print(f"\nWake the Mac before the run (run this yourself, not executed here):\n  {PMSET}")


if __name__ == "__main__":
    main()
