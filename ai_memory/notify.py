"""
Desktop notifications for conditions the user must act on (ADR-0022).

Today that's one: the LLM account is out of credit. Without an alert, three
outages went unnoticed for days, because the daemon only wrote to its logs.

Windows only: a toast through PowerShell's WinRT bridge, with no extra
dependencies. Elsewhere, and on any failure, it's a logged no-op. A
notification is a convenience; it must never take the daemon down.
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys

logger = logging.getLogger(__name__)

# Windows PowerShell's AppUserModelID: a registered app id is required for a
# toast to show, and this one exists on every Windows 10/11 install.
_APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"

# Title and body arrive through environment variables and are XML-escaped in
# PowerShell, so no text is ever spliced into the script itself.
_TOAST_PS = (
    "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, "
    "ContentType = WindowsRuntime] | Out-Null;"
    "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, "
    "ContentType = WindowsRuntime] | Out-Null;"
    "$t = [System.Security.SecurityElement]::Escape($env:AIMEM_TOAST_TITLE);"
    "$b = [System.Security.SecurityElement]::Escape($env:AIMEM_TOAST_BODY);"
    "$x = New-Object Windows.Data.Xml.Dom.XmlDocument;"
    "$x.LoadXml(\"<toast><visual><binding template='ToastGeneric'><text>$t</text>"
    "<text>$b</text></binding></visual></toast>\");"
    "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
    "$env:AIMEM_TOAST_APPID).Show([Windows.UI.Notifications.ToastNotification]::new($x))"
)


def toast(title: str, body: str) -> bool:
    """Show a desktop toast. Returns True if one was launched; never raises."""
    if sys.platform != "win32":
        logger.info("toast (not shown, non-Windows): %s — %s", title, body)
        return False
    env = {
        **os.environ,
        "AIMEM_TOAST_TITLE": title,
        "AIMEM_TOAST_BODY": body,
        "AIMEM_TOAST_APPID": _APP_ID,
    }
    try:
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
             "-Command", _TOAST_PS],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("toast failed: %s", exc)
        return False
