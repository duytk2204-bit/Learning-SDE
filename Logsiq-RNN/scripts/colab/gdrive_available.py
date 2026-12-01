"""Check whether public Google Drive files can currently be downloaded.

    python scripts/colab/gdrive_available.py --ids <id> [<id> ...]     # exit code 0 = all available
    python scripts/colab/gdrive_available.py --ids <id> --wait 30      # re-check every 30 min until available

Large popular files (such as the NTU RGB+D skeleton archives) are sometimes blocked for up
to 24 hours with "Too many users have viewed or downloaded this file recently".  Checking
first avoids renting a GPU runtime for nothing.  The check follows the same steps as a real
download up to the response headers and then closes the connection: nothing is downloaded.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

QUOTA_MARKERS = ("Too many users have viewed or downloaded this file recently", "uc-error-subcaption")
HEADERS = {"User-Agent": "Mozilla/5.0"}


def status(file_id: str, timeout: float = 60.0) -> str:
    """Return ``"available"``, ``"blocked"`` or ``"unknown: <reason>"``."""
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    url = "https://drive.google.com/uc?" + urllib.parse.urlencode({"id": file_id, "export": "download"})
    try:
        for _ in range(3):  # landing page -> confirmation form -> file
            with opener.open(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as response:
                if response.headers.get("Content-Disposition"):
                    return "available"  # the file itself is being served: stop here
                page = response.read(500_000).decode("utf-8", errors="replace")
            if any(marker in page for marker in QUOTA_MARKERS):
                return "blocked"
            form = re.search(r'<form[^>]*id="download-form"[^>]*action="([^"]+)"', page)
            if form is None:
                return "unknown: no download form in the page"
            fields = dict(re.findall(r'<input[^>]*type="hidden"[^>]*name="([^"]+)"[^>]*value="([^"]*)"', page))
            url = form.group(1).replace("&amp;", "&") + "?" + urllib.parse.urlencode(fields)
        return "unknown: too many confirmation steps"
    except urllib.error.HTTPError as exc:
        return f"unknown: HTTP {exc.code}"
    except Exception as exc:  # network problems etc.
        return f"unknown: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", nargs="+", required=True, help="Google Drive file ids")
    parser.add_argument("--wait", type=float, default=None, metavar="MINUTES",
                        help="keep checking at this interval until every file is available")
    args = parser.parse_args()
    while True:
        states = {file_id: status(file_id) for file_id in args.ids}
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{stamp}] " + "; ".join(f"{file_id}: {state}" for file_id, state in states.items()), flush=True)
        if all(state == "available" for state in states.values()):
            sys.exit(0)
        if args.wait is None:
            sys.exit(1)
        time.sleep(args.wait * 60)


if __name__ == "__main__":
    main()
