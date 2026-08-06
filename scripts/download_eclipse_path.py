"""Download NASA's 2026 eclipse path table as a pinned JSON asset."""

import html
import json
import re
import urllib.request
from pathlib import Path

URL = "https://eclipse.gsfc.nasa.gov/SEpath/SEpath2001/SE2026Aug12Tpath.html"
OUTPUT = Path(__file__).parents[1] / "src/ecmwf_charts/assets/eclipse_path_2026-08-12.json"

_ROW = re.compile(
    r"^\s*(?P<time>\d{2}:\d{2}|Limits)\s+"
    r"(?P<nlat>-|\d+\s+\d+\.\d+[NS])\s+(?P<nlon>-|\d+\s+\d+\.\d+[EW])\s+"
    r"(?P<slat>-|\d+\s+\d+\.\d+[NS])\s+(?P<slon>-|\d+\s+\d+\.\d+[EW])\s+"
    r"(?P<clat>\d+\s+\d+\.\d+[NS])\s+(?P<clon>\d+\s+\d+\.\d+[EW])\s+"
    r"(?P<ratio>\d+\.\d+)\s+(?P<alt>-?\d+)\s+(?P<azm>-|\d+)\s+"
    r"(?P<width>\d+)\s+(?P<duration>\S+)\s*$"
)


def _coordinate(degrees: str, minutes: str, direction: str) -> float:
    value = float(degrees) + float(minutes) / 60
    if direction in "SW":
        value = -value
    return value


def _parse_coordinate(value: str) -> float:
    match = re.fullmatch(r"(\d+)\s+(\d+\.\d+)([NS EW])", value)
    if not match:
        raise ValueError(f"invalid coordinate {value!r}")
    return _coordinate(*match.groups())


def _point(latitude: str, longitude: str) -> list[float] | None:
    if latitude == "-" and longitude == "-":
        return None
    return [_parse_coordinate(latitude), _parse_coordinate(longitude)]


def parse_path_page(source: str) -> dict:
    source = html.unescape(source)
    pre = re.search(r"<pre>(.*?)</pre>", source, re.DOTALL | re.IGNORECASE)
    if pre is None:
        raise ValueError("NASA path table <pre> not found")

    rows = []
    for line in pre.group(1).splitlines():
        match = _ROW.match(line)
        if match is None:
            continue
        values = match.groupdict()
        rows.append({
            "utc": None if values["time"] == "Limits" else values["time"],
            "northern_limit": _point(values["nlat"], values["nlon"]),
            "southern_limit": _point(values["slat"], values["slon"]),
            "centreline": _point(values["clat"], values["clon"]),
            "diameter_ratio": float(values["ratio"]),
            "sun_altitude": int(values["alt"]),
            "sun_azimuth": None if values["azm"] == "-" else int(values["azm"]),
            "path_width_km": int(values["width"]),
            "central_duration": values["duration"],
        })
    if not rows:
        raise ValueError("NASA path table contained no data rows")
    for index, row in enumerate(rows):
        if row["utc"] is None:
            nearest = min(
                (candidate for candidate in range(len(rows))
                 if rows[candidate]["utc"] is not None),
                key=lambda candidate: abs(candidate - index),
            )
            row["utc"] = rows[nearest]["utc"]
        for field in ("northern_limit", "southern_limit"):
            if row[field] is None:
                nearest = min(
                    (candidate for candidate in range(len(rows))
                     if rows[candidate][field] is not None),
                    key=lambda candidate: (abs(candidate - index), candidate < index),
                )
                row[field] = rows[nearest][field]
    return {"source_url": URL, "rows": rows}


def main() -> None:
    with urllib.request.urlopen(URL, timeout=30) as response:
        page = response.read().decode("utf-8")
    OUTPUT.write_text(json.dumps(parse_path_page(page), indent=2) + "\n")
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
