"""Check every installed overlay archive against versioned PyPI release metadata."""
import concurrent.futures
import json
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]


def verify(package):
    name = package["metadata"]["name"]
    version = package["metadata"]["version"]
    download = package["download_info"]
    source = Path(unquote(urlsplit(download["url"]).path)).name
    sha256 = download["archive_info"]["hashes"]["sha256"]
    request = Request(f"https://pypi.org/pypi/{quote(name)}/{quote(version)}/json",
                      headers={"User-Agent": "AutoDL-VLA-provenance"})
    with build_opener(ProxyHandler({})).open(request, timeout=15) as response:
        release = json.load(response)
    if not any(item["filename"] == source and item["digests"]["sha256"] == sha256
               for item in release["urls"]):
        raise ValueError(f"Release hash mismatch: {source}")
    return {"name": name, "version": version, "filename": source, "sha256": sha256}


if __name__ == "__main__":
    report = json.loads((ROOT / "configs/training-install-report.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        verified = list(pool.map(verify, report["install"]))
    path = ROOT / "configs/training-pypi-verified.json"
    path.write_text(json.dumps(verified, indent=2) + "\n")
    print("OFFICIAL_PYPI_HASHES_OK", len(verified), path)
