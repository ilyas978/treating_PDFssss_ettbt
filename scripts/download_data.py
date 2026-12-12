"""Download the FinanceBench subset used by this project.

Source: https://github.com/patronus-ai/financebench
The source repository shows no licence, so the files are downloaded here
instead of being committed. They land in data/financebench/, which Git ignores.

Usage:
    python scripts/download_data.py
"""
from pathlib import Path
from urllib.request import Request, urlopen

# Pinned commit: everyone who runs this script gets exactly the same files.
COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
BASE_URL = f"https://raw.githubusercontent.com/patronus-ai/financebench/{COMMIT}"

# The four annual reports with the most labelled questions (26 in total).
DOCS = [
    "AMD_2022_10K",
    "AMERICANEXPRESS_2022_10K",
    "BOEING_2022_10K",
    "PEPSICO_2022_10K",
]

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "financebench"

# remote path in the source repo -> local path under OUT_DIR
FILES = {f"pdfs/{doc}.pdf": f"pdfs/{doc}.pdf" for doc in DOCS}
FILES["data/financebench_open_source.jsonl"] = "questions.jsonl"


def download(remote: str, local: Path) -> None:
    if local.exists():
        print(f"skip   {local.name} (already there)")
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    request = Request(f"{BASE_URL}/{remote}", headers={"User-Agent": "python-urllib"})
    with urlopen(request, timeout=60) as response:
        content = response.read()
    local.write_bytes(content)
    print(f"saved  {local.name} ({len(content) / 1_048_576:.1f} MB)")


def main() -> None:
    for remote, local in FILES.items():
        download(remote, OUT_DIR / local)
    print(f"done: {OUT_DIR}")


if __name__ == "__main__":
    main()
