"""Download real 10-K filings from SEC EDGAR -> data/raw_docs/ (public domain)."""
import json
import time
import urllib.request
from pathlib import Path

# SEC requires a descriptive User-Agent or it blocks you
HEADERS = {"User-Agent": "legal-doc-intelligence portfolio-project contact@example.com"}

COMPANIES = {
    "AAPL": "0000320193",   # Apple
    "MSFT": "0000789019",   # Microsoft
    "JPM":  "0000019617",   # JPMorgan Chase
    "WMT":  "0000104169",   # Walmart
    "PFE":  "0000078003",   # Pfizer
}

OUT_DIR = Path("data/raw_docs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def latest_10k(cik: str) -> dict:
    """Find the most recent 10-K accession number for a company."""
    data = get_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
    recent = data["filings"]["recent"]
    for form, accession, doc in zip(
        recent["form"], recent["accessionNumber"], recent["primaryDocument"]
    ):
        if form == "10-K":
            return {"accession": accession, "doc": doc}
    raise ValueError("No 10-K found")


def download(ticker: str, cik: str) -> None:
    info = latest_10k(cik)
    accession = info["accession"].replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/{info['doc']}"
    req = urllib.request.Request(url, headers=HEADERS)
    out = OUT_DIR / f"{ticker}_10k.htm"
    with urllib.request.urlopen(req, timeout=180) as r, open(out, "wb") as f:
        f.write(r.read())
    print(f"{ticker}: saved {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    time.sleep(0.5)  # be polite to SEC servers


if __name__ == "__main__":
    for ticker, cik in COMPANIES.items():
        try:
            download(ticker, cik)
        except Exception as e:
            print(f"{ticker}: FAILED - {type(e).__name__}: {e}")
    print("\nCorpus download complete. Check the data/raw_docs folder.")