"""The register of credit institutions, how each licence ended and monthly balance sheets, all from cbr.ru.

- The web service CreditOrgInfo.asmx gives the register, the status of every institution, form 101 (the
  monthly balance sheet) as a time series of one account for all banks in one request, and form 135 (the
  prudential ratios) for one bank and one date.
- The section of the site on liquidation gives, for a bank that is closed, the order that ended its licence.

Nothing is stored in this repository. Download it into data/ with

    python -m bankfailures.data

That is about 2,500 requests, two a second at most. Every raw response is kept in data/raw/, so the download
can be restarted and continues from where it stopped.
"""

import gzip
import json
import ssl
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import certifi
import numpy as np
import pandas as pd

SERVICE = "https://www.cbr.ru/CreditInfoWebServ/CreditOrgInfo.asmx"
ORDERS = "https://www.cbr.ru/Queries/AjaxDataSource/31948?part=0&regnum={}"
ENVELOPE = ('<?xml version="1.0" encoding="utf-8"?><soap12:Envelope '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
            'xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
            'xmlns:soap12="http://www.w3.org/2003/05/soap-envelope"><soap12:Body>'
            '<{0} xmlns="http://web.cbr.ru/">{1}</{0}></soap12:Body></soap12:Envelope>')
DATA = Path(__file__).resolve().parent.parent / "data"
START, END = "2012-06-01", "2019-11-01"     # report dates of form 101
# Form 135 with the prudential ratios comes one bank and one date a request, so only three dates are taken
SNAPSHOTS = ["2017-01-01", "2018-01-01", "2019-01-01"]
RATIOS = {"Н1.0": "n1", "Н2": "n2", "Н3": "n3"}     # capital adequacy, instant and current liquidity

# Balance-sheet items: prefixes of the accounts of chapter A and the weights of their debit and credit
# balances. ITGAP is the total of the chapter.
CAPITAL = ("102", "105", "106", "107", "108", "109", "111", "706", "707", "708")
ITEMS = {
    "total": (("ITGAP",), 1, 0),
    # debit balances that are not assets: losses, expenses and own shares, settlements between branches,
    # claims on currency deals that are not settled yet
    "offsets": (CAPITAL + ("30302", "30306", "47408"), 1, 0),
    "equity": (CAPITAL, -1, 1),
    "profit": (("706",), -1, 1),            # income less expenses since the start of the year
    "retail": (("423", "426", "40817", "40820"), 0, 1),
    "interbank": (("30109", "30111", "312", "313", "314", "315", "316"), 0, 1),
    "cash": (("20202", "20208"), 1, 0),
    "accounts": (("30102", "30110", "30114"), 1, 0),
    "loans": (("452", "454", "455"), 1, 0),
    "overdue": (("45812", "45814", "45815"), 1, 0),
}


def fetch(name, url, body=None):
    """The file with a response of cbr.ru: taken from data/raw/ or requested, at most twice a second."""
    path = DATA / "raw" / f"{name}.gz"
    if not path.exists():
        # The site answers 403 to the default Python client
        headers = {"User-Agent": "Mozilla/5.0"}
        if body:
            headers["Content-Type"] = "application/soap+xml; charset=utf-8"
        request = urllib.request.Request(url, data=body and body.encode(), headers=headers)
        context = ssl.create_default_context(cafile=certifi.where())
        for pause in (0.5, 5, 30):      # now and then the site drops the connection or sends an empty page
            time.sleep(pause)
            try:
                with urllib.request.urlopen(request, timeout=900, context=context) as response:
                    content = response.read()
            except OSError:
                content = b""
            if content:
                break
        else:
            raise OSError(f"no response for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_bytes(gzip.compress(content))
        partial.rename(path)
    return path


def records(name, operation, arguments, tag):
    """Rows of the table `tag` in the answer of an operation of the web service, as dictionaries."""
    path = fetch(name, SERVICE, ENVELOPE.format(operation, arguments))
    with gzip.open(path) as stream:
        for _, element in ET.iterparse(stream):
            if element.tag == tag:
                yield {field.tag: field.text for field in element}
                element.clear()


def register():
    """Every credit institution the service knows: number, name, state (1 works, 2 licence revoked,
    0 closed) and the dates of registration, of revocation and of removal from the register."""
    found = records("register", "SearchByNameXML", "<NamePart>%</NamePart>", "EnumCredits")
    codes = [row["IntCode"] for row in found]
    rows = []
    for i in range(0, len(codes), 100):     # the service answers for 100 institutions at most
        arguments = "".join(f"<double>{code}</double>" for code in codes[i:i + 100])
        rows += records(f"status_{i:04d}", "CreditInfoByIntCodeExXML",
                        f"<InternalCodes>{arguments}</InternalCodes>", "CO")
    names = {"RegNumber": "bank", "OrgName": "name", "cistate": "state", "DateKGRRegistration": "registered",
             "licwithddate": "revoked", "cdin": "closed"}
    frame = pd.DataFrame(rows)[list(names)].rename(columns=names)
    for column in ["registered", "revoked", "closed"]:
        frame[column] = pd.to_datetime(frame[column].str[:10])
    return frame.astype({"bank": int, "state": int}).sort_values("bank").reset_index(drop=True)


def balances(banks):
    """Form 101 summed into the items above: one row per bank and report date, in thousands of roubles."""
    accounts = records("accounts", "Form101IndicatorsEnumXML", "", "EIND")
    prefixes = tuple(prefix for item in ITEMS.values() for prefix in item[0])
    codes = sorted({row["IndCode"] for row in accounts if row["IndChapter"] == "А"
                    and len(row["IndCode"]) == 5 and row["IndCode"].startswith(prefixes)})
    numbers = "".join(f'<anyType xsi:type="xsd:int">{bank}</anyType>' for bank in banks)
    sums = {}
    for n, code in enumerate(["ITGAP"] + codes):
        print(f"\rform 101, account {code} ({n + 1} of {len(codes) + 1})", end="", flush=True)
        arguments = (f"<CredorgNumbers>{numbers}</CredorgNumbers><IndCode>{code}</IndCode>"
                     f"<DateFrom>{START}T00:00:00</DateFrom><DateTo>{END}T00:00:00</DateTo>")
        for row in records(f"f101_{code}", "Data101FullExV2XML", arguments, "FDF"):
            if row["pln"] != "А":
                continue
            for item, (owned, debit, credit) in ITEMS.items():
                weight = debit if row["ap"] == "1" else credit
                if weight and code.startswith(owned):
                    key = (int(row["regn"]), row["dt"][:10], item)
                    sums[key] = sums.get(key, 0.0) + weight * float(row["iitg"])
    print()
    frame = pd.Series(sums).rename_axis(["bank", "date", "item"]).unstack("item")
    frame = frame[frame["total"].notna()].fillna(0.0).reset_index()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame[["bank", "date"] + list(ITEMS)]


def ratios(reports):
    """Prudential ratios in percent for the banks that have a balance sheet on a snapshot date."""
    wanted = reports[reports["date"].isin(pd.to_datetime(SNAPSHOTS))]
    rows = []
    for n, (bank, date) in enumerate(zip(wanted["bank"], wanted["date"], strict=True)):
        print(f"\rform 135, report {n + 1} of {len(wanted)}", end="", flush=True)
        arguments = f"<CredorgNumber>{bank}</CredorgNumber><OnDate>{date:%Y-%m-%d}T00:00:00</OnDate>"
        found = records(f"f135_{bank}_{date:%Y}", "Data135FormFullXML", arguments, "F135_3")
        rows.append({"bank": bank, "date": date} | {RATIOS[row["C3"]]: row.get("V3") for row in found
                                                    if row["C3"] in RATIOS})
    print()
    return pd.DataFrame(rows, columns=["bank", "date"] + list(RATIOS.values()))


def orders(banks):
    """The order that ended the licence of each bank: revocation or annulment, document id, file name."""
    rows = []
    for n, bank in enumerate(banks):
        print(f"\rorders, bank {n + 1} of {len(banks)}", end="", flush=True)
        with gzip.open(fetch(f"order_{bank}", ORDERS.format(bank))) as stream:
            for document in json.load(stream):
                rows.append({"bank": bank, "document": document["Doc_ID"], "title": document["Title"],
                             "file": document["Doc_filename"].strip().split("\\")[-1]})
    print()
    return pd.DataFrame(rows)


def interpolate(documents, known, dates):
    """Dates of orders by their document ids, which grow with time, from orders with known dates."""
    order = np.argsort(known)
    days = dates.astype("datetime64[D]").astype(float)
    days = np.interp(documents, np.asarray(known, float)[order], days[order])
    return days.round().astype("int64").astype("datetime64[D]")


def exits(banks, documents):
    """How and when each bank left: exit is 'revoked', 'other' (voluntary liquidation, merger) or 'none'.

    The service dates a revocation only while the bank is being wound up. For a bank that is already closed
    the date is read from the name of the file with the order, and if it is not there it is interpolated
    from the document id between orders with known dates. A closed bank without an order was merged into
    another one and left on the day it was struck off the register.
    """
    documents = documents[documents["title"].str.contains("отзыв|аннулир")]
    frame = banks.join(documents.sort_values("document").groupby("bank").first(), on="bank")
    written = frame["file"].str.extract(r"(\d\d)-(\d\d)-(\d\d)\D*\.\w+$")
    written = pd.to_datetime("20" + written[2] + written[1] + written[0], format="%Y%m%d", errors="coerce")
    date = frame["revoked"].fillna(written)
    known, unknown = date.notna() & frame["document"].notna(), date.isna() & frame["document"].notna()
    date[unknown] = interpolate(frame.loc[unknown, "document"], frame.loc[known, "document"],
                                date[known].to_numpy())
    voluntary = frame["title"].str.contains("аннулир", na=False)
    other = voluntary | (date.isna() & (frame["state"] == 0))
    frame["exit"] = np.select([other, date.notna()], ["other", "revoked"], "none")
    frame["exit_date"] = date.fillna(frame["closed"].where(other))
    frame["source"] = np.select([frame["revoked"].notna(), written.notna(), unknown, other],
                                ["service", "file", "id", "register"], "")
    return frame[["bank", "name", "registered", "exit", "exit_date", "source", "document"]]


def download():
    listed = register()
    listed = listed[(listed["state"] != 0) | (listed["closed"] >= START)]
    reports = balances(listed["bank"].tolist())
    reports.to_csv(DATA / "reports.csv", index=False)
    reporting = listed[listed["bank"].isin(reports["bank"])]
    documents = orders(reporting.loc[reporting["state"] != 1, "bank"].tolist())
    exits(reporting, documents).to_csv(DATA / "banks.csv", index=False)
    ratios(reports).to_csv(DATA / "ratios.csv", index=False)
    print(f"data/reports.csv  {len(reports)} reports of {reports['bank'].nunique()} banks")
    print(f"data/banks.csv    {len(reporting)} banks")


def load():
    """The tables made by exits(), balances() and ratios()."""
    if not (DATA / "ratios.csv").exists():
        raise FileNotFoundError(f"{DATA} is empty, run: python -m bankfailures.data")
    banks = pd.read_csv(DATA / "banks.csv", parse_dates=["registered", "exit_date"])
    reports = pd.read_csv(DATA / "reports.csv", parse_dates=["date"])
    return banks, reports, pd.read_csv(DATA / "ratios.csv", parse_dates=["date"])


if __name__ == "__main__":
    download()
