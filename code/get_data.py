"""Download the public datasets used in 'Exploratory Data Analysis: Look Before You Model' into ../data/.

Run once:  python get_data.py
Breast Cancer Wisconsin ships with scikit-learn (load_breast_cancer), so it is not downloaded.
"""
import io
import os
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

UCI = "https://archive.ics.uci.edu/static/public/"
ZIPS = {
    "Steel_industry_data.csv": UCI + "851/steel+industry+energy+consumption.zip",
    "household_power_consumption.txt":
        UCI + "235/individual+household+electric+power+consumption.zip",
    "secom.data": UCI + "179/secom.zip",
    "diabetic_data.csv":
        UCI + "296/diabetes+130-us+hospitals+for+years+1999-2008.zip",
    "SMSSpamCollection": UCI + "228/sms+spam+collection.zip",
}
OPENFLIGHTS = ("https://raw.githubusercontent.com/jpatokal/openflights/"
               "master/data/")
PENGUINS = ("https://raw.githubusercontent.com/mwaskom/seaborn-data/"
            "master/penguins.csv")

for name, url in ZIPS.items():
    if os.path.exists(os.path.join(DATA, name)):
        print("have", name)
        continue
    print("downloading", url)
    with urllib.request.urlopen(url) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA)

if not os.path.exists(os.path.join(DATA, "penguins.csv")):
    print("downloading", PENGUINS)
    urllib.request.urlretrieve(PENGUINS, os.path.join(DATA, "penguins.csv"))

for f in ("airports.dat", "routes.dat", "airlines.dat"):
    dst = os.path.join(DATA, "of_" + f)
    if not os.path.exists(dst):
        print("downloading", OPENFLIGHTS + f)
        urllib.request.urlretrieve(OPENFLIGHTS + f, dst)

print("done:", sorted(os.listdir(DATA)))
