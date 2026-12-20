# Exploratory Data Analysis: Look Before You Model (companion code)

Companion code for *Exploratory Data Analysis: Look Before You Model* by Sanjiv Kumar Jha (a Step by Step book, 2026). Every number and figure in the book is printed by a script here.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
python get_data.py           # downloads the public datasets into ../data/; data is not shipped
python ch01.py               # one script per chapter, in any order
```

CPU is enough for every script. Data files are downloaded from their original publishers by `code/get_data.py` and are not redistributed here; see each source's own terms.

The code is released under the MIT License (`LICENSE`).

## Notes from the code folder

One script per chapter. Each recomputes every number printed in its chapter (text and tables) and redraws its figures into `../images/`.

## Setup

```bash
pip install pandas numpy scipy matplotlib \
    scikit-learn statsmodels pandera duckdb skrub \
    pyampute umap-learn cleanlab ruptures \
    sentence-transformers mlcroissant
# ch03.py caches the parsed household file as ../data/cache_household_C.pkl
python get_data.py        # downloads the public datasets into ../data/
python ch01.py            # then any chapter, in any order
```

| Script | Chapter | Dataset |
|---|---|---|
| `ch00_front.py` | Start here (the six-stage map) | none |
| `ch01.py` | 1. Start with the question | Steel industry energy consumption (UCI 851) |
| `ch02.py` | 2. Provenance and the audit | Household power (UCI 235); OpenFlights |
| `ch03.py` | 3. Missing data: diagnose, then decide | Diabetes 130-US hospitals (UCI 296); household power; SECOM |
| `ch04.py` | 4. One variable at a time | Palmer penguins, household power, steel plant, diabetes |
| `ch05.py` | 5. Relationships, and the traps in them | Palmer penguins, steel plant |
| `ch06.py` | 6. Time and telemetry | Household power |
| `ch07.py` | 7. Many variables: a biological dataset | Breast Cancer Wisconsin (bundled with scikit-learn) |
| `ch08.py` | 8. Beyond numbers: categories, text and places | Diabetes codes; SMS Spam Collection (UCI 228); OpenFlights |
| `ch09.py` | 9. Fit for use | Diabetes 130-US hospitals |
| `ch10.py` | 10. From EDA to a decision, end to end | SECOM semiconductor manufacturing (UCI 179) |
| `ch11.py` | 11. Checking an AI assistant's EDA | The book's own reference numbers |

`bookstyle.py` sets the figure style used in the book. The packages after pandera serve one section each (2.10 SQL on the file and profile, 3.3 Little's test cross-check, 7.8 UMAP, 7.10 confident learning, 10.3 change points, 8.5 text embeddings, 10.7 Croissant card); a script skips that part with a note if the package is missing. `ch08.py` downloads the all-MiniLM-L6-v2 embedding model on first run. `ch02.py` sets Python-backed strings so its memory sizes match the book whether or not pyarrow is installed. Numbers were last recomputed in December 2026 with pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, SciPy 1.18, statsmodels 0.15, skrub 0.12, cleanlab 2.9, mlcroissant 1.1, duckdb 2.0, ruptures 1.1 and sentence-transformers 6.3; memory sizes and a few library defaults differ on older versions. From scikit-learn 1.10, `IterativeImputer` imports directly from `sklearn.impute`, without the `enable_iterative_imputer` line that `ch03.py` uses.

Data licenses: the UCI datasets are CC BY 4.0; Palmer penguins is CC0; OpenFlights is ODbL (database) and DbCL (contents).
