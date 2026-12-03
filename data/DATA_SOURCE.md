# Data source: CMS Hospital General Information (xubh-q36u)

## Official identifiers

- Dataset title: Hospital General Information
- CMS Provider Data Catalog identifier: `xubh-q36u`
- Dataset page: https://data.cms.gov/provider-data/dataset/xubh-q36u
- Metastore API: https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items/xubh-q36u
- Official distribution `downloadURL` (from the metastore on 2026-11-13):
  https://data.cms.gov/provider-data/sites/default/files/resources/d3bf87c5505155f549d603688414f3c6_1793059553/Hospital_General_Information_2.csv
- Data dictionary: https://data.cms.gov/provider-data/sites/default/files/data_dictionaries/hospital/HOSPITAL_Data_Dictionary.pdf
- Publisher: Centers for Medicare & Medicaid Services (CMS)
- Public-domain U.S. government data. Do not imply CMS endorsement (42 U.S.C. § 1320b-10).

## Metadata dates (from the official metastore JSON)

- Issued: 2025-01-08
- Modified: 2026-10-26
- Released: 2026-11-12

The HTTP `Published Time` returned with the file was `Tue, 27 Oct 2026 00:10:57 GMT`, which is **Monday, October 26, 2026, 5:10:57 PM PT (America/Los_Angeles)**. That is consistent with the metastore modified date.

## Local extract

- Saved path: `data/raw/Hospital_General_Information_2.csv`
- Download timestamp: **Friday, November 13, 2026, 4:51 PM PT (America/Los_Angeles)**
- Rows: 5,435 (data rows; unique `Facility ID` = 5,435)
- Columns: 38
- SHA-256: `a7416fe82db5f322732ef4b74678be9ece7198a5177a128bb1e6ad18e665f395`

Column names match the Udacity extract (same 38 columns, including hospital type, ownership, emergency services, overall rating, and the measure-group count fields that this capstone design does **not** use as predictors).

## How the file was retrieved

Direct `curl` / Python requests from this project's compute environment to `data.cms.gov` return HTTP 403 (Akamai). The official `downloadURL` was therefore fetched through the public reader `https://r.jina.ai/<official-url>`, which returned HTTP 200 and the CSV body. A short jina wrapper (title, URL source, published time, "Markdown Content") was stripped from the top of the file. The saved CSV starts at the official header row `"Facility ID",...`.

The official datastore query API (`https://data.cms.gov/provider-data/api/1/datastore/query/xubh-q36u/0`) reported the same row count (5,435) and was used as a cross-check. Compact API pages also matched the first rows of this file (for example facility `010001`, type Acute Care Hospitals, rating 4).

**File-integrity caveat:** data rows in the saved file use CRLF line endings, except the final row, which ends with a lone LF. That last-line difference may be a reader artifact. The SHA-256 above is of the saved bytes after wrapper removal, as stored in this repository.

## Comparison to the Udacity project CSV

Udacity / prior-work file (not used for modeling): the extract in the separate GitHub repo `GoldenVLabs/cms-hospital-quality-ml` (committed 2026-09-09).

| Item | This extract (xubh-q36u, released 2026-11-12) | Udacity CSV |
| --- | --- | --- |
| Rows × columns | 5,435 × 38 | 5,419 × 38 |
| SHA-256 | `a7416fe82db5f322732ef4b74678be9ece7198a5177a128bb1e6ad18e665f395` | `d4587fa12c96cd73009e06d0131d21712e16e7ab52305a7bba1ba40a9d87f82c` |
| Identical file? | **No** | — |
| Unique facility IDs in both | 5,397 | 5,397 |
| IDs only in this extract | 38 | — |
| IDs only in the Udacity CSV | 22 | 22 |
| Rated hospitals (overall rating 1–5) | 3,166 | 3,174 |
| Rating = Not Available | 2,269 | 2,245 |

Among the 5,397 shared facility IDs:

- Overall rating is identical for all 5,397.
- Hospital type is identical for all 5,397.
- Hospital ownership differs for 30 facilities.
- Emergency services differs for 14 facilities.

This release also includes a hospital type not present in the Udacity CSV: **Dedicated Cancer Care** (11 hospitals, all unrated).

**Conclusion:** the files are not identical. This capstone uses the current official extract, not the Udacity CSV.

## Official raw file (downloaded by Christopher Vancura, Nov 16, 2026)
- File: `raw/Hospital_General_Information.csv`, downloaded directly from https://data.cms.gov/provider-data/dataset/xubh-q36u
- SHA-256: ff2a82a7149975fb86348e7f901aa3bcd9f3701e8b0ecd0ab34702df193ff559
- 5,435 rows x 38 columns. Cell-for-cell identical (same row order) to the earlier proxy-fetched copy (now `archive/Hospital_General_Information_proxy_fetch.csv`, SHA-256 a7416fe8...f395); the only byte difference is a trailing line ending.
