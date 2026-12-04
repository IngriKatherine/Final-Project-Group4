Exploratory fetch, 2026-12-04 ~05:20 UTC, before 25_gdelt_fetch.py existed. Kept because the
GDELT API then started refusing every request from this server (HTTP 429).
URL: https://api.gdeltproject.org/api/v2/doc/doc?query=%22crude%20oil%22%20sourcelang:english&format=csv&timelinesmooth=0&mode=timelinevolraw&startdatetime=20170101000000&enddatetime=20261203000000
Same query as gdelt_config.yaml. The end time is 2026-12-03 00:00, so the last day (2026-12-03) is partial.
