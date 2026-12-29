# Spain: feeds that lost services

A newer file of the Spanish National Access Point (NAP) can lack lines that still run. These lines are taken from an older file of the same feed, also published by the NAP.

## Feeds restored

Lines with service on a usual weekday, in the newest file used and in the older one.

| Feed | Missing in the newest file | Newest | Older | Older file | Use |
|---|---|---|---|---|---|
| 1134 Metro de Madrid | line 3: listed, without trips | 12 | 13 | 26 March 2025 (98395) | replaces the feed |
| 1526 Comunitat Valenciana, interurban buses | the València Metropolitana concessions (Nord, Nord-Oest, Oest, Sud) and other lines | 220 | 302 | 5 June 2026 (159365) | missing lines added as feed `1526_lost` |
| 2069 Autocares Costa | 125 lines | 47 | 172 | 29 May 2025 (103983) | replaces the feed |

The number after each date is the file id in the NAP history. The restored services have the timetable of the older file, which may have changed since.

## How they were found

All 168 feeds of the study were compared with up to five older files, from about two years back to the newest.

1. Each file is measured on its own usual weekday (`pyGTFSHandler.service_day.own_day`); a departure published twice counts once.
2. Feeds with clearly fewer trips or lines than an older file were checked by hand.
3. Seasonal services (summer, islands) and small timetable changes are not losses.

An older file is refused when it serves under half of the places of the newest one or most of its trips have one stop: the NAP history of 1710 (Fuengirola) holds a file of Tolosa and Buruntzaldea, and that of 2070 (Autocares Álvarez) one-stop trips.

A line is missing when the newest file runs no line of the same name with at least half of its stops (`pyGTFSHandler.utils.lost_lines`).

## Add or change a feed

1. Find the file id in the NAP history of the dataset: `/Fichero/historico/<dataset id>`.
2. Add it to `OLDER` in `spain/nap_fetch.py`: `"all"` replaces the feed, `"lost"` adds only the missing lines as `<feed id>_lost`.
3. Delete the feed's folder in `spain/data/gtfs_dirs/`, then run `python nap_fetch.py` and `python unpack_gtfs.py`.
