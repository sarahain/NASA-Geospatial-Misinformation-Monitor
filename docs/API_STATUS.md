# API and evidence-source status

Measured by `python src/api_status.py` at 2026-12-07T15:34:15+00:00. `connected` means a live request succeeded at that moment; `blocked` means credentials are missing; `not implemented` means only the interface exists. Re-run the script to refresh.

## Evidence sources

| Source | Product | Independence group | Categories | State | Credentials | Note |
|---|---|---|---|---|---|---|
| NASA FIRMS active fire |  | satellite_active_fire | wildfire | connected | FIRMS_MAP_KEY | HTTP 200 |
| USGS Water Data | OGC API v1 continuous + daily values | stream_gauge | flood, hydrology, drought | connected | none | HTTP 200 |
| FloodNet NYC street sensors | NYC Open Data aq7i-eu5q (events), kb2e-tjy3 (sensors) | street_flood_sensor | flood | connected | none | HTTP 200 |
| Open-Meteo archive (ERA5 reanalysis) | ERA5 daily precipitation_sum, wind_speed_10m_max | weather_reanalysis | severe_weather, flood | connected | none | HTTP 200 |
| NWS Local Storm Reports (IEM archive) | NWS LSR | storm_report | flood, hydrology, severe_weather, wildfire | connected | none | HTTP 200 |
| NASA POWER daily meteorology | POWER Daily API: PRECTOTCORR, WS10M_MAX, T2M_MAX (MERRA-2) | weather_reanalysis | flood, hydrology, severe_weather, drought | connected | none | HTTP 200 |
| EPA AirNow observations | AirNow historical observations by lat/long | air_quality_monitor | air_quality | blocked | AIRNOW_API_KEY | missing credentials: AIRNOW_API_KEY |
| EPA Air Quality System | AQS Data Mart API | air_quality_monitor | air_quality | not implemented | AQS_EMAIL, AQS_KEY | missing credentials: AQS_EMAIL, AQS_KEY |
| NASA OPERA DSWx surface water extent | OPERA_L3_DSWX-S1 / DSWX-HLS | satellite_surface_water | flood | not implemented | EARTHDATA_TOKEN | missing credentials: EARTHDATA_TOKEN |
| US Drought Monitor | USDM weekly categories | drought_index | drought | not implemented | none | not implemented (no drought claims in the corpus) |

## Other services

| Service | Purpose | State | Credentials | Note |
|---|---|---|---|---|
| X API v2 (recent + full-archive search) | post collection | credentials set (not called) | X_BEARER_TOKEN | paid per post returned; no request is made by this check; full-archive access unconfirmed |
| TikTok Research API | post collection | blocked: credentials missing | TIKTOK_CLIENT_KEY, TIKTOK_CLIENT_SECRET | adapter only; research access not approved |
| Google Geocoding | geocoding fallback | blocked: credentials missing | GOOGLE_GEOCODING_API_KEY | optional |
| PostGIS | spatial database | blocked: credentials missing | DATABASE_URL | optional; files are the default store |
| OpenStreetMap Nominatim | geocoding | connected | none | HTTP 200 |
| Ollama (local LLM) | machine annotation of posts | unreachable | none | ConnectionError |
| Hugging Face Hub | model weights | connected | none | HTTP 200 |
