# Real Estate Search: Project Knowledge Base

Rebuilt on 2026-12-08, after the earlier chat sessions were lost to automatic cleanup. Sources:

- **[code]**: read directly from the repository at `main` / `a7f9ad7` (2026-09-21). This is the current truth.
- **[notes]**: production facts, measurements and product decisions carried over from earlier session notes (Aug–Sep 2026). They could not be re-checked here: the VPS was not accessed and the local DB is down. Treat them as "true when written".

Line numbers drift. Function and constant names are the stable references.

**The three documents:**
- this file: what the system does, plus history, operations and open issues;
- [PRINCIPLES.md](PRINCIPLES.md): the rules the design follows, why, and where they're currently broken;
- [CODE_MAP.md](CODE_MAP.md): which module does what, a glossary, and recipes for common changes.

**Second pass (2026-12-08).** The whole codebase was re-read and every [code] claim re-checked: `main.py` and `orchestrator.py` directly, and the ingestion and search modules by two independent audits. Corrections are folded in below. The headline bugs in §11.2 were reproduced or confirmed in code; items marked *(unverified)* are read from code but not reproduced.

---

## 1. What this project is

A natural-language property search API. A user types something like *"3 bedroom with a screened pool near a good school in Melbourne under 500k"* and gets back the listings that match every hard criterion.

- **Deterministic results.** Filtering is indexed SQL and PostGIS. LLMs only translate the query into structured criteria and resolve feature wording ("screened pool" → which photo tags count). There is no similarity ranking; results are ordered only by soft-wish matches or open-house time.
- **Photo-derived features.** Every listing photo goes through GPT vision once at ingest. The output is a room type, a dominant color and free-form feature tags ("quartz countertops", "covered pool"). "White kitchen with blue cabinets" is answered from these tags.
- **Data source.** The live source is an MLS (Spark / RESO) feed, pushed by an exporter developer who shares listing GUIDs with the frontend's database [notes]. The original source was Zillow scrapes (March–August 2026); that format is still accepted.
- **Coverage.** Brevard County, Florida (the Space Coast) is the default area. The region data covers the whole US, but only Florida has boundary polygons in practice.
- **Consumers.** A separate frontend team calls `/search`, `/properties` and `/search/photos`. A PM relays client requests [notes].
- **Repo:** `github.com/jason15xen/real-estate-search`, branch `main`. Production runs on an Azure VPS (deploy branch `main-new`) [notes].

---

## 2. Architecture

```
            ┌────────────── docker compose project "realestatesearch" ───────────────┐
 frontend → │ app  (uvicorn src.main:app, :8888)     worker (src.img_analyzer.worker_main) │
            │   /search, /properties, /process …       claims raw rows → vision → tables    │
            │   LISTEN feature_change  ◄──────────── NOTIFY feature_change                  │
            │            │                                   │                              │
            │            └────────────► db (Postgres 16 + PostGIS 3.4 + pgvector) ◄─────────┘
            └──────────────────────────────  host port 5433 → 5432  ─────────────────────────┘
 OpenAI API: gpt-5.1 (parse, tag filter, geocode, vision), text-embedding-3-small
 Overpass API: OSM POIs per county (pulled by the worker in the background)
```

**Ingestion.** `POST /process` writes the record into `raw_properties` and returns 202. The worker then:

1. diffs the photo URLs against what is already stored;
2. runs vision on new photos (synchronously, or through the OpenAI Batch API);
3. writes `properties`, `rooms`, `room_instances`, `property_schools` and `property_open_houses`;
4. assigns region ids;
5. sends `NOTIFY feature_change`.

When the app receives that notification it rebuilds its in-memory tag registry and embeds any new tags.

**Search.** `POST /search` runs these steps:

1. Exact-address detection.
2. LLM parse into criteria.
3. Default-location injection.
4. Region resolution.
5. One SQL hard filter.
6. Proximity, area relation, color, pool and beachside checks.
7. Feature-tag matching, with tag alternatives from embeddings plus an LLM, and auto-relaxation.
8. Ranking, page assembly and the `updated_query` rewrite.

**Stack:** Python 3.11, FastAPI, asyncpg (pool size 5–20 per process), pydantic-settings and the `openai` SDK. There are only 8 requirements, all unpinned (`>=`). There is no ORM and no migration tool.

---

## 3. History (from git: 143 commits, 2026-03-18 → 2026-09-21, 19 merged PRs)

| Period | What happened |
|---|---|
| Mar–Apr | Initial structure, Azure-era POC (31 Mar), CORS, parser retries, re-upload merge, background processing, map-bounds search, stable results, debug view, `/property/{id}`, search-speed work |
| May | New request schema (PR #1), color per feature, "white kitchen with blue cabinets" (PR #2) |
| Jun | New ingest pipeline (`job_manager` removed), vision-accuracy A/B endpoint (PR #3), covered pool (PR #4), **Azure → OpenAI API** (PR #5), kitchen color = cabinet color (PR #6), location / detailed-address search (PR #7), county search (PR #8) |
| Jul | POI proximity (PR #9), **OpenAI Batch vision** v1, then v2 (photo-level, grouped prompts, PR #10), "21 issues from a 4-agent audit", image filtering endpoint (PR #11), backend pagination (PR #12), **geo-location search by region polygon** (PR #13) |
| Aug | Response fields (PR #14), IP-detected location (PR #15; the IP tier was later removed in `cbf5471`), `updated_query`, remove-boundary flag (PR #16), search by regionId (PR #17), region return for text search (PR #18), community-pool guards, bare price = max, filters echoed in response, **natural-language hard/soft search + auto-relax** (`7c100ba`), exact-address search |
| Sep | **MLS adapter** (PR #19, `2b65c1d`), listing classes, case-insensitive MLS keys, `GET /properties/{id}`, lots included by default, rentals and `home_status`, card photo min width, **location-first region assignment** (`1f64279`), open-house label then open-house search, `POST /properties`, speed boost (`a3d316c`), negation fix (`c53d771`), **parse-cache seeding + join-shaped feature match** (`a7f9ad7`, last commit) |

Branches: 20 local, all mirrored on origin (`feat/*`, `test/*`). Nothing is stashed and the working tree is clean.

---

## 4. Data model [code]

`schema/postgresql.sql` runs **only when the `pgdata` volume is first created** (`/docker-entrypoint-initdb.d`). Some DDL also runs at startup, idempotently. Everything else needs manual `ALTER`s on an older database (see §11).

| Table | Purpose | Notes |
|---|---|---|
| `properties` | One searchable listing | `guid` = raw id = API `propertyId`; `zpid` (unique, partial) also holds the MLS `ListingId`; `geom GEOGRAPHY(Point)` ((0,0) = undisclosed); price, area, denormalized room counts; `home_type`, `home_status`; `has_pool`, `pool_override` (no writer exists), `has_covered_pool`, `has_waterfront`; `financing TEXT[]`; `city_region_id`, `city_region_ids BIGINT[]`, `county_region_id`, `zipcode_region_id`, `neighborhood_region_id`, `location_trusted`. Many btree, trigram, GIN and GiST indexes |
| `rooms` | (property, room_type) → count | cascade from properties |
| `room_instances` | One row per analyzed photo | `room_type`, `instance_index`, `features TEXT[]` (GIN), `features_text` (trigram), `color` (13-color palette), `photo_url` = canonical (widest) URL. Unique (property_id, room_type, instance_index) |
| `raw_properties` | Ingest staging queue | `id` = exporter GUID, `data JSONB` (internal "Zillow-shaped" record), `status`, `ingest_attempts`, `created_at`, `updated_at`. Prune uses `created_at` (not upload time) to decide which same-`zpid` record is newer |
| `property_schools` | Schools near a listing | rating, distance, trigram on name |
| `property_open_houses` | Open-house events | `starts_at`/`ends_at` (UTC), `host`, `livestream`; rebuilt per property on every write; no unique key |
| `feature_embeddings` | pgvector `vector(1536)` per distinct tag | HNSW cosine index; never pruned by ingest (only `cleanup_absence_tags` deletes rows) |
| `feature_phrase_cache` | phrase → curated tag list | makes LLM curation stable; **wiped whenever new tags are embedded**; created at runtime by `feature_resolver` |
| `vision_batches`, `vision_results`, `vision_attempts` | Batch-vision bookkeeping | in the schema, and also created lazily by `batch_vision._ensure_tables` |
| `pois`, `poi_coverage` | OSM points of interest per county | grocery, convenience_store, church (any place of worship), gas_station, pharmacy, restaurant (incl. fast food/cafe), hospital, bank, school, park, gym |
| `regions` | 72,382 (+1 Viera) US regions | `regiontype` '0' city, '1' neighborhood, '2' ZIP, '3' county, '4' state; `geom MultiPolygon` for only ~915 rows (909 in FL; 20 of 67 FL counties incl. Brevard = regionid 1556) |

**Startup self-migration.** `db_ingest.ensure_property_columns` runs in both the app and the worker, serialized by a **session** advisory lock `724113`. It creates:

- `properties.home_status`, `city_region_ids` and `location_trusted`;
- the indexes `idx_raw_properties_updated_at`, `idx_properties_home_status` and `idx_properties_city_region_ids`;
- the `property_open_houses` table and its 2 indexes;
- backfills of open houses and `home_status`.

**Schema-only objects.** These are never created at runtime:

- the extensions (`postgis`, `pg_trgm`, `vector`);
- the core tables;
- `raw_properties.ingest_attempts`;
- the widened status CHECK (`failed`, `skipped_not_for_sale`);
- `pool_override`, `has_covered_pool`, the region-id columns and most indexes.

Other tables created at runtime by their own modules: `pois`/`poi_coverage` (`import_pois._ensure_tables`) and `regions` (`import_regions`).

**Region data.** Loaded by `python -m src.data.import_regions` from `src/data/region/`: `regions_data.sql`, `script.sql` (a UTF-16 SSMS export with boundaries), and `regions_supplement.sql` (the Viera row, regionid 54947). Boundaries load row by row *after* the TRUNCATE + COPY commits, so anything ingested during an import gets `location_trusted = false`, and region ids are not re-run automatically afterwards (run `backfill_region_ids`). An untracked `real_estate_data/Full-FL-Regions_script.sql` has **3,752 FL polygons covering all 67 counties**. That would be the upgrade if the footprint grows beyond the 20 polygon counties.

**Cross-process signals.** `NOTIFY feature_change` goes from the worker (and `cleanup_absence_tags`) to the app listener. Advisory lock `776655` guards POI imports.

---

## 5. Ingestion pipeline [code]

### 5.1 API (`src/img_analyzer/router.py`, no auth)

- **`POST /process`** takes a JSON array of `{id, data}`, where `data` is a legacy/Zillow record or a raw MLS record. It returns 202 with `total`, `message` and counts: `added`, `updated_with_all_photos_changed`, `updated_with_partial_photo_changes`, `updated_without_photo_changes`, `failed` and `partial_diffs`. Items are processed one at a time; a per-item error counts as `failed` and is not rolled back. A structurally malformed element (no `id`, or `data` not an object) fails the **whole** request with a FastAPI 422 before anything is stored.
- **`POST /process/upload`** takes a multipart `file` holding a JSON array. Bare MLS records are auto-wrapped with `id = SparkId or ListingKey`. It returns 400 if the file is not a JSON array and 422 if any element fails validation (the whole file is rejected). There is no size cap.
- **`GET /process/status`** returns counts per status. `failed` and `skipped_not_for_sale` are not broken out. Since 2026-12-09 it also returns **`last_received_at`** (ISO UTC, the last time any listing arrived via `/process`) and **`received_last_24h`**. Both are read from `raw_properties.received_at`, which only `/process` sets; the worker never touches it, unlike `updated_at`. The column self-migrates, and existing rows are backfilled from `updated_at`.
- **`POST /test/compare-vision`** (`test_router.py`) runs a vision A/B between `OPENAI_MODEL` and `OPENAI_TEST_MODEL` on one photo URL. It makes paid calls and is unauthenticated.

**Identity.** The raw row `id` is `properties.guid`, which is the API `propertyId`.

- **MLS:** the wrapper id (the exporter GUID) wins. A zero-GUID or empty id falls back to `SparkId`, then `ListingKey`. `ListingId` goes into `zpid`.
- **Zillow:** a re-scrape creates a new GUID. The worker *adopts* the existing property by `zpid` (moves it to the new GUID and deletes the old raw row) and does not check which record is newer.

### 5.2 Staging statuses (`raw_db.py`)

On upsert, the canonical photo URLs (the widest JPEG per photo) are diffed against `room_instances.photo_url`:

| Status | Meaning / next step |
|---|---|
| `unprocessed` | New row, no stored photos, or no overlap → **full** path (vision on all photos). A queued `unprocessed` row is never downgraded by a re-upload |
| `image_only_processed` | Same photos → **metadata-only** refresh (no vision) |
| `partial_image_only_processed` | Some photos added or removed → **partial** path (vision on added photos only; removed instances deleted) |
| `processed` | Done (`mark_processed` with an optimistic `updated_at` check; a race re-queues the row) |
| `skipped_not_for_sale` | Parked by prune: `homeStatus` is not in the catalog |
| `failed` | Parked after `MAX_INGEST_ATTEMPTS = 5` failures (`worker._record_failure`) |
| `batch_submitted` | Legacy batch-v1 value; read but never written now |

`CATALOG_STATUSES = ("FOR_SALE", "PENDING", "FOR_RENT")`. Only these rows are claimed, batched or kept. **Prune** (`raw_db.prune_non_for_sale`, scheduled in `worker._catalog_prune`) works like this:

- **What it does:** deletes properties whose raw status left the catalog; deletes properties superseded by a newer same-`zpid` record that is off-catalog; parks off-catalog pending rows.
- **When it runs:** incrementally from a watermark (previous pass start − 2 min), with a 5 s minimum interval. A full pass runs at process start and every 30 min.

### 5.3 Worker loop (`worker.py`, single replica)

Each iteration:

1. Prune.
2. Batch step, if batch mode is on.
3. Claim **1** row (`WORKER_BATCH_SIZE = 1`, oldest `updated_at` first, `FOR UPDATE SKIP LOCKED`). The claim transaction commits *before* processing, so exclusivity relies on running only one worker.
4. Run the path for the row's status.
5. Send `NOTIFY feature_change` and trigger the debounced POI `ensure_coverage` (only after full or partial rows).

Sleep is 5 s when idle, and 10 s after an error or after an iteration that claimed rows but completed none (raced or bounced rows).

**With `VISION_USE_BATCH=true` the batch path owns all photo vision:**
- The regular claim takes only `image_only_processed` rows.
- Every batch-ready property is ingested in one iteration, not one row at a time.
- An `image_only` row whose property is missing goes back to `unprocessed` for the batch path.
- Submit and readiness look only at the oldest `VISION_BATCH_MAX_ITEMS` (150) pending rows.

- **Full** (`_process_unprocessed`): vision on all photos → unit-pool verification → one transaction (insert / adopt-by-zpid / delete-and-rebuild children) → `mark_processed`.
- **Metadata-only** (`_process_image_only`): scalars, room counts and schools; no vision.
- **Partial** (`_process_partial`): recompute the diff live; vision only on added photos; delete removed instances; insert new ones; resync `rooms.count`.
- **"Unknown" stub**: a failed or empty vision result still inserts a `room_instances` row (`room_type='Unknown'`, no tags) holding the photo URL, so the photo is never re-analyzed. **The catch:** a transient API failure becomes permanent (§11).

### 5.4 Vision (`analyzer.py`, `prompt/prompt.txt`)

**Sync path:**
- One `gpt-5.1` call per image (`OPENAI_MODEL`), `detail: high`, JSON mode, concurrency 5 per property.
- System prompt = `prompt.txt` + `feature.txt` vocabulary (~19k chars), re-sent on every call.
- Output: `{RoomType, Color, Features[]}`.
- Room types: **Kitchen, Bedroom, Bathroom, Living Room, Dining Room, Exterior, Pool, Garage**; anything else becomes Unknown.
- Colors: a 13-color palette (white, black, gray, brown, beige, blue, green, red, yellow, purple, pink, orange, gold) with synonyms (navy→blue, oak→brown, …).

**Key prompt rules:**
- Ignore ceiling color.
- For kitchens, use the cabinet color.
- Tag only what IS present (no "not visible" tags).
- Pool block: tag "pool", plus one of "covered pool" or "uncovered pool". Cover means a screen, cage or roof *over the water*; a fence or adjacent lanai is not cover. Community pools get "community pool" and none of the private-pool tags. Ignore neighbors' pools and ponds; no pool tags at all on aerial or multi-home shots.
- In practice the prompt also allows "pool" alone, and search then treats that photo as uncovered.
- The prompt's "for a CONDO, assume community" rule can't fire: the request sends only the image, never the listing type. Unit-pool verification (below) is what actually handles condos.

**Unit-pool verification.** For a CONDO, or a TOWNHOUSE/MULTI_FAMILY at a unit address, each Pool photo with no community or private tag gets a 2nd short call that classifies it as community or private.

**Batch API v2** (`batch_vision.py`, since `7cebcc9`), enabled with `VISION_USE_BATCH=true`:

- Up to 20 images per grouped request, with the prompt sent once per request.
- Token estimate: 1,600 tokens per image + ~5.1k per request.
- `custom_id = sha1(pid)[:16]#seq`; a manifest is stored in `vision_batches.items`.
- Results go into `vision_results`. A property is ingested once every needed URL has a result.
- Failed requests retry with smaller groups (tier sizes 20 → 5 → 1). After 3 attempts the photo gets an Unknown stub.
- A failed submit or batch backs off for 600 s. A cancelled batch, or a batch cancelled because its manifest could not be stored, does not back off.
- Requests lost in an expired batch are resubmitted at the same group size without counting an attempt.
- Unit-pool verification still runs synchronously at full price.

**Cost [notes].** About $0.0033 per image on the sync path (GPT-5.1). The Batch API is 50% cheaper. Example: the September re-stage of 32,656 photos cost about $108.

### 5.5 MLS adapter (`mls_adapter.py`)

- **Detection:** `ListingKey` or `SparkId`, plus `StandardStatus`, and no `homeStatus`. Keys are case-insensitive (`_CI`), so both camelCase and PascalCase work.
- **Flat values:** the flat exporter value wins; an empty one falls back to the embedded `StandardFieldsJson` Spark record (`_merged`).
- **Masked values:** `********` counts as empty.

**Status mapping:**
- Active → FOR_SALE.
- Active Under Contract or Pending → PENDING.
- Closed → SOLD.
- Withdrawn, Expired, Canceled, Coming Soon and Hold → OTHER.

**PropertyType mapping** (applies only to Active or Pending listings):

| Code | Class | Result |
|---|---|---|
| A, B | residential | stays for sale |
| C | land | `home_type` LOT (searchable) |
| D | commercial sale | OTHER (never in the catalog) |
| E | commercial lease | FOR_RENT + `home_type` COMMERCIAL |
| F | residential lease | FOR_RENT; price = monthly rent |

**Field details:**
- **Subtype → home_type:** SINGLE_FAMILY, CONDO (apartment → CONDO), TOWNHOUSE (villa → TOWNHOUSE), MANUFACTURED, MULTI_FAMILY (duplex/triplex/quadruplex), LOT. An unmapped subtype gives `home_type` NULL. A missing PropertyType letter falls back to PropertyTypeLabel, then PropertyClass.
- **Schools:** the adapter writes `schools: []` and keeps only the school *names* in `mlsSchools`, deliberately, until a ratings source exists. **MLS listings therefore never match a school criterion** (see §11.3).
- **Street:** number + direction + name + suffix + direction, with an `" APT {unit}"` suffix. Duplicate suffixes or directions are dropped.
- **Photo ladder:** Uri300…Uri2048 plus UriLarge (nominal width 2560). The Primary photo comes first; inactive photos are dropped. A URL repeated under several size keys is labeled with its largest width. The widest URL is the canonical id.
- **Open houses:** UTC timestamps, or Date + time interpreted in the listing's time zone (Central for 9 panhandle counties, otherwise Eastern). Host comes from `AdditionalInfo "Hosted By"`.

### 5.6 Writing rows (`db_ingest.py`)

**`assign_region_ids`, location-first** (since `1f64279`):
1. **Pin trust.** A pin is trusted when it is present and within **5,000 m** of the stated county's polygon. If that county has **no** polygon, the pin is trusted only when it is within 5,000 m of *any* polygon county in the same state. With polygons for only ~20 FL counties, listings deeper inside the other 47 counties come out untrusted (see §11.3).
2. **Trusted pins.** County = the covering polygon, else the nearest within **2,000 m**, else a name match. `city_region_ids` = **every** covering city polygon (cities can overlap, e.g. Viera with Rockledge/Melbourne). Only when no city polygon covers the pin is the mailing city used, if it is within **250 m** or has no polygon. ZIP and neighborhood come from the covering polygons; ZIP falls back to the postal-code text.
3. **Untrusted pins.** Use the raw feed ids (cityId, countyId, …) first, then names; the neighborhood comes only from the raw id. The pin is hidden (coordinates null, excluded from bounds and drawn-polygon filters).

**Other details:**
- **Pool flags:**
  - `has_pool` comes from the feed (`PoolYN`), but `_apply_pool_metadata_guard` demotes it for condos/units or community-pool descriptions that have no private Pool photo. It spares descriptions that say "private pool" and honors `pool_override`.
  - `has_covered_pool` = some non-community instance carries one of a fixed 14-tag covered-pool list (exact match), corroborated by `has_pool` or a non-community Pool photo. It is **recomputed on every write** of the property.
  - Searches decide pool presence from **image evidence**, not `has_pool`.
- **Absence tags:** `drop_absence_tags` removes tags like "… not visible" or "absent" on both write paths.
- **Counts:** bedrooms and bathrooms come from the feed (0 → photo count). Kitchen, living, dining and garage counts come from RESO rooms, then photo counts. `financing` = normalized listing terms (`cash`, `va_loan`, …).

---

## 6. Search pipeline [code]

### 6.1 Request / response (`src/main.py`)

**`SearchRequest`:**
- `query` (no max length), `bounds {north,south,east,west}` (unvalidated), `filters`, `clientLocation {lat,lng}`, `ignore_region`, `drawnPolygon [{Lat,Lng}]` (3–1000 points), `page`, `pageSize` (1–200, default 50), `debug` (public).
- `filters` fields:
  - `price_min/max`, `beds_min`, `baths_min`, `sqft_min/max`, `year_from/to`;
  - `property_types` (SINGLE_FAMILY, CONDO, TOWNHOUSE, MANUFACTURED, MULTI_FAMILY, LOT, COMMERCIAL);
  - `financing`;
  - `listing_type` (`sale` | `rent`);
  - `open_house` (`true`, or an object with `date_from/to`, `time_from/to`, `days_of_week`, `happening_now`, `livestream`, `host`).
- Falsy filter values mean "unset".

**`SearchResponse`** (mixed casing):
- `query`, `updated_query`, `briefproperties` (the page), `pins` (**all** matches: `propertyId`, lat/lng, price).
- `totalCount`, `page`, `pageSize`, `totalPages`.
- `regionName`, `regionId`, `polygons`.
- `detectedLocation`.
- `filters`: snake_case, with 0/[] meaning unset. Built from the **parsed query only** (`_extract_filters`; first criterion of each kind wins), not from the request's filters. `listing_type` is the effective mode ("" for an address lookup). `open_house` is true if the parse or the request asked for open houses. An exact parsed count is reported as `beds_min`.
- `relaxed`, `softCriteria`, `exactAddress`, `debug`.

**`BriefProperty`:**
- `propertyId`, `price`, `currency`, `latitude`, `longitude`, `bedrooms`, `bathrooms`, `livingArea`.
- `address{streetAddress, city, state, zipcode, neighborhood, community, subdivision}`.
- `homeStatus`, `homeType`, `propertyphotos[{roomType, urls}]`, `daysOnmarket`, `yearBuilt`, `county`, `lotAreaValue`, `openHouse` (label), `matchedSoft`.

**Errors:**
- 422 when the query yields no criteria and there are no bounds, filters, drawn polygon, address or `ignore_region`.
- 503 on parser failure.
- 500 otherwise. An embedding-API or geocode-API outage surfaces as a 500.

**Request log.** Every `/search` request and response is appended to `LOG_DIR/<year>-W<week>.jsonl`. Bodies over 200 KB are truncated. The log includes browser `clientLocation`, which is PII.

### 6.2 Phases, in actual execution order (`orchestrator.search`)

0. **Exact address** (`address_lookup.py`, no LLM).
   - A token scan: from each house-number-shaped word (`^\d{1,6}[A-Za-z]?$`), collect up to 7 street words and keep the longest span ending in a street suffix. The suffix list includes "bay" and "is", so cities like Palm Bay and Merritt Island look like streets (see the §11.2 bug).
   - Then an optional unit (marker required: apt/unit/suite/ste/lot/#; "bldg" ends the street but is not captured), city (after a comma, or a known catalog city without one; cities cached 10 min), FL/Florida only, and ZIP. Zillow URL slugs and numbered routes (A1A, County Road 769) are recognized.
   - If matched, the remainder becomes the query, and bounds/polygon are dropped. Listing mode is None (any status). No unit given = all units. A unit is matched by **prefix** ("Apt 1" also hits 10, 101, 1A). An address typed exactly as stored wins over direction-tolerant matches.
   - An address that matches nothing gives an **empty result**, not a fallback search.
   - `exactAddress` = an address query with exactly 1 result.
1. **Parse** (`query_parser.py`).
   - Model `gpt-5.1` (`OPENAI_MODEL_FOR_QUERY`), JSON mode.
   - System prompt = template + canonical room types + "known catalog regions" (cities, neighborhoods and counties actually in use) + feature rules. A second system message carries the Eastern-time date context (today, weekend, next 7 weekdays).
   - 2 attempts in total, then `QueryParseError` → 503.
   - **10 criterion types:** `room_count`, `feature` (with `room_context`, `negated`, `strength` hard|soft), `price`, `area`, `location` (no zip field), `proximity`, `property` (home_type, listing_type, rent, year, lot, stories), `color_room`, `area_relation` (near/neighbors/between), `open_house`.
   - Deterministic post-processing:
     - An exact room count becomes a minimum unless "exact/exactly/only/just" appears **anywhere** in the query (so "just listed 3 bed" stays exact).
     - A min==max pair: price drops the **min** (a bare price = at most), while area and year drop the **max** (= at least).
     - Proximity defaults to 3 mi. `room_context` is mapped to the 8 canonical room types or None. `strength` defaults to hard. `area_relation` needs `place_a`; its radius is used only when > 0.
     - Malformed criteria are skipped one at a time; a non-object JSON answer raises `QueryParseError`.
   - Prompt rules worth knowing: concession clauses give no criterion; "beachside" is emitted as a feature; a negated modifier produces two criteria; a monthly amount means rent; home-type phrases are not features. With `SEARCH_USE_EMBEDDING_RETRIEVAL=false` the full tag catalog goes into the prompt.
   - Parse cache: `_PARSE_CACHE`, 5 min TTL, 500 entries, key = Eastern date + lowercased query.
1.2. **`ignore_region`** removes all location criteria ("remove boundaries"). This deliberately allows an empty query = browse everything.
1.4. **Detected location.** Runs only when there is no place (a `location` or `area_relation` criterion), no bounds, no polygon, no address, and at least one criterion. The code comments say the frontend sends `bounds` on every search; if so, this default rarely fires for frontend traffic. `clientLocation` → the smallest covering city polygon, else county polygon (`geolocate.py`); otherwise `default_search_county` (Brevard County, FL). **The IP tier no longer exists** (removed 2026-08-08).
1.6. **Feature resolution starts early** as an asyncio task, running concurrently with phases 1.5–3.
1.5. **Region resolution** (`region_resolver.py`).
   - The most specific place field is matched to `regions`: neighborhood > locality > district > city > county > state. City and locality values fall through region types city → neighborhood → county. A bare "Brevard" also tries "Brevard County".
   - A single candidate is taken as is. With duplicate names, the populated one wins and an ambiguous match is dropped. A neighborhood must match the parsed parent city, unless the parser copied the same name into both fields.
   - **ID mode** (`SEARCH_USE_REGION_IDS`; `.env` = true, code default false) filters by stored region ids. Cities match `city_region_ids @> [id]` (overlap-aware), falling back to `city_region_id` when the array is NULL. A region holding 0 homes becomes display-only and the next region type is tried. A state never filters by id.
   - **Polygon mode** filters on a cached id set built with `ST_Covers` (`_REGION_IDS_CACHE`).
   - **Name matching** when neither applies, or when resolution throws: a `city` value matches the city or locality column by whole-field equality, or neighborhood/district/county by whole word; a `locality` value matches locality or city; street by whole word. Name mode also runs `drop_district_name_outliers` after the hard filter, and the majority-state trim after Phase 4.
   - Several `location` criteria are ANDed. If the parser emits two places for "Melbourne or Palm Bay", the result is empty *(unverified: depends on what the parser emits)*.
2. **Hard filters** (`filter_engine.py`): one SQL statement over `properties`.
   - **Request filters override** the parsed equivalents. A UI `beds_min` replaces even an exact parsed count.
   - Listing mode: `rent` → `home_status='FOR_RENT'`. Otherwise (`sale`, the default) → not FOR_RENT, which in practice means FOR_SALE + PENDING, including LOTs.
   - A drawn polygon or bounds excludes untrusted pins.
   - A UI beds/baths filter also drops a parsed **max**, not only an exact count. The request's `listing_type` beats a parsed one.
   - Room types without a count column (Pool, Exterior) are counted through the `rooms` table.
   - Rent bounds apply to `price_usd` in rent mode and to `rent_estimate` otherwise. A NULL `home_status` counts as sale.
   - Open house: `open_house: true` defers to a parsed window, while a request object always wins. Only events that have not ended count. Dates compare on the event's local start date; `time_from` = still running after that time, `time_to` = starts before it; weekdays use the local ISO day of the start; `host` requires every typed word (ILIKE). Nine panhandle counties use Central time.
3. **Proximity** (`geo_search.py`), in this order:
   1. Schools: rating words → rating ≥ 7; a named school → trigram > 0.3.
   2. POI category (`pois`, `ST_DWithin`), by first keyword hit in `_POI_SYNONYMS` (park, hospital, "medical center", church, publix, walmart, cvs, …). This runs **before** geocoding, so a *named* place containing a keyword becomes the generic category: "near Wickham Park" = near any park (§11.2).
   3. Fuzzy school name.
   4. LLM geocode (`OPENAI_MODEL`).
   - A named-school query that matches no school falls through to POI, then geocode.
   - An unresolvable landmark is **silently skipped**.
3.6. **Area relation**: the centroid of catalog matches for the place (contains-`ILIKE` on locality/neighborhood/city/district, no state scope) or an LLM geocode. Spread = the MAX distance from the centroid; near = spread + 2 mi (or the parsed radius). "Neighbors of X" excludes every home whose place fields *contain* X. An unresolvable place, or "between" without `place_b`, is skipped silently.
3.5. **Color room**: the dominant color per room type (by photo count), with fallback palettes for positive queries.
3.7. **Pool**: image evidence only. "pool" = a private Pool photo or `has_covered_pool`; "covered pool" = `has_covered_pool`; "uncovered pool" = a pool and not covered. Only the exact phrases pool / swimming pool / covered pool / uncovered pool take this path.
3.8. **Beachside**: Cocoa Beach, Cape Canaveral, Satellite Beach, Indian Harbour Beach, Indialantic, Melbourne Beach (by region id or city text).
   - Pool and beachside phrases are pulled out of the feature list **before** the hard/soft split, so they always filter, even when worded as a wish, and never relax.
4. **Features.**
   - **Alternatives per phrase:**
     1. the in-memory resolver `_cache`, then a `feature_phrase_cache` hit, or
     2. embed the phrase → pgvector top-`search_embedding_top_k` (200) → **LLM tag filter** (gpt-5.1, one bundled call for all new phrases). If the call fails, or a phrase is missing from its answer, the raw top-K are used and that phrase is not cached;
     3. **union** with registry word-subset matches (`feature_registry.get_feature_alternatives`);
     4. then `drop_non_asserting`, which removes "… prep/ready/rough-in/hookup", "not visible/absent", "no X/without X" and opposite-polarity tags such as "needs …" / "… potential".
   - **Matching:** one SQL query per feature, run sequentially. `_match_feature_set` uses GIN `features && tags` for fewer than 24 tags and an `unnest` join at 24 or more (`_FEATURE_JOIN_MIN_TAGS`).
   - **Hard and soft:** hard features (plus every negation) filter: negation = subtract the homes that HAVE it. Soft features only rank. Negated soft features are dropped.
   - **`RELAX_FLOOR = 5`:** while hard features leave fewer than 5 homes, the weakest positive hard feature becomes soft and is reported in `relaxed`. Structured criteria never relax, and address queries never relax.
   - Name mode only: a majority-state trim follows.
5. **Rank and paginate.** Sort by the soonest matching open house (open-house searches), then the number of soft matches (descending), then internal id. **There is no price or relevance sort.**
6. **Assemble:**
   - **Pins:** all matches.
   - **Cards:** only the current page. Photo groups start with a synthetic "Main" group, then Exterior, Pool, Kitchen, …, "Community Pool". Card photo URLs are the smallest rendition ≥ 640 px (`SEARCH_CARD_PHOTO_MIN_WIDTH`).
   - **`openHouse` labels** use the listing's time zone and the earliest event that has not ended:
     - "Open House until 3:00 PM" (running now, ends today);
     - "Open House until Fri, Sep 18, 3:00 PM" (running now, ends on a later day);
     - "Open House Today, 12:00 PM – 3:00 PM";
     - "Open: Sat, 12:00 PM – 3:00 PM (09/20)" (a later day; shortened in `d516cfa`).
   - **Region fields** are returned when the region filtered the search, or as "display only".
7. **`updated_query`** (`main.py`):
   - The typed query, plus `in <region>` when the location was auto-detected; places are stripped when `ignore_region` is set.
   - **Client rule:** a request filter that restates the typed value adds nothing. A differing value *replaces* the typed phrase (single mention). Beds/baths are rewritten to "N+ bedrooms".
   - Then `seed_parse_cache(updated_query, parsed)` runs, only when nothing was merged in. It exists because the frontend echoes `updated_query` back as a third call; seeding avoids a second 2–5 s LLM parse.

### 6.3 Caches

| Cache | Scope | Invalidation |
|---|---|---|
| `_PARSE_CACHE` | process memory, 5 min, 500 entries | TTL, date rollover; seeding never overwrites |
| resolver `_cache` | memory, 5,000 phrases | cleared when new tags are embedded |
| `feature_phrase_cache` | DB table, permanent | **wiped** when new tags are embedded (on NOTIFY/reconnect, not at startup). In practice ingest empties it often [notes] |
| `FeatureRegistry` | memory (all distinct tags) | rebuilt at startup, on each NOTIFY, and after a listener reconnect |
| `_REGION_IDS_CACHE` | memory, 5 min, 64 regions (polygon mode only) | TTL |
| registry `_alternatives_cache` | memory (word-subset alternatives) | rebuilt with the registry |
| `known_cities` (address parser) | memory, 10 min | TTL |
| regions prompt block (parser) | memory, 10 min | TTL. **A DB failure caches an empty block for 10 min**, so the parser loses its region list |

### 6.4 LLM call sites

| Call | Model setting | Failure behavior |
|---|---|---|
| Query parse | `OPENAI_MODEL_FOR_QUERY` | 503 |
| Tag filter | `OPENAI_MODEL_FOR_QUERY` | silent fallback to raw top-K |
| Embeddings | `OPENAI_EMBEDDING_MODEL` | **500** |
| Landmark/area geocode | `OPENAI_MODEL` | parse error → criterion skipped; API error → 500 |

All calls share one `AsyncOpenAI` client with no explicit timeout (SDK default 600 s, 2 retries). For the parse that means up to 600 s × 3 tries × 2 attempts, about an hour, before a stalled call turns into a 503. Nothing uses Anthropic or Azure at runtime; the Azure files in `schema/` and `chroma_db/` are leftovers.

---

## 7. API reference (all routes)

| Route | Purpose |
|---|---|
| `POST /search` | Main search (§6) |
| `POST /search/photos` | `{propertyIds[1..500]}` → full-resolution photo groups per id (GUID match is case-sensitive) |
| `POST /properties` | `{propertyIds[1..500]}` → `{properties: [BriefProperty], notFound}` (case-insensitive fallback) |
| `GET /properties/{propertyId}` | One `BriefProperty`, or 404 |
| `GET /property/{guid}` | Legacy detailed snake_case view: rooms, all features, schools |
| `GET /health` | `{status, properties_in_db}` (used by the compose healthcheck) |
| `GET /health/disk` | Disk and DB size with 20%/10% free thresholds |
| `POST /process`, `POST /process/upload`, `GET /process/status` | Ingestion (§5.1) |
| `POST /test/compare-vision` | Vision model A/B |

FastAPI `/docs` is enabled. **No route has authentication**, and CORS is `*`.

---

## 8. Configuration [code]

`config/settings.py` (pydantic `BaseSettings`; env var = field name in upper case; `.env` is loaded; empty values are ignored; `extra=ignore`):

| Setting | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | "" | single client |
| `OPENAI_MODEL` | gpt-5.1 | vision, geocode, reclassify script |
| `OPENAI_MODEL_FOR_QUERY` | gpt-5.1 | parse + tag filter |
| `OPENAI_EMBEDDING_MODEL` | text-embedding-3-small | `OPENAI_EMBEDDING_DIM` (1536) is unused; the dimension is hard-coded in the schema |
| `OPENAI_TEST_MODEL` | "" | compare-vision endpoint |
| `SEARCH_USE_EMBEDDING_RETRIEVAL` | True | False = legacy full catalog in the prompt (~$0.25/search) |
| `SEARCH_EMBEDDING_TOP_K` | 200 | dropping it to 100 lost real matches [notes] |
| `SEARCH_USE_REGION_IDS` | **False** | `.env.example` and local `.env` say **true** |
| `SEARCH_CARD_PHOTO_MIN_WIDTH` | 640 | |
| `DEFAULT_SEARCH_COUNTY` / `_STATE` | Brevard County / FL | |
| `VISION_USE_BATCH` | False | local `.env` = true |
| `VISION_BATCH_MAX_ITEMS` / `_POLL_SECONDS` | 150 / 60 | |
| `VISION_BATCH_QUEUE_TOKENS` / `_MAX_TOKENS` | 90,000 / 80,000 | local `.env` 900,000 / 200,000; size the queue budget to the org's Batch queue limit − 10% |
| `VISION_GROUP_MAX_IMAGES` | 20 | |
| `POSTGRES_HOST/PORT/USER/PASSWORD/DB` | localhost/5432/admin/**admin123**/real_estate | compose overrides host=db, port=5432 |
| `LOG_LEVEL`, `LOG_DIR` | INFO, /app/log | |

**Compose-only settings:** `PG_SHARED_BUFFERS`, `PG_EFFECTIVE_CACHE_SIZE` and `PG_WORK_MEM`. The defaults are 512MB / 2GB / 8MB. Production uses 2GB / 5GB / 16MB [notes].

**Missing from `.env.example`:** `OPENAI_EMBEDDING_DIM`, `SEARCH_CARD_PHOTO_MIN_WIDTH`, `DEFAULT_SEARCH_COUNTY` and `DEFAULT_SEARCH_STATE`. `.env.example` leaves `POSTGRES_PASSWORD` blank; because empty values are ignored, a copied example silently runs with `admin123`.

---

## 9. Operations

### 9.1 Local

- `docker compose up -d --build` starts `db` (host port 5433), `app` (8888) and `worker`. The volume is `realestatesearch_pgdata`.
- **Current state (2026-12-08):** the `db` container exited cleanly on 2026-09-28 and has **no restart policy**. `app` and `worker` (`restart: unless-stopped`) have been crash-looping since: 58,932 and 59,859 restarts at the second check. The data volume (889 MB) is intact. To resume, run `docker compose up -d db`. To prevent a repeat, add `restart: unless-stopped` to `db`.
- **Image size:** the app image is **5.8 GB** because `.dockerignore` doesn't exclude `*.dump`, `local_data/`, `vps_data/`, `real_estate_data/`, `log/` or the large root JSON files, and `COPY . .` sends everything. It also misses `.claude/` (plaintext DB password) and the PII sample files, so both end up inside the image.
- **Tests:** there are none; `tests/` is empty.

### 9.2 Scripts (run inside the app container: `docker exec realestatesearch-app-1 python -m …`)

| Module | Effect |
|---|---|
| `src.data.import_regions` | TRUNCATE and reload `regions` plus boundaries |
| `src.data.import_pois` | Full POI re-import (the worker auto-imports new counties anyway) |
| `src.data.backfill_region_ids` | Re-run `assign_region_ids` on every property |
| `src.data.cleanup_absence_tags [--dry-run]` | Strip absence tags; backs up to `LOG_DIR`; sends NOTIFY |
| `src.data.audit_pool_tags` | Read-only pool-tag tripwire |
| `src.img_analyzer.reclassify_pool_coverage [--pool-only]` | **Paid** re-vision → `has_covered_pool`; no dry-run. Without `--pool-only` it also re-visions Exterior photos tagged with "pool" (against the "never Exterior" decision). It writes only the flag, which the next write of that property recomputes from tags, so **results don't last**. An API error counts as "none" and can clear a covered flag |

One-off scripts mentioned in the old notes (`restage_parked.py`, `rebuild_photo_ladders.py`) lived in session scratch folders and **are gone**.

### 9.3 Production [verified on the VPS 2026-12-08, read-only]

- **Host:** Azure VM named `RealEstateAISearch`.
  - Ubuntu 24.04, 2 vCPU, 7.8 GB RAM, 30 GB disk (56% used). Docker 29.7, Compose v5.4.
  - Up since 2026-08-07, with no reboot since.
  - Repo at `/home/azureuser/real-estate-search`, on branch `main-new` at `a7f9ad7`.
  - The other VPS branches (`main` at `ae2d0ee`, `tmp-deploy`, etc.) are all already in local `main`; nothing exists only there.
- **Access:** `ssh -i ~/Desktop/RealEstateAISearch_key.pem azureuser@<VPS IP>`.
  - The user has the IP; it is kept out of this file.
  - `azureuser` has passwordless sudo.
  - There is no `~/.ssh/config` alias.
- **Deploy procedure:**
  1. Make a git bundle of the new commits locally and copy it to the VPS.
  2. On the VPS, fetch the bundle and run `git merge --ff-only` into `main-new`.
  3. Run `docker compose up -d --build app worker`, or include `db` only when DB settings changed.
  4. Run any backfill or cleanup the change needs.
  5. Verify live searches.
  - Deploys have been run from Claude sessions, with the user making the commits.
  - In practice (2026-12-09): `git bundle create x.bundle <deployed>..main` → `scp` → on the VPS `git fetch x.bundle main` + `git merge --ff-only FETCH_HEAD`. The local compose edit survives when the commit doesn't touch `docker-compose.yml`. Then `docker compose build app worker` and `docker compose up -d --no-deps app worker`; `--no-deps` keeps `db` from being recreated with its newer image.
- **Deploy history** (from the notes):

  | Date (2026) | Commit | What went live |
  |---|---|---|
  | 09-08 | `b4f7226` | MLS adapter accepts both key casings |
  | 09-11 | `797240d` | Pending and lots in the catalog; rentals (`home_status`, `listing_type`); the self-migration backfilled 6,135 rows. The restage added 1,432 rentals (32,656 photos, about $108) |
  | 09-11 | `9e0636b` | Card photo at 640 px or wider |
  | 09-14 | `1f64279` | Location-first region assignment. The backfill took about 15 minutes; backup table `properties_region_backup_20260914` |
  | 09-14 | `3c51d87` | `openHouse` card label; backfill of `data.openHouses` |
  | 09-16 | `d56bb7b` (+ `d516cfa`) | Open-house search, `property_open_houses` table |
  | 09-17 | `a3d316c` | Speed work: incremental prune, PG memory settings added to the VPS `.env` (backup `.env.bak_20260917`), DB restarted, about 30 s downtime |
  | 09-17 | `c53d771` | Negation fix; production cleanup removed 23 absence tags (backup `log/absence_tags_backup_20260917T142722Z.json`) |
  | 09-21 | `a7f9ad7` | Parse-cache seeding and join-shaped tag matching (the user confirmed and the VPS verified on 2026-12-08) |
  | 12-09 | `45d6afc` | `GET /process/status` gains `last_received_at` / `received_last_24h`; `raw_properties.received_at` self-migrated (10,385 rows backfilled from `updated_at`). Pre-deploy backup `~/pre_deploy_20261209.dump` (377 MB) on the VPS. App and worker only (`--no-deps`), about 20 s API downtime. **Latest deploy** |

- **Live state (2026-12-08):**
  - **Containers:**
    - All 3 are up with 0 restarts: `db` since 09-17, `app` and `worker` since 09-21.
    - `app` is healthy and uses about 110 MB; `worker` about 70 MB; `db` about 1 GB.
    - The DB is 1.08 GB; the volume `real-estate-search_pgdata` is 1.26 GB.
    - PG settings are live: `shared_buffers` 2 GB, `effective_cache_size` 5 GB, `work_mem` 16 MB.
  - **Catalog:**
    - 9,093 properties: 5,710 FOR_SALE, 1,820 FOR_RENT, 1,563 PENDING.
    - Raw rows: 9,093 processed, 1,292 `skipped_not_for_sale`.
    - Other tables: 27,031 POIs, 72,390 regions, 32,164 feature embeddings, 498 open-house events (only 1 still upcoming).
  - **The MLS feed stopped:**
    - The last `POST /process` was **2026-10-19**, and the last property write was 2026-10-19 15:42 UTC.
    - All 882 ingest calls came from 4 Azure IPs (168.61.176–183.x, the exporter).
    - **Cadence:** when running, the exporter calls every 10 minutes (:00, :10, …, 1–2 calls per tick), but only in bursts. It ran 09-21 → 09-22, 10-02 → 10-06, 10-08 → 10-10, 10-12 → 10-13 and 10-19 (11:00–15:40), with gaps of 10, 2, 1.5 and 5.5 days. Every call returned 202.
    - On 10-19, 432 properties were received, 365 of them new.
    - The same IP `168.61.176.197` still makes `/search` and `/properties` calls (12-05, 12-07, 12-08), so the network path works: their sync job stopped, not the connection.
    - The catalog has been frozen since then. Sold or withdrawn listings are still shown, because removal relies on the exporter re-sending them.
  - **Traffic:**
    - `/search` fell from about 580 a week (mid-September) to 2–24 a week since October; recent queries look like testing.
    - The frontend calls `POST /properties` and `GET /properties/{id}`.
  - **Phrase cache:** `feature_phrase_cache` is empty (0 rows). This is expected: it is cleared whenever new tags are embedded (last on 10-19), and the few later searches with feature phrases targeted places outside the catalog.
- **Logs (all read 2026-12-08):**
  - **App** (09-21 → now):
    - No 5xx and no tracebacks. The only 422 was a search on 09-22.
    - About 226k 200s, mostly the 30 s `/health` checks.
    - About 3,000 "Invalid HTTP request" and WebSocket-probe warnings, all from bots.
    - A test search from outside (`3 bedroom pool home in Melbourne`) returned 199 homes in 7.1 s.
  - **Worker** (09-21 → 10-19, silent since because idle; the prune only logs when it does something). There were no errors and 7 warnings:
    - Overpass POI import failed for Clay County (10-02) and Sarasota County (10-05) on 504s and timeouts. Both were imported on a retry the same day.
    - `poi_coverage` now lists 41 counties, including the odd entries `(unknown)` and a duplicate `Volusia` / `Volusia County`.
    - `unmapped PropertySubType` appeared for 'RV Community', 'Ranch' and 'Stock Cooperative', leaving `home_type` NULL.
  - **DB:** all 9 errors since 09-17 came from hand-typed diagnostic queries, none from the app. No FATAL or PANIC.
  - **Container log rotation:** json-file, 100 MB × 3.
  - **Search request logs** (`log/*.jsonl`):
    - 2,801 searches between 08-03 and 12-07; the peak was about 580 a week in mid-September.
    - Large responses are stored truncated, and the logs contain no latency.
    - Entries include the client's GPS `clientLocation`, which counts as PII.
  - **System:**
    - **The disk filled on 2026-08-24** (about 10k rsyslog "No space left on device" errors that day only; now 56% used).
    - `/var/lib/containerd` is 6.8 GB, including about 5 GB of build cache that grows with every deploy. Prune it so the disk doesn't fill again.
    - No OOM kills, no docker daemon warnings.
  - **SSH:**
    - Password and keyboard-interactive auth are off; key only.
    - All 887 accepted logins since 08-07 came from **one IP with the one Azure key** (the dev machine).
    - About 111k failed attempts (root/admin/test guesses) and about 300 rejected legacy `ssh-rsa` attempts, mostly from one scanner. Nothing got in.
- **Exposure (no domain, HTTPS or reverse proxy):**
  - The app listens on plain HTTP `0.0.0.0:8888`, and `ufw` is inactive.
  - nginx, caddy and other proxies are not running.
  - The DB is on 127.0.0.1 only.
  - Bots scan the API constantly (`/.env`, `/etc/passwd`, `/mcp`, …; thousands of 404s).
  - Because `/process` has no auth, anyone who finds it can inject listings and spend vision money.
  - Azure NSG rules can't be seen from the VM.
- **Backups (since 2026-12-10):**
  - **Nightly:** `~/backups/backup_db.sh`, run from azureuser's crontab at `0 8 * * *` (08:00 UTC = 03:00 Eastern). It:
    - writes a `pg_dump -Fc` to `~/backups/real_estate_YYYYMMDD_HHMM.dump` (about 360 MB, about 80 s);
    - checks the dump with `pg_restore -l` before keeping it;
    - keeps the newest 7;
    - skips the run if less than 3 GB is free;
    - logs to `~/backups/backup.log`.
  - Restore: `docker exec -i real-estate-search-db-1 sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists' < FILE`.
  - **Off-server copies are manual.** The newest one is `vps_data/vps_full_20261210.dump` on the dev machine; its sha256 matched the server copy.
  - Older one-off dumps in `~`: 08-07, 08-12, 08-17, 08-21 and `pre_deploy_20261209.dump`.
- **Reboot behaviour (fixed 2026-12-10):**
  - `db` now has restart policy `unless-stopped`. It was set live with `docker update` and is also committed in `docker-compose.yml`.
  - The pending kernel and libc updates were applied by a reboot at 07:41 UTC. The kernel went from 6.17.0-1021 to 7.0.0-1020-azure.
  - All 3 containers came back by themselves. The API was healthy again 52 s after the reboot command, with 0 errors and identical search results.
- **Pending DB recreate:** the running `db` container uses image `8e175faf`, but the `realestatesearch-db:local` tag now points to `35a64e70`.
  - The next `docker compose up` that includes `db` will recreate it, a short DB restart. The committed compose changes (restart policy, port line) would also trigger a recreate.
  - Deploys use `--no-deps app worker`, which avoids this.
  - Image `8e175faf` is no longer in the image store; it was already gone on 2026-12-08. The container runs from its own snapshot, which survived the 2026-12-10 reboot. It cannot be recreated from `8e175faf`, only from `35a64e70`.
  - Recreating is safe: `35a64e70` has the same PostgreSQL 16.4, PostGIS 3.4.3 and pgvector 0.8.6 as the installed extensions (checked 2026-12-10). Take a backup first anyway.
- **Housekeeping:**
  - The Docker build cache was pruned on 2026-12-10, freeing 5.5 GB; the disk went from 59% to 42% used.
  - About 1.5 GB of old dumps remain in `~`.
  - The untracked `.env.bak_20260917` is still in the repo.
- **Not in this repo:** the frontend and the MLS exporter.
- **Compose on the VPS:** the DB loopback binding `127.0.0.1:5433:5432` and `restart: unless-stopped` are committed now (local change of 2026-12-10, pending the user's commit). Until the VPS repo has that commit, it keeps its old uncommitted edit of the port line.
  - For the deploy that brings the commit: `git stash` → `git merge --ff-only` → **`git stash drop`**. Don't use `stash pop`: the commit already contains the binding, and pop would conflict.
  - Afterwards, `git status` should be clean and `ss -ltn | grep 5433` should show 127.0.0.1.
- **Verification checklist:**
  - `SHOW shared_buffers`;
  - `/dev/shm` is 1G;
  - the index `idx_raw_properties_updated_at` exists;
  - the worker log is clean;
  - re-time a few searches.
- **Production size (2026-09-17):** about 7,619 properties and 7,834 raw rows. The September restage added about 1,432 rentals. Production request logs live in `~/real-estate-search/log/*.jsonl`.

### 9.4 Data and backups in the working tree (untracked unless noted)

- **Database dumps:**
  - `real_estate_backup_20260813.dump` (289 MB, repo root);
  - `local_data/local_full_20260904.dump`;
  - `vps_data/vps_full_2026090{3,5}.dump` and `vps_regions_20260903.dump` (production copies; may contain agent PII);
  - `real_estate_data/`: Zillow raw parts, older dumps, `Full-FL-Regions_script.sql`, and the deleted-ID list.
- **Tracked samples:** `req.json`, `zillow_raw__20260402_185502.json`, `mls_sample15.json`, `sample_data/Listing_1FromApi.json`, model and size comparison JSONs, and dedupe outputs (`removed_ids.txt`, `removed_duplicates.csv`, `property_ids.txt`).
- **`log/`:** weekly local search logs (gitignored, apart from two early files).

---

## 10. Decision log [notes]

| Date | Decision |
|---|---|
| 2026-07-07 | The owner commits all changes; no Co-Authored-By trailers. |
| Jun–Jul | Covered pool is a single boolean. Uncovered = has a pool and not covered. Pool existence comes from image evidence, not the RESO flag. Re-vision Pool photos only, never Exterior. |
| 2026-08-21 / 08-24 | Two server-side fixes for the filters round-trip were reverted; the owner then shipped the "client rule" (§6.2 step 7). Don't change `updated_query` merge behavior without agreeing the exact output string first. |
| 2026-08-25 | Natural-language semantics: hard/soft strength, concession clauses produce no criterion, `RELAX_FLOOR = 5`, beachside = barrier-island cities, persistent phrase cache. |
| 2026-09-07 | Upload identity = exporter GUID wrapper id; search `propertyId` = that GUID. |
| 2026-09-08 | Accept both camelCase and PascalCase MLS exports. |
| 2026-09-10 | Pending and Active Under Contract are searchable (PENDING); land is searchable as LOT. No delete endpoint: removals come from the exporter re-sending a non-Active status, or a manual ID-list delete. |
| 2026-09-11 | "Show all sales": lots appear in every result set unless a type narrows it. Rentals (E/F) are searchable through listing_mode rent; commercial sales (D) never are. Card photos ≥ 640 px. |
| 2026-09-14 | Location-first regions: the pin decides county/city/ZIP/neighborhood, overlapping cities count for both, untrusted pins are hidden. Open-house label in US Eastern / Central time. |
| 2026-09-16 | Open-house search through the `property_open_houses` table; `updated_query` unchanged by open-house filters. |
| 2026-09-17 | Negation = homes WITH X subtracted; absence and provision tags are cleaned at source and guarded at search time. top_k stays at 200. Other speed options (per-phrase parallel LLM filter, time budget, phrase-cache pre-fill) were **deferred** ("let's see later"). |
| 2026-09-21 | Shipped parse-cache seeding for the frontend's echo call, and the join-shaped feature match (long-tag phrases 5–8 s → ~0.5 s in production). |

---

## 11. Open issues and known gaps

### 11.1 Operational and security (do first)

1. **Local DB is down.** See §9.1 for the restart and the fix.
2. **Listing-agent PII is committed to GitHub.** `mls_sample15.json` (agent emails and phones, plus `PrivateRemarks`, in all 15 records) and `sample_data/Listing_1FromApi.json`. Removing them from history would need a history rewrite.
3. **Plaintext DB password** in one allow rule in `.claude/settings.local.json`. The default `admin123` password is also in `settings.py` and the README.
4. **No authentication anywhere,** including the paid endpoints (`/process`, `/test/compare-vision`). CORS is `*`, `/docs` is public, `debug` is public, and the upload has no size cap. Locally the DB and API listen on 0.0.0.0.
5. **5.8 GB image** (`.dockerignore` gaps).
6. **Schema drift risk.** Some columns and constraints exist only in `schema/postgresql.sql`, so a database created before them is missing them silently. The failure modes are loops, not errors:
   - Without `ingest_attempts`, `_record_failure`'s UPDATE fails and is swallowed. `updated_at` is not bumped, so the oldest-first claim picks the same bad row every 10 s and **blocks the queue**.
   - Without `failed` in the status CHECK, a failing row retries forever (the 2026-08 loop).
   - Without `skipped_not_for_sale`, prune part 3 fails whenever an off-catalog pending row exists. The watermark is never set, so every prune is a full pass, every 5 s.

### 11.2 Correctness, observed in code

**Search: highest impact first (found in the second pass):**

- **Prices and counts are read as street addresses** (reproduced locally with `parse_address`). The house-number pattern accepts "300k" and "2", and "bay"/"is" are street suffixes. So "homes under 300k Palm Bay", "pool homes 350k Merritt Island", "2 Palm Bay pool homes" and "4 Merritt Island homes" become address lookups that match nothing, which returns **0 results**, skips location detection and switches listing mode to "any". Palm Bay and Merritt Island are two of the largest Brevard cities. "$300k" is safe (a `$` prefix is skipped), and "in Palm Bay under 400k" is safe.
- **Named landmarks collapse to POI categories** (confirmed in code). The keyword check runs before geocoding: "near Wickham Park" = near any park, and "near Holmes Regional Medical Center" = near any hospital.
- **"Near X" centroids can blow up** (confirmed in code). The centroid query doesn't exclude (0,0) undisclosed-address pins or untrusted pins, and has no state scope. Spread is the MAX distance, so one bad pin can make "near Melbourne" cover everything.
- **"Neighbors of Melbourne" drops the real neighbors** (confirmed in code). The exclusion is a contains-ILIKE, so West Melbourne, Melbourne Beach and Melbourne Village are all excluded.
- **Unit numbers match by prefix**, so "Apt 1" matches several units and `exactAddress` comes back false.

**Ingestion and data:**

- **Transient vision failures become permanent** "Unknown" stubs. The photo is never retried, because a re-upload sees no URL diff.
- **`ingest_attempts` is never reset**, so a re-uploaded `failed` row is parked again after one new failure.
- **The claim lock is released before processing,** so a second worker replica would double-process rows and double vision spend.
- **zpid adoption ignores recency,** so a late stale record can overwrite a newer one. MLS `ListingId` also shares the `zpid` namespace with old Zillow ids.
- **Pool guard during full rebuilds** runs while `room_instances` are deleted, so a condo with a private-pool photo can lose `has_pool` until its next refresh.
- **`pool_override` has no writer.**
- **Phase 4 match sets are keyed by phrase only.** The same phrase with a different `room_context` or negation overwrites the other's set.
- **The majority-state trim runs after relaxation**, so relaxation can be decided on rows that are later dropped.
- **Exact bedroom counts widen on echo.** "exactly 2 bedrooms" echoes `beds_min=2`; if the frontend resends it, the search becomes ≥2 (the results half of the filters round-trip).
- **Unresolvable landmarks are silently skipped,** so the result is unfiltered with no flag. Embedding and geocode API outages give a 500.
- **Area-relation centroids** use unscoped `ILIKE '%place%'` ("Melbourne" also matches Melbourne Beach and West Melbourne).
- **Open-house card label** shows the first upcoming event, not the one that matched the search window.
- **NOTIFY cost.** `feature_embeddings` is never pruned by ingest. Every ingested property sends a NOTIFY. The app then rebuilds the registry (DISTINCT room_type plus DISTINCT unnest over all tags), and the embedding sync runs another DISTINCT unnest plus a full read of `feature_embeddings`.
- **`zpid` is shared between Zillow and MLS.** A new MLS row whose `ListingId` equals an old Zillow zpid takes over that unrelated property. On the update path `zpid = COALESCE(...)` can hit the unique index, and after 5 failures the row is parked as `failed` *(unverified)*.
- **An exclusive lock on `pois` after every ingest.** `ensure_coverage` runs `ALTER TABLE pois ADD COLUMN IF NOT EXISTS` each time, which takes an ACCESS EXCLUSIVE lock even when the column exists. Proximity searches can queue behind it (db_ingest avoids this same trap with its advisory lock) *(unverified under load)*.
- **POI coverage is frozen after a county's first import.** The fetch box is the property spread at that moment + 0.12°, tracked per county name and never widened. Later listings elsewhere in the county get no POIs. Bad pins can blow the box up, and properties with no county share one "(unknown)" box.
- **Paid re-vision on races.** An upload that arrives while a new row is being processed (non-batch path) leaves it `unprocessed`; `mark_processed` fails and the next claim re-analyzes every photo. A Zillow re-scrape under a new GUID also re-analyzes everything, because the photo diff is keyed by GUID.
- **`cleanup_absence_tags` leaves empty rows**: instances it empties keep their room type with no tags (not Unknown), and `rooms.count` is not updated.
- **The parser's region list can vanish for 10 min** after one DB error (an empty block is cached).
- **No OpenAI client timeout**: a stalled parse can hold a request for about an hour (§6.4).

### 11.3 Product gaps carried from the notes (still present in code)

- **School search can't find MLS listings.** The adapter stores no school rows, so "near a good school" or a named school matches only legacy Zillow rows, or nothing. This is the practical cost of the unstarted ratings backfill below.
- **Listings outside the ~20 polygon counties are hidden from the map.** Their pins come out untrusted (§5.6), so they have null coordinates and are dropped from bounds and drawn-polygon searches. Loading `Full-FL-Regions_script.sql` (all 67 counties) and re-running `backfill_region_ids` would fix this.

- **ZIP searches** ("homes in 32940"): there is no ZIP field in the parser, so the ZIP becomes a feature plus the Brevard default. ZIP regions are never used for search.
- **Bare unit numbers** ("1420 Huntington Lane 2101") are not parsed as units. Proposed rule: a bare token after the street suffix counts as a unit when it is followed by city/state/ZIP/end.
- **Relative weekdays:** "sunday afternoon open houses" can parse as *any* Sunday. Proposed deterministic guard: a single weekday with no dates and no "every/any" wording → the next such date.
- **Default-area scoping:** queries that name no place are scoped to Brevard, which hides other counties' MLS listings (e.g. Sebastian). Revisit once the MLS footprint is known.
- **Parser wording variance:** "updated" vs "updated home" gave 573 vs 45 results. The phrase cache is keyed by the exact phrase.
- **`feature_phrase_cache` is wiped on ingest.** Pre-filling it from the 388 distinct production queries only helps once the wipe stops. Also deferred: per-phrase parallel LLM filtering with a ~6 s budget.
- **Frontend issues:** the triple call per search (the echo is now cheap); appending " in Brevard County, FL" to place-less queries; handling LOT / COMMERCIAL / PENDING / FOR_RENT.
- **Not started:** a school-ratings backfill (FL DOE grades), and a decision on whether to retire the `rent_estimate` filter or find a source for it.

### 11.4 Stale documentation

- `README.md` (last updated May) describes Azure OpenAI, `/job`, `/saveprocesseddata`, `job_manager.py`, a `zillowProperties` response and "not vector search". All of that is wrong now.
- `schema/README.md` is an Azure provisioning guide (legacy).
- Some schema comments are stale: the catalog statuses, `locality`, the `vision_batches.items` layout, and region ids being the "source of truth".
- The `main.py` and `region_resolver.py` docstrings still mention IP detection and "regionId only when the polygon filtered".
