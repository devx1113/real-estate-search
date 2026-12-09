# Real Estate Search: Code Map, Glossary and How-To

Where each piece of logic lives, what the project's terms mean, and step-by-step recipes for common changes. Companion to [PROJECT_KNOWLEDGE.md](PROJECT_KNOWLEDGE.md) (behavior) and [PRINCIPLES.md](PRINCIPLES.md) (rules and reasons). Verified against `a7f9ad7` on 2026-12-08. Line counts are approximate.

---

## 1. Repository layout

```
config/settings.py          all settings (pydantic BaseSettings, reads .env)
src/main.py                 FastAPI app: /search, /properties, /property, /health; request log; LISTEN supervisor
src/llm_client.py           the single AsyncOpenAI client + embed_texts()
src/models/search.py        criterion models (10 types) + ParsedQuery
src/search/                 the search pipeline (read side)
src/img_analyzer/           ingestion: API, worker, vision, MLS adapter, DB writes (write side)
src/data/                   DB pool, tag registry, regions/POIs import, one-off maintenance scripts
src/data/region/            region catalog + boundary SQL exports (large)
schema/postgresql.sql       full DDL, run only when the pgdata volume is first created
schema/*azure*, chroma_db/  leftovers from the Azure era; unused
docker-compose.yml          db (PostGIS+pgvector) / app / worker
Dockerfile, Dockerfile.db   app image (COPY . .) and db image
tests/                      empty (only __init__.py)
*.json, *.csv, *.txt (root) samples and dedupe outputs; see PROJECT_KNOWLEDGE §9.4
```

Runtime processes:
- **app**: `uvicorn src.main:app`, port 8888.
- **worker**: `python -m src.img_analyzer.worker_main`.
- **db**: host port 5433.

They talk to each other only through Postgres: the `raw_properties` queue table, and `NOTIFY feature_change`.

---

## 2. Module reference

### 2.1 Web tier: `src/main.py` (~1,280 lines)
| Piece | What it does |
|---|---|
| `lifespan` | Opens the DB pool, runs `ensure_property_columns`, builds the tag registry, syncs embeddings (errors logged, not fatal), starts `_ListenerSupervisor` |
| `_ListenerSupervisor` / `_refresh_registry_and_embeddings` | Keeps `LISTEN feature_change` alive (30 s heartbeat, 2 s reconnect). On a NOTIFY: rebuild the registry, embed new tags, and **clear both resolver caches** if any tag was new |
| `log_request_response` middleware | `/search` only: appends `{req, res}` to `LOG_DIR/<year>-W<week>.jsonl` (gzip-decoded, bodies over 200 KB truncated) |
| `SearchRequest`, `Filters`, `OpenHouseFilter` | Request validation: pageSize 1–200, polygon 3–1000 points, allowed property types and listing types |
| `search_properties` (`POST /search`) | Cleans the filters (0/[] = unset), calls `orchestrator.search`, raises the 422 zero-criteria guard, builds `updated_query`, seeds the parse cache |
| `_extract_filters` | Parsed criteria → response `filters` |
| `_strip_locations`, `_merge_query_filters`, `_swap_phrase`, `_describe_filters` | Build the `updated_query` display line |
| `get_brief_properties` / `get_brief_property` | `POST /properties`, `GET /properties/{id}`: cards by GUID, case-insensitive fallback |
| `get_property` | `GET /property/{guid}`: legacy detailed snake_case view |
| `health`, `health_disk` | `/health`, `/health/disk` |

### 2.2 Search pipeline: `src/search/`
| Module | Responsibility | Key functions |
|---|---|---|
| `orchestrator.py` (~1,340) | Runs all phases in order (PROJECT_KNOWLEDGE §6.2); pool, beachside and color filters; feature matching and relaxation; ranking; cards and pins | `search`, `_match_feature_set`, `_extract_pool_filters`, `_filter_by_pool_evidence`, `_color_room_matched`, `_listing_mode`, `_load_results`, `_load_pins`, `_photo_groups`, `_collect_hard_filter_steps` (debug) |
| `query_parser.py` (~770) | LLM parse: system prompt, known-regions block, date context, post-processing rules, parse cache | `parse_query`, `_parse_query_uncached`, `seed_parse_cache`, `_build_system_prompt`, `_known_regions_block`, `canonical_room_context`, `QueryParseError` |
| `filter_engine.py` (~500) | Builds the single hard-filter SQL statement: rooms, price, area, location (name, polygon or region id), property attributes, request filters, listing mode, open house, bounds, drawn polygon | `apply_hard_filters`, `drop_district_name_outliers`, `effective_open_house_filter`, `_word_match_pattern` |
| `region_resolver.py` (~300) | Maps the searched place to one `regions` row before filtering (ID, polygon or display-only mode); majority-state trim | `resolve_search_region`, `region_membership_sql`, `region_property_ids`, `search_area_target`, `extract_search_area`, `keep_majority_location` |
| `geo_search.py` (~380) | Proximity (schools → POI category → fuzzy school → LLM geocode) and area relations (near / neighbors / between) | `apply_proximity_filters`, `apply_area_relation_filters`, `_resolve_poi_category`, `_resolve_area_centroid`, `geocode_landmark` |
| `feature_resolver.py` (~320) | Phrase → curated tag list: memory cache → DB phrase cache → embedding top-K → bundled LLM filter; the asserting-tag guard | `resolve_feature_phrases`, `_llm_filter`, `drop_non_asserting`, `clear_cache`, `clear_persisted_cache` |
| `feature_index.py` (~80) | Keeps `feature_embeddings` in sync; pgvector retrieval (sets `hnsw.ef_search ≥ k`) | `sync_feature_embeddings`, `retrieve_candidates` |
| `address_lookup.py` (~300) | Deterministic street-address detection and matching | `parse_address`, `match_address`, `known_cities` |
| `open_house.py` (~200) | Card label, value normalizers, parser date context, open-house SQL | `open_house_label`, `listing_timezone`, `local_date_context`, `open_house_where`, `open_house_exists_sql` |
| `photo_search.py` (~70) | `/search/photos`: full-size photo groups | `detailed_photos` |

### 2.3 Ingestion: `src/img_analyzer/`
| Module | Responsibility | Key functions |
|---|---|---|
| `router.py` | `POST /process`, `/process/upload`, `GET /process/status` (queue counts + `last_received_at` / `received_last_24h` feed liveness). Wraps bare MLS records, upserts into `raw_properties` | `_ingest_items`, `process_properties_upload` |
| `models.py` | `PropertyInput {id, data}` and the photo / vision-result models | `PropertyInput`, `PhotoResult` |
| `mls_adapter.py` (~460) | MLS/RESO record → internal Zillow-shaped record (status, class, home type, street, photo ladder, open houses, financing) | `is_mls_record`, `transform_mls`, `_CI`, `_merged`, `_listing_class`, `_photos`, `_open_houses` |
| `raw_db.py` (~260) | Staging queue: photo-URL diff → status, claim, optimistic `mark_processed`, catalog prune | `upsert_raw_property`, `claim_pending_batch`, `mark_processed`, `prune_non_for_sale`, `CATALOG_STATUSES` |
| `worker.py` (~670) | The loop: prune → batch step → claim 1 row → full / metadata-only / partial path → NOTIFY + POI refresh; failure accounting | `run_worker_forever`, `_worker_iteration`, `_process_unprocessed`, `_process_image_only`, `_process_partial`, `_batch_step`, `_record_failure`, `_catalog_prune` |
| `worker_main.py` | Worker process entry point (pool, signal handling, starts the loop) | `main` |
| `analyzer.py` (~330) | Sync vision calls, prompt building, output parsing, unit-pool verification | `build_vision_system_prompt`, `build_grouped_system_prompt`, `parse_vision_content`, `parse_group_output`, `analyze_photos`, `verify_unit_pool_photos` |
| `batch_vision.py` (~660) | Batch API v2: pack photo groups, submit within token budgets, collect and validate, retry tiers, readiness | `submit_waves`, `collect_completed`, `ready_properties`, `clear_property`, `gc`, `recover_when_disabled` |
| `db_ingest.py` (~820) | Writes `properties` and child rows; tolerant value parsing; pool guards; startup DDL; region-id assignment; open houses; home status | `ensure_property_columns`, `assign_region_ids`, `update_property_with_children`, `update_property_scalars`, `update_property_metadata`, `_apply_pool_metadata_guard`, `_refresh_has_covered_pool`, `drop_absence_tags`, `refresh_open_houses` |
| `prompt/prompt.txt`, `prompt/feature.txt` | Vision instructions (~116 lines) and suggested tag vocabulary (~420 lines) | |
| `test_router.py` | `POST /test/compare-vision` model A/B | `compare_vision` |
| `reclassify_pool_coverage.py` | Paid one-off: re-vision pool photos → `has_covered_pool` | `main` |

### 2.4 Shared data and scripts: `src/data/`
| Module | Responsibility |
|---|---|
| `database.py` | `get_pool()`: asyncpg pool of 5–20 connections, 15 connection attempts at startup |
| `feature_registry.py` | `registry`: every distinct tag and room type in memory, plus word-subset alternatives (`get_feature_alternatives`) |
| `geolocate.py` | `locate_by_point`: browser coordinates → the smallest covering city polygon, else the county |
| `us_states.py` | State and country name ↔ code variants |
| `import_regions.py` | Script: reload `regions` and boundaries (TRUNCATE + COPY) |
| `import_pois.py` | Overpass → `pois`; `ensure_coverage` auto-imports new counties (advisory lock 776655, 15-min cooldown) |
| `backfill_region_ids.py` | Script: re-run `assign_region_ids` for every property |
| `cleanup_absence_tags.py` | Script: strip absence tags (with backup and `--dry-run`), then NOTIFY |
| `audit_pool_tags.py` | Script: read-only community-pool tagging check |

---

## 3. How a request flows through the code

**Search:** `main.search_properties` → `orchestrator.search`:
1. `address_lookup.parse_address` / `match_address`
2. `query_parser.parse_query`
3. ignore_region and detected-location handling (`geolocate.locate_by_point`)
4. start `feature_resolver.resolve_feature_phrases` as a background task
5. `region_resolver.resolve_search_region`
6. `filter_engine.apply_hard_filters`
7. `geo_search.apply_proximity_filters` and `apply_area_relation_filters`
8. color, pool and beachside filters
9. Phase 4 feature matching and relaxation
10. `region_resolver.keep_majority_location`
11. ranking
12. `_load_pins` + `_load_results`

`main` then builds `updated_query` and the response.

**Ingest:** `router._ingest_items` (`mls_adapter.transform_mls` if needed) → `raw_db.upsert_raw_property`. Then the worker runs `worker._worker_iteration`:
- **Full path:** `analyzer.analyze_photos` / `batch_vision` → `db_ingest` writes → `raw_db.mark_processed`.
- **Partial path:** `_process_partial`.
- **Metadata-only path:** `_process_image_only`.

Each completed row ends with `_signal_features_changed` (NOTIFY plus the POI refresh). In the app, the LISTEN callback then runs `registry.build_from_db` + `sync_feature_embeddings`.

---

## 4. Glossary

| Term | Meaning |
|---|---|
| **GUID / `guid` / `propertyId`** | The listing's public id: the exporter's GUID, shared with the frontend's database. Same as `raw_properties.id` |
| **internal id** | `properties.id` (serial). Used inside the pipeline and as the final sort key; never exposed |
| **`zpid`** | Zillow property id; for MLS rows it holds `ListingId`. Used to adopt re-scraped listings under a new GUID |
| **SparkId / ListingKey / ListingId** | MLS identifiers. SparkId or ListingKey is the id fallback; ListingId goes into `zpid` |
| **Canonical photo URL** | The widest JPEG rendition of a photo. The identity of a photo for diffing, and `room_instances.photo_url` |
| **Room instance** | One analyzed photo: room type, dominant color, tags |
| **Tag / feature** | Free-text label from vision ("quartz countertops"). Stored in `room_instances.features` |
| **Unknown stub** | A `room_instances` row with `room_type='Unknown'` and no tags, written when vision fails, so the photo is never re-analyzed |
| **Registry** | In-memory set of every distinct tag and room type (`feature_registry.registry`) |
| **Phrase / alternatives** | A user's feature wording, and the stored tags that count as matching it |
| **Phrase cache** | `feature_phrase_cache`: phrase → curated alternatives, persisted for stability |
| **Asserting tag** | A tag that says the feature IS present. "Fan prep", "no fan" and "fan not visible" are non-asserting (`drop_non_asserting`) |
| **Hard / soft** | A requirement that filters / a wish that only ranks |
| **Relaxed** | A hard feature turned into a soft one because fewer than 5 homes matched; returned in `relaxed` |
| **Criterion** | One structured piece of a parsed query (10 types in `models/search.py`) |
| **Catalog statuses** | FOR_SALE, PENDING, FOR_RENT: the only statuses kept and searchable |
| **Listing mode** | `sale` (FOR_SALE + PENDING, lots included) or `rent` (FOR_RENT); `None` for address lookups |
| **Region / regionid / regiontype** | A row in `regions`; type '0' city, '1' neighborhood, '2' ZIP, '3' county, '4' state |
| **ID mode / polygon mode / name mode** | The three ways a place filters a search: stored region ids, `ST_Covers` on the polygon, or text matching |
| **Display-only region** | A region returned for labeling or drawing even though it didn't filter (e.g. Viera) |
| **Trusted pin** | Coordinates that agree with the stated county (within 5 km). Untrusted pins are hidden |
| **Location-first** | Region assignment from the pin and polygons, not the mailing address |
| **Detected location** | The area used when a query names no place: browser location, else Brevard County |
| **`updated_query`** | Display-only line describing the effective search; the frontend echoes it back |
| **Client rule** | The owner's rule for merging UI filters into `updated_query` (restated = no change; different = replace) |
| **Full / partial / metadata-only path** | The three worker paths, chosen by the photo-URL diff |
| **Batch v2** | The OpenAI Batch API vision pipeline (grouped, photo-level, prompt sent once per group) |
| **Unit-pool verification** | A second vision call for condo/unit Pool photos: community or private? |
| **Beachside** | Homes in the six barrier-island towns |
| **POI** | Point of interest from OpenStreetMap (grocery, church, park, …) |

---

## 5. How-to recipes

Each recipe lists the places that must change together. Missing one is the usual source of bugs.

### 5.1 Add a new criterion type
1. `src/models/search.py`: add a `CriterionType` value, a model class, and include it in the `Criterion` union.
2. `query_parser.SYSTEM_PROMPT_TEMPLATE`: describe it with examples. Add a branch in `_parse_query_uncached` post-processing; unknown types are skipped.
3. Apply it:
   - a SQL column condition goes in `filter_engine.apply_hard_filters`;
   - anything else gets its own phase in `orchestrator.search`.
4. Debug: add labels in `orchestrator._criterion_labels`, and add it to `hard_types` in `_collect_hard_filter_steps` if it's a hard filter.
5. If the frontend's filter panel should show it: `main.SearchFilters` + `_extract_filters`.
6. Check `orchestrator.search`'s location detection (`has_location`) and `ignore_region` handling if it is place-like.

### 5.2 Add a request filter (UI control)
1. `main.Filters`: the field plus a validator. Remember that 0, [] and "" mean unset.
2. `filter_engine.apply_hard_filters`: the condition. Add the field to the `covered` logic if it should override a parsed value.
3. `orchestrator._FILTER_STEP_LABELS` for the debug view.
4. Decide whether it changes `updated_query` (`main._describe_filters` / `_merge_query_filters`) and agree the exact string with the owner first (PRINCIPLES C).

### 5.3 Add a POI category
1. `import_pois._category`: map OSM tags to the new category.
2. `geo_search._POI_SYNONYMS`: user wording → category. Order matters: the first keyword match wins.
3. The parser prompt's proximity section: list it.
4. Re-import POIs (`python -m src.data.import_pois`); existing counties aren't re-fetched automatically.

### 5.4 Add a column to `properties`
1. `schema/postgresql.sql`, for fresh databases.
2. **Also** `db_ingest._ensure_property_columns_locked` (`ADD COLUMN IF NOT EXISTS` plus any backfill). Without this step, existing databases silently lack the column (PRINCIPLES B10).
3. Write it in `db_ingest._extract_property_fields` and the INSERT/UPDATE statements: `worker._insert_primary_full`, `update_property_scalars`, `update_property_metadata`, `update_property_with_children`.
4. For MLS data, map it in `mls_adapter.transform_mls` (the internal Zillow-shaped key).

### 5.5 Map a new MLS field
1. Read it through `_merged(data, sf)` or `_ci(...)` in `mls_adapter.transform_mls`, so camelCase/PascalCase and the StandardFieldsJson fallback all work.
2. Put it under the key the internal (Zillow-shaped) record already uses, so downstream code needs no change. Otherwise follow 5.4.
3. Test with `mls_sample15.json`. *Note:* that file contains agent personal information; don't paste it anywhere external.

### 5.6 Change the vision prompt or taxonomy
1. Edit `prompt/prompt.txt` (rules) or `prompt/feature.txt` (suggested vocabulary). Both the sync and batch paths pick it up.
2. Room types and colors are also hard-coded in `analyzer._normalize_room_type` / `_normalize_color`, the parser prompt (`color_room`, `room_context`), `CANONICAL_ROOM_TYPES` and `orchestrator._GROUP_ORDER`.
3. **Existing photos are not re-analyzed.** The photo diff skips them. Re-vision needs a deliberate re-stage that sets rows back to `unprocessed`, and it is paid: about $0.0033 per image sync, half that with the Batch API. The old re-stage helper scripts are lost.
4. Compare models first with `POST /test/compare-vision`.

### 5.7 Debug a search
1. Send the same body with `"debug": true`. The response then has `debug.parsed_query` (what the LLM understood), `debug.filter_steps` (count after every step) and `debug.stats`.
2. App logs show each phase (`Phase 0` … `Pipeline complete`), the feature alternatives used, and the relaxed phrases.
3. Request logs: `log/<year>-W<week>.jsonl` (production: `~/real-estate-search/log/` on the VPS).
4. Common causes:
   - the parser emitted a different criterion than expected (check `parsed_query`);
   - a phrase's cached alternatives are stale (`feature_phrase_cache`);
   - a place resolved to the wrong region (`filter_steps` shows the region mode);
   - the query was taken as an address (log line `Phase 0: exact address`).

### 5.8 Run maintenance scripts
`docker exec realestatesearch-app-1 python -m <module>`; see PROJECT_KNOWLEDGE §9.2. Paid or destructive ones:
- `reclassify_pool_coverage` (paid);
- `import_regions` (TRUNCATE; re-run `backfill_region_ids` afterwards);
- `cleanup_absence_tags` (run `--dry-run` first).

### 5.9 Deploy to production
See PROJECT_KNOWLEDGE §9.3. In short: the VPS repo at `~/real-estate-search`, branch `main-new`. Use `git stash`, then merge, then `git stash pop` (an uncommitted compose edit binds the DB to 127.0.0.1), then `docker compose up -d --build`, then run the checklist. Confirm with the owner before any production action.

### 5.10 Bring the local stack back up
`docker compose up -d db` (the db has no restart policy). The app and worker reconnect by themselves. Check `curl localhost:8888/health`.
