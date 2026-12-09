# Real Estate Search: Design Principles

The rules this project follows, why each exists, where the code enforces it, and where it is currently broken. Companion to [PROJECT_KNOWLEDGE.md](PROJECT_KNOWLEDGE.md), which describes *what* the system does, and [CODE_MAP.md](CODE_MAP.md), which says *where* it lives.

**Sources:**
- code comments marked "Product rule", "Client requirement" or "client feedback";
- the parser's system prompt (`query_parser.SYSTEM_PROMPT_TEMPLATE`);
- the commit messages (143 commits, Mar–Sep 2026);
- the decisions in earlier session notes.

All verified against `a7f9ad7` on 2026-12-08.

**Before changing behavior,** check whether it breaks one of these rules. Several of them came from client requests and were agreed explicitly, so changing them is a product decision, not a code cleanup.

---

## Part A: Product principles (what a result means)

### A1. Return only homes that match every requirement
- **Rule:** a result must satisfy *all* hard criteria. Nothing is ranked by similarity, and nothing "close enough" is padded in.
- **Why:** this is the product promise. The app's own description says "returns only properties that match ALL criteria". Vector search is used only to *find which tags count* for a phrase, never to rank homes.
- **Where:** `orchestrator.search` intersects id sets phase by phase. The only ordering is open-house time, then soft-wish count, then id.
- **Exception:** auto-relaxation (A5) loosens a hard *feature* when it would leave fewer than 5 homes, and it says so in `relaxed`.

### A2. Same query, same answer
- **Rule:** an identical request returns the identical result set in the identical order.
- **Why:** the client noticed results changing between identical searches (commits "stable result per query" and "stable count sum", Apr 2026). LLM output varies from call to call, so every LLM-dependent step is pinned down.
- **Where:**
  - Results sort by internal id as the final tie-break, and pages are sliced from one sorted list.
  - `feature_phrase_cache` stores each phrase's curated tag list permanently, so the LLM curates a phrase once.
  - `_PARSE_CACHE` holds parses for 5 minutes, keyed by Eastern date + query.
  - `seed_parse_cache` makes the frontend's echo call reuse the first parse instead of re-asking the LLM ("updated" vs "updated home" once gave 573 vs 45 homes).
- **Known breaks:**
  - The phrase cache is wiped whenever new tags are embedded, which happens on most ingests.
  - Parser wording varies between calls once the 5-minute cache expires.

### A3. The LLM translates; deterministic code decides
- **Rule:** LLMs are used for exactly four jobs:
  1. turning the query into criteria;
  2. choosing which tags match a phrase;
  3. geocoding an unknown landmark;
  4. describing photos.

  Everything else is SQL, PostGIS or plain Python. Any product rule the prompt states is *also* enforced in code after the LLM answers.
- **Why:** LLM output drifts. The comments say "The prompt says so too, but enforce it deterministically".
- **Where:**
  - The post-processing in `query_parser._parse_query_uncached` (bare-number rules, room-type and strength normalization).
  - `drop_non_asserting` filters the LLM-curated tag lists.
  - `address_lookup` detects addresses with no LLM.
  - Room types and colors are normalized to fixed vocabularies at ingest.

### A4. Trust what the camera saw, not what the listing claims
- **Rule:** amenities visible in photos are decided from the photo analysis, not the listing's metadata flags.
- **Why:** listing agents in amenity communities tick "private pool" for the *community's* pool. That produced wrong pool results (Aug 2026: "consider only image pool evidence, not metadata").
- **Where:**
  - A pool search uses a private Pool photo or `has_covered_pool` (`_filter_by_pool_evidence`).
  - `_apply_pool_metadata_guard` demotes the feed's `has_pool` for condos and units, and for community-pool descriptions, when no private Pool photo exists.
  - A pool counts as covered only when the screen or roof is over the *water*.
  - Kitchen color = cabinet color, and ceiling color is ignored (prompt rules, Jun 2026).
- **Related rules:**
  - Re-vision Pool photos only, never Exterior (decision, Jun–Jul).
  - Community pools are tagged "community pool" and never count as the home's pool. This is enforced in three places: a prompt rule, the `_ensure_community_pool_tag` backstop, and unit-pool verification.
- **Known break:** `reclassify_pool_coverage` without `--pool-only` re-visions Exterior photos too.

### A5. Never return nothing because of a wish
- **Rule:** the parser splits features into **hard** (concrete and checkable: "granite countertops", "fenced yard") and **soft** (opinions and feelings: "great kitchen", "feels private").
  - Hard features filter. Soft features only rank, and each card lists the soft wishes it satisfies (`matchedSoft`).
  - When unsure, the parser picks soft: a wrong hard requirement can wipe out every result.
  - If the hard features leave fewer than `RELAX_FLOOR = 5` homes, the weakest one (the fewest matches) is turned into a soft wish. This repeats until at least 5 homes remain, and each loosened phrase is reported in `relaxed`.
- **Why:** conversational queries mix requirements with wishes (commit `7c100ba`, 2026-08-25).
- **Never relaxed:**
  - structured criteria: place, price, beds/baths, size, year, type, pool, beachside, color;
  - negations;
  - any search containing a typed address.
- **Concessions** ("don't mind an older kitchen", "yard doesn't matter") produce **no criterion at all**. A negated soft wish ("doesn't need to be big") is dropped and never excludes homes.

### A6. Explicit input beats inferred input
- **Rule:** the more deliberate the input, the higher its priority:
  1. A typed street address overrides the map viewport and any drawn polygon.
  2. A request filter (a UI control) overrides the value parsed from text. A UI `beds_min` even replaces an exact parsed count or a parsed maximum.
  3. The request's `listing_type` beats a parsed rent intent.
  4. A place named in the query beats location detection.
- **Where:** `filter_engine.apply_hard_filters` (the `covered` set), `orchestrator._listing_mode`, Phase 0 in `orchestrator.search`.

### A7. Bare numbers have fixed meanings
| Typed | Meaning | Enforced in |
|---|---|---|
| "3 bedrooms" | at least 3 (exact only with "exactly/only/just") | parser post-processing |
| "400k homes" | at most $400k | parser post-processing (`min == max` → drop min) |
| "2000 sqft" | at least 2,000 | parser post-processing (drop max) |
| "built in 2005" | 2005 or newer | parser post-processing (drop max) |
| "$2k/mo" | a rent bound, and the search switches to rentals | parser prompt |

- **Why:** an exact-price parse matched almost nothing ("homes 400k" gave 3 results instead of ~900). Agreed with the client on 2026-08-18 and 2026-08-24.

### A8. Negation means "exclude homes that HAVE it", and nothing broader
- **Rule:**
  - "No pool" is an **atomic** negation: exclude homes with a pool.
  - "Uncovered pool" is a **modifier** negation: require a pool, and exclude covered ones.
  - A negation never spreads to related features ("without granite" does not exclude quartz).
  - A negation matches only tags that *assert* the feature. "Ceiling fan prep" or "ceiling fan not visible" must not count as having a fan.
- **Where:**
  - the parser prompt (NEGATION SEMANTICS);
  - `feature_resolver.drop_non_asserting`, applied to both the resolver's list and the registry union;
  - `db_ingest.drop_absence_tags` (absence tags are dropped at ingest), plus the `cleanup_absence_tags` script for older rows (commit `c53d771`).
- **Special case:** "no uncovered pool" = no pool, or a covered one. It's an OR, handled by `_filter_by_no_uncovered_pool`.

### A9. Places are municipalities, and the map pin decides membership
- **Rules:**
  - **Strict names.** "Melbourne" does not include West Melbourne, Melbourne Beach or Melbourne Village: city and locality must equal the name exactly. Neighborhood, subdivision and county match on whole words, so "viera" matches "Viera East" but not "Riviera" (commit `73b90dc`).
  - **Location-first.** A property's county, city, ZIP and neighborhood come from where its pin falls in the boundary polygons, not from the mailing address. Overlapping cities count for both (a home in Viera is also in Rockledge or Melbourne). A pin far from its stated county is *untrusted* and hidden from the map (commit `1f64279`, 2026-09-14).
  - **Region honesty.** A returned `regionId` and polygon is the boundary that filtered or labeled the search. Originally the rule was "an id is a promise the pins are that region's geometry"; a display-only case was added later (Viera).
- **Where:** `filter_engine` name matching, `db_ingest.assign_region_ids`, `region_resolver.resolve_search_region`.
- **Known breaks:** area relations ("near X", "neighbors of X") use a contains-match, so they violate strict naming (PROJECT_KNOWLEDGE §11.2).

### A10. The catalog is what is for sale (or for rent), never mixed
- **Rule:**
  - Searchable statuses are FOR_SALE and PENDING (Active Under Contract), plus FOR_RENT.
  - Sale searches never include rentals, whose price is a monthly rent. Rent searches never include sales.
  - Land lots appear in every sale search unless a home type narrows it. Commercial *sales* are never searchable; commercial *leases* are rentals.
  - There is no delete endpoint. A listing leaves when the exporter re-sends it with an inactive status.
- **Why:** client requirements, 2026-09-10 and 2026-09-11.
- **Where:** `raw_db.CATALOG_STATUSES`, `raw_db.prune_non_for_sale`, `orchestrator._listing_mode`, `filter_engine` (listing mode), and the `mls_adapter` class mapping.

### A11. The map must never lie
- **Rule:**
  - Pins are never paginated: every match gets a pin, while the cards are paged.
  - A listing with no coordinates gets null, never a fake (0,0) that would drop a pin in the Atlantic.
  - Untrusted pins are null and excluded from map-area searches.
  - The polygon returned is drawn from the same row that filtered the search.
- **Where:** `orchestrator._load_pins`, `_load_results`, `SearchResponse.polygons`.

### A12. Presentation is predictable
- **Photo groups** use a fixed order: Exterior, Pool, Kitchen, Living Room, Dining Room, Bedroom, Bathroom, Garage, Community Pool, then legacy types, with Other always last (client feedback).
- **The "Main" strip** takes the first photo of each group. Its first photo is the house front (a client requirement), or the listing's lead photo when there is no exterior shot.
- **Pool photos** that show water sort ahead of equipment shots.
- **Card photos** use the smallest rendition at least 640 px wide (frontend requirement, 2026-09-11); `/search/photos` serves full size.
- **Open-house labels** use the listing's local time: Eastern, or Central for 9 panhandle counties.
- **`query` vs `updated_query`.** `query` is echoed *verbatim*. `updated_query` is display-only:
  - It is the typed text plus the detected area.
  - A UI filter that restates the typed value adds nothing.
  - A UI filter that differs *replaces* the typed phrase, so each value is mentioned once (the owner's "client rule", 2026-08-24).
  - Open-house and listing-type filters never change it.
- **The `filters` object uses 0 and [] to mean unset** (client contract), and the API treats 0 and [] sent back to it as unset too.

### A13. Fail visibly; never dump the catalog
- **Rule:**
  - A query that yields no criteria (gibberish), with no bounds, filters or drawn polygon, gets a **422**, not the whole catalog.
  - A parse failure (e.g. an LLM outage) gets a **503**, not an unfiltered "match everything".
  - An address that matches no home gives an empty result.
- **Why:** audit, 2026-07-02.
- **Deliberate exceptions:** `ignore_region` ("remove boundaries") and a drawn polygon may run with zero criteria.
- **Known breaks:**
  - An unresolvable landmark or area is skipped silently, which widens the result with no flag.
  - The price-as-address bug (PROJECT_KNOWLEDGE §11.2) returns 0 homes for a valid query.

---

## Part B: Engineering principles (how it is built)

### B1. Spend on vision once per photo, and as cheaply as possible
- Each photo is analyzed **once**. Re-uploads diff the canonical (widest) photo URL against `room_instances.photo_url`. The result is one of three paths:
  - same photos → a metadata-only refresh, with no vision;
  - some photos changed → vision only on the new ones;
  - new listing → vision on every photo.
- A failed analysis still stores an "Unknown" stub, so the photo is never paid for twice. Cost wins over completeness here; see PROJECT_KNOWLEDGE §11.2.
- **The Batch API path** halves the price. Grouping up to 20 images per request sends the ~19k-character prompt once per group, not per image (~1.8k vs ~6.8k tokens per photo). In batch mode, photos are never analyzed at full price ("must never drain at full price", `raw_db.claim_pending_batch`).
- **Search-side savings:**
  - embedding top-K plus an LLM filter, instead of putting the whole tag catalog in the prompt (~$0.25 per search in legacy mode);
  - incremental embedding;
  - the parse cache and seeding.

### B2. Never guess when matching LLM output
- A grouped vision reply must echo each image's index. A reply without exactly one entry per index is rejected. The group retries at 5 images, then 1, then gets an Unknown stub: "never guessed" (commit `7cebcc9`).
- Request-level failures climb the same retry ladder. Malformed output lines are isolated so they can't stall a batch.

### B3. Ingestion is idempotent and safe under races
- **Raw rows:** upserts use `ON CONFLICT`. The loser of an insert race must not drop its payload.
- **Optimistic concurrency:** `mark_processed` succeeds only if `updated_at` is unchanged since the claim. A concurrent re-upload re-queues the row instead of being lost.
- **Child rebuilds** (delete, then insert) run in one transaction, so a crash can't leave a property without rooms.
- **Poison rows** go to the back of the queue. After `MAX_INGEST_ATTEMPTS = 5` they are parked as `failed`, so they can't block the queue (2026-07-02, 2026-08-25).
- **Schema changes at startup** are serialized with a session advisory lock, because `ALTER TABLE` takes an exclusive lock even when nothing changes. POI imports have their own advisory lock.
- **Claims** use `FOR UPDATE SKIP LOCKED`. *Caveat:* the claim commits before processing, so exactly one worker replica must run.

### B4. Background loops heal themselves
- **The app's LISTEN connection** is supervised: a heartbeat every 30 s, reconnect on failure, and one compensating refresh after a reconnect (NOTIFYs sent while disconnected are lost).
- **Prune** runs incrementally from a watermark, with a full pass every 30 min.
- **POI import** is automatic for new counties, has a cooldown, and one county's failure doesn't abort the others.
- **Startup** retries the DB connection 15 times, because "the database system is starting up". An embedding outage at startup is logged and doesn't block boot.
- **Location detection** "must never break a search" (`geolocate.locate_by_point` swallows errors).

### B5. Deterministic guards around every LLM output
- Vision:
  - Room types are mapped to 8 canonical names, anything else to Unknown.
  - Colors are mapped to the 13-color palette.
  - Absence tags are dropped.
  - A community-pool tag is added when the amenity signals are unambiguous.
  - Condo pools get a second verification call.
- Parser:
  - Bare-number rules, `room_context` mapped to canonical rooms, `strength` defaulting to hard, distances validated.
  - Malformed criteria are skipped one at a time instead of failing the whole parse.
- Tag curation: `drop_non_asserting`. If the LLM filter fails, the raw top-K is used but **not cached**, so a bad answer doesn't persist.

### B6. One internal record shape
- **Rule:** all ingestion consumes one record shape, the historical Zillow layout. `mls_adapter.transform_mls` converts MLS/RESO records into it, so the worker, `db_ingest` and search didn't change when the data source did (Sep 2026).
- **Corollary:** fields the adapter drops are invisible downstream (e.g. MLS school names; see PROJECT_KNOWLEDGE §11.3).

### B7. Shared code paths, so outputs never drift
- `/properties`, `/properties/{id}` and `/search` cards all come from `orchestrator._load_results`.
- `/search/photos` uses the same `_photo_groups` as the cards.
- The sync and batch vision paths share `build_vision_system_prompt` and `parse_vision_content`, so both produce identical results.
- The test router reuses the real vision parser.

### B8. Scale through configuration, not code
- **Rule:** limits that depend on the OpenAI account are settings: `VISION_BATCH_QUEUE_TOKENS`, `VISION_BATCH_MAX_TOKENS`, `VISION_GROUP_MAX_IMAGES`, `VISION_BATCH_MAX_ITEMS`. "A tier raise is now purely an .env change" (commit `48ef84e`).
- **Same idea:**
  - model names (`OPENAI_MODEL`, `OPENAI_MODEL_FOR_QUERY`);
  - the default area (`DEFAULT_SEARCH_COUNTY`);
  - the card photo width;
  - the retrieval mode.

### B9. Measure before optimizing, and record the numbers
- **The feature-match SQL shape** switches at 24 tags. The crossover was measured on production over three pool sizes, and both shapes were checked to return identical sets over 24 phrases (comment above `_FEATURE_JOIN_MIN_TAGS`).
- **`top_k` stays at 200**, because 100 lost real matches.
- **Page first:** the expensive photo and raw-record load runs only for the requested page.
- **Overlap:** feature-phrase resolution starts right after the parse and runs alongside region resolution and the SQL filters.
- **GZip** applies to responses over 8 KB.

### B10. Self-migrating schema, for additions only
- **Rule:** new columns, indexes and tables are added at startup with idempotent DDL (`ensure_property_columns`, and each module's `_ensure_tables`), because `schema/postgresql.sql` runs only on a fresh volume.
- **Known break:** older schema-only items were never back-ported (PROJECT_KNOWLEDGE §11.1 item 6). **New schema changes should follow the startup-DDL pattern.**

### B11. Operational hygiene learned from incidents
- **Disk:** `/health/disk` exists because runaway logs filled the disk and took Postgres down (2026-08). Request logs are weekly JSONL files, one line per request, with bodies over 200 KB truncated.
- **Startup:** a blank `.env` value used to crash startup; now empty values are ignored. Caveat: a blank `POSTGRES_PASSWORD` silently becomes `admin123`.
- **Worker size:** the worker processes 1 row per claim. `WORKER_BATCH_SIZE` went from 3 to 1 on 2026-06-18 (commit `a6504d7`; no reason recorded).

---

## Part C: Working agreements with the owner

- **Commits:** the owner commits all changes. Claude doesn't commit or push, and never adds Co-Authored-By trailers (decision, 2026-07-07).
- **Confirm first:** irreversible actions need confirmation. That includes push, deletes, dropping tables, restarting production, and paid bulk re-vision.
- **`updated_query`:** don't change its merge behavior without first agreeing the exact output string. Two server-side fixes were reverted in Aug 2026 for this reason.
- **Production data:** production data contains listing-agent personal information. Inspect it on the VPS; don't copy raw rows to local machines.
- **Deferred ideas:** speed options deferred on 2026-09-17 ("let's see later") are listed in PROJECT_KNOWLEDGE §11.3. Don't start them unprompted.

---

## Part D: Where the code currently breaks these principles

Details and file references are in PROJECT_KNOWLEDGE §11.

| Principle | Break |
|---|---|
| A1, A13 | "homes under 300k Palm Bay" is read as a street address, giving 0 results |
| A1 | A named landmark ("Wickham Park") collapses to its POI category ("any park") |
| A9 | "Near X" / "neighbors of X" use a contains-match; one bad pin can stretch the radius to cover everything |
| A13 | Unresolvable landmarks and areas are skipped silently, widening results with no flag |
| A2 | The phrase cache is wiped on most ingests; parser wording varies once the cache expires |
| A4 | `reclassify_pool_coverage` also re-visions Exterior photos, and its results are overwritten on the next write |
| A10 / B6 | MLS listings carry no school rows, so school searches can't find them |
| A11 | Listings outside the ~20 polygon counties get untrusted pins and disappear from the map |
| B1 | A transient vision failure becomes a permanent Unknown stub (cost wins over completeness) |
| B3 | Only safe with a single worker; `ingest_attempts` never resets |
| B10 | Schema-only columns and constraints are missing silently on older databases |
