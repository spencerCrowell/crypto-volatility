"""
Pull crypto-related events from the GDELT DOC 2.0 API via the `gdeltdoc`
package, one category at a time (regulatory / security_hack / influencer —
see config.GDELT_CATEGORY_TERMS), chunked into config.GDELT_CHUNK_DAYS-day
windows across the full study period.

Each category query is built as:
    (crypto OR cryptocurrency OR bitcoin) (<category terms OR'd>)
i.e. the shared "crypto context" terms AND'd against the category-specific
terms, using GDELT's implicit-AND-via-juxtaposition query syntax. The
`gdeltdoc` package's public `Filters(keyword=...)` API only supports a
single OR'd group, so the two groups are combined by inserting a second
clause directly into the Filters object's internal query_params list.

GDELT enforces a strict rate limit per IP (shared across every tool hitting
it, not just this script), so every request is spaced by
config.GDELT_REQUEST_DELAY_SECONDS, with increasing backoff on retries.

PERSISTENCE / RESUME DESIGN:
Every successful chunk's articles are written IMMEDIATELY to their own file
in data/raw/events/_chunks/, as soon as that chunk succeeds — not held in
memory and saved only at the end. This is what makes the pipeline safe to
interrupt and resume: the final per-category CSV is assembled by reading
every chunk file on disk (across ALL runs, not just the current one), and
a chunk is only skipped on a rerun if its actual data file is confirmed to
exist on disk (not merely because the manifest log says "success") —
so a run that gets interrupted, crashes, or is killed partway through can
never silently lose data on the next run.
"""

import time
from datetime import datetime, timedelta

import pandas as pd
from gdeltdoc import Filters, GdeltDoc
from gdeltdoc.errors import RateLimitError

from src import config


def _build_filters(category_terms: list[str], start_date: str, end_date: str, num_records: int = 250) -> Filters:
    """
    Build a Filters object matching:
        (GDELT_CONTEXT_TERMS OR'd) (category_terms OR'd)
    which GDELT interprets as an AND between the two parenthesized groups.
    """
    f = Filters(
        keyword=config.GDELT_CONTEXT_TERMS,  # OR'd internally by gdeltdoc
        start_date=start_date,
        end_date=end_date,
        num_records=num_records,
    )

    # Manually insert a second OR'd clause (category terms) so the two
    # groups combine via GDELT's implicit AND. This reaches into gdeltdoc's
    # internals since its public API only supports a single keyword group.
    #
    # IMPORTANT: must insert at index 1 (right after the keyword clause),
    # NOT append at the end. The date/maxrecords clauses embed literal "&"
    # characters that become real top-level URL parameters when the query
    # string is built - appending after them would corrupt "&maxrecords=250"
    # into "&maxrecords=250(hack OR ...)", silently breaking the request.
    category_clause = "(" + " OR ".join(category_terms) + ") "
    f.query_params.insert(1, category_clause)

    return f


def _generate_date_chunks(start_date: str, end_date: str, chunk_days: int) -> list[tuple[str, str]]:
    """Split [start_date, end_date] into a list of (chunk_start, chunk_end) date-string pairs."""
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")

    chunks = []
    current = start
    while current < end:
        chunk_end = min(current + timedelta(days=chunk_days), end)
        chunks.append((current.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        current = chunk_end
    return chunks


def _chunks_dir():
    d = config.RAW_EVENTS_DIR / "_chunks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _chunk_file_path(category: str, chunk_start: str, chunk_end: str):
    """
    Path for a single chunk's saved data. Only created when a chunk returns
    at least one article (empty-but-successful chunks have no file - see
    _is_chunk_done for how that's still tracked as complete).
    """
    return _chunks_dir() / f"{category}__{chunk_start}__{chunk_end}.csv"


def _is_chunk_done(category: str, chunk_start: str, chunk_end: str, manifest: "pd.DataFrame | None") -> bool:
    """
    A chunk counts as done (safe to skip on a rerun) only if BOTH:
      1. The manifest has a "success" or "success_empty" row for it, AND
      2. For "success" (non-empty) chunks specifically, its data file
         actually exists on disk.

    This second check is the important one: it means a chunk that was
    marked "success" in an old manifest but whose data was never actually
    persisted (e.g. from a bug, or a run that was killed right after
    logging but before saving) will NOT be skipped - it gets retried
    instead of silently staying lost. "failed" chunks are always retried.
    """
    if manifest is None or len(manifest) == 0:
        return False

    match = manifest[
        (manifest["category"] == category)
        & (manifest["chunk_start"] == chunk_start)
        & (manifest["chunk_end"] == chunk_end)
        & (manifest["status"].isin(["success", "success_empty"]))
    ]
    if len(match) == 0:
        return False

    # If any matching row claims a non-empty success, verify the file is
    # really there before trusting it.
    had_nonempty_success = (match["status"] == "success").any()
    if had_nonempty_success:
        return _chunk_file_path(category, chunk_start, chunk_end).exists()

    # Only success_empty rows matched - nothing to verify, there's no data to lose.
    return True


def assemble_category_from_chunks(category: str) -> pd.DataFrame:
    """
    Read every saved chunk file for this category (from any past run) and
    concatenate them into one DataFrame. This is the sole source of truth
    for a category's final output - it is never assembled from in-memory
    results of a single run.
    """
    frames = []
    for path in sorted(_chunks_dir().glob(f"{category}__*.csv")):
        df = pd.read_csv(path)
        if len(df) > 0:
            frames.append(df)

    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


def _load_manifest() -> "pd.DataFrame | None":
    manifest_path = config.RAW_EVENTS_DIR / "gdelt_fetch_manifest.csv"
    if not manifest_path.exists():
        return None
    return pd.read_csv(manifest_path, dtype={"chunk_start": str, "chunk_end": str})


def _query_one_chunk(gd: GdeltDoc, category_terms: list[str], chunk_start: str, chunk_end: str) -> tuple[pd.DataFrame | None, str, str]:
    """
    Run a single chunk query, with retries (increasing backoff) on failure.
    Returns (articles_df_or_None, status, error_message).
    status is one of: "success", "success_empty", "failed"
    """
    attempts = config.GDELT_MAX_RETRIES + 1

    for attempt in range(1, attempts + 1):
        try:
            f = _build_filters(category_terms, chunk_start, chunk_end)
            articles = gd.article_search(f)
            if articles is None or len(articles) == 0:
                return articles, "success_empty", ""
            return articles, "success", ""

        except RateLimitError as e:
            if attempt < attempts:
                time.sleep(config.GDELT_RETRY_DELAY_SECONDS * attempt)
                continue
            return None, "failed", f"RateLimitError after {attempts} attempts: {e}"

        except Exception as e:
            if attempt < attempts:
                time.sleep(config.GDELT_RETRY_DELAY_SECONDS * attempt)
                continue
            return None, "failed", f"{type(e).__name__}: {e}"

    return None, "failed", "unreachable"  # safety net, shouldn't hit this


def fetch_category(category: str, category_terms: list[str], start_date: str, end_date: str) -> int:
    """
    Fetch all chunks for a single category across the full date range.
    Skips chunks already confirmed done (see _is_chunk_done). Saves each
    successful chunk's data to disk IMMEDIATELY (not just at the end).
    Returns the number of NEW chunks successfully fetched in this run.
    """
    gd = GdeltDoc()
    chunks = _generate_date_chunks(start_date, end_date, config.GDELT_CHUNK_DAYS)
    manifest = _load_manifest()

    manifest_rows = []
    new_successes = 0

    for i, (chunk_start, chunk_end) in enumerate(chunks, start=1):
        if _is_chunk_done(category, chunk_start, chunk_end, manifest):
            print(f"[{category}] chunk {i}/{len(chunks)}: {chunk_start} to {chunk_end} — already done, skipping")
            continue

        print(f"[{category}] chunk {i}/{len(chunks)}: {chunk_start} to {chunk_end}")

        articles, status, error_message = _query_one_chunk(gd, category_terms, chunk_start, chunk_end)

        if articles is not None and len(articles) > 0:
            articles = articles.copy()
            articles["event_category"] = category
            articles["chunk_start"] = chunk_start
            articles["chunk_end"] = chunk_end
            # Save THIS CHUNK to disk right now, before doing anything else.
            articles.to_csv(_chunk_file_path(category, chunk_start, chunk_end), index=False)

        if status in ("success", "success_empty"):
            new_successes += 1

        manifest_rows.append(
            {
                "category": category,
                "chunk_start": chunk_start,
                "chunk_end": chunk_end,
                "status": status,
                "num_records": 0 if articles is None else len(articles),
                "error_message": error_message,
                "queried_at": datetime.utcnow().isoformat(),
            }
        )

        # Append to the manifest immediately too, so progress is never lost
        # even if the script is killed mid-run.
        _append_manifest([manifest_rows[-1]])

        time.sleep(config.GDELT_REQUEST_DELAY_SECONDS)

    return new_successes


def _append_manifest(rows: list[dict]) -> None:
    """Append rows to the shared manifest CSV immediately (creating it if needed)."""
    config.ensure_data_dirs_exist()
    manifest_path = config.RAW_EVENTS_DIR / "gdelt_fetch_manifest.csv"
    new_rows = pd.DataFrame(rows)

    if manifest_path.exists():
        existing = pd.read_csv(manifest_path, dtype={"chunk_start": str, "chunk_end": str})
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows

    combined.to_csv(manifest_path, index=False)


def fetch_all_categories(start_date: str, end_date: str) -> dict[str, int]:
    """Run every category in config.GDELT_CATEGORY_TERMS across the full date range."""
    new_counts = {}
    for category, terms in config.GDELT_CATEGORY_TERMS.items():
        new_counts[category] = fetch_category(category, terms, start_date, end_date)
    return new_counts


def save_raw_events() -> None:
    """
    Assemble each category's final CSV from ALL saved chunk files on disk
    (across every run, not just the current one), and write
    data/raw/events/gdelt_<category>.csv.
    """
    config.ensure_data_dirs_exist()
    for category in config.GDELT_CATEGORY_TERMS:
        full_df = assemble_category_from_chunks(category)
        out_path = config.RAW_EVENTS_DIR / f"gdelt_{category}.csv"
        full_df.to_csv(out_path, index=False)
        print(f"[{category}] assembled {len(full_df)} total articles into {out_path.name}")


def print_summary() -> None:
    """Print a quick success/failure summary from the manifest after a run."""
    manifest = _load_manifest()
    if manifest is None:
        print("No manifest found.")
        return

    print("\n=== Fetch summary (all runs so far, per unique chunk) ===")
    latest_status_per_chunk = (
        manifest.groupby(["category", "chunk_start", "chunk_end"])["status"]
        .apply(lambda s: "success" if s.isin(["success", "success_empty"]).any() else "failed")
        .reset_index(name="final_status")
    )
    print(latest_status_per_chunk.groupby(["category", "final_status"]).size().unstack(fill_value=0))

    still_failing = latest_status_per_chunk[latest_status_per_chunk["final_status"] == "failed"]
    if len(still_failing) > 0:
        print(f"\n{len(still_failing)} chunk(s) have never succeeded:")
        print(still_failing[["category", "chunk_start", "chunk_end"]])


if __name__ == "__main__":
    new_counts = fetch_all_categories(start_date=config.START_DATE, end_date=config.END_DATE)
    print("\nNew chunks fetched this run:", new_counts)
    save_raw_events()
    print_summary()