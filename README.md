<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Audio Features — Tempo, MFCC, Spectral, Key & Beats in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-audio/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-audio/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-audio/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-audio?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/audio/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-audio</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://query.farm) worker that brings **audio feature extraction** into
DuckDB/SQL. It runs [`librosa`](https://librosa.org/) over audio you reference by
**file path** *or* pass as **raw bytes (BLOB)** — pulling out duration, sample
rate, tempo, MFCCs, spectral features, a heuristic musical key, and beat onset
times — as plain SQL functions.

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/audio/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'audio' AS audio (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-audio@v0.5.0 vgi-audio-worker'
);

-- Feature table over the built-in example clips: name, duration, and
-- estimated tempo.
SELECT name, duration, audio.main.tempo(audio) AS bpm
FROM audio.main.example_clips
ORDER BY name;

-- Skip quiet clips (mean RMS energy at or below 0.1), then report
-- brightness and estimated key for the built-in clips that remain.
SELECT name, round(audio.main.rms_energy(audio), 3) AS rms,
  round(audio.main.spectral_centroid(audio), 1) AS centroid_hz,
  audio.main.estimated_key(audio) AS musical_key
FROM audio.main.example_clips
WHERE audio.main.rms_energy(audio) > 0.1
ORDER BY name;

-- Timbre distance between each pair of built-in clips: Euclidean distance
-- between their default MFCC means with MFCC-0 (overall loudness) dropped;
-- smaller means more alike.
SELECT a.name AS clip, b.name AS other_clip,
  round(
    list_distance(
      audio.main.mfcc(a.audio)[2:],
      audio.main.mfcc(b.audio)[2:]
    ),
    1
  ) AS timbre_distance
FROM audio.main.example_clips AS a
JOIN audio.main.example_clips AS b ON a.name < b.name
ORDER BY timbre_distance, clip, other_clip;
```

## Documentation

- **[Orchard: Audio Features — Tempo, MFCC, Spectral, Key & Beats](https://query.farm/products/orchard/connectors/audio/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/audio/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make test-unit   # pytest unit + integration
make test-sql    # end-to-end SQL via haybarn-unittest
make lint        # ruff + mypy
make check       # everything CI runs
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
