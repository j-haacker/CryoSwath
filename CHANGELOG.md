# Changelog

This changelog is intentionally lightweight. It records user-visible changes and release notes that are useful to remember, without listing every commit.

## Unreleased

- Derive the satellite azimuth from a 21-waveform centred circular moving
  mean of record headings instead of a cubic fit over the whole L1b file.
  This follows the local ground track and handles bearings crossing north
  or south. Existing L1b/L2 caches require reprocessing to benefit.

- Repair only verified invalid/truncated L1b payloads using a validated, atomic
  replacement of the same product; preserve inputs on decoding/ambiguous errors.

- Preserve glacier rows for Greenland subdivision and avoid polygon union for
  its preliminary bounding rectangle.

- Fix L1b glacier masks for overlapping regional outlines by using general
  polygon union rather than the non-overlapping coverage optimization.

- Add automatic EOLIS swath-track comparison with native-range association,
  regional tile retrieval, coverage counts and point-difference statistics,
  using a default along-track association window of ±140 m. Construct half-open
  intervals from all native samples before L2 filtering, retain ambiguous
  waveform assignments as diagnostics, and support reusing associations across
  processing versions with raw-source validation.
- Preserve sub-nanosecond L1b window-delay precision previously lost during
  timedelta decoding. The loss could shift every sample range in a waveform
  by centimetres and bias derived elevations. Relative range-bin spacing is
  unchanged. Existing L2 caches require explicit reprocessing to benefit.
- Require Xarray 2026.9.0 or newer to avoid silently enabling inaccurate
  Bottleneck reductions on large float32 arrays. Retain Bottleneck acceleration
  locally for waveform rolling minima and short rolling sums.

## 0.2.10 - 2026-11-05

- Fix `l4.append_elevation_reference()` to retain the averaged DEM reprojection
  before alignment, restoring reference elevations across different coordinate
  systems and resolutions. Restore NaN nodata for missing reference elevations.
- Limit automatic ESA keyring lookups to 10 seconds so locked keyrings cannot
  indefinitely block unattended processing.
- Preserve missing values and fractional averaged values in DEM cache bands
  sourced from integer rasters, and specify the dimension for chunk-index reductions.
- Stabilize waveform noise estimation for constant and nearly constant samples
  while retaining the Welch-test threshold.

## 0.2.9 - 2026-10-13

- Fix MAAP track catalogue lookup when the STAC sensing time differs from the
  timestamp in the product filename.
- Update the production extra to require `xarray[accel]>=2026.4`.

## 0.2.8 - 2026-10-03

- Prefer ESA MAAP for CryoSat L1b delivery and track discovery, with bounded
  authenticated Science Server FTP fallback when required.
- Make track database updates locked, parallel, checkpointed, and resumable with
  `cryoswath update-tracks --resume`.
- Provision only intersecting ArcticDEM or REMA tiles by default, maintain
  incremental regional caches, and retain full archive downloads as an explicit option.
- Add track database validation and auxiliary-data archive tooling for safer releases.
- Improve handling of sparse L2 results, missing phase solutions, partial DEM coverage,
  credentials, and temporary network failures.
- Require `stackstac>=0.5.1` for compatibility with NumPy 2.

## 0.2.7 - 2026-07-11

- Use MAAP CryoSat STAC metadata with authenticated PDS HTTPS delivery for L1b
  downloads, and fail fast rather than automatically falling back to FTP.
- Check the local L1b cache before resolving ESA credentials, resolve credentials
  once per batch, and dispatch only missing tracks to download workers.
- Add STAC-backed CryoSat SARIn L1b track discovery with a richer local cache,
  deterministic baseline/version selection, and legacy local-cache fallback.
- Report PGC STAC API timeout and connectivity failures with a clear runtime error.
- Avoid xarray MultiIndex deprecation warnings during hypsometric void filling.
- Allow `fill_voids` to use existing basin/group IDs without requiring basin shape files.
- Add strict finalized L3 NetCDF extension merging with CF history provenance and a
  Svalbard split/remerge validation experiment.

## 0.2.6 - 2026-05-17

- Added configurable project layouts and package-backed setup helpers so processing projects and notebooks no longer depend on branch-local bootstrap code.
- Added automatic RGI and auxiliary-data preparation paths, including notebook test project initialization.
- Added installed-wheel and fresh-environment test workflows to catch packaging issues and local-state assumptions.
- Simplified tutorial notebooks and docs to assume CryoSwath is installed.

## 0.2.5.post2 - 2026-04-19

- Fixed default path handling and repaired the CryoSat HTTPS download flow.
- Updated the Pixi lockfile for the patch release.

## 0.2.5.post1 - 2026-04-16

- Hardened CryoSat data downloads, ESA credential resolution, and atomic file writes.
- Added automatic download support for missing DEM and RGI reference datasets.
- Added provenance sidecars, CF history helpers, optional xzarrguard support, and an L3 dataset extension workflow.
- Tightened dependency synchronization, xarray compatibility handling, and release/test maintenance.

## 0.2.5 - 2026-02-15

- Improved robustness across L1B-L4 processing for empty data, stale caches, scalar coordinates, missing columns, and clearer failure paths.
- Improved multiprocessing and zarr chunk handling for more portable processing.
- Added Pixi-first environment support, locked test workflows, tutorial notebook automation, and CRISTAL portability notes.
- Pinned xarray below 2025.12 due to known upstream compatibility issues.

## Earlier Releases

- Earlier releases are not tracked here in detail. See the git tags and commit history when needed.
