# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- **Gaia DR4 support** via new opt-in products (`source_dr4`, `bright_sources_dr4`, `continuous_spectra_dr4`), fully backward compatible with the existing DR3 products. Migration is a one-word change of the `product=` argument.
- DR4 products are read from Parquet and use the HEALPix nested quadtree `region=` partitioning (files may be split into several chunks per region, transparently downloaded and concatenated).
- `spectro_wavelengths()` is now release-aware: the DR4 continuous spectra grid is 685 points (336–1020 nm, 1 nm step) versus 343 for DR3.
- New public helpers `read_gaia_parquet()` and `parse_md5sum_regions()`.

### Changed
- `GaiaProduct` gained `release`, `partition`, `file_format` and `source_product` fields, all included in the cache key so DR3/DR4 caches never collide.
- `continuous_spectra` enrichment now resolves the companion source catalogue via `source_product` (so DR4 continuous spectra are enriched from `source_dr4`).
- The `spectro` extra now requires `gaiaxpy>=3.0` (DR4 calibration, native Parquet input, DR4 dispersion relation).

### Dependencies
- New optional extra `[parquet]` (`polars>=1.0`), required to read the DR4 Parquet products.

## [0.3.1] — 2025-05-31

### Fixed
- `source_id` precision loss for large values — converted bytes directly with `int(v)` instead of `int(float(v))` which loses precision for 19-digit Gaia source IDs

## [0.3.0] — 2025-05-28

### Added
- **Spectroscopy support**: `query_spectra()`, `spectro_wavelengths()`, `match_catalogs()` — query Gaia sampled mean spectra (343 flux points, 336–1020 nm)
- **Rectangular region queries**: `query_rectangular()`, `query_spectra_rectangular()` — query by RA/DEC bounds with RA wrapping support
- **Configurable cache directory**: `GAIAXCACHE` env var to override default cache location
- Added module and class docstrings

### Changed
- `source_id` is now an integer (was string)
- Improved airmass computation

### Fixed
- README: corrected wavelength range for sampled spectra (336–1020 nm)

## [0.2.0] — 2025-05-27

### Added
- Product system with configurable column selection, filters, and custom products
- Coordinate transforms: `gaia_to_topocentric()`, `compute_airmass()`
- `list_products()`, `register_product()`, `unregister_product()` API

## [0.1.0] — Initial release

- Basic Gaia catalog download and caching
- Circular cone search queries
