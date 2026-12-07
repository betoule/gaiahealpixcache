# Prise en charge de Gaia DR4 — note de synthèse

*Date : décembre 2026. Basée sur la documentation officielle Gaia DR4 (doc release 1.0,
30 nov. 2026) et la vérification directe du dépôt vrac `cdn.gea.esac.esa.int/Gaia/gdr4/`.*

## 1. Contexte : ce qu'apporte DR4

Gaia DR4 est la release « nominale » (mission 5 ans + 6 mois d'extension, données du
25/07/2014 au 20/01/2020). Différences majeures vs DR3 :

- **Volume** : ~400-426 TB (vs ~10 TB en DR3). L'essentiel est des données de bas niveau
  (epoch astrometry/photometry/images), hors périmètre de ce repo.
- **Sources** : publication de **toutes** les sources traitées (~2,8 Md). Le tableau
  `gaia_source` est réduit à un sous-ensemble de **~2 Md** de sources de haute qualité
  astrométrie + photométrie, **consolidé** entre modules (ex. modèle binaire plutôt que
  modèle binaire unique par défaut).
- **Nouveautés scientifiques** pertinentes : 85 M de vitesses radiales, paramètres
  astrophysiques pour ~1 Md de sources, abondances pour 20 espèces chimiques,
  27 M d'étoiles variables classées, courbes de lumière d'époque, images d'époque,
  cartes d'extinction, cadres de référence Gaia-CRF4, etc.
- **Époque astrométrique** : J2017.5 (comme DR3). `source_id` **inchangé de principe**
  mais *non garanti identique* entre releases (cross-match fourni via `dr3_neighbourhood`).

## 2. Ce qui est compatible avec l'architecture actuelle

Le repo repose sur un téléchargement **vrac partitionné** (pas TAP/ADQL). Bonne nouvelle :
le dépôt vrac HEALPix-like **existe toujours pour DR4**.

- **Miroir vrac** : `https://cdn.gea.esac.esa.int/Gaia/gdr4/` (backend S3
  `gaia-dr4.eu-1.cdn77-storage.com`), avec `_MD5SUM.txt` — le mécanisme
  `parse_md5sum` / `cached_download` reste conceptuellement valide.
- **Colonnes** : le schéma parquet de `gaia_source` DR4 (123 colonnes) **conserve tous les
  noms** de `COLUMNS_OF_INTEREST` (`ra`, `dec`, `parallax`, `pmra`, `phot_g_mean_mag`,
  `radial_velocity`, …). Le produit `source` / `bright_sources` et le système `where`
  restent directement applicables une fois la couche de lecture adaptée.
- **Spectroscopie continue** : `XpContinuousMeanSpectrum` est toujours présent et conserve
  les colonnes `bp_coefficients` / `rp_coefficients` consommées par **gaiaxpy**. Mieux :
  **gaiaxpy 3.0.0 (2026-12-02) supporte déjà DR4 + Parquet + détection auto de release**,
  donc le produit `continuous_spectra` est *portable* (cf. §3.3).

## 3. Ce que DR4 implique (ruptures techniques)

### 3.1 Format et partitionnement — RUPTURE PRINCIPALE

| Aspect | DR3 (actuel) | DR4 |
|---|---|---|
| Format fichier | `.csv.gz` (CSV gzip) | **`.parquet`** |
| Partition | HEALPix **level 8**, plage de pixels `GaiaSource_0-63.csv.gz` | Arborescence `GaiaSource/data/region=NNN/sector_NNN/GaiaSource_NNN_NNN_NNN.parquet` |
| Fichier index | `_MD5SUM.txt` (préfixe/suffixe dans le nom) | `_MD5SUM.txt` (chemins `./data/region=.../...parquet`) |
| Répartition | tuile = une plage HEALPix | région dérivée du HEALPix **level 12** encodé dans `source_id` ; fichiers *sectors* + découpage en chunks |

Conséquences sur le code :

- `gaia.get_pix_range()` (level 8 → plage `a-b`) ne correspond plus à rien : il faut un
  **nouveau mapping coordonnée → (region, sector)**. C'est le cœur du chantier.
  Avantage possible : le `source_id` encode directement l'index HEALPix level 12
  (`source_id / 2**(59-2n)`), ce qui peut simplifier le routage vers la bonne `region`.
- `gaia.read_gaia()` (parsing CSV ligne à ligne en bytes) doit être **remplacé par une
  lecture parquet** (`pyarrow`/`pandas`). Choix à faire : dépendance `pyarrow` (lourde mais
  native) vs `fastparquet`. Le parsing manuel actuel ne tient plus.
- `parse_md5sum()` : le préfixe/`file_ext` ne suffisent plus à retrouver les plages ; il
  faut parser les chemins `region=NNN/sector_NNN` et gérer le fait qu'**une région peut
  couvrir plusieurs fichiers** (`_001`, `_002`, …).
- `GaiaProduct` : ajouter la notion de release/chemin. Le champ `url`, `file_prefix`,
  `file_ext` passent à `gdr4`, préfixe `GaiaSource` (sans `_plage`), ext `.parquet`, et un
  nouveau champ de partition (region/sector) au lieu de `pixel_range`.
- `_cache_filename()` / clés de cache : inclure la release pour éviter toute collision
  DR3/DR4 et invalider les caches existants.

### 3.2 Spectroscopie échantillonnée — RUPTURE

- **`XpSampledMeanSpectrum` n'existe plus** dans le dépôt vrac DR4 (produit supprimé ; les
  spectres moyens BP/RP ne sont publiés qu'en représentation **continue**). Le produit
  `sampled_spectra` — produit spectro par défaut (`query_spectra`) — **n'a pas d'équivalent
  direct** en DR4.
- **Décision retenue : `sampled_spectra` reste « DR3-only ».** Il continue de pointer sur le
  dépôt vrac DR3 (`gdr3/.../xp_sampled_mean_spectrum/`, CSV.gz) et n'est pas porté en DR4.
  En contrepartie, `query_spectra(..., release="dr4")` doit **refuser explicitement** le
  produit `sampled_spectra` avec un message clair orientant vers `continuous_spectra`.
- Les longueurs d'onde `_SPECTRO_WAVELENGTHS` (336–1020 nm, 343 pts) restent la grille de
  sortie pour le chemin DR3. **Attention en DR4** : gaiaxpy 3.0.0 introduit une **nouvelle
  relation de dispersion DR4** pour convertir longueur d'onde ↔ pseudo-longueur d'onde ; la
  grille d'échantillonnage de sortie DR4 est à vérifier/recalibrer via gaiaxpy plutôt que
  d'hériter en dur de `_SPECTRO_WAVELENGTHS` (cf. §3.3).

### 3.3 Spectroscopie continue — ADAPTATION (priorité immédiate)

- Passage CSV→parquet et nouveau partitionnement (comme §3.1).
- `process_continuous_spectra()` dézippe un ECSV puis appelle `gaiaxpy.calibrate`. Il faudra
  alimenter gaiaxpy depuis parquet (via le support d'entrée parquet/DataFrame de gaiaxpy ou
  un ECSV intermédiaire).
- **Bonne nouvelle : gaiaxpy 3.0.0 (sorti le 2026-12-02) supporte déjà DR4.** Il faut passer
  la dépendance de `gaiaxpy>=1.0` à **`gaiaxpy>=3.0`**. Ce qu'apporte cette version :
  - calibration / conversion / photométrie synthétique pour les **spectres moyens BP/RP DR4**
    (tout en gardant DR3) ;
  - **support natif des fichiers Parquet** en entrée ;
  - **détection automatique de la release** (DR3/DR4) depuis fichiers et DataFrames ;
  - **nouvelle relation de dispersion DR4** (wavelength ↔ pseudo-wavelength) ;
  - sélection de plusieurs jeux de bases inverses (basic / smooth / value-added) pour la
    calibration DR4.
- **Breaking changes gaiaxpy à anticiper dans notre code :**
  - l'argument `release` devient **obligatoire** lors d'un accès direct à l'Archive (on passe
    par des fichiers, donc impact limité, mais à passer explicitement pour lever toute
    ambiguïté) ;
  - `wl_to_pwl()` / `pwl_to_wl()` **n'extrapolent plus** hors du domaine tabulé (`ValueError`)
    — concerne la génération de la grille de longueurs d'onde de sortie ;
  - depuis 2.2.0, les identifiants de systèmes photométriques portent la release
    (`DR3_JKC`, `DR4_...`).
- Conséquence : le risque « dépend gaiaxpy DR4 » du §5 est **largement levé** (gaiaxpy DR4
  est disponible) ; l'effort restant est l'intégration parquet + validation de la grille de
  sortie DR4.

#### 3.3.1 Lecture ≠ calibration : le cache filtré/compressé est préservé

Il faut distinguer deux étapes que `retrieve_gaia_data` (gaia.py:278) enchaîne aujourd'hui :

1. **Lire le fichier** (parquet) → **pas besoin de gaiaxpy**. IO + sélection de colonnes +
   pushdown de prédicats via pyarrow/polars (mieux que le parsing CSV `read_gaia`,
   gaia.py:350). Pour `source`/`bright_sources`, gaiaxpy **n'intervient jamais**.
2. **Calibrer le continu** (coefficients de base → flux échantillonné) → c'est **là** que
   gaiaxpy sert (fonctions de base + calibration instrumentale + dispersion + calibration
   externe). Ce n'est pas de la lecture ; s'en affranchir = réimplémenter la calibration de
   référence (régressif/risqué).

**Conséquence architecture : rien ne change pour le cache.** gaiaxpy reste une dépendance de
*construction de cache*, jamais du chemin de requête :

- **Couche 1** `cached_download(url)` (cache.py:43) : brut téléchargé, clé = md5(url), atomic
  rename — inchangée pour les URLs parquet region/sector.
- **Couche 2** bloc `FileLock` → lecture parquet → (éventuel `gaiaxpy.calibrate`) → filtre
  colonnes + `where` → `np.save`/`np.savez` compressé, clé = `config_hash` (gaia.py:336).
- **Query-time** : `_load_cached` (gaia.py:409) relit juste le `.npy`/`.npz` — **ni IO distant,
  ni gaiaxpy**.

Donc pour `continuous_spectra` DR4 on garde le schéma exact : lire le parquet, appeler
`gaiaxpy.calibrate` **une seule fois** dans le lock, slicer `spectro_flux_cols` + filtrer
`meta` par `where`, puis `np.savez` du `(meta, flux)` filtré. Le `.npz` reste la source de
vérité au query-time.

À corriger au passage (indépendant de gaiaxpy) : `config_hash` (products.py:60) et
`_cache_filename` (gaia.py:193) **n'incluent pas la release** → ajouter `release` pour
isoler/invalider les caches DR3 vs DR4.

### 3.4 Sémantique / qualité des données

- `gaia_source` DR4 = **consolidé** multi-modules : une valeur donnée (ex. parallaxe) peut
  venir d'un module différent selon la source. À documenter ; colonnes d'origine ajoutées
  (`astrometry_origin`, `g_photometry_origin`, `radial_velocity_origin`, …).
- `source_id` **non garanti identique** à DR3 → tout appariement inter-releases doit passer
  par `dr3_neighbourhood`, pas par égalité directe des ids.
- Nouveaux indicateurs de qualité : `astrometric_gof_al` (préféré à `ruwe`),
  `unreliable_astrometry`, `tentative_parallax_bias` (correction à retrancher).
- Issues connues signalées sur `gaia_source` (doublons, parallaxes/pm manquants, etc.).

## 4. Ce que DR4 apporterait au repo

- **Astrométrie/photométrie améliorées** (~2 Md sources de référence, modèles consolidés,
  meilleures précisions, correction de biais de parallaxe intégrée).
- **RV pour 85 M de sources** (vs ~33 M en DR3) → produit RV plus complet.
- **Paramètres astrophysiques / abondances / classifications** disponibles → nouveaux
  produits (`ap_*`, `class`, etc.) envisageables en extension.
- **Fraîcheur des données** : DR4 = release nominale complète, successeur de référence de DR3.
- **Performance de lecture** : le parquet permet la sélection de colonnes + prédication au
  niveau fichier (row groups), *a priori* plus rapide et plus léger en mémoire que le parsing
  CSV gzip actuel — bénéfice collatéral à exploiter.

## 5. Estimation du chantier

| Tâche | Effort | Risque |
|---|---|---|
| Nouveau mapping coord → (region, sector) + parsing `_MD5SUM` region/sector | Élevé | Moyen (schéma à inverser précisément) |
| Layer de lecture parquet (remplace `read_gaia` / `read_gaia_spectra`) | Moyen | Faible-moyen (nouvelle dépendance) |
| Multi-release dans `GaiaProduct` + namespace de cache | Moyen | Faible |
| `sampled_spectra` : décision **DR3-only** (non porté) | Faible | Faible |
| Port `continuous_spectra` (parquet + gaiaxpy>=3.0 DR4) | Moyen | Moyen (gaiaxpy DR4 dispo, grille de sortie à valider) |
| Docs, tests, jeu de données de test DR4 | Moyen | Faible |

## 6. Recommandations

1. **Priorité immédiate : la spectrophotométrie continue (`continuous_spectra`) en DR4.**
   C'est le besoin n°1 à court terme : gaiaxpy 3.0.0 fournit déjà la calibration DR4 + la
   lecture Parquet + la détection auto de release. Le travail se concentre donc sur (a) le
   routage coordonnée → fichier parquet DR4 et (b) la validation de la grille de longueurs
   d'onde de sortie DR4. Les produits photométriques `source`/`bright_sources` suivront
   (même couche parquet, sans gaiaxpy). `sampled_spectra` reste **DR3-only** (cf. §3.2).

2. **API rétro-compatible et migration DR3→DR4 transparente pour les clients.** L'objectif
   est qu'un code client existant **continue de fonctionner sans modification** (défaut DR3)
   et puisse passer à DR4 par un simple changement de paramètre. Pistes concrètes :
   - Ajouter un paramètre `release="dr3" | "dr4"` (défaut `"dr3"`) aux points d'entrée
     (`query`, `query_rectangular`, `query_spectra`, `query_spectra_rectangular`). Défaut =
     DR3 ⇒ **rétro-compat totale** : aucun appel actuel n'est cassé.
   - Attacher la release au **produit** : `get_pix_range`/`retrieve_gaia_data` lisent la
     release depuis le `GaiaProduct`, donc un client qui ne change rien obtient exactement le
     comportement d'aujourd'hui.
   - Exposer des produits DR4 dédiés via le registre existant (`register_product`) — ex.
     `continuous_spectra_dr4` — ou, plus élégant, un même nom de produit décliné par release.
     Le `config_hash()` / nom de cache **doit inclure la release** pour isoler les caches et
     invalider proprement les tuiles DR3 au passage.
   - Garder une **interface de lecture unique** `read_tile(source, columns, where)` avec deux
     implémentations (CSV-DR3, parquet-DR4) sélectionnées par `release`. Le reste du code
     (filtre `where`, `match_catalogs`, topocentrique, requêtes) est **inchangé** : seule la
     couche d'accès diffère.
   - Prévoir une **période de transition** où DR3 et DR4 coexistent ; documenter un chemin de
     migration minimal (changer `release=`) plutôt qu'une rupture.

3. **Choix de la dépendance parquet : PyArrow vs Polars.**
   - **Polars lit bien le Parquet** (`pl.read_parquet` / `pl.scan_parquet`, vérifié avec
     polars 2.2.0), est **plus rapide et plus économe** que pandas, et offre la projection de
     colonnes + le pushdown de prédicats via `scan_parquet` (lazy) — très adapté au chemin
     **photométrique** pur (`source`/`bright_sources`) où l'on ne sort que quelques colonnes.
   - **Contrainte d'interop** : gaiaxpy attend des **DataFrames pandas** (cf. FAQ gaiaxpy)
     pour `calibrate`. Pour le chemin **spectro continu**, il faudra donc soit charger en
     pandas, soit charger en polars puis convertir (`.to_pandas()`, coût mémoire).
   - **Recommandation** : reposer sur **PyArrow** comme socle (c'est le moteur de lecture
     sous-jacent à la fois de pandas et de polars, et gaiaxpy 3.0.0 accepte directement le
     Parquet) ; envisager **Polars en option** pour le chemin photométrique comme
     accélérateur, à départager par un benchmark sur une tuile réelle (cf. §6.5). Ne pas
     ajouter les deux par défaut : choisir selon le bench, en gardant pandas là où gaiaxpy
     l'exige.

4. **Spectro** : `sampled_spectra` = **DR3-only** (décision actée, cf. §3.2) ; faire de
   `continuous_spectra` le produit spectro DR4 de référence, en s'appuyant sur gaiaxpy>=3.0.

5. **Spike préalable** : inverse mapping region/sector ↔ ciel, et bench de lecture parquet
   (PyArrow vs Polars) sur une tuile réelle, avant de s'engager sur le refactor complet.

---

### Annexe — points vérifiés directement (déc. 2026)

- `Gaia/gdr4/` contient : `GaiaSource/`, `GaiaSourceWithRv/`, `All-source/`,
  `Spectroscopy/`, `Astrophysical_parameters/`, `Variability/`, etc.
- `Spectroscopy/` : `XpContinuousMeanSpectrum/`, `XpSummary/`, `RvsMeanSpectrum/`,
  `RvsEpochParameters*` — **pas de `XpSampledMeanSpectrum`**.
- Fichiers : `GaiaSource/data/region=NNN/sector_NNN/GaiaSource_NNN_NNN_NNN.parquet`.
- Schéma parquet `gaia_source` : 123 colonnes, tous les noms `COLUMNS_OF_INTEREST` présents.
- Schéma parquet `XpContinuousMeanSpectrum` : conserve `bp_coefficients` / `rp_coefficients`.
- `gaia_source` DR4 : 2 000 033 276 lignes (~586 GB).
- **gaiaxpy 3.0.0** (2026-12-02) : support DR4 (calibrate/convert/generate), **entrée
  Parquet**, **détection auto de release**, nouvelle dispersion DR4. 2.2.0 = dernière version
  DR3-only. → passer `pyproject.toml` de `gaiaxpy>=1.0` à `gaiaxpy>=3.0` pour la voie DR4.
- **Polars 2.2.0** : lit le Parquet (`read_parquet`/`scan_parquet`) — vérifié.
