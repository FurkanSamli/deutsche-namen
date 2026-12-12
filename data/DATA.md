# Data

This folder contains a **snapshot** of the data used for all results in this repository:

- `processed/first_names.csv`, `processed/surnames.csv`, `processed/villages.csv`: the training data of the
  three tasks, with the train/val/test split (made by `scripts/build_datasets.py` and
  `scripts/clean_geonames.py`);
- `population.csv`: the population of the 16 Bundesländer (written by hand from the Destatis table, see below).

The raw downloads (`raw/`) are not in the repository; they can be downloaded again with
`python run_all.py --refresh-data`. All sources are live databases, so a new download will differ a little
from this snapshot. The checksums below document exactly which files the results are based on.

**Licenses.** The data remain under the licenses of their sources, listed below. The project's
[LICENSE](../LICENSE) covers only the code and the trained models.

## Processed snapshot (in the repository)

| File | Size | Rows | SHA-256 |
|---|---|---|---|
| `data/processed/first_names.csv` | 18.38 MB | 303,222 | `02553a4284d1b066296af102ccb9514bb4829f08530d8eab9150f4051dd12e98` |
| `data/processed/surnames.csv` | 3.91 MB | 134,912 | `1203fb8137f4342a8c3b6ff030ed6052b5d79fd1c86156e6b57cf54036a67b19` |
| `data/processed/villages.csv` | 2.06 MB | 68,366 | `bbbfa6775218599efcf08165e292d2f2cd55e0eb57c7100c1cb83286fd8284b4` |
| `data/population.csv` | 1 KB | 16 | `fc464b6062a078ab92ee06d12797260ace75395d3d327f659301a9c4a73f5f97` |

Rows = lines without the header.

## Sources

All raw files were downloaded on **2026-12-07** (file dates of the downloads). Rows = lines without the
header (the GeoNames `.txt` files have no header).

### Wikidata

- Content: people born in Germany with given name, family name, birth date, gender and the Bundesland of
  the birthplace. The raw files have one row per combination of a person's statements (two given names × two
  birth dates = four rows); `scripts/clean_wikidata.py` turns them into one row per person.
- Source: [Wikidata](https://www.wikidata.org), queried via the QLever SPARQL endpoint
  (https://qlever.dev/api/wikidata) with `scripts/fetch_wikidata.py`.
- License: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (no attribution required).

| File | Size | Rows | SHA-256 |
|---|---|---|---|
| `data/raw/wikidata/name_labels.csv` | 1.70 MB | 75,287 | `b8b10cd72dfa0f2030b6c3b6fed9e7d8f1077cb16e219d3dccb1c8322cb8973a` |
| `data/raw/wikidata/persons_Baden-Württemberg.csv` | 3.17 MB | 47,414 | `44c6b08435b580bcaf2007bce079d02d7514560861c9c8f30491184e4fdc3a69` |
| `data/raw/wikidata/persons_Bayern.csv` | 3.29 MB | 49,071 | `c29663ff4bb2ab8ba98995a10317d429df0fbbc7f82dc8edc2cf86820600f570` |
| `data/raw/wikidata/persons_Berlin.csv` | 1.95 MB | 30,318 | `e1dd035990abc9c9a546b7fef3a81ebb6f86c72de66b93be11a4373fc04379cc` |
| `data/raw/wikidata/persons_Brandenburg.csv` | 0.72 MB | 10,635 | `5d40767ff23573ec9916c2929d63a89628cf0c16d1c57b2bd9a2e27735d69613` |
| `data/raw/wikidata/persons_Bremen.csv` | 0.26 MB | 3,819 | `c81539422248b0e62a024fc8c4bdea6fc9f1fb3f550ac41ec98626abbd9bef04` |
| `data/raw/wikidata/persons_Hamburg.csv` | 0.83 MB | 12,646 | `fca1afd26d50119032242ff4bb6c2ade54a9865289cac06533e0bd0d569009a3` |
| `data/raw/wikidata/persons_Hessen.csv` | 1.91 MB | 28,551 | `a32c707fcecaf2476a452307751acf72b3e868d33fe3a91b3d7e9a23acb9f8d0` |
| `data/raw/wikidata/persons_Mecklenburg-Vorpommern.csv` | 0.65 MB | 9,658 | `7e5b7e216c5f717b7624e097a24386185d0bc71ba8502f82220403deee546863` |
| `data/raw/wikidata/persons_Niedersachsen.csv` | 2.08 MB | 30,991 | `bc91c35ee4c1ea33926d04c3952694f3ccf11aed1c455db167380e64af9dfb98` |
| `data/raw/wikidata/persons_Nordrhein-Westfalen.csv` | 3.97 MB | 59,701 | `37885860506c4f5e6655c2d8ae0a240b47faf3bc1a6ce8bb82a3f16bec87efad` |
| `data/raw/wikidata/persons_Rheinland-Pfalz.csv` | 1.21 MB | 18,105 | `ba69e84c66cce61a27451395ad53a67fdabdc16ae9a42e3ea8cd6fc99b6f6486` |
| `data/raw/wikidata/persons_Saarland.csv` | 0.23 MB | 3,397 | `787fb6fc66482b5a8d6b639afdb3691253b72abd05ce0d5368b9153d53728692` |
| `data/raw/wikidata/persons_Sachsen-Anhalt.csv` | 1.13 MB | 16,782 | `853cf8a3b5003e830296a11ca695ecce9ae66ac31ff3636d2ba940ce58a94a9c` |
| `data/raw/wikidata/persons_Sachsen.csv` | 2.31 MB | 34,633 | `4e10aaae252da3e8b289ba082315856e3a30f3e2faa82ec746c33a1cfd655227` |
| `data/raw/wikidata/persons_Schleswig-Holstein.csv` | 0.73 MB | 10,865 | `1f66eb23b8a30a2bbb5e5df322fc0d6c23701b6de67bce49c3375da96a43c163` |
| `data/raw/wikidata/persons_Thüringen.csv` | 1.22 MB | 18,052 | `6e7bd7fb75ab98649ab2efbd21af5cc471e71fd92a8fc72ba15a6b55bbc81c43` |

### First names of newborns: München

- Source: Statistisches Amt München, [Vornamen von Neugeborenen](https://opendata.muenchen.de/dataset/vornamen-von-neugeborenen),
  2013–2025, via `scripts/fetch_cities.py`.
- License: [Datenlizenz Deutschland – Namensnennung – Version 2.0](https://www.govdata.de/dl-de/by-2-0)
  (dl-de/by-2-0). Attribution: "Statistisches Amt München, Vornamen von Neugeborenen, dl-de/by-2-0".
  Changes: names cleaned and combined with the other sources; small counts ("4 oder weniger", in 2025
  "5 oder weniger") set to 2.

| File | Size | Rows | SHA-256 |
|---|---|---|---|
| `data/raw/cities/muenchen/open_data_portal_2022.csv` | 0.10 MB | 4,390 | `0e60aee9fee9bcf401c405112890a71bfd7861a959c3fc8ec72ff1d456a78f17` |
| `data/raw/cities/muenchen/vornamen-muenchen-2023.csv` | 0.10 MB | 4,289 | `07c61e65920e7f608f06d91b17a2a3bb8fcb76dea11fd4d321fcc89c7b82f972` |
| `data/raw/cities/muenchen/vornamen2016.csv` | 0.10 MB | 4,309 | `6d0f880fdfe797c975f9b9bdf86872a58fde951f80d0022d9d0afc637ef5a463` |
| `data/raw/cities/muenchen/vornamen2017.csv` | 0.10 MB | 4,242 | `5661080c47b74356a1a8c814da2788f038b2240df191a016bb95a9dc1edda2d1` |
| `data/raw/cities/muenchen/vornamen2019.csv` | 0.10 MB | 4,264 | `e3c01b8475b7725e1083ffc351a143fa2a679d34a4209f6cddc8c9deee514ad7` |
| `data/raw/cities/muenchen/vornamen_2013.csv` | 0.09 MB | 4,012 | `0268e63c7f0f93ff14b70ecd4db77909bf231eb8f31c3a7ab8f21b284de276a7` |
| `data/raw/cities/muenchen/vornamen_2014.csv` | 0.09 MB | 4,032 | `a2f37057ed251a0f991b30959415a569b91b26820dbb6b47252681d48babdd2f` |
| `data/raw/cities/muenchen/vornamen_2015.csv` | 0.09 MB | 3,933 | `38b73fb904a479973a63ce53c628780eb5e8e4e6b48907bd5a36b94b5f50eaf2` |
| `data/raw/cities/muenchen/vornamen_2018.csv` | 0.10 MB | 4,183 | `977653cd80a3b490eb5e80f66bc3df29e5d398ca56811e1132fc87233d184a78` |
| `data/raw/cities/muenchen/vornamen_2020.csv` | 0.10 MB | 4,342 | `7af48917c4b8458fa8df49c153bc5b6035134358041311b926ef2258abdbf1fa` |
| `data/raw/cities/muenchen/vornamen_2021.csv` | 0.10 MB | 4,378 | `34a1e062d76b8fc2f3a50756d9fd72c22a2a6721c980c31fccf5a14dd2e94daa` |
| `data/raw/cities/muenchen/vornamen_muenchen2024.csv` | 0.10 MB | 4,290 | `d01a7b8d4a98b7229b0a19aca449a947213018ee9f3cb47350502c3c703afd67` |
| `data/raw/cities/muenchen/vornamen_muenchen2025.csv` | 0.10 MB | 4,175 | `69d95e5536b6eb9d0a462cf035c7f27e439841ee3d6dfe4bf7d4a02a254eca58` |

### First names of newborns: Köln

- Source: Standesamt Stadt Köln via open.nrw: [2010–2018](https://ckan.open.nrw.de/dataset/vornamen-2010-2018-k),
  [2019–2022](https://ckan.open.nrw.de/dataset/vornamen-2019-2022-k), [2023](https://ckan.open.nrw.de/dataset/vornamen-2023-k).
- License: [Datenlizenz Deutschland – Zero – Version 2.0](https://www.govdata.de/dl-de/zero-2-0) (dl-de/zero-2-0).

| File | Size | Rows | SHA-256 |
|---|---|---|---|
| `data/raw/cities/koeln/Gesamt_Vornamen_2010-2018_0.csv` | 0.87 MB | 50,597 | `d2c1898d126041fb25ccf4c2f26c97925d3dc0d855aa6385aaddbe7ae0f8e5aa` |
| `data/raw/cities/koeln/Gesamt_Vornamen_2019-2022_0.csv` | 0.51 MB | 27,170 | `353293ced97bb3d11cdd3ed22fef815c75cddba6f57068e30dc6d821235fe2ca` |
| `data/raw/cities/koeln/Vornamenstatistik_2023.csv` | 0.09 MB | 6,612 | `5b7ddd4119b9be477a2c814770b83eab9e932d6ab4f3626ab8572b824ac56490` |

### First names of newborns: Bonn

- Source: Bundesstadt Bonn via open.nrw, datasets `vornamen-von-neugeborenen-im-jahr-<year>-bn`, 2021–2025
  (https://ckan.open.nrw.de).
- License: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

| File | Size | Rows | SHA-256 |
|---|---|---|---|
| `data/raw/cities/bonn/Vornamen2025.csv` | 0.06 MB | 3,995 | `82f80c2c95b2890f71db8a2495a6b7e076bc92b5c05ecb89645d72396ccac716` |
| `data/raw/cities/bonn/Vornamenstatistik2021.csv` | 0.05 MB | 4,111 | `f82a8276639a8c88b26a99b014703b50780019f3deb149277a22a72e929fec14` |
| `data/raw/cities/bonn/VornamenstatistikBonn2022.csv` | 0.05 MB | 4,047 | `a781a6c8eba1c63c917f749c94beabfff3352619b1158657a1b299e6fd4e4d4f` |
| `data/raw/cities/bonn/Vornamenstatistik_2023-Bonn.csv` | 0.05 MB | 3,900 | `3abf7ac4757b9b865639c5031c10eb318cc7057d905a89ca72e43f16b98b992c` |
| `data/raw/cities/bonn/Vornamenstatistik_2024-01-01_2024-12-31.csv` | 0.05 MB | 3,932 | `1552e9815d75dbd947adb9aa5fee890922d54060115d41407fbf8e9877121c77` |

### GeoNames

- Content: all places in Germany; populated places (feature class P) are used for the village model.
- Source: [GeoNames](https://www.geonames.org), https://download.geonames.org/export/dump/DE.zip and
  `admin1CodesASCII.txt`, via `scripts/fetch_geonames.py`.
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution: "GeoNames
  (www.geonames.org), CC BY 4.0". Changes: filtered to populated places, cleaned, deduplicated per state,
  places in Berlin, Hamburg and Bremen removed (see `scripts/clean_geonames.py`).

| File | Size | Rows | SHA-256 |
|---|---|---|---|
| `data/raw/geonames/DE.txt` | 28.67 MB | 222,359 | `96cc8e2194f8df63a3da4337f2c76a00273a608de770cd0a542ebd4d39b80808` |
| `data/raw/geonames/DE.zip` | 7.54 MB | – | `3a87e1d4594e69b4a98e51838616c0e0a9bfe1dcc8d27cf7bb4c01be3565d4a7` |
| `data/raw/geonames/admin1CodesASCII.txt` | 0.15 MB | 3,865 | `2e4867f5397acb056ea26377601b57af37cb4c81399770225018e9e439e91ad3` |

### Destatis: population of the Bundesländer

- Source: Statistisches Bundesamt (Destatis), Gemeindeverzeichnis, "Bundesländer mit Hauptstädten nach Fläche,
  Bevölkerung und Bevölkerungsdichte am 31.12.2024"
  ([page](https://www.destatis.de/DE/Themen/Laender-Regionen/Regionales/Gemeindeverzeichnis/Administrativ/02-bundeslaender.html),
  xlsx downloaded on 2026-12-07, SHA-256 `04f6287e41fd9ab8b200a0abb4c55a7af18fb03523404b3a7edac88f88733224`).
  Population on 31.12.2024, based on the Zensus 2022. The 16 numbers were copied into `population.csv` and
  checked against the file (sum 83,577,140 = the Germany total in the file).
- License (from the file): "© Daten (im Auftrag der Herausgebergemeinschaft Statistische Ämter des Bundes und
  der Länder) Statistisches Bundesamt (Destatis), 2025. Vervielfältigung und Verbreitung, auch auszugsweise, mit
  Quellenangabe gestattet." (reproduction and distribution permitted with source attribution).
