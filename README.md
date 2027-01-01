# IRM cérébrales multicentriques : du DICOM brut au BIDS

Projet personnel sur la collection publique *Vestibular Schwannoma MC-RC* (Imaging Data Commons, CC BY 4.0) : 160 patients, 487 séries IRM (363 T2, 124 T1), quatre constructeurs. L'objectif est de reconnaître automatiquement le contraste T1/T2 de chaque série pour ranger les données en BIDS, en comparant des règles sur les en-têtes DICOM, un LLM ouvert et un CNN 3D, avec une évaluation qui ne triche pas sur les constructeurs.

| Constructeur | Séries | T1 | T2 |
|---|---|---|---|
| Siemens | 234 | 71 | 163 |
| GE | 139 | 47 | 92 |
| Philips | 113 | 6 | 107 |
| Hitachi | 1 | 0 | 1 |

105 patients sur 160 ont des examens sur plusieurs constructeurs.

## Notebooks

- `01_pipeline.ipynb` : téléchargement IDC par lots, en-têtes (`headers.csv`), volumes 96³ à 1,5 mm isotrope dans une orientation commune, règles, LLM, CNN 3D, contrôle géométrique.
- `02_geometry_neutralized.ipynb` : CNN refait sans accès à la forme du volume, vérification du plan d'acquisition.
- `03_bids_export.ipynb` : conversion dcm2niix et organisation BIDS.
- `04_harmonization_combat.ipynb` : harmonisation inter-constructeurs par ComBat sur des descripteurs d'intensité, effet constructeur contre signal T1/T2.
- `05_bids_validation.ipynb` : validateur BIDS officiel (bids-validator 3.1.1) sur le dataset exporté.

Chaque étape est isolée (si le LLM échoue, le CNN tourne quand même), écrit ses sorties au fur et à mesure et journalise ses durées. Une variable `SMOKE` fait tourner tout le pipeline sur 12 séries avant le run complet.

## Précautions d'évaluation

- La vérité terrain est le préfixe `_T1_`/`_T2_` ajouté par les curateurs dans SeriesDescription. Il est retiré de toutes les entrées et un contrôle vérifie qu'aucun autre champ utilisé ne le contient.
- Test « constructeur jamais vu » : quand on teste sur un constructeur, tous les patients qui ont au moins une série chez lui sont retirés de l'entraînement. L'hôpital n'étant pas indiqué dans les données, on ne peut pas parler d'hôpital jamais vu.
- Hitachi (1 série) n'est jamais un groupe de test. Philips n'a que 6 T1 : l'exactitude équilibrée et les effectifs sont donnés partout.
- 30 époques fixées à l'avance, dernier point conservé, 3 graines. Aucune époque n'est choisie sur le test.
- Contrôle : une régression logistique sur la géométrie seule (dimensions, espacement, étendue physique) sur les mêmes découpages.

## Règles et LLM

| Méthode | Séries résolues | Erreurs |
|---|---|---|
| Règle 1 : « t1 » ou « t2 » dans l'intitulé | 366 / 487 | 0 |
| Règle 2 : règle 1 + mots-clés de séquence | 466 / 487 | 0 |
| Règle 3 : TR/TE seuls | 487 / 487 | 126 |
| Règle 2 puis règle 3 | 487 / 487 | 5 |
| Qwen2.5-7B-Instruct, zero-shot | 366 / 487 | 0 |
| Qwen2.5-7B-Instruct, few-shot | 361 / 487 | 6 |

Les mots-clés de la règle 2 (FIESTA, CISS, SPACE, DRIVE, FSPGR, BRAVO, MPRAGE...) ont été choisis en regardant ces intitulés : son score est optimiste. TR/TE seuls échouent sur les séquences 3D en écho de gradient et en état d'équilibre (65 % d'erreurs chez GE). Le LLM, à température 0 avec une sortie JSON validée par Pydantic, résout en zero-shot exactement autant de séries que la règle 1 : il n'apporte rien au-delà de la lecture de « T1 » ou « T2 » dans l'intitulé. Le few-shot (exemples pris uniquement chez les autres constructeurs) ne l'améliore pas. Sur le plan de coupe, il se trompe souvent sur les intitulés Siemens, alors que le plan écrit dans l'intitulé et celui calculé avec ImageOrientationPatient ne divergent que sur une seule série.

## CNN 3D

Exactitude équilibrée, moyenne sur 3 graines (écart-type ≤ 0,005) :

| Test | n (T1/T2) | CNN 3D | Géométrie seule |
|---|---|---|---|
| CV 5 plis groupée par patient | 487 (124/363) | 0,992 | 0,954 |
| GE jamais vu | 139 (47/92) | 1,000 | 0,973 |
| Philips jamais vu | 113 (6/107) | 0,998 | 0,995 |
| Siemens jamais vu | 234 (71/163) | 0,986 | 0,836 |

La géométrie seule fait presque aussi bien : l'épaisseur et la forme du volume trahissent largement la classe. Le score du CNN 3D ne prouve donc pas à lui seul qu'il lit le contraste.

## CNN sans géométrie

Pour chaque série, on garde un bloc central de 72 × 72 mm sur 12 mm d'épaisseur dans l'axe de coupe, ramené à deux tranches de 6 mm, entièrement couvert par l'image : toutes les séries ont la même forme et la même résolution, sans bord vide qui trahirait l'épaisseur. Rotations et symétries aléatoires masquent aussi l'orientation anatomique. 458 séries sur 487 ont un bloc entièrement couvert (29 exclues : 2 T1, 27 T2).

| Test | CNN 2D sur bloc | Géométrie seule | Plan seul |
|---|---|---|---|
| CV par patient | 0,997 | 0,936 | 0,52 |
| GE jamais vu | 0,979 | 0,973 | 0,50 |
| Philips jamais vu | 1,000 | 0,995 | 0,48 |
| Siemens jamais vu | 0,956 | 0,839 | 0,47 |

Sans accès à la forme du volume, le CNN reste au-dessus de la géométrie, nettement sur Siemens et en validation croisée : il lit bien le contraste. Sur GE et Philips, les deux sont proches du plafond et ne se départagent pas. Le plan d'acquisition seul est au niveau du hasard.

## Harmonisation inter-constructeurs (ComBat)

Sur les 457 séries dont le bloc central est entièrement couvert (Hitachi exclu, une seule série), 16 descripteurs d'intensité sont calculés dans le bloc : percentiles, moyenne, écart-type, asymétrie, aplatissement, entropie, gradient. Les intensités sont déjà ramenées au 99,5e percentile de chaque volume à la préparation. ComBat (neuroCombat) est appliqué avec le constructeur comme lot, puis on mesure l'effet constructeur restant et le signal T1/T2 conservé.

| | Brut | ComBat sans étiquette | ComBat avec T1/T2 en covariable |
|---|---|---|---|
| Constructeur reconnu à partir des descripteurs, toutes séries (hasard 0,33) | 0,811 | 0,289 | 0,378 |
| Constructeur reconnu, T2 seulement | 0,829 | 0,910 | 0,699 |
| Effet constructeur moyen (η²) parmi les T2 | 0,198 | 0,054 | 0,014 |
| Effet constructeur moyen (η²) parmi les T1 | 0,145 | 0,103 | 0,042 |
| Effet T1/T2 moyen (η²) à constructeur fixé | 0,352 | 0,352 | 0,339 |
| T1/T2 par régression logistique, Siemens jamais vu | 0,969 | 0,961 | 0,983 |

Exactitudes équilibrées, constructeur reconnu par régression logistique en validation croisée groupée par patient. Pour T1/T2, la validation croisée par patient donne 0,990 / 0,990 / 0,985, GE jamais vu 1,000 / 1,000 / 0,979, Philips jamais vu 0,995 / 0,990 / 0,995.

ComBat sans étiquette ramène le constructeur au niveau du hasard sur l'ensemble des séries, mais ce résultat est trompeur. La proportion de T1 varie beaucoup d'un constructeur à l'autre (6 % chez Philips, 34 % chez GE) et ComBat aligne la moyenne de chaque constructeur sans savoir quelles séries sont des T1 : une partie de l'écart de composition devient un décalage propre au constructeur. Parmi les seules T2, le constructeur devient plus facile à reconnaître (0,829 puis 0,910), alors que l'effet moyen par descripteur baisse. Donner T1/T2 en covariable réduit réellement l'effet constructeur à classe fixée (0,699, η² de 0,014), mais il faut alors connaître le contraste de chaque série, y compris pour un nouveau centre. Ici, les prédictions du pipeline (règle 2 puis CNN) correspondent à la vérité sur toutes les séries et peuvent servir de covariable pour harmoniser les données, mais pas pour évaluer la classification T1/T2 elle-même. Le signal T1/T2 reste intact dans les trois cas : c'est la mesure de l'effet constructeur qui dépend du réglage de ComBat.

## Export BIDS

Le contraste vient de la règle 2 et, pour les 21 séries qu'elle ne résout pas, de la prédiction hors échantillon du CNN 3D (validation croisée par patient), qui les classe toutes correctement. La source est notée dans chaque fichier JSON (`ContrastLabelSource`). Les noms suivent `sub-<id>_ses-<nn>_acq-<plan>[_ce-gd][_run-<n>]_<T1w|T2w>.nii.gz` : `acq` donne le plan calculé avec ImageOrientationPatient, `ce-gd` marque les T1 injectés, les sessions sont numérotées par ordre de date d'examen. Le préfixe des curateurs est retiré du SeriesDescription des fichiers JSON.

Résultat : les 487 séries sont converties sans erreur (160 sujets, 427 sessions, 978 fichiers, 6,4 Go). On obtient 363 T2w et 124 T1w, dont 120 en `ce-gd`. Le contraste exporté correspond à la vérité terrain pour les 487 séries. Le validateur BIDS officiel (bids-validator 3.1.1, schéma 2.0.1) ne relève aucune erreur. Il donne 5 644 avertissements : des clés recommandées mais facultatives absentes des JSON des 487 images (par exemple InstitutionName ou PulseSequenceType), et l'absence d'auteurs dans `dataset_description.json`.

## Limites

- Constructeur jamais vu, pas hôpital jamais vu : l'hôpital n'est pas renseigné.
- 6 T1 chez Philips seulement : les scores Philips sont fragiles.
- La règle 2 est optimiste, ses mots-clés ayant été choisis sur ces données.
- Le test sans géométrie exclut 29 séries, dont 16 des 21 que la règle 2 ne résout pas.
- ComBat est estimé sur toutes les séries à la fois, sur 16 descripteurs simples d'un bloc central : c'est une mesure de l'effet constructeur, pas une harmonisation des images elles-mêmes.
- Une seule collection, centrée sur le conduit auditif interne : à confirmer sur des IRM cérébrales plus variées.
- Le dataset BIDS passe le validateur sans erreur, mais les clés recommandées absentes des JSON (5 644 avertissements) n'ont pas été complétées.

## Suite

Tests pytest, image Docker, ComBat sur des descripteurs radiomiques plus riches ou harmonisation au niveau des images.
