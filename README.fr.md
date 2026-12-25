# Extraction de spécifications automobiles

[English](README.md) | **Français**

[![CI](https://github.com/ahmedramibelghuith/vehicle-spec-agentic-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ahmedramibelghuith/vehicle-spec-agentic-rag/actions/workflows/ci.yml)
[![Licence : MIT](https://img.shields.io/badge/license-MIT-64748b)](LICENSE)

Un pipeline RAG local qui extrait les couples de serrage, capacités, dimensions,
matériaux et références de pièces d'un manuel de réparation automobile en PDF. Il
utilise PyMuPDF, FastEmbed, Qdrant, LangChain et un serveur vLLM compatible avec
l'API OpenAI pour renvoyer des réponses structurées, avec la preuve exacte et sa page.

Le projet comprend une CLI, une interface Streamlit, un service FastAPI et un jeu
d'évaluation vérifié.

La conception et la méthode d'évaluation sont décrites dans
[`PIPELINE_DESIGN.md`](PIPELINE_DESIGN.md) (en anglais).

## Démo

[![Démo de l'application Streamlit qui répond à cinq questions avec des preuves citées](docs/demo/vehicle-spec-demo.gif)](docs/demo/vehicle-spec-demo.mp4)

Cinq recherches réelles dans l'interface Streamlit : un couple de serrage, une
capacité, une référence de pièce, une question ambiguë et une question que le manuel
ne couvre pas. Cliquez sur l'aperçu pour ouvrir la
[vidéo en pleine qualité](docs/demo/vehicle-spec-demo.mp4).

L'enregistrement utilise le [manuel synthétique](#essayer-la-démo-synthétique) : ses
valeurs sont donc inventées. Il a été réalisé avec `qwen3:4b-instruct` via Ollama sur
le GPU de 4 Go d'un ordinateur portable, au lieu de la configuration vLLM par défaut.
Les réponses ont pris de 17 à 60 secondes et les temps d'attente sont accélérés.

## Architecture

```mermaid
flowchart TB
    accTitle: Recherche et extraction de spécifications automobiles
    accDescr: Les manuels sont indexés dans Qdrant. La CLI, Streamlit et FastAPI partagent la recherche hybride, le reranking, l'extraction et la validation des preuves. Une validation échouée est retentée une fois, puis les passages sont renvoyés sans réponse.

    PDF["Manuel de réparation PDF"] --> Ingest["Analyser, découper et indexer"]
    Ingest -->|Stocker les chunks| Qdrant[("Qdrant<br/>Un index par manuel")]
    Client["CLI / Streamlit / FastAPI"] --> Query["QueryService<br/>Recherche hybride et reranking"]
    Qdrant -->|Passages du manuel| Query
    Query --> LLM["vLLM<br/>Extraire des affirmations structurées"]
    LLM --> Validate{"Les preuves confirment<br/>chaque affirmation ?"}
    Validate -->|Oui| Result["Spécification et citation"]
    Validate -->|"Non, premier essai"| Retry["Un nouvel essai avec<br/>un prompt plus strict"]
    Retry --> Validate
    Validate -->|"Non, après le nouvel essai"| Review["Non vérifié<br/>Passages à examiner"]

    classDef neutral fill:#f8fafc,stroke:#64748b,color:#0f172a
    classDef blue fill:#eff6ff,stroke:#64748b,color:#0f172a
    classDef mint fill:#ecfdf5,stroke:#64748b,color:#0f172a
    class PDF,Client,Ingest,LLM,Validate,Retry,Review neutral
    class Qdrant,Query blue
    class Result mint
```

La vue d'ensemble ci-dessous (en anglais) montre aussi la
[recherche de sources officielles](#trouver-des-sources-officielles-pour-un-manuel-manquant),
facultative, pour les véhicules sans manuel indexé.

![Deux chemins : une question sur un manuel local passe par Qdrant, puis par vLLM et un validateur, jusqu'à une spécification citée ; sans manuel indexé, la recherche web d'OpenAI renvoie des liens vers des sources officielles à examiner](docs/architecture-overview.jpg)

Voir aussi les [notes de conception](PIPELINE_DESIGN.md) et les
[autres vues de l'architecture](docs/architecture-views.md) (en anglais).

## Essayer la démo synthétique

Générez un manuel fictif original et interrogez-le avec la configuration Qdrant
embarquée par défaut. La démo utilise son propre répertoire d'index. Ses valeurs sont
inventées pour tester le logiciel.

```bash
uv sync --locked --all-groups
uv run python examples/create_demo_manual.py
uv run vehicle-specs ingest --pdf artifacts/demo/synthetic-workshop.pdf \
  --index-path artifacts/demo/qdrant --rebuild \
  --pages-path artifacts/demo/pages.jsonl \
  --chunks-path artifacts/demo/chunks.jsonl \
  --quality-path artifacts/demo/page_quality.jsonl
uv run vehicle-specs retrieve "Atlas front module fastener torque" \
  --index-path artifacts/demo/qdrant --mode sparse --context-k 1
```

Quelques champs du premier résultat de recherche, avec un texte raccourci :

```json
{
  "source": "synthetic-workshop.pdf",
  "pdf_pages": [1],
  "section_id": "910-01",
  "text": "Section 910-01: Atlas Front Module\nCategory: SPECIFICATIONS\n\nAtlas front module fastener: 17 Nm"
}
```

Pour essayer l'extraction structurée, démarrez vLLM et interrogez le même index de démo :

```bash
docker compose up -d --wait vllm
uv run vehicle-specs query "Atlas front module fastener torque" \
  --index-path artifacts/demo/qdrant --output human
```

Voici une réponse structurée abrégée pour la spécification fictive :

```json
{
  "status": "found",
  "validation": "passed",
  "results": [{
    "component": "Atlas front module fastener",
    "spec_type": "torque",
    "value": "17",
    "unit": "Nm",
    "source": {
      "chunk_id": "synthetic-workshop-910-01-a0001-p0001-prose-001",
      "pdf_page": 1,
      "section_id": "910-01",
      "evidence": "Atlas front module fastener: 17 Nm"
    }
  }]
}
```

La CI utilise les [questions de référence synthétiques](examples/demo_gold.jsonl) pour
vérifier que la preuve attendue apparaît dans les cinq et dix premiers résultats.

### Périmètre actuel

Le projet indexe des manuels de réparation contenant du texte. En mode catalogue,
choisissez explicitement le manuel du véhicule avant la recherche. Le routage
automatique, l'OCR et la prise en charge des schémas font partie des
[objectifs à long terme](#objectifs-à-long-terme).

## Installation

### Prérequis

- Python 3.11 ou plus récent
- [`uv`](https://docs.astral.sh/uv/)
- Docker avec le plugin Compose
- NVIDIA Container Toolkit pour l'inférence du LLM
- Un manuel de réparation PDF contenant du texte pour le véhicule à interroger

L'ingestion du PDF et la recherche s'exécutent sur le CPU. Les requêtes avec LLM et
l'interface nécessitent un GPU NVIDIA ; la configuration vLLM fournie est réglée pour
une RTX 4060 de 8 Go.

### Tout démarrer

Procurez-vous un manuel de réparation sur le portail d'information technique du
constructeur ou auprès d'un fournisseur agréé. Enregistrez le PDF dans `docs/`. Copiez
`.env.example` vers `.env` et indiquez le fichier dans `VEHICLE_SPECS_PDF_PATH`, par
exemple `docs/service-manual.pdf`. Pour plusieurs véhicules, utilisez le catalogue de
manuels décrit plus bas.

Vérifiez une fois l'accès de Docker au GPU :

```bash
docker run --rm --gpus all \
  nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi
```

Démarrez ensuite l'application complète depuis la racine du dépôt :

```bash
docker compose up --build --wait
```

Cette seule commande construit l'image de l'application, crée ou réutilise l'index du
PDF, démarre Qdrant et vLLM, puis attend que l'interface soit prête. Le premier
démarrage est plus long, car il télécharge les modèles d'embedding et le LLM, puis
indexe le manuel.

Ouvrez [http://localhost:8501](http://localhost:8501) une fois la commande terminée.
Pour consulter les journaux et arrêter l'application :

```bash
docker compose logs -f
docker compose down
```

Les fichiers générés restent dans `artifacts/`. Les collections Qdrant et les poids du
modèle vLLM sont conservés dans des volumes Docker. Compose partage Qdrant entre les
conteneurs de l'interface et de la CLI. vLLM regroupe les requêtes des sessions
simultanées et utilise `VLLM_MAX_NUM_SEQS=4` par défaut.

### Utiliser la CLI en local

Installez l'environnement Python verrouillé et construisez l'index :

```bash
uv sync --frozen --all-groups
uv run vehicle-specs ingest
uv run vehicle-specs index-status
```

La recherche ne nécessite pas vLLM :

```bash
uv run vehicle-specs retrieve \
  "Torque for front brake caliper guide pin bolts" \
  --context-k 3
```

Quand Compose est démarré, définissez `VEHICLE_SPECS_QDRANT_URL=http://localhost:6333`
dans `.env` pour utiliser les mêmes collections depuis la machine hôte. Gardez ce
réglage pour l'ingestion, la recherche et l'évaluation sur l'hôte. Interrogez ensuite
le pipeline complet :

```bash
uv run vehicle-specs query \
  "Torque for front brake caliper guide pin bolts" \
  --output human
```

`query` applique le reranking par défaut, comme l'interface et l'API. Utilisez
`--no-rerank` pour le désactiver. `retrieve` et `evaluate` ne l'appliquent qu'avec
`--rerank`, afin de pouvoir comparer les configurations. Tous les points d'entrée
partagent un même pipeline et donnent des résultats comparables avec les mêmes réglages.

Utilisez `docker compose --profile cli run --rm app <command>` pour exécuter la même
CLI dans Docker. Si l'UID/GID de l'utilisateur hôte n'est pas `1000:1000`, définissez
`LOCAL_UID` et `LOCAL_GID` dans `.env`.

### Interroger un catalogue de manuels

Créez `docs/manuals.local.json` et placez les PDF dans le même dossier :

```json
{
  "manuals": [
    {
      "id": "taos-2023",
      "make": "Volkswagen",
      "model": "Taos",
      "year": 2023,
      "pdf": "taos-2023.pdf"
    }
  ]
}
```

Ajoutez un champ `variant` facultatif pour distinguer les motorisations ou les
finitions. Donnez à chaque manuel un identifiant unique, toujours associé au même
véhicule et à la même variante. Les chemins relatifs des PDF partent de l'emplacement
du catalogue. Le catalogue et les PDF restent en local.

```bash
uv run vehicle-specs catalog
uv run vehicle-specs ingest --manual taos-2023
uv run vehicle-specs retrieve "brake caliper torque" --manual taos-2023
uv run vehicle-specs query "brake caliper torque" --manual taos-2023
```

Construisez chaque index une seule fois. Relancez l'ingestion avec `--rebuild` après
avoir remplacé un PDF. Chaque index enregistre une empreinte SHA-256 de son PDF et les
réglages de découpage. Les requêtes s'arrêtent avec une erreur si le PDF ou les réglages
configurés ne correspondent plus, pour l'index par défaut comme pour les manuels du
catalogue. Un index reconstruit est vérifié avant de remplacer l'ancien. Conservez le
PDF, car cette vérification en a besoin. Un index ouvert avec `--index-path` n'a pas de
PDF configuré : seuls ses réglages sont vérifiés. Les index créés avant l'ajout de cette
vérification doivent être reconstruits une fois.

Chaque manuel a sa propre collection sur le serveur Qdrant, ou son propre index embarqué
avec le stockage local. Dans Streamlit, sélectionnez le manuel du véhicule avant la
recherche. Pour construire un index dans Docker, utilisez
`docker compose --profile cli run --rm app ingest --manual taos-2023`. Compose n'ingère
pas automatiquement le PDF d'exemple quand le catalogue existe. Sans catalogue, le
fonctionnement par défaut avec un seul manuel reste disponible.

### API HTTP et métriques

Compose expose l'API sur [localhost:8080/docs](http://localhost:8080/docs).
L'API, la CLI et Streamlit utilisent le même `QueryService` Python.

```bash
curl http://localhost:8080/v1/manuals
curl -X POST http://localhost:8080/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"Torque for the front brake caliper guide pin bolts"}'
curl http://localhost:8080/metrics
```

Ajoutez `"manual_id": "taos-2023"` au corps de la requête si vous utilisez un catalogue.
`GET /health` indique si le service répond. `/metrics` expose le nombre de requêtes, la
latence, les requêtes en cours et les résultats de validation. Les métriques utilisent
des libellés de résultat fixes.

Si une affirmation échoue à la validation des preuves, le pipeline fait un nouvel essai
avec un prompt plus strict. S'il réussit, les résultats vérifiés sont renvoyés avec
`validation: recovered`.

| Statut | Signification |
|---|---|
| `found` | Une spécification vérifiée |
| `ambiguous` | Plusieurs spécifications vérifiées correspondent à la question |
| `not_found` | Aucune correspondance confirmée dans les passages trouvés |
| `unverified` | Les affirmations ont échoué deux fois à la vérification ; les passages sont renvoyés pour examen |

`ranking_score` est un indicateur de diagnostic de 0 à 1 qui combine le classement du
passage cité et sa répétition sur d'autres pages. Ce n'est pas la probabilité que la
réponse soit correcte.

### Trouver des sources officielles pour un manuel manquant

Définissez `OPENAI_API_KEY` dans votre environnement ou dans le fichier `.env` local pour
activer cette recherche facultative. Elle utilise l'API Responses d'OpenAI avec la
recherche web et n'envoie que les informations du véhicule et la question saisies. Les
requêtes sur un manuel local continuent d'utiliser le pipeline local. Les domaines
officiels par défaut sont ceux de Ford Motorcraft Service et de la NHTSA. Pour ajouter
d'autres constructeurs, définissez `VEHICLE_SPECS_RESEARCH_DOMAINS` avec une liste JSON
de noms d'hôte approuvés.

```bash
uv run vehicle-specs official-sources "Where is the charging system service bulletin?" \
  --make Ford --model "Mustang Mach-E" --year 2023 --market US
```

Dans Streamlit, ouvrez **No manual for your vehicle? Search official sources**.
Les clients de l'API peuvent appeler `POST /v1/official-sources` avec `query`, `make`,
`model`, `year` et, si besoin, `variant` et `market`. Utilisez ce point d'accès
séparément de `/v1/query` quand le véhicule choisi n'a pas de manuel local. Pour la
seule recherche de sources, démarrez l'API directement avec
`uv run uvicorn vehicle_specs.api:app --port 8080`.

La recherche renvoie des liens vers des documents de domaines officiels et des notes à
examiner. Les résultats externes ont le statut `unverified` ou `not_found`. Ils n'entrent
pas dans le catalogue local et ne deviennent pas des spécifications vérifiées.

### Reconstruire les index après une mise à jour

Le format d'index enregistre désormais le texte provenant de chaque page du PDF.
Reconstruisez une fois chaque index existant avec `vehicle-specs ingest --rebuild`.
Utilisez `--manual <id>` pour chaque entrée du catalogue, ou reprenez les options `--pdf`
et `--index-path` d'origine pour un index autonome.

### Lancer les vérifications

```bash
uv run pytest
uv run ruff format --check src tests examples streamlit_app.py
uv run ruff check src tests examples streamlit_app.py
uv run mypy src
docker compose config --quiet
```

Les tests liés au manuel de référence s'exécutent quand ce PDF précis est disponible dans
`docs/sample-service-manual 1.pdf`. Les autres utilisent les données de test du dépôt.
GitHub Actions lance Ruff, mypy et pytest à chaque push et pull request.

## Résultats de l'évaluation

Le manuel de référence de 852 pages a produit 637 chunks qui suivent la structure du
document, dont 100 chunks de tableaux. Le jeu d'évaluation contient 30 questions
vérifiées à la main : 29 avec réponse et une sans réponse dans le manuel.

> **Résultats historiques, pipeline 1.5.0.** Les scores ci-dessous sont antérieurs à la
> validation des preuves, au nouvel essai et au format d'index actuels du pipeline 1.7.0.
> Ils n'ont pas été mesurés à nouveau avec la version actuelle.

### Recherche

| Configuration | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| Dense seule | 0.897 | 0.931 | 0.868 |
| BM25 (sparse) seule | 1.000 | 1.000 | 0.836 |
| Dense + sparse avec RRF | 0.966 | 0.966 | 0.848 |
| RRF + reranking par cross-encoder | **1.000** | **1.000** | **0.931** |

### Extraction de bout en bout

L'exécution finale utilisait vLLM `v0.29.0`,
`RedHatAI/Qwen3.5-4B-quantized.w4a16`, le reranking, le prompt `1.4.0` et le pipeline
`1.5.0`.

| Métrique | Résultat |
|---|---:|
| Questions évaluées | 30 |
| Résultats exacts | 34 / 34 |
| Exactitude du statut | 1.000 |
| Exactitude sur les cas ambigus | 1.000 |
| Exactitude des abstentions | 1.000 |
| Exactitude du composant | 1.000 |
| Exactitude de la valeur | 1.000 |
| Exactitude de l'unité | 1.000 |
| Exactitude de la citation | 1.000 |
| Précision des résultats | 1.000 |
| Réponses entièrement exactes | **1.000** |
| Échecs d'exécution | 0 |

Les rapports détaillés sont disponibles dans
[`eval/retrieval_results.md`](eval/retrieval_results.md),
[`eval/retrieval_results.json`](eval/retrieval_results.json),
[`eval/vllm_results.md`](eval/vllm_results.md) et
[`eval/vllm_results.json`](eval/vllm_results.json).

Ces résultats décrivent le jeu d'évaluation du dépôt. Ils ne constituent pas un benchmark
général valable pour tous les manuels automobiles.

## Objectifs à long terme

- **OCR et schémas.** Extraire le texte des pages scannées et interpréter les figures,
  comme les schémas d'ordre de serrage. Évaluer un analyseur de mise en page tel que
  Docling ou Surya, ou un modèle vision-langage, sur un jeu dédié de scans et de schémas.
- **Routage entre plusieurs manuels.** Aller au-delà de la sélection explicite en
  détectant le véhicule dans la question, en choisissant l'index correspondant et en
  comparant les spécifications entre véhicules.
- **Résolution des renvois.** Suivre les renvois de page et les expressions comme
  « identique à ci-dessus » en récupérant le passage visé et en le citant.
- **Déploiement en production.** Déployer sur Kubernetes ou un service GPU géré, avec
  authentification, limitation du débit et réindexation avec des index versionnés.
- **Retours des utilisateurs.** Permettre de signaler les résultats incorrects dans
  l'interface. Examiner ces retours avant d'ajouter des cas au jeu d'évaluation ou de les
  utiliser pour le fine-tuning du reranker.
- **Conversion et normalisation des unités.** Convertir entre N·m et lb·ft, et entre mm et
  pouces. Afficher les valeurs converties à côté de la valeur et de l'unité imprimées,
  pour que la citation reste vérifiable.

## Licence

Le code original du projet est disponible sous [licence MIT](LICENSE). Les manuels
automobiles et les contenus tiers restent soumis à leurs propres conditions. Le moteur PDF
actuel est [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright),
disponible sous AGPL ou sous licence commerciale. Consultez ces conditions avant de
redistribuer une version qui l'intègre.
