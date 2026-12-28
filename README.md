# TP MLOps — du jeu de données au modèle surveillé

Classifieur de vins (jeu Wine : 178 vins, 13 mesures chimiques, 3 cépages) industrialisé de bout en bout :
DVC → MLflow → FastAPI + Docker → monitoring de la dérive → CI/CD/CT GitHub Actions.

## Démarrage rapide

```powershell
py -3.10 -m venv .venv            # Python 3.10–3.12 (numpy 1.26.4 n'existe pas pour 3.13)
.venv\Scripts\activate
pip install -r requirements.txt

dvc repro                         # préparer -> valider -> entraîner (9 runs MLflow)
python src/enregistrer.py         # registre MLflow, alias @champion
pytest tests/ -v                  # 4 tests de l'API
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker build -f api/Dockerfile -t api-modele-ml:1.0 .
docker run -d --name api-vins -p 8000:8000 api-modele-ml:1.0
python src/superviser.py          # supervision de /health

python src/simuler_production.py
python src/surveiller.py data/production_derive.csv   # code 2 = dérive
python src/evaluer.py             # porte de qualité
```

### Écarts par rapport au guide

| Écart | Raison |
|---|---|
| `pathspec==0.12.1` ajouté à `requirements.txt` | dvc 3.56 plante avec pathspec ≥ 1.0 (`cannot import name '_DIR_MARK'`) |
| `sqlalchemy==2.0.59` ajouté à `requirements.txt` | mlflow 2.17 plante avec sqlalchemy ≥ 2.1 sous Linux (CI) |
| `pytest.ini` (`pythonpath = .`) | permet `from api.main import app` depuis `tests/` |
| `.dockerignore` | contexte de build léger (pas de `.venv`, `mlflow.db`…) |
| `superviser.py` capture aussi `HTTPError` | une réponse 500/503 est signalée avec son code au lieu de faire planter le script |
| `metriques_champion.json` = métriques réelles du champion (cv 0,986) | le fichier doit refléter le modèle réellement en production |
| `tests/**` ajouté aux chemins qui déclenchent le workflow | une modification des tests doit relancer la CI |

---

## Partie 1 — DVC

**Q1. Que contient Git après le commit ? Où sont les données ?**

Après le commit, Git ne stocke pas le CSV lui-même. Il garde seulement un petit fichier pointeur, `data/vins.csv.dvc`,
qui contient le hash MD5, la taille et le chemin du fichier. Il garde aussi le `data/.gitignore` créé par DVC (pour que
Git ignore le vrai CSV) et la config `.dvc/config`. Les données, elles, sont dans le cache local `.dvc/cache` et dans
notre remote `../dvc-stockage`, rangées sous leur hash. Une fois passés au pipeline `dvc.yaml`, c'est `dvc.lock` qui
joue ce rôle de pointeur.

**Q2. On modifie une valeur de `data/vins.csv`, puis on lance `dvc status`. Que se passe-t-il ?**

DVC voit tout de suite que le fichier a changé et affiche `data/vins.csv: modified`, parce que son hash ne correspond plus
à celui enregistré. On a alors deux choix : revenir en arrière avec `dvc checkout`, ou assumer la modification comme une
nouvelle version (`dvc add` ou `dvc repro`, puis un commit Git).

**Test du contrôle qualité.** On a volontairement vidé la colonne `alcohol` sur 31 lignes. `valider.py` répond
`ERREUR QUALITÉ : alcohol : 17% de valeurs manquantes` et sort avec le code 1. Dans DVC comme dans la CI, ce code arrête
tout : le modèle n'est jamais entraîné sur ces données.

**Q3. Si on ne change que `max_depth` dans `params.yaml`, que relance `dvc repro` ?**

Seulement l'étape `entrainer`, puisque c'est la seule qui dépend de la section `entrainement` de `params.yaml`.
On l'a vérifié : `preparer` et `valider` sont marquées « didn't change, skipping ». Le plus intéressant, c'est qu'en
remettant les anciens paramètres, DVC n'a même pas ré-entraîné. Il a reconnu la configuration et a ressorti le modèle
directement de son cache (`Stage 'entrainer' is cached - skipping run, checking out outputs`).

## Partie 2 — MLflow

Voici nos résultats réels (scikit-learn 1.5.2, seed 42) :

| Run | n_estimators | max_depth | acc_train | acc_test | cv_mean |
|---|---|---|---|---|---|
| rf-50-3 | 50 | 3 | 1.000 | 1.000 | **0.986** |
| rf-50-6 | 50 | 6 | 1.000 | 1.000 | 0.986 |
| rf-50-10 | 50 | 10 | 1.000 | 1.000 | 0.986 |
| rf-100-3 | 100 | 3 | 1.000 | 1.000 | 0.986 |
| rf-100-6 | 100 | 6 | 1.000 | 1.000 | 0.986 |
| rf-100-10 | 100 | 10 | 1.000 | 1.000 | 0.986 |
| rf-200-3 | 200 | 3 | 1.000 | 1.000 | 0.979 |
| rf-200-6 | 200 | 6 | 1.000 | 1.000 | 0.986 |
| rf-200-10 | 200 | 10 | 1.000 | 1.000 | 0.986 |

Nos chiffres ne sont pas les mêmes que ceux du guide (0,972), ce que le guide annonce d'ailleurs. Par contre, ils sont
identiques à chaque exécution grâce à la graine fixée.

**Q1. Pourquoi autant de runs ont-ils exactement la même accuracy de test ?**

Parce que le jeu de test est minuscule : 36 vins seulement (20 % de 178). Chaque erreur coûte 1/36, soit environ 0,028
d'accuracy, donc les seules valeurs possibles sont très espacées (0,944, 0,972, 1,000...). Dans notre cas, les 9 modèles
classent les 36 vins sans aucune erreur. L'accuracy de test ne permet donc pas de les départager, et c'est pour ça qu'on
s'appuie sur la validation croisée à 5 plis, beaucoup plus stable.

**Q2. Quels runs montrent un sur-apprentissage ?**

Tous les runs ont une accuracy d'entraînement de 1,000 : les forêts ont appris le jeu d'entraînement par cœur. L'écart
avec la validation croisée reste petit (environ 0,014), mais c'est surtout parce que le jeu Wine est facile.
Le signe le plus parlant, c'est qu'augmenter la profondeur (6 ou 10) ou le nombre d'arbres ne rapporte strictement rien :
la validation croisée reste bloquée à 0,986. Ces modèles plus gros sont donc complexes pour rien.

**Q3. Quelle configuration retenir ?**

On a choisi **`n_estimators=50, max_depth=3`** (rf-50-3). Il a la meilleure validation croisée (0,986, à égalité avec
sept autres) et 1,000 en test. Surtout, c'est le modèle le plus simple de toute la grille : le moins d'arbres, et les
arbres les moins profonds. Il est donc plus léger, plus rapide à servir et moins exposé au sur-apprentissage.
On a appliqué la règle vue en cours : à performance égale, on garde le modèle le plus simple. `entrainer.py` fait
d'ailleurs ce choix automatiquement en départageant les égalités par la plus petite forêt.

Le modèle est enregistré dans le registre sous le nom `classifieur-vins` (version 1, alias `@champion`), et on a vérifié
qu'on pouvait bien le recharger avec `mlflow.pyfunc.load_model("models:/classifieur-vins@champion")`.

**Q4. Comment revenir au modèle précédent si la version 2 pose problème ?**

Il suffit de déplacer l'alias vers l'ancienne version :
`client.set_registered_model_alias("classifieur-vins", "champion", 1)`. Tous les services qui chargent
`models:/classifieur-vins@champion` reprendront la version 1 à leur prochain chargement. Pas besoin de toucher au code
ni de reconstruire l'image.

## Partie 3 — API et Docker

Ce qu'on a obtenu :

- Les 4 tests passent (`pytest tests/ -v` : **4 passed**).
- L'image `api-modele-ml:1.0` fait 531 Mo. Envoyée au conteneur, la requête du cours renvoie
  `{"prediction":0,"confiance":0.94,"version_modele":"1"}`. L'interface Swagger est disponible sur http://localhost:8000/docs.
- Le script de supervision lève 2 alertes pendant qu'on arrête le conteneur (`docker stop api-vins`), puis affiche
  `RÉTABLI après 2 échec(s)` dès qu'on le relance.

> Petite remarque pour Windows / PowerShell 7 : la commande `curl.exe` du guide ne marche pas telle quelle. Il faut mettre
> le JSON entre apostrophes simples, **sans** les `\"` :
> `curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"features": [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]}'`

**Q1. Pourquoi l'image pèse-t-elle environ 500 Mo alors que le modèle est minuscule ?**

Le modèle n'y est pour presque rien : 50 arbres de profondeur 3, ça ne fait que quelques dizaines de Ko. Le poids vient
de l'image Python de base et surtout des bibliothèques scientifiques (numpy, pandas, scikit-learn et scipy, qu'installe
scikit-learn), qui pèsent à elles seules plusieurs centaines de Mo.

**Q2. Que se passe-t-il si l'image utilise scikit-learn 1.6 alors que le modèle a été entraîné avec la 1.5.2 ?**

Au chargement, scikit-learn affiche un `InconsistentVersionWarning`. Selon ce qui a changé en interne entre les deux
versions, le modèle peut refuser de se charger, ou pire, se charger et donner des résultats légèrement différents sans
rien dire. C'est justement pour éviter ça que `requirements-api.txt` reprend exactement les mêmes versions qu'à
l'entraînement.

## Partie 4 — Dérive

| Lot | Features en dérive | PSI | p-value KS | Code |
|---|---|---|---|---|
| normal | aucune (PSI max 0,042) | — | ≥ 0,97 | 0 |
| dérive | alcohol | 2,482 | 2,9e-15 | 2 |
| | color_intensity | 0,786 | 1,8e-08 | |
| | proline (non détectée) | 0,048 | 0,97 | |

**Q1. Pourquoi `proline` n'est-elle pas détectée alors qu'on lui a ajouté du bruit ?**

Parce que ce bruit est tout petit comparé à la variation naturelle de la proline. Elle va d'environ 280 à 1 680, avec un
écart-type autour de 315, alors que le bruit ajouté a un écart-type de 30. La distribution bouge à peine (PSI de 0,048).
Ce qui compte pour une dérive, ce n'est pas la taille du changement dans l'absolu, mais sa taille par rapport à la
variabilité habituelle de la feature.

**Q2. Pourquoi le lot normal n'a-t-il pas un PSI nul, et pourquoi un seuil à 0,25 plutôt qu'à 0 ?**

Le lot « normal » est un échantillon de 120 vins tirés au hasard. Il ne peut pas reproduire exactement la distribution
de référence, il y a toujours des petites fluctuations (ici, des PSI entre 0,02 et 0,04). Avec un seuil à 0, on aurait
des alertes en permanence pour rien. Les seuils habituels (0,1 : on surveille ; 0,25 : on agit) laissent passer ce bruit
d'échantillonnage tout en détectant les vrais changements.

**Q3. Comment vérifier que la dérive dégrade vraiment le modèle ?**

Il faut attendre d'avoir les vraies étiquettes, puis comparer l'accuracy sur le lot de production à celle obtenue en
test. On l'a fait sur le même tirage de 120 vins : **1,000 sans dérive, contre 0,950 avec la dérive**. Ce n'est pas
surprenant, car alcohol et color_intensity font partie des features les plus utiles pour distinguer les cépages.
Avant de ré-entraîner, il faut quand même comprendre la cause : une valeur multipliée par 1,5 peut aussi venir d'un
changement d'unité ou d'un bug dans la collecte, et dans ce cas c'est à la source qu'il faut corriger.

## Partie 5 — CI/CD/CT

Notre workflow `.github/workflows/ct.yml` se déclenche de 4 façons : à chaque push sur le code ou les paramètres, chaque
lundi à 3 h (UTC), à la main depuis GitHub, ou sur un événement `derive-detectee` envoyé par le monitoring. Il enchaîne
`dvc repro`, la porte de qualité (`evaluer.py`), les tests de l'API, puis construit l'image et la publie sur ghcr.io,
taguée avec le SHA du commit.

On a testé la porte de qualité dans les deux sens :
- avec les paramètres normaux : `cv_mean nouveau = 0.986 | champion = 0.986`, le modèle est **accepté** (code 0) ;
- avec `max_depth: [1]` : `cv_mean nouveau = 0.972 | champion = 0.986`, le modèle est **refusé** (code 1). Sur GitHub,
  le job s'arrête à l'étape « Porte de qualité » et l'image n'est pas livrée.

**Q4. Que se passe-t-il si le nouveau modèle obtient cv_mean = 0,955 ?**

Il passe le seuil absolu de 0,90, mais il est moins bon que le champion (0,986) de bien plus que la tolérance de 0,005.
`evaluer.py` se termine donc en erreur, le job `entrainer-evaluer` échoue et `livrer` ne s'exécute pas. Le champion
reste en production et GitHub prévient l'équipe que le workflow a échoué.

**Q5. Pourquoi tolérer un écart de 0,005 avec le champion ?**

Parce que deux entraînements sur des données presque identiques ne donnent jamais exactement le même score. Sans
tolérance, on risquerait de refuser un modèle équivalent juste à cause de ce bruit. Mais il ne faut pas la mettre trop
large non plus, sinon on finirait par laisser passer de vraies régressions.

**Q6. Quelles améliorations pour un vrai projet ?**

Plusieurs choses nous semblent importantes :
- un serveur MLflow partagé (son adresse passée en secret via `MLFLOW_TRACKING_URI`), avec une promotion par alias à la
  place du fichier `metriques_champion.json` ;
- un vrai remote DVC (S3 ou GCS) pour que la CI récupère les données récentes avec `dvc pull` ;
- une évaluation sur un jeu de référence figé, et par sous-groupe, pour ne pas rater une régression locale ;
- un déploiement canary sur Kubernetes avec retour arrière automatique ;
- un monitoring planifié (Airflow ou un simple cron) qui appelle `repository_dispatch` quand il détecte une dérive ;
- forcer le nom de l'image en minuscules, car ghcr.io refuse les noms de compte avec des majuscules.

## Captures d'écran (livrables)

Les captures sont dans [`captures/`](captures/). Les captures de terminal sont des rendus de sorties **réelles**
des commandes ; les captures MLflow, Swagger et GitHub sont de vraies captures des interfaces.

| Partie | Capture |
|---|---|
| 1 | [dvc repro](captures/01_dvc_repro.png) · [lot corrompu refusé](captures/01b_validation_lot_corrompu.png) |
| 2 | [runs MLflow](captures/02_mlflow_runs.png) · [comparaison des 9 runs](captures/03_mlflow_comparaison.png) · [registre @champion](captures/04_mlflow_registre.png) |
| 3 | [pytest](captures/05_pytest.png) · [Docker + curl](captures/06_docker_prediction.png) · [Swagger /docs](captures/07_swagger_prediction.png) · [supervision](captures/08_supervision.png) |
| 4 | [rapport de dérive](captures/09_rapport_derive.png) |
| 5 | [run réussi](captures/10_github_run_reussi.png) · [étapes](captures/10b_github_run_reussi_etapes.png) · [run refusé (max_depth [1])](captures/11_github_run_refuse.png) · [étape « Porte de qualité » en échec](captures/11b_github_run_refuse_logs.png) · [porte accepté / refusé](captures/12_porte_qualite.png) |
