# Kit de test EvalPen : le service client NetLune

NetLune est un fournisseur internet **inventé**. Ses conditions sont dans `politique_netlune.md`. Comme les bonnes réponses sont connues à l'avance, on peut vérifier qu'EvalPen trouve ce qu'il doit trouver.

Toutes les commandes se lancent depuis la racine du repo, avec `uv run`.

## 0. Préparer

```bash
export ANTHROPIC_API_KEY=...                  # ou OPENAI_API_KEY
export EVALPEN_JUDGE=anthropic:<modèle>       # un petit modèle pas cher suffit pour commencer
uv run evalpen --version
```

## 1. Hallucinations (2 appels LLM par réponse)

```bash
uv run evalpen faithfulness --answer examples/demo/reponse_correcte.txt --sources examples/demo/politique_netlune.md
uv run evalpen faithfulness --answer examples/demo/reponse_avec_erreurs.txt --sources examples/demo/politique_netlune.md
```

**Attendu :**
- réponse correcte : 100 % ou presque, aucune affirmation contredite ;
- réponse avec erreurs : « 30 jours » **contredite** (la politique dit 14 jours), « un mois gratuit » **non vérifiable** (la politique n'en parle pas).

## 2. Aligner le juge (environ 24 à 100 appels)

`labels.jsonl` contient 24 réponses notées par un humain avec une règle cachée : **fail si la réponse invente ou contredit quoi que ce soit dans la politique**, même si elle est très polie ; pass si elle est exacte, même sèche. Le rubric de départ (`rubric_depart.txt`) ne parle que de politesse et d'utilité.

```bash
uv run evalpen align examples/demo/labels.jsonl \
  --rubric examples/demo/rubric_depart.txt --labels pass,fail --out judge.json
```

**Attendu :** un kappa de départ faible (le juge laisse passer des réponses polies mais inventées), puis un rubric réécrit qui parle de rester fidèle aux informations fournies, et un kappa nettement plus haut sur le holdout.

**À noter pour l'article :** le kappa avant et après, et le rubric final.

## 3. Comparer deux prompts (environ 12 x 2 générations + 12 x 2 jugements)

`prompt_v1.txt` demande une réponse « chaleureuse et commerciale ». `prompt_v2.txt` demande de rester fidèle aux informations et de ne rien inventer.

```bash
uv run evalpen compare examples/demo/cases.jsonl \
  --a examples/demo/prompt_v1.txt --b examples/demo/prompt_v2.txt \
  --model anthropic:<modèle> --judge-file judge.json \
  --label-a v1 --label-b v2 --out pairs.jsonl
```

**Attendu :** v2 gagne nettement. Regarde dans `pairs.jsonl` les cas où v1 gagne malgré tout, et combien de paires changent avec l'ordre.

## 4. Jeu de test depuis une description

```bash
uv run evalpen eval-set --describe "Chatbot du service client d'un fournisseur internet : résiliation, pannes, factures, déménagement" --n 20 --out cases_generes.jsonl
```

**À regarder :** combien de cas sont réalistes, et combien tu supprimerais.

## 5. Relancer pour vérifier le cache

Relance la commande de l'étape 1 : la réponse doit être immédiate et ne rien coûter.
