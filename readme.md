# 📊 QuantResearch Agent — Assistant d'Analyse Quantitative (Agentic GenAI)

**Cours :** Séminaire de langages de programmation 2026 — Université de Genève
**Travail :** Course work n°2 — Application Python utilisant un modèle d'IA générative agentique (*Agentic GenAI*)

---

## 1. Présentation et motivation du projet

### Pourquoi avoir choisi cette approche ?
Les modèles de langage (LLM) classiques souffrent de deux limites majeures lorsqu'on les interroge sur les marchés financiers :
1. **Connaissances figées :** Ils ne connaissent pas les taux de change ou les prix des actifs en temps réel.
2. **Hallucinations et biais déterministes :** Sans accès à des sources externes, un LLM a tendance à inventer des chiffres ou à affirmer de manière hasardeuse qu'un actif va monter ou descendre.

Plutôt que de demander à l'IA de « deviner » l'avenir, nous avons conçu un **agent de recherche quantitative et économétrique**. Son objectif est de croiser des **données empiriques en temps réel** (taux de change fiduciaires, prix des cryptomonnaies, coefficient de volatilité $\beta$) avec la **littérature scientifique récente** (*arXiv*) portant sur la modélisation stochastique et les probabilités directionnelles de marché.

### Pourquoi ce choix d'architecture et de modèle ?
* **Exécution 100 % locale et gratuite :** L'application repose sur **Ollama** et trois API publiques sans clé d'authentification requise (`ExchangeRate-API`, `CoinPaprika`, `arXiv`). Aucune donnée n'est envoyée vers un cloud propriétaire payant.
* **Choix du modèle `qwen3.5:4b` (Contrainte matérielle de 8 Go de RAM) :** Comme étudié dans le cours (Lecture 6, choix du modèle selon la mémoire disponible), une machine équipée de **8 Go de RAM** permet d'exécuter confortablement des modèles de **2 à 4 milliards de paramètres**. Le modèle `qwen3.5:4b` offre un excellent compromis entre faible empreinte mémoire, rapidité d'inférence et support natif fiable de l'appel de fonctions (*Tool Calling*).

---

## 2. Architecture et explication du code (`app.py`)

L'application est structurée autour de quatre composants principaux :

### A. Les 3 services et outils (*Tools*)
Chaque outil est une fonction Python typée et documentée par une *docstring* en anglais afin que le LLM comprenne précisément quand et comment l'appeler :

1. **`get_exchange_rate(base_currency, target_currency)`**
   * **Service :** *ExchangeRate-API* (`open.er-api.com`).
   * **Rôle :** Récupère le taux de change officiel en direct entre deux devises au format ISO 4217 (ex. `CHF`, `EUR`, `USD`) ainsi que l'horodatage de la dernière mise à jour.
2. **`get_crypto_metrics(crypto_query)`**
   * **Service :** *CoinPaprika API* (`api.coinpaprika.com`).
   * **Rôle :** Effectue d'abord une recherche pour convertir le nom ou symbole (ex. `BTC` ou `Bitcoin`) en identifiant unique, puis extrait le prix spot en USD, le classement, le volume sur 24h, la capitalisation, les variations multi-horizons (24h, 7j, 30j) et le **coefficient $\beta$** (*beta value*, mesurant la sensibilité/volatilité de l'actif par rapport au marché global).
3. **`search_scientific_papers(topic, max_results=3)`**
   * **Service :** *arXiv API* (`export.arxiv.org`).
   * **Rôle :** Interroge la base de prépublications scientifiques *arXiv*, parse la réponse XML via `xml.etree.ElementTree`, et extrait le titre, les auteurs, la date de publication, le lien direct et un résumé méthodologique (*abstract* tronqué à 450 caractères afin de préserver la fenêtre de contexte du modèle local).

### B. Le Prompt Système (`SYSTEM_PROMPT`)
Il définit le rôle de l'agent (assistant rigoureux en finance quantitative et économétrie) et lui impose des règles strictes :
* Toujours privilégier les outils plutôt que ses connaissances internes pour les données chiffrées et les études.
* Traduire automatiquement les requêtes scientifiques de l'utilisateur en mots-clés anglais précis avant d'interroger *arXiv*.
* Distinguer clairement les données empiriques observées des résultats probabilistes issus de la recherche, tout en rappelant l'incertitude stochastique des marchés.

### C. La Boucle Agentique (`call_model_with_tools`)
Contrairement à un chatbot classique, l'agent fonctionne en **deux passes** :
1. **Décision (Appel 1) :** Le script envoie l'historique de conversation et la signature des trois fonctions Python à `ollama.chat(..., tools=[...])`. Si le modèle estime qu'un ou plusieurs outils sont nécessaires, il retourne une liste d'objets `tool_calls` contenant le nom de la fonction et les arguments extraits.
2. **Exécution & Synthèse (Appel 2) :** Python exécute dynamiquement les fonctions correspondantes via le dictionnaire `AVAILABLE_FUNCTIONS`, ajoute les résultats bruts dans l'historique avec le rôle `"tool"`, puis rappelle le LLM pour qu'il rédige une synthèse claire et sourcée à partir de ces observations réelles.

### D. L'Interface Utilisateur (`Streamlit`)
* **Barre latérale :** Permet d'ajuster la température (réglée par défaut à $0.2$ pour maximiser la rigueur factuelle), le nombre maximum de tokens et de réinitialiser la session.
* **Transparence de l'agent :** Un panneau dépliable (`🛠️ Outils sollicités par l'agent`) affiche en temps réel les fonctions appelées, les arguments générés par le LLM et la réponse brute des API.

---

## 3. Installation et lancement

### Prérequis
* **Python 3.8+** installé sur la machine.
* **Ollama** installé et actif en arrière-plan ([télécharger Ollama](https://ollama.com/download)).
* **8 Go de RAM** minimum recommandés.

### Étapes d'installation

1. **Télécharger le modèle local dans Ollama :**
   Ouvrir un terminal et exécuter :
   ```bash
   ollama pull qwen3.5:4b
   ```

2. **Installer les dépendances Python :**
   Dans le dossier contenant `app.py` et `requirements.txt`, exécuter :
   ```bash
   pip install -r requirements.txt
   ```
   *(Sur macOS, si la commande `pip` n'est pas reconnue directement, utiliser : `python3 -m pip install -r requirements.txt`)*

3. **Lancer l'application Streamlit :**
   ```bash
   streamlit run app.py
   ```
   *(Ou sur macOS : `python3 -m streamlit run app.py`)*

L'interface s'ouvrira automatiquement dans le navigateur à l'adresse `http://localhost:8501`.

---

## 4. Scénarios de démonstration (exemples de prompts)

Voici trois requêtes permettant de tester progressivement l'orchestration des outils :

* **Test 1 — Taux de change en direct (1 outil) :**
  > *"Quel est le taux de change actuel entre le franc suisse (CHF) et l'euro (EUR) ?"*
* **Test 2 — Métriques crypto & volatilité (1 outil) :**
  > *"Donne-moi le prix actuel d'Ethereum (ETH), ses variations sur 7 et 30 jours, ainsi que son coefficient Beta."*
* **Test 3 — Analyse croisée Marché + Littérature scientifique (Multi-outils) :**
  > *"Quel est le prix actuel du Bitcoin et que disent les articles scientifiques récents sur les modèles permettant d'estimer la probabilité de hausse ou de baisse des cryptomonnaies ?"*
  **Test 3 — Analyse croisée Marché + Littérature scientifique (Multi-outils) :**
  < *"Quel est le prix de l'action chez Infomaniak et quel est le % de hausse des actions basé sur les nouvelles revues scienti!ques et économiques ?"*

---

## 5. Analyse critique : avantages et limites (exigences du cours)

### Ce que cette approche permet de faire qu'un LLM traditionnel ne peut pas faire
* **Ancrage dans le réel (*Grounding*) :** Accès instantané à des données financières volatiles (cours spot, taux de change) impossibles à connaître lors de l'entraînement du modèle.
* **Recherche bibliographique vérifiable :** Extraction d'articles scientifiques réels avec liens *arXiv* valides, éliminant les fausses citations fréquentes chez les LLM standards.
* **Orchestration autonome :** L'agent décide seul s'il doit appeler zéro, un ou plusieurs outils en parallèle selon la complexité de la question posée.

### Avantages
* **Fiabilité accrue :** Réduction drastique des hallucinations sur les valeurs numériques et les références académiques.
* **Modularité :** L'architecture découplée (`AVAILABLE_FUNCTIONS`) permet d'ajouter facilement de nouveaux services (ex. : exportation de rapports PDF/CSV, calculatrice financière).
* **Confidentialité :** Le traitement du langage naturel s'effectue entièrement en local sur la machine de l'utilisateur.

### Limites
* **Latence plus élevée :** Une requête nécessitant des outils demande deux inférences complètes du LLM ainsi que le temps de réponse des requêtes HTTP externes.
* **Contraintes liées à la taille du modèle (4B) :** Avec 8 Go de RAM, le modèle `qwen3.5:4b` peut parfois produire des synthèses plus courtes qu'un grand modèle cloud ou nécessiter des consignes très explicites pour formater les arguments d'appel.
* **Limites académiques de la source *arXiv* :** Les documents récupérés sont des prépublications (*preprints*) qui n'ont pas toutes fait l'objet d'une révision par les pairs (*peer-review*), et l'API ne fournit que le résumé (*abstract*) plutôt que l'intégralité des démonstrations mathématiques de l'article.