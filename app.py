import urllib.parse
import xml.etree.ElementTree as ET
import ollama
import requests
import streamlit as st

# To run the code, use the Terminal and do not run all : python3 -m streamlit run app.py

# Configuration du modèle
# il faut avoir exécuté `ollama pull qwen3.5:4b' - choix du modèle : car uniquement 8 gb RAM
MODEL_NAME = "qwen3.5:4b"

# Outil 1 - Taux de change en direct
def get_exchange_rate(base_currency: str, target_currency: str) -> str:
    """
    Get the real-time exchange rate between two fiat currencies (ISO 4217 codes).

    Args:
        base_currency: Base currency code, e.g., "CHF", "EUR", "USD".
        target_currency: Target currency code, e.g., "USD", "CHF", "JPY".

    Returns:
        Current exchange rate and last update timestamp.
    """
    base = base_currency.strip().upper()
    target = target_currency.strip().upper()

    try:
        url = f"https://open.er-api.com/v6/latest/{base}"
        resp = requests.get(url, timeout=10)
        data = resp.json()

        if data.get("result") != "success":
            return f"Impossible de récupérer les taux pour la devise de base '{base}'."

        rates = data.get("rates", {})
        if target not in rates:
            return f"La devise cible '{target}' n'est pas reconnue."

        rate = rates[target]
        last_update = data.get("time_last_update_utc", "N/A")
        return (
            f"Taux de change actuel : 1 {base} = {rate:.4f} {target} "
            f"(Dernière mise à jour : {last_update})."
        )
    except Exception as e:
        return f"Erreur lors de l'appel à l'API de taux de change : {e}"


# Outil 2 - données & volatilité crypto en live
def get_crypto_metrics(crypto_query: str) -> str:
    """
    Get real-time price, market cap, multi-horizon price changes, and beta volatility
    for a cryptocurrency.

    Args:
        crypto_query: Cryptocurrency symbol or name, e.g., "BTC", "Bitcoin", "ETH", "Solana".

    Returns:
        Detailed market metrics in USD including price, 24h/7d/30d variations, and beta value.
    """
    query = crypto_query.strip()
    if not query:
        return "Nom ou symbole de cryptomonnaie vide."

    try:
        # 1) Résolution automatique du symbole/nom vers l'ID CoinPaprika (ex: BTC -> btc-bitcoin)
        search_url = "https://api.coinpaprika.com/v1/search"
        search_resp = requests.get(
            search_url,
            params={"q": query, "c": "currencies", "limit": 1},
            timeout=10,
        ).json()

        currencies = search_resp.get("currencies") or []
        if not currencies:
            return f"Aucune cryptomonnaie trouvée pour '{query}'."

        coin_id = currencies[0]["id"]

        # 2) Récupération des données de marché et du coefficient Beta
        ticker_url = f"https://api.coinpaprika.com/v1/tickers/{coin_id}"
        data = requests.get(ticker_url, timeout=10).json()

        name = data.get("name", query)
        symbol = data.get("symbol", "")
        rank = data.get("rank", "N/A")
        beta = data.get("beta_value")
        usd = data.get("quotes", {}).get("USD", {})

        price = usd.get("price", 0)
        vol_24h = usd.get("volume_24h", 0)
        mcap = usd.get("market_cap", 0)
        chg_24h = usd.get("percent_change_24h", 0)
        chg_7d = usd.get("percent_change_7d", 0)
        chg_30d = usd.get("percent_change_30d", 0)

        beta_str = f"{beta:.3f}" if isinstance(beta, (int, float)) else "N/A"

        return (
            f"Cryptomonnaie : {name} ({symbol}) | Rang : #{rank}\n"
            f"- Prix actuel : ${price:,.4f} USD\n"
            f"- Variations : {chg_24h:+.2f}% (24h) | {chg_7d:+.2f}% (7j) | {chg_30d:+.2f}% (30j)\n"
            f"- Volume 24h : ${vol_24h:,.0f} | Capitalisation : ${mcap:,.0f}\n"
            f"- Coefficient Beta (sensibilité au marché) : {beta_str}"
        )
    except Exception as e:
        return f"Erreur lors de la récupération des données crypto : {e}"


# Outil 3 - recherche de revues et d'articles scientifiques (arXiv)
def search_scientific_papers(topic: str, max_results: int = 3) -> str:
    """
    Search peer-reviewed preprints and scientific papers on arXiv regarding quantitative finance,
    exchange rate forecasting, cryptocurrency price probability, or econometric models.

    Args:
        topic: Search keywords in English for best academic coverage, e.g.,
               "cryptocurrency price forecasting probability" or "exchange rate volatility prediction".
        max_results: Number of papers to retrieve (default 3, max 5).

    Returns:
        Formatted list of scientific papers with title, authors, year, URL, and abstract summary.
    """
    if not topic.strip():
        return "Sujet de recherche scientifique vide."

    limit = min(max(1, int(max_results)), 5)
    encoded_query = urllib.parse.quote(f"all:{topic}")
    url = (
        f"http://export.arxiv.org/api/query?"
        f"search_query={encoded_query}&start=0&max_results={limit}&sortBy=relevance"
    )

    try:
        resp = requests.get(url, timeout=12)
        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)

        if not entries:
            return f"Aucun article scientifique trouvé sur arXiv pour '{topic}'."

        papers = []
        for idx, entry in enumerate(entries, 1):
            title = (
                entry.find("atom:title", ns)
                .text.strip()
                .replace("\n", " ")
            )
            summary = (
                entry.find("atom:summary", ns)
                .text.strip()
                .replace("\n", " ")
            )
            published = entry.find("atom:published", ns).text[:10]
            link = entry.find("atom:id", ns).text.strip()

            authors = [
                a.find("atom:name", ns).text
                for a in entry.findall("atom:author", ns)
            ]
            authors_str = ", ".join(authors[:3]) + (
                " et al." if len(authors) > 3 else ""
            )

            # On tronque l'abstract à 450 caractères pour ne pas saturer la fenêtre de contexte du LLM
            short_abstract = (
                summary[:450] + "..." if len(summary) > 450 else summary
            )

            papers.append(
                f"[{idx}] {title} ({published})\n"
                f"    Auteurs : {authors_str}\n"
                f"    Lien : {link}\n"
                f"    Résumé méthodologique : {short_abstract}"
            )

        return "\n\n".join(papers)
    except Exception as e:
        return f"Erreur lors de l'interrogation d'arXiv : {e}"


AVAILABLE_FUNCTIONS = {
    "get_exchange_rate": get_exchange_rate,
    "get_crypto_metrics": get_crypto_metrics,
    "search_scientific_papers": search_scientific_papers,
}

# Streamlit interface
st.set_page_config(
    page_title="I am your QuantResearch agent, ask me anything about numbers !", page_icon="📊", layout="centered"
)

# Streamlit interface
st.set_page_config(
    page_title="I am your QuantResearch agent, ask me anything about numbers !", page_icon="📊", layout="centered"
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,600;0,700;1,400&display=swap');

    html, body, .stApp, p, li, h1, h2, h3, h4, input, textarea, button, label,
    [data-testid="stHeading"] *, [data-testid="stHeadingWithActionElements"] * {
        font-family: 'EB Garamond', Georgia, serif !important;
    }

    p, li, input, textarea, button, label {
        font-size: 1.08rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("I am your QuantResearch agent, ask me anything about numbers !")
st.caption(
    f"Modèle local : `{MODEL_NAME}` via Ollama · Services : Forex, Crypto & Littérature arXiv"
)

SYSTEM_PROMPT = (
    "You are a rigorous quantitative finance and econometrics research assistant.\n"
    "You have access to three real-time tools:\n"
    "1. `get_exchange_rate(base_currency, target_currency)`: for live fiat exchange rates.\n"
    "2. `get_crypto_metrics(crypto_query)`: for live crypto prices, multi-day returns, and beta volatility.\n"
    "3. `search_scientific_papers(topic, max_results)`: to retrieve academic papers from arXiv on price forecasting, "
    "volatility modeling, and directional probabilities.\n\n"
    "Rules:\n"
    "- Always use tools when asked about current prices, exchange rates, or scientific studies.\n"
    "- When calling `search_scientific_papers`, translate the user's scientific query into precise English keywords "
    "(e.g., 'Bitcoin price directional probability machine learning' or 'EUR CHF exchange rate forecasting').\n"
    "- Maintain a scientific, objective tone: distinguish empirical market data from probabilistic findings in academic papers, "
    "cite the retrieved papers (title, year, link), and remind the user that financial markets exhibit stochastic uncertainty."
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "assistant",
            "content": (
                "Bonjour ! Je suis votre assistant d'analyse quantitative. "
                "Je peux consulter en direct les **taux de change**, les **métriques des cryptomonnaies** "
                "et croiser ces données avec des **articles scientifiques (arXiv)** sur les modèles de prévision et probabilités de marché."
            ),
        },
    ]

# Sidebar (left)
with st.sidebar:
    st.header("Paramètres du modèle")
    temperature = st.slider(
        "Température (0 = très factuel)", 0.0, 1.0, 0.2, 0.1
    )
    max_tokens = st.slider("Max tokens", 256, 2048, 768, 64)

    st.markdown("---")
    st.markdown("**Outils connectés :**")
    st.markdown("`ExchangeRate - API` (devises) 💱")
    st.markdown("`CoinPaprika API` (crypto & beta) 🪙")
    st.markdown("`arXiv API` (articles scientifiques) 📚")

    st.markdown("---")
    if st.button("Réinitialiser la conversation"):
        st.session_state.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "assistant",
                "content": "Nouvelle session démarrée. Quelle analyse souhaitez-vous effectuer ?",
            },
        ]
        st.rerun()

# Historique
for msg in st.session_state.messages:
    if msg["role"] in ("system", "tool"):
        continue
    # Ne pas afficher les messages assistants vides qui servent uniquement au tool_call
    if msg["role"] == "assistant" and not msg.get("content"):
        continue
    with st.chat_message("assistant" if msg["role"] == "assistant" else "user"):
        st.markdown(msg["content"])


# Boucle argentique
def call_model_with_tools(messages):
    """
    1. Envoie le contexte et la définition des outils au LLM.
    2. Si le LLM décide d'appeler un ou plusieurs outils, exécute les fonctions Python.
    3. Renvoie les observations au LLM pour la synthèse finale.
    """
    response = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        tools=[get_exchange_rate, get_crypto_metrics, search_scientific_papers],
        options={
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    )

    assistant_message = {
        "role": "assistant",
        "content": response.message.content or "",
    }
    if response.message.tool_calls:
        assistant_message["tool_calls"] = response.message.tool_calls
    messages.append(assistant_message)

    tool_calls = response.message.tool_calls or []
    executed_logs = []

    if tool_calls:
        for tool in tool_calls:
            func_name = tool.function.name
            args = tool.function.arguments or {}
            func = AVAILABLE_FUNCTIONS.get(func_name)

            if func is None:
                tool_output = f"Outil '{func_name}' non implémenté."
            else:
                try:
                    tool_output = func(**args)
                except Exception as e:
                    tool_output = (
                        f"Erreur lors de l'exécution de '{func_name}' : {e}"
                    )

            executed_logs.append({
                "tool": func_name,
                "args": args,
                "output": tool_output,
            })

            messages.append({
                "role": "tool",
                "name": func_name,
                "content": tool_output,
            })

        # Deuxième appel au modèle avec les données fraîches des outils
        final_resp = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        )
        final_text = final_resp.message.content
        messages.append({"role": "assistant", "content": final_text})
        return final_text, executed_logs

    return response.message.content, executed_logs


# Entrée de l'utilisateur
user_input = st.chat_input(
    "Ex: Quel est le prix du Bitcoin et que disent les études sur la probabilité de hausse ?"
)

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Analyse des marchés et de la littérature en cours..."):
            try:
                answer, logs = call_model_with_tools(st.session_state.messages)

                # Affichage transparent des outils appelés (idéal pour la démo CW2)
                if logs:
                    with st.expander(
                        f"🛠️ Outils sollicités par l'agent ({len(logs)})",
                        expanded=True,
                    ):
                        for log in logs:
                            st.markdown(
                                f"**Fonction :** `{log['tool']}` · **Arguments :** `{log['args']}`"
                            )
                            st.code(log["output"], language="text")

                st.markdown(answer)
            except Exception as e:
                st.error(f"⚠️ Attention - Erreur dans le pipeline agentique : `{e}`")