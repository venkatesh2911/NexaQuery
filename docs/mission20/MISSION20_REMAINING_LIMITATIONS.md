# Mission 20 — Remaining Limitations

1. **Lightweight models vs foundation LLMs:** Pure-Python TF-IDF classifiers and extractive templates are not equivalent to a general-purpose generative LLM.
2. **Domain Classifier generalization (`0.3333` on unseen jargon):** The 12-domain v2 training split is still synthetic/template-based and needs curated real-world technical corpora to raise unseen-concept recall.
3. **Intent Classifier (`0.6587` raw NB on 208 unseen paraphrases):** Deterministic guardrails and hybrid structural cues supplement the NB model at runtime; adding diverse non-template human paraphrases will further improve raw ML generalization.
4. **Live Chrome browser UAT:** Chrome DevTools MCP (`DevToolsActivePort`) was unavailable earlier; UI verification was performed via Streamlit `AppTest` and local HTTP health checks.
5. **Cloud Deployment:** Mission 19 & 20 changes remain uncommitted locally awaiting approval before pushing to `origin/team/core-integration`.
