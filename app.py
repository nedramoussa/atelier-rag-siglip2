"""Interface Streamlit pour rechercher un produit à partir d'une photo.

Utilisation : uv run streamlit run app.py
"""

import tempfile

import streamlit as st
from PIL import Image

from rag import rechercher, repondre  # R : SigLIP2 + Chroma | A + G : Gemini

st.set_page_config(
    page_title="Recherche dans le catalogue",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Ce produit est-il dans le catalogue ?")

photo = st.file_uploader(
    "Photo du produit",
    type=["jpg", "jpeg", "png", "webp"],
)

question = st.text_input(
    "Question (facultatif)",
    placeholder="Ex. : Est-ce que c'est en promotion ?",
)

if photo and st.button("Rechercher", type="primary"):
    # Streamlit donne un fichier en mémoire : on l'enregistre sur le disque.
    image = Image.open(photo).convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        image.save(f, "PNG")
        chemin = f.name

    with st.spinner("Recherche dans le catalogue (SigLIP2 + Chroma)..."):
        recherche = rechercher(chemin)

    verdict, resultats = recherche
    m = resultats[0]

    if verdict.startswith("OUI"):
        st.success(f"{verdict} (score {m['score']:.3f})", icon="✅")
    elif verdict.startswith("PROCHE"):
        st.warning(f"{verdict} (score {m['score']:.3f})", icon="⚠️")
    else:
        st.error(f"{verdict} (score {m['score']:.3f})", icon="❌")

    gauche, droite = st.columns(2)
    gauche.image(image, caption="Votre photo", width=200)
    droite.image(
        m["image"],
        caption=f"Catalogue, page {m['page']}",
        width=300,
    )

    st.subheader(m["produit"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Références", m["references"] or "aucune")
    c2.metric("Page", m["page"])
    c3.metric("Similarité", f"{m['score']:.0%}")

    with st.expander("Fiche du catalogue"):
        st.write(m["fiche"])

    if not verdict.startswith("NON"):
        st.subheader("Réponse de l'assistant")

        with st.spinner("Gemini décrit le produit..."):
            reponse = repondre(chemin, question, recherche)

        if isinstance(reponse, list):
            reponse = "".join(
                bloc["text"]
                for bloc in reponse
                if isinstance(bloc, dict) and bloc.get("type") == "text"
            )

        with st.container(border=True):
            st.markdown(reponse)

    if len(resultats) > 1:
        with st.expander("Autres candidats"):
            colonnes = st.columns(len(resultats) - 1)
            for col, r in zip(colonnes, resultats[1:]):
                col.image(r["image"], width=150)
                col.caption(
                    f"Page {r['page']} · {r['references'] or '-'} · "
                    f"score {r['score']:.3f}"
                )
                