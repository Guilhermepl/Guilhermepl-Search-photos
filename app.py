from __future__ import annotations

from pathlib import Path

import streamlit as st

from agents.environment import ImageSearchEnvironment
from agents.feedback_agent import FeedbackAgent
from agents.indexing_agent import IndexingAgent
from agents.search_agent import SearchAgent
from embeddings import AVAILABLE_MODELS, MODEL_KEYS, MODEL_KEY_EN
from vector_store import reset_all_collections, get_collection

BASE_DIR = Path(__file__).parent
IMAGES_DIR = BASE_DIR / "data" / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

env = ImageSearchEnvironment(default_model_key=MODEL_KEY_EN)
feedback_agent = FeedbackAgent(env)
search_agent = SearchAgent(env, feedback_agent)

st.set_page_config(
    page_title="Google Photos Local",
    layout="wide",
)

st.title("📸 Google Photos Local – Busca Semântica de Imagens")

tab_index, tab_search = st.tabs(["🔁 Indexar imagens", "🔍 Buscar imagens"])

with tab_index:
    st.subheader("1. Envie suas fotos para indexação")

    uploaded_files = st.file_uploader(
        "Envie imagens (JPG/PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

    col_btns = st.columns(2)

    with col_btns[0]:
        if st.button("🧹 Limpar índices", type="secondary"):
            reset_all_collections(MODEL_KEYS)
            st.success(
                "Índices vetoriais limpos. "
                "Reindexe as imagens para usar a busca novamente."
            )

    with col_btns[1]:
        if st.button("Indexar imagens", type="primary"):
            if not uploaded_files:
                st.warning("Nenhuma imagem enviada.")
            else:
                indexing_agent = IndexingAgent(IMAGES_DIR, MODEL_KEYS)
                indexed = 0
                errors: list[str] = []

                with st.spinner("Indexando imagens..."):
                    for file in uploaded_files:
                        try:
                            indexing_agent.index_image_file(
                                file_name=file.name,
                                file_bytes=file.getbuffer(),
                            )
                            indexed += 1
                        except Exception as e:
                            errors.append(f"{file.name}: {e}")

                st.success(f"{indexed} imagem(ns) indexada(s) com sucesso.")

                if errors:
                    st.warning(
                        "Algumas imagens não foram indexadas:\n"
                        + "\n".join(f"- {msg}" for msg in errors)
                    )

                st.markdown("##### Tamanho atual dos índices por modelo:")
                for mk in MODEL_KEYS:
                    col = get_collection(mk)
                    count = col.count()
                    st.write(f"- {AVAILABLE_MODELS[mk]} (`{mk}`): **{count}** imagens no índice.")

with tab_search:
    st.subheader("2. Busque por descrição em linguagem natural")

    selected_model_for_search = st.selectbox(
        "Modelo de embeddings para esta busca:",
        options=MODEL_KEYS,
        index=MODEL_KEYS.index(MODEL_KEY_EN),
        format_func=lambda k: AVAILABLE_MODELS[k],
    )

    query = st.text_input(
        "Digite aqui (ex.: 'criança sorrindo na praia', "
        "'a sad cat on a sofa', 'prato de comida caseira')",
        "",
    )

    n_results = st.slider(
        "Quantidade de resultados a exibir",
        min_value=1,
        max_value=12,
        value=6,
    )

    if "last_results" not in st.session_state:
        st.session_state["last_results"] = None

    buscar = st.button("Buscar", type="primary")

    if buscar and not query.strip():
        st.warning("Digite uma descrição antes de buscar.")

    if buscar and query.strip():
        with st.spinner("Buscando imagens semelhantes..."):
            results = search_agent.search(
                query.strip(),
                n_results=n_results,
                model_key=selected_model_for_search,
            )
        st.session_state["last_results"] = (
            query.strip(),
            selected_model_for_search,
            results,
        )

    if st.session_state["last_results"]:
        last_query, last_model_key, results = st.session_state["last_results"]
        if not results:
            st.info(
                "Nenhuma imagem indexada ainda ou nenhum resultado encontrado "
                f"para o modelo {AVAILABLE_MODELS[last_model_key]}."
            )
        else:
            st.markdown(
                f"#### Resultados (modelo: {AVAILABLE_MODELS[last_model_key]})"
            )
            cols = st.columns(3)

            for idx, r in enumerate(results):
                col = cols[idx % 3]
                with col:
                    img_path = r.metadata["path"]
                    original_name = r.metadata.get("original_name", "imagem")
                    category = r.metadata.get("category", "sem categoria")

                    st.image(
                        img_path,
                        caption=(
                            f"{original_name}\n"
                            f"cat: {category} | model: {r.model_key}\n"
                            f"U={r.utility:.2f} "
                            f"(base={r.base_score:.2f}, "
                            f"fb={r.feedback_boost:.2f}, "
                            f"catb={r.category_boost:.2f})"
                        ),
                        use_column_width=True,
                    )

                    if st.button(
                        f"👍 Relevante (#{idx+1})",
                        key=f"fb_{idx}_{img_path}",
                    ):
                        feedback_agent.perceive_feedback(
                            query=last_query,
                            image_id=r.image_id,
                            base_score=r.base_score,
                        )
                        st.success("Feedback registrado para este resultado.")
