import os
from typing import List, Optional

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel


class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[str]
    plot_summary: str
    notable_details: Optional[str]
    quick_summary: str


MOVIE_PROMPT = PromptTemplate(
    template=(
        "You are a movie information assistant. Extract the requested movie details from the paragraph below. "
        "Reply only with valid JSON that matches the schema instructions and do not add any extra commentary."
        "\n\n{format_instructions}\n\nParagraph:\n{paragraph}"
    ),
    input_variables=["paragraph", "format_instructions"],
)


DEFAULT_PARAGRAPH = (
    "3 idiots is a 2009 Indian coming-of-age comedy–drama directed by Rajkumar Hirani. "
    "The film stars Aamir Khan, R. Madhavan, Sharman Joshi, Kareena Kapoor, and Boman Irani. "
    "Set in an engineering college, the story explores themes of friendship, academic pressure, "
    "and following one's passion rather than societal expectations. The movie became one of the "
    "highest-grossing Indian films of its time and received immense praise for its humor and emotional depth. "
    "It has a rating of 8.4 on IMDb and remains a cultural favorite across generations."
)


@st.cache_resource
def create_model() -> ChatMistralAI:
    return ChatMistralAI(model="mistral-small-2506", temperature=0)


def get_movie_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=Movie)


def run_extraction(paragraph: str) -> Movie:
    parser = get_movie_parser()
    prompt_text = MOVIE_PROMPT.format(
        paragraph=paragraph,
        format_instructions=parser.get_format_instructions(),
    )
    model = create_model()
    response = model.invoke(prompt_text)
    return parser.parse(response.content)


def format_movie_fields(movie: Movie) -> str:
    genre_text = ", ".join(movie.genre) if movie.genre else "N/A"
    cast_text = ", ".join(movie.cast) if movie.cast else "N/A"

    return (
        f"**Movie Name:** {movie.title}\n\n"
        f"**Director:** {movie.director or 'N/A'}\n\n"
        f"**Genre:** {genre_text}\n\n"
        f"**Release Year:** {movie.release_year or 'N/A'}\n\n"
        f"**Rating:** {movie.rating or 'N/A'}\n\n"
        f"**Cast:** {cast_text}\n\n"
        f"**Plot Summary:** {movie.plot_summary}\n\n"
        f"**Notable Details:** {movie.notable_details or 'N/A'}\n\n"
        f"**Quick Summary:** {movie.quick_summary}"
    )


def main() -> None:
    load_dotenv()

    st.set_page_config(
        page_title="CineSage Movie Extractor",
        page_icon="🎬",
        layout="wide",
    )

    st.sidebar.title("CineSage Movie UI")
    st.sidebar.write("Paste a movie paragraph and extract structured movie information.")
    st.sidebar.caption("Built with Streamlit, LangChain, and Mistral AI")

    st.title("🎬 Movie Paragraph Extractor")
    st.write(
        "Use the paragraph box below to extract movie name, director, cast, genre, release year, rating, "
        "plot summary, and notable details." 
    )

    if not os.getenv("MISTRAL_API_KEY"):
        st.error("Please add MISTRAL_API_KEY to your .env file before using this app.")
        st.stop()

    if "movie_output" not in st.session_state:
        st.session_state.movie_output = None
        st.session_state.raw_json = None

    paragraph = st.text_area(
        "Movie paragraph",
        value=DEFAULT_PARAGRAPH,
        height=240,
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("Extract Movie Details"):
            if not paragraph.strip():
                st.warning("Please enter a movie paragraph before extracting.")
            else:
                with st.spinner("Extracting movie details..."):
                    try:
                        movie = run_extraction(paragraph.strip())
                        st.session_state.movie_output = movie
                        st.session_state.raw_json = movie.dict()
                    except Exception as exc:
                        st.error(f"Extraction failed: {exc}")
                        st.session_state.movie_output = None
                        st.session_state.raw_json = None

    with col2:
        st.markdown("### Example Paragraph")
        st.info(DEFAULT_PARAGRAPH)
        if st.button("Use Example Paragraph"):
            st.experimental_set_query_params(example="true")

    if st.session_state.movie_output:
        st.markdown("### Extracted Movie Details")
        st.markdown(format_movie_fields(st.session_state.movie_output))

        st.markdown("### JSON Output")
        st.json(st.session_state.raw_json)
    else:
        st.info("Click the button to extract movie details from the paragraph above.")


if __name__ == "__main__":
    main()
