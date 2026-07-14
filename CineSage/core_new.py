import os
from typing import List, Optional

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
        "Reply only with valid JSON that matches the schema instructions."
        "\n\n{format_instructions}\n\nParagraph:\n{paragraph}"
    ),
    input_variables=["paragraph", "format_instructions"],
)


def load_environment() -> None:
    load_dotenv()


def create_model() -> ChatMistralAI:
    return ChatMistralAI(model="mistral-small-2506", temperature=0)


def get_movie_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=Movie)


def read_paragraph() -> str:
    print("Enter the movie paragraph. Press Enter twice to finish.")
    lines: List[str] = []

    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line and lines:
            break
        if line:
            lines.append(line)

    return "\n".join(lines).strip()


def run_prompt(paragraph: str) -> Movie:
    parser = get_movie_parser()
    prompt_text = MOVIE_PROMPT.format(
        paragraph=paragraph,
        format_instructions=parser.get_format_instructions(),
    )
    model = create_model()
    response = model.invoke(prompt_text)
    return parser.parse(response.content)


def format_movie_output(movie: Movie) -> str:
    genre_text = ", ".join(movie.genre) if movie.genre else "N/A"
    cast_text = ", ".join(movie.cast) if movie.cast else "N/A"

    return (
        f"Movie Name: {movie.title}\n"
        f"Director: {movie.director or 'N/A'}\n"
        f"Genre: {genre_text}\n"
        f"Release Year: {movie.release_year or 'N/A'}\n"
        f"Rating: {movie.rating or 'N/A'}\n"
        f"Cast: {cast_text}\n"
        f"Plot Summary: {movie.plot_summary}\n"
        f"Notable Details: {movie.notable_details or 'N/A'}\n"
        f"Quick Summary: {movie.quick_summary}"
    )


def main() -> None:
    load_environment()

    if not os.getenv("MISTRAL_API_KEY"):
        raise RuntimeError(
            "MISTRAL_API_KEY is not set in the environment. Add it to your .env file."
        )

    paragraph = read_paragraph()
    if not paragraph:
        raise ValueError("No paragraph was provided.")

    movie = run_prompt(paragraph)
    print("\n=== Extracted Movie Details ===\n")
    print(format_movie_output(movie))


if __name__ == "__main__":
    main()
