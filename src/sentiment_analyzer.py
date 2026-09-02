from src.config import setup_environment
from nltk.sentiment import SentimentIntensityAnalyzer

setup_environment()

analyzer = SentimentIntensityAnalyzer()  # Diccionario de palabras con polaridad (positivas/negativas)

def get_compound(text: str):
    if not isinstance(text,
                      str) or text.strip() == "":  # Comprueba que el texto pasado por parámetro no es un tipo text
        return 0.0

    return analyzer.polarity_scores(text)["compound"]


def classify_sentiment(compound: float) -> int:
    if compound >= 0.05:
        return 1  # Positivo
    elif compound <= -0.05:
        return 0  # Negativo
    else:
        return -1  # Neutral
