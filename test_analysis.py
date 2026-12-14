from analysis import extract_features


RANDOM_WORD_LIST = """Apple river quantum pencil mountain zebra laptop sunshine oxygen triangle
coffee galaxy window elephant keyboard thunder bicycle ocean plastic mirror tiger notebook
cloud diamond forest pizza rocket candle umbrella chocolate satellite garden whisper orange
engine butterfly keyboard volcano silver turtle mathematics balloon railway computer flower
dinosaur rainbow bottle adventure."""


MEANINGFUL_TEXT = """Artificial intelligence helps students communicate ideas clearly.
Strong writing combines accurate grammar with coherent structure and relevant vocabulary."""


def test_random_word_list_is_not_assessed_as_high_quality():
    result = extract_features(RANDOM_WORD_LIST)
    assert result["semantic_score"] < 0.20
    assert result["coherence_score"] < 0.20
    assert result["vocabulary_score"] < 0.30
    assert result["overall_score"] < 45
    assert result["quality_level"] == "Needs Improvement"
    assert result["gmm"]["label"] == "Needs Improvement"
    assert 0.0 <= result["gmm"]["assignment_probability"] <= 1.0


def test_meaningful_text_is_distinguished_from_random_words():
    result = extract_features(MEANINGFUL_TEXT)
    random_result = extract_features(RANDOM_WORD_LIST)
    assert result["overall_score"] > random_result["overall_score"]
    assert result["semantic_score"] > random_result["semantic_score"]
    assert result["coherence_score"] > random_result["coherence_score"]
    assert result["gmm"]["label"] == result["quality_level"]
