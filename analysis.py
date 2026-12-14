from __future__ import annotations

import re
from typing import Iterable
from functools import lru_cache
import hashlib

import numpy as np
import textstat
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


@staticmethod
def _noop():
    return None


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    try:
        import nltk
        nltk.download("punkt_tab", quiet=True)
        from nltk.tokenize import sent_tokenize
        return [s.strip() for s in sent_tokenize(text) if s.strip()]
    except Exception:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def split_words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())


@lru_cache(maxsize=8)
def get_sbert_model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        return None


@lru_cache(maxsize=128)
def encode_text(text: str) -> tuple:
    model = get_sbert_model()
    if model is None:
        return ()
    try:
        from numpy import array
        return tuple(array(model.encode([text], normalize_embeddings=True)[0]).tolist())
    except Exception:
        return ()


def cosine_to_100(score: float) -> float:
    return max(0.0, min(1.0, (float(score) + 1.0) / 2.0))


def readability_score(flesch: float) -> float:
    # Flesch Reading Ease is useful, but text becomes less readable outside 0-100.
    return max(0.0, min(1.0, (flesch + 0.0) / 100.0))


def improve_readability_norm(flesch: float, words: list[str], sentences: list[str]) -> float:
    formula_score = readability_score(flesch)
    if not words or not sentences:
        return 0.0
    avg_sentence = len(words) / len(sentences)
    avg_word = sum(len(word) for word in words) / len(words)

    sentence_score = 1.0
    if avg_sentence > 28:
        sentence_score = max(0.25, 1.0 - (avg_sentence - 28) / 35)
    elif avg_sentence < 6:
        sentence_score = 0.75

    word_score = 1.0
    if avg_word > 7:
        word_score = max(0.35, 1.0 - (avg_word - 7) / 8)
    elif avg_word < 3.5:
        word_score = 0.70

    structural_score = sentence_score * 0.65 + word_score * 0.35
    if len(words) < 20:
        return 0.35 * formula_score + 0.65 * structural_score
    return 0.55 * formula_score + 0.45 * structural_score


def estimate_semantic_content(words: list[str], sentences: list[str]) -> dict:
    common_words = {
        "a","an","and","are","as","at","be","been","but","by","can","could","did","do","does",
        "for","from","had","has","have","he","her","him","his","if","in","into","is","it","its",
        "may","might","more","most","must","not","of","on","or","our","should","so","than","that",
        "the","their","them","then","there","these","they","this","to","up","use","used","was",
        "we","were","what","when","which","who","will","with","would","you","your","because","also",
        "after","before","about","through","while","both","between","without","writing","text","textual",
        "system","information","study","research","analysis","process","result","quality","model","data",
        "student","learning","education","problem","solution","different","important","clear","sentence",
        "language","meaning","readable","grammar","semantic","coherence","vocabulary","research","project"
    }
    if not words:
        return {"meaningfulness": 0.0, "common_ratio": 0.0, "stopword_ratio": 0.0, "nonsense_probability": 1.0}

    common = sum(word in common_words for word in words)
    common_ratio = common / len(words)
    stopwords = sum(word in common_words for word in words)
    stopword_ratio = stopwords / len(words)
    unique_ratio = len(set(words)) / len(words)

    repeated_ratio = sum(words.count(word) / len(words) for word in set(words) if words.count(word) >= 4)
    vowel_ratio = sum(
        sum(ch in "aeiou" for ch in word) / max(len(word), 1)
        for word in words
    ) / len(words)

    meaningful = (
        0.55 * common_ratio
        + 0.20 * stopword_ratio
        + 0.15 * min(unique_ratio, 0.75) / 0.75
        + 0.10 * min(vowel_ratio, 0.55) / 0.55
    )
    meaningful -= min(repeated_ratio, 0.35) * 0.20
    meaningful = max(0.0, min(1.0, meaningful))

    # A single isolated sentence with no function words is likely a word list.
    if len(sentences) <= 1:
        meaningful *= (0.45 + 0.55 * min(stopword_ratio * 4.0, 1.0))
    elif len(sentences) >= 2 and stopword_ratio >= 0.20:
        meaningful = min(1.0, meaningful + 0.18)

    nonsense_probability = 1.0 - meaningful
    unique_ratio = len(set(words)) / len(words)
    has_sentence_structure = stopword_ratio >= 0.12 or len(sentences) >= 2
    if unique_ratio >= 0.85 and stopword_ratio < 0.10 and len(words) >= 18:
        # Random, highly diverse nouns/objects usually form a word list, not prose.
        meaningful = min(meaningful, 0.12)
        nonsense_probability = max(nonsense_probability, 0.88)
    return {
        "meaningfulness": round(meaningful, 4),
        "common_ratio": round(common_ratio, 4),
        "stopword_ratio": round(stopword_ratio, 4),
        "nonsense_probability": round(nonsense_probability, 4),
    }


def extract_features(text: str, reference: str | None = None) -> dict:
    sentences = split_sentences(text)
    words = split_words(text)
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    content_profile = estimate_semantic_content(words, sentences)

    unique_words = set(words)
    ttr = len(unique_words) / max(len(words), 1)
    avg_sentence = len(words) / max(len(sentences), 1)
    avg_word = sum(len(w) for w in words) / max(len(words), 1)

    readability = float(textstat.flesch_reading_ease(text)) if words else 0.0
    grade = float(textstat.flesch_kincaid_grade(text)) if words else 0.0
    difficult = []
    seen = set()
    for word in words:
        if len(word) >= 10 and word not in seen:
            seen.add(word)
            difficult.append(word)

    reference_score = None
    semantic_method = "Coherence"
    sentence_similarity = []
    embeddings = None
    model = get_sbert_model()
    try:
        if model is None:
            raise RuntimeError("SBERT unavailable")
        embeddings = model.encode(sentences or [text], normalize_embeddings=True)
        if reference:
            ref_embeddings = model.encode(split_sentences(reference) or [reference], normalize_embeddings=True)
            matrix = cosine_similarity(embeddings, ref_embeddings)
            reference_score = float(np.mean(np.max(matrix, axis=1)))
            semantic_method = "SBERT vs reference"
            for i, sentence in enumerate(sentences):
                sentence_similarity.append({
                    "sentence": sentence,
                    "score": float(np.max(matrix[i])) if i < len(matrix) else 0.0,
                })
        else:
            semantic_method = "SBERT coherence"
            if len(embeddings) > 1:
                matrix = cosine_similarity(embeddings[:-1], embeddings[1:])
                for i, sentence in enumerate(sentences[:-1]):
                    sentence_similarity.append({
                        "sentence": sentence,
                        "score": float(matrix[i][i]),
                    })
    except Exception:
        corpus = sentences or [text]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(corpus)
        if reference:
            ref_matrix = vectorizer.transform(split_sentences(reference) or [reference])
            sim = cosine_similarity(matrix, ref_matrix)
            reference_score = float(np.mean(np.max(sim, axis=1)))
            semantic_method = "TF-IDF vs reference"
            sentence_similarity = [
                {"sentence": s, "score": float(np.max(sim[i]))}
                for i, s in enumerate(corpus)
            ]
        else:
            sim = cosine_similarity(matrix)
            semantic_method = "TF-IDF coherence"
            vals = [float(sim[i][i + 1]) for i in range(len(corpus) - 1)]
            sentence_similarity = [
                {"sentence": corpus[i], "score": vals[i] if i < len(vals) else 1.0}
                for i in range(len(corpus))
            ]

    coherence = (
        float(np.mean([item["score"] for item in sentence_similarity]))
        if sentence_similarity else 0.65
    )
    coherence = max(0.0, min(1.0, coherence))
    semantic_text_quality = content_profile["meaningfulness"]
    nonsense_probability = content_profile["nonsense_probability"]
    if len(sentences) == 1:
        coherence = min(coherence, 0.58)
    repetitive = 1.0 - ttr
    vocabulary = min(1.0, (ttr * 0.72) + (min(len(unique_words), 120) / 120.0 * 0.28))
    vocabulary *= (0.55 + 0.45 * semantic_text_quality)

    grammar = check_grammar(text)
    readability_norm = improve_readability_norm(readability, words, sentences)
    if reference:
        reference_similarity = max(0.0, min(1.0, reference_score))
        semantic_score = reference_similarity * (0.55 + 0.45 * semantic_text_quality)
    else:
        semantic_score = max(0.0, min(1.0, 0.42 * coherence + 0.58 * semantic_text_quality))
    if nonsense_probability >= 0.88:
        semantic_score = min(semantic_score, 0.12)
    expected_error_units = max(1.0, len(words) / 20.0)
    grammar_score = max(0.0, 1.0 - (grammar["error_count"] / expected_error_units))
    coherence_score = max(0.0, min(1.0, coherence))
    if len(sentences) >= 2:
        coherence_score = max(0.0, min(1.0,
            0.45 * coherence_score + 0.55 * semantic_text_quality
        ))
    else:
        coherence_score = coherence_score * (0.45 + 0.55 * semantic_text_quality)
    vocabulary_score = max(0.0, min(1.0, vocabulary))
    if nonsense_probability >= 0.88:
        coherence_score = min(coherence_score, 0.12)
        vocabulary_score = min(vocabulary_score, 0.25)

    overall = 100 * (
        0.25 * semantic_score
        + 0.20 * readability_norm
        + 0.25 * grammar_score
        + 0.15 * coherence_score
        + 0.15 * vocabulary_score
    )

    key_terms = []
    missing_concepts = []
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12)
        vectorizer.fit([text] + ([reference] if reference else []))
        scores = vectorizer.transform([text]).toarray()[0]
        terms = vectorizer.get_feature_names_out()
        key_terms = [
            terms[i] for i in np.argsort(scores)[::-1]
            if scores[i] > 0
        ][0:12]
        if reference:
            ref_scores = vectorizer.transform([reference]).toarray()[0]
            source_terms = set(key_terms)
            missing_concepts = [
                terms[i] for i in np.argsort(ref_scores)[::-1]
                if ref_scores[i] > 0 and terms[i] not in source_terms
            ][0:10]
    except Exception:
        key_terms = list(dict.fromkeys(words))[:12]

    repeated_phrases = []
    lowered = re.sub(r"[^\w\s]", " ", text.lower())
    phrase_words = lowered.split()
    for size in (3, 4):
        counts = {}
        for i in range(len(phrase_words) - size + 1):
            phrase = " ".join(phrase_words[i:i + size])
            counts[phrase] = counts.get(phrase, 0) + 1
        repeated_phrases.extend(
            phrase for phrase, count in counts.items()
            if count >= 2
        )
    repeated_phrases = repeated_phrases[:10]

    gmm_result = classify_gmm(
        semantic_score,
        readability_norm,
        grammar_score,
        coherence_score,
        vocabulary_score,
    )
    quality_level = gmm_result["label"]
    if nonsense_probability >= 0.72:
        quality_level = "Needs Improvement"
    elif semantic_score < 0.35 and coherence_score < 0.35:
        quality_level = "Needs Improvement"

    issue_sentences = identify_issue_sentences(
        sentences,
        sentence_similarity,
        grammar["matches"],
    )
    if nonsense_probability >= 0.72:
        for i, sentence in enumerate(sentences):
            found = next((item for item in issue_sentences if item["index"] == i), None)
            if found:
                found["issues"].append("Possible word list or low semantic meaning")
            else:
                issue_sentences.append({
                    "index": i,
                    "sentence": sentence,
                    "issues": ["Possible word list or low semantic meaning"],
                })

    return {
        "word_count": len(words),
        "character_count": len(text),
        "sentence_count": len(sentences),
        "paragraph_count": len(paragraphs),
        "reading_time": max(1, round(len(words) / 200)),
        "readability": round(readability, 1),
        "grade_level": round(grade, 1),
        "difficult_words": difficult[:20],
        "average_sentence_length": round(avg_sentence, 1),
        "average_word_length": round(avg_word, 1),
        "ttr": round(ttr, 3),
        "repetitive_ratio": round(repetitive, 3),
        "semantic_method": semantic_method,
        "semantic_score": semantic_score,
        "readability_score": readability_norm,
        "grammar_score": grammar_score,
        "coherence_score": coherence_score,
        "vocabulary_score": vocabulary_score,
        "overall_score": round(overall, 1),
        "quality_level": quality_level,
        "gmm": gmm_result,
        "sentence_similarity": sentence_similarity,
        "grammar": grammar,
        "issue_sentences": issue_sentences,
        "key_terms": key_terms,
        "missing_concepts": missing_concepts,
        "repeated_phrases": repeated_phrases,
        "content_profile": content_profile,
        "analysis_version": "TextQual Research Engine v2",
        "scores": {
            "Semantic Relevance": round(semantic_score * 100, 1),
            "Readability": round(readability_norm * 100, 1),
            "Grammar": round(grammar_score * 100, 1),
            "Coherence": round(coherence_score * 100, 1),
            "Vocabulary": round(vocabulary_score * 100, 1),
        },
    }


@lru_cache(maxsize=64)
def check_grammar(text: str) -> dict:
    matches = []
    try:
        import language_tool_python
        tool = language_tool_python.LanguageTool("en-US")
        raw_matches = tool.check(text)
        for match in raw_matches[:100]:
            context = match.context
            matches.append({
                "message": match.message,
                "rule": match.ruleId,
                "offset": match.offset,
                "length": match.errorLength,
                "category": getattr(match.category, "name", str(match.category)),
                "replacements": match.replacements[:3],
                "context": context.text if hasattr(context, "text") else str(context),
            })
        tool.close()
    except Exception as exc:
        matches = local_grammar_fallback(text)
        return {"error_count": len(matches), "matches": matches, "engine": f"Local fallback ({exc.__class__.__name__})"}

    return {"error_count": len(matches), "matches": matches, "engine": "LanguageTool"}


def local_grammar_fallback(text: str) -> list[dict]:
    matches = []
    patterns = [
        (r"\b([a-z])\.", "A sentence should begin with a capital letter."),
        (r"\s{2,}", "Extra whitespace detected."),
        (r"\b([A-Za-z]+)\s+\1\b", "Repeated word detected."),
        (r"\s+([,.!?])", "Remove space before punctuation."),
    ]
    for pattern, message in patterns:
        for match in re.finditer(pattern, text):
            matches.append({
                "message": message,
                "rule": "LOCAL_RULE",
                "offset": match.start(),
                "length": match.end() - match.start(),
                "category": "Style",
                "replacements": [],
                "context": match.group(0),
            })
    return matches


@lru_cache(maxsize=1)
def get_gmm_calibrator():
    rng = np.random.default_rng(42)
    training = np.vstack([
        rng.normal(0.24, 0.07, (200, 5)),
        rng.normal(0.58, 0.07, (200, 5)),
        rng.normal(0.86, 0.06, (200, 5)),
    ])
    training = np.clip(training, 0.0, 1.0)
    scaler = StandardScaler().fit(training)
    gmm = GaussianMixture(
        n_components=3,
        covariance_type="diag",
        n_init=5,
        random_state=42,
    )
    gmm.fit(scaler.transform(training))
    cluster_means = scaler.inverse_transform(gmm.means_)
    ranked_clusters = np.argsort(np.mean(cluster_means, axis=1))
    return scaler, gmm, ranked_clusters


def classify_gmm(
    semantic: float,
    readability: float,
    grammar: float,
    coherence: float,
    vocabulary: float,
) -> dict:
    scaler, gmm, ranked_clusters = get_gmm_calibrator()
    features = np.array([[semantic, readability, grammar, coherence, vocabulary]])
    scaled_features = scaler.transform(features)
    cluster = int(gmm.predict(scaled_features)[0])
    probabilities = gmm.predict_proba(scaled_features)[0]
    rank = int(np.where(ranked_clusters == cluster)[0][0])
    return {
        "label": ["Needs Improvement", "Good", "Excellent"][rank],
        "cluster": cluster,
        "assignment_probability": float(probabilities[cluster]),
        "probabilities": {
            ["Needs Improvement", "Good", "Excellent"][int(np.where(ranked_clusters == i)[0][0])]:
            float(probabilities[i])
            for i in range(len(probabilities))
        },
    }


def identify_issue_sentences(
    sentences: list[str],
    similarity_items: list[dict],
    grammar_matches: list[dict],
) -> list[dict]:
    low_similarity = {item["sentence"] for item in similarity_items if item["score"] < 0.45}
    gram_offsets = {(m["offset"], m["offset"] + m["length"]) for m in grammar_matches}
    issues = []
    for i, sentence in enumerate(sentences):
        sentence_issues = []
        if sentence in low_similarity:
            sentence_issues.append("Low semantic coherence")
        if len(split_words(sentence)) > 28:
            sentence_issues.append("Overly complex sentence")
        if grammar_matches and i < len(sentences):
            for match in grammar_matches:
                context = str(match.get("context", "")).lower()
                if context and context in sentence.lower():
                    sentence_issues.append(match["message"])
                    break
        if sentence_issues:
            issues.append({"index": i, "sentence": sentence, "issues": sentence_issues[:3]})
    return issues


def improve_sentences(text: str, weak_sentences: Iterable[str], use_model: bool = True) -> list[dict]:
    weak = list(weak_sentences)
    if not weak:
        return []

    if use_model:
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            import torch
            tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
            model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
            results = []
            for sentence in weak[:5]:
                prompt = (
                    "Rewrite this sentence clearly and correctly while preserving its meaning: "
                    + sentence
                )
                inputs = tokenizer(prompt, return_tensors="pt", max_length=256, truncation=True)
                with torch.no_grad():
                    output = model.generate(**inputs, max_new_tokens=80, num_beams=4)
                revised = tokenizer.decode(output[0], skip_special_tokens=True)
                results.append({"original": sentence, "improved": revised, "engine": "FLAN-T5"})
            return results
        except Exception:
            pass

    results = []
    for sentence in weak[:5]:
        revised = sentence.strip()
        revised = re.sub(r"\b([a-z])", lambda m: m.group(1).upper(), revised, count=1)
        revised = re.sub(r"\bi\b", "I", revised)
        revised = re.sub(r"\s+([,.!?])", r"\1", revised)
        revised = re.sub(r"\bvery very\b", "very", revised, flags=re.I)
        if not revised.endswith((".", "!", "?")):
            revised += "."
        results.append({"original": sentence, "improved": revised, "engine": "Rule-based fallback"})
    return results
