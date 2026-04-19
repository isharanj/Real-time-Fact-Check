from flask import Flask, render_template, request
import json
import os
import pickle
import re
import string

import nltk
import requests
from ddgs import DDGS
from dotenv import load_dotenv
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from requests.adapters import HTTPAdapter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from urllib3.util.retry import Retry


MODEL_PATH = "naive_bayes_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"
MODEL_METADATA_PATH = "model_metadata.json"
FACT_CHECK_API_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

# Load environment variables from .env in the project root.
load_dotenv()

FACT_CHECK_API_KEY = os.getenv("GOOGLE_FACT_CHECK_API_KEY", "").strip()
REQUEST_TIMEOUT_SECONDS = 8
FACT_MATCH_MIN_SCORE = 0.24


def ensure_nltk_resources():
    for resource in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass


def load_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file_obj:
            data = json.load(file_obj)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def build_http_session():
    session = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.4,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET"]),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


ensure_nltk_resources()

# Load the trained model and TF-IDF vectorizer
with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)
with open(VECTORIZER_PATH, "rb") as vectorizer_file:
    tfidf_vectorizer = pickle.load(vectorizer_file)

model_metadata = load_json(MODEL_METADATA_PATH)
MODEL_DECISION_THRESHOLD = float(model_metadata.get("decision_threshold", 0.5))

ENGLISH_STOPWORDS = set(stopwords.words("english"))
HTTP_SESSION = build_http_session()

FALSE_RATING_KEYWORDS = (
    "false",
    "misleading",
    "pants on fire",
    "incorrect",
    "inaccurate",
    "fake",
    "hoax",
    "scam",
)
TRUE_RATING_KEYWORDS = ("mostly true", "true", "correct", "accurate")
MIXED_RATING_KEYWORDS = (
    "mixed",
    "partly",
    "partially",
    "half true",
    "unproven",
    "unverified",
)

RUMOR_INDICATOR_KEYWORDS = (
    "false",
    "debunk",
    "myth",
    "misleading",
    "hoax",
    "conspiracy",
    "not true",
    "no evidence",
    "fake",
)
TRUTH_INDICATOR_KEYWORDS = (
    "confirmed",
    "official",
    "successfully",
    "accurate",
    "verified",
    "true",
    "evidence shows",
)

NEGATED_CAUSE_PATTERNS = (
    r"\bdoes\s+not\s+cause\b",
    r"\bdo\s+not\s+cause\b",
    r"\bdid\s+not\s+cause\b",
    r"\bnot\s+caus(?:e|ing|ed)\b",
    r"\bno\s+evidence\s+(?:that\s+)?(?:it\s+)?caus(?:es|ed|ing)?\b",
)

NEGATED_IMPROVE_PATTERNS = (
    r"\bdoes\s+not\s+improv(?:e|es|ed|ing)\b",
    r"\bdo\s+not\s+improv(?:e|es|ed|ing)\b",
    r"\bnot\s+improv(?:e|es|ed|ing)\b",
    r"\bwon't\s+significantly\s+enhance\b",
    r"\bwill\s+not\s+enhance\b",
    r"\bno\s+evidence\s+(?:that\s+)?(?:it\s+)?improv(?:es|ed|ing)?\b",
)

RUMOR_CONTEXT_PHRASES = (
    "fact check",
    "debunk",
    "myth",
    "hoax",
    "conspiracy",
    "false claim",
)

# Initialize Flask app
app = Flask(__name__)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    punctuation_to_remove = string.punctuation.replace("-", "")
    text = text.translate(str.maketrans("", "", punctuation_to_remove))
    words = word_tokenize(text)
    preserved_words = {"5g", "covid-19", "nasa", "rover", "perseverance"}
    filtered_words = [
        word for word in words if word not in ENGLISH_STOPWORDS or word in preserved_words
    ]
    return " ".join(filtered_words)


def normalize_token(token):
    token = token.strip().lower()
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def lexical_overlap_score(query, claim_text):
    query_tokens = {normalize_token(token) for token in clean_text(query).split() if len(token) > 2}
    claim_tokens = {
        normalize_token(token) for token in clean_text(claim_text).split() if len(token) > 2
    }

    if not query_tokens or not claim_tokens:
        return 0.0

    intersection = len(query_tokens.intersection(claim_tokens))
    union = len(query_tokens.union(claim_tokens))
    return intersection / union if union else 0.0


def get_rumor_probability(cleaned_texts):
    transformed = tfidf_vectorizer.transform(cleaned_texts)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(transformed)[:, 1]
    predictions = model.predict(transformed)
    return [float(value) for value in predictions]


def compute_relevance_scores(query, texts):
    normalized_texts = [str(text).strip() for text in texts]
    if not normalized_texts:
        return []
    try:
        relevance_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = relevance_vectorizer.fit_transform([query] + normalized_texts)
        scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
        return [float(max(0.0, min(1.0, value))) for value in scores]
    except ValueError:
        return [0.0 for _ in normalized_texts]


def classify_rating(rating):
    normalized = str(rating).lower().strip()
    if any(keyword in normalized for keyword in FALSE_RATING_KEYWORDS):
        return "false"
    if any(keyword in normalized for keyword in TRUE_RATING_KEYWORDS):
        return "true"
    if any(keyword in normalized for keyword in MIXED_RATING_KEYWORDS):
        return "mixed"
    return "unknown"


def keyword_rumor_probability(text, query=""):
    normalized = str(text).lower()
    query_normalized = str(query).lower()
    rumor_hits = sum(1 for keyword in RUMOR_INDICATOR_KEYWORDS if keyword in normalized)
    truth_hits = sum(1 for keyword in TRUTH_INDICATOR_KEYWORDS if keyword in normalized)

    query_has_causal_claim = bool(
        re.search(r"\b(cause|causing|caused|linked|link)\b", query_normalized)
    )
    query_has_improvement_claim = bool(
        re.search(r"\b(improve|improves|improved|enhance|enhances|vision|night)\b", query_normalized)
    )

    if query_has_causal_claim and any(
        re.search(pattern, normalized) for pattern in NEGATED_CAUSE_PATTERNS
    ):
        rumor_hits += 2

    if query_has_improvement_claim and any(
        re.search(pattern, normalized) for pattern in NEGATED_IMPROVE_PATTERNS
    ):
        rumor_hits += 2

    if any(phrase in normalized for phrase in RUMOR_CONTEXT_PHRASES):
        rumor_hits += 1

    if rumor_hits > 0 and truth_hits == 0:
        return 0.85
    if truth_hits > 0 and rumor_hits == 0:
        return 0.15
    if rumor_hits == 0 and truth_hits == 0:
        return 0.5

    blended = 0.5 + 0.1 * (rumor_hits - truth_hits)
    return max(0.1, min(0.9, blended))


def fact_check_api(query):
    if not FACT_CHECK_API_KEY:
        return []

    params = {"query": query, "key": FACT_CHECK_API_KEY}
    try:
        response = HTTP_SESSION.get(
            FACT_CHECK_API_URL,
            params=params,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return []

    claims = payload.get("claims") or []
    fact_results = []

    for claim in claims[:8]:
        if not isinstance(claim, dict):
            continue
        claim_text = str(claim.get("text", "")).strip()
        claimant = str(claim.get("claimant", "Unknown")).strip() or "Unknown"

        claim_reviews = claim.get("claimReview") or []
        review = claim_reviews[0] if claim_reviews and isinstance(claim_reviews[0], dict) else {}
        publisher = review.get("publisher") if isinstance(review.get("publisher"), dict) else {}

        if not claim_text:
            continue

        fact_results.append(
            {
                "text": claim_text,
                "claimant": claimant,
                "rating": str(review.get("textualRating", "Unknown")).strip() or "Unknown",
                "source": str(publisher.get("name", "Unknown")).strip() or "Unknown",
                "url": str(review.get("url", "")).strip(),
            }
        )

    relevance_scores = compute_relevance_scores(query, [item["text"] for item in fact_results])
    for item, score in zip(fact_results, relevance_scores):
        lexical_score = lexical_overlap_score(query, item["text"])
        match_score = 0.6 * score + 0.4 * lexical_score
        item["relevance"] = round(score, 4)
        item["lexical_overlap"] = round(lexical_score, 4)
        item["match_score"] = round(match_score, 4)

    return sorted(fact_results, key=lambda value: value.get("match_score", 0.0), reverse=True)


def web_search(query, max_results=8):
    search_results = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                title = str(item.get("title", "")).strip()
                snippet = str(item.get("body", "")).strip()
                url = str(item.get("href", "")).strip()
                if not snippet:
                    continue
                search_results.append(
                    {
                        "title": title or "Untitled",
                        "snippet": snippet,
                        "url": url,
                    }
                )
    except Exception:
        return []
    return search_results


def score_fact_consensus(fact_results):
    relevant_claims = [
        item for item in fact_results if item.get("match_score", 0.0) >= FACT_MATCH_MIN_SCORE
    ]

    true_weight = 0.0
    false_weight = 0.0
    mixed_count = 0

    for claim in relevant_claims:
        stance = classify_rating(claim.get("rating", ""))
        weight = max(claim.get("match_score", 0.0), 0.05)
        if stance == "true":
            true_weight += weight
        elif stance == "false":
            false_weight += weight
        elif stance == "mixed":
            mixed_count += 1

    supported_total = true_weight + false_weight
    true_probability = (true_weight / supported_total) if supported_total else None
    false_probability = (false_weight / supported_total) if supported_total else None

    return {
        "claims_returned": len(fact_results),
        "claims_used": len(relevant_claims),
        "true_probability": true_probability,
        "false_probability": false_probability,
        "mixed_count": mixed_count,
    }


def score_web_evidence(query, web_results):
    if not web_results:
        return {
            "results_returned": 0,
            "results_used": 0,
            "avg_relevance": 0.0,
            "rumor_probability": None,
            "rumor_support_count": 0,
            "true_support_count": 0,
            "evidence": [],
        }

    evidence_texts = [f"{item['title']} {item['snippet']}".strip() for item in web_results]
    relevance_scores = compute_relevance_scores(query, evidence_texts)

    cleaned_snippets = []
    valid_indexes = []
    for index, item in enumerate(web_results):
        cleaned = clean_text(item["snippet"])
        if cleaned:
            valid_indexes.append(index)
            cleaned_snippets.append(cleaned)

    probability_by_index = {}
    if cleaned_snippets:
        probabilities = get_rumor_probability(cleaned_snippets)
        probability_by_index = {
            index: float(probability)
            for index, probability in zip(valid_indexes, probabilities)
        }

    weighted_rumor = 0.0
    weighted_total = 0.0
    rumor_support_count = 0
    true_support_count = 0
    evidence = []

    for index, item in enumerate(web_results):
        relevance = relevance_scores[index] if index < len(relevance_scores) else 0.0
        if relevance < 0.12:
            continue

        keyword_probability = keyword_rumor_probability(
            f"{item['title']} {item['snippet']}", query=query
        )
        rumor_probability = probability_by_index.get(index)
        if rumor_probability is None:
            combined_probability = keyword_probability
            model_probability_value = None
        else:
            combined_probability = 0.15 * rumor_probability + 0.85 * keyword_probability
            model_probability_value = rumor_probability

        weight = relevance
        weighted_rumor += combined_probability * weight
        weighted_total += weight

        if combined_probability >= 0.5:
            rumor_support_count += 1
        else:
            true_support_count += 1

        evidence.append(
            {
                "title": item["title"],
                "snippet": item["snippet"],
                "url": item["url"],
                "relevance": round(relevance, 4),
                "ai_rumor_probability": round(combined_probability, 4),
                "model_rumor_probability": round(model_probability_value, 4)
                if model_probability_value is not None
                else None,
                "keyword_rumor_probability": round(keyword_probability, 4),
            }
        )

    evidence.sort(key=lambda value: value.get("relevance", 0.0), reverse=True)

    return {
        "results_returned": len(web_results),
        "results_used": len(evidence),
        "avg_relevance": round(sum(relevance_scores) / len(relevance_scores), 4)
        if relevance_scores
        else 0.0,
        "rumor_probability": (weighted_rumor / weighted_total) if weighted_total else None,
        "rumor_support_count": rumor_support_count,
        "true_support_count": true_support_count,
        "evidence": evidence,
    }


def fuse_truth_scores(model_rumor_probability, fact_metrics, web_metrics):
    fact_probability = fact_metrics.get("false_probability")
    web_probability = web_metrics.get("rumor_probability")

    components = []

    if fact_probability is not None:
        components.append((0.55, float(fact_probability)))

    if web_probability is not None:
        web_weight = 0.85 if fact_probability is None else 0.30
        components.append((web_weight, float(web_probability)))

    # The local classifier acts as a weak prior when external evidence exists.
    model_weight = 0.15 if components else 1.0
    components.append((model_weight, model_rumor_probability))

    weighted_sum = sum(weight * value for weight, value in components)
    total_weight = sum(weight for weight, _ in components)
    rumor_score = weighted_sum / total_weight
    true_score = 1.0 - rumor_score
    confidence = abs(rumor_score - 0.5) * 2.0

    # Return one deterministic final class to avoid conflicting user-facing outputs.
    label = "Rumor" if rumor_score >= 0.5 else "True News"

    return {
        "label": label,
        "rumor_score": rumor_score,
        "true_score": true_score,
        "confidence": confidence,
    }


# Home route: renders the input form
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# Prediction route: processes input, collects evidence, and returns score-backed verdicts
@app.route("/predict", methods=["POST"])
def predict():
    user_text = request.form.get("text", "").strip()
    if not user_text:
        return render_template(
            "result.html",
            input_text="",
            fact_check_results=[],
            web_evidence=[],
            final_decision="Please provide input text.",
            metrics={},
        )

    cleaned_text = clean_text(user_text) or user_text.lower()
    model_rumor_probability = float(get_rumor_probability([cleaned_text])[0])

    fact_results = fact_check_api(user_text)
    fact_metrics = score_fact_consensus(fact_results)

    web_results = web_search(user_text)
    web_metrics = score_web_evidence(user_text, web_results)

    fusion = fuse_truth_scores(model_rumor_probability, fact_metrics, web_metrics)
    final_decision = (
        f"{fusion['label']} | Confidence: {fusion['confidence'] * 100:.1f}%"
    )

    metrics = {
        "model_rumor_probability": round(model_rumor_probability * 100, 2),
        "model_true_probability": round((1 - model_rumor_probability) * 100, 2),
        "model_threshold": round(MODEL_DECISION_THRESHOLD * 100, 2),
        "fact_claims_returned": fact_metrics["claims_returned"],
        "fact_claims_used": fact_metrics["claims_used"],
        "fact_false_probability": round(fact_metrics["false_probability"] * 100, 2)
        if fact_metrics["false_probability"] is not None
        else None,
        "fact_true_probability": round(fact_metrics["true_probability"] * 100, 2)
        if fact_metrics["true_probability"] is not None
        else None,
        "web_results_returned": web_metrics["results_returned"],
        "web_results_used": web_metrics["results_used"],
        "web_avg_relevance": round(web_metrics["avg_relevance"] * 100, 2),
        "web_rumor_probability": round(web_metrics["rumor_probability"] * 100, 2)
        if web_metrics["rumor_probability"] is not None
        else None,
        "fusion_confidence": round(fusion["confidence"] * 100, 2),
        "final_truth_score": round(fusion["true_score"] * 100, 2),
        "final_rumor_score": round(fusion["rumor_score"] * 100, 2),
    }

    return render_template(
        "result.html",
        input_text=user_text,
        fact_check_results=fact_results[:6],
        web_evidence=web_metrics["evidence"][:8],
        final_decision=final_decision,
        metrics=metrics,
        fact_check_enabled=bool(FACT_CHECK_API_KEY),
    )


if __name__ == "__main__":
    app.run(debug=True)
