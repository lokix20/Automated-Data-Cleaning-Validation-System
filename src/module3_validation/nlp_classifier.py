"""NLP column semantic classifier and mislabeled-column / semantic-inconsistency detector."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.common.schemas import NLPColumnClassification
from src.module1_profiling.metadata_engine import DATE_RE, EMAIL_RE, ID_RE, POSTCODE_RE

# Curated multi-domain training prototypes for column header classification
TRAINING_PROTOTYPES: List[Tuple[str, str]] = [
    # ID
    ("employee_id", "ID"), ("user_id", "ID"), ("customer_id", "ID"), ("order_id", "ID"),
    ("record_id", "ID"), ("account_id", "ID"), ("patient_id", "ID"), ("transaction_id", "ID"),
    ("id", "ID"), ("emp_code", "ID"),
    # EMAIL
    ("email", "EMAIL"), ("email_address", "EMAIL"), ("work_email", "EMAIL"), ("user_email", "EMAIL"),
    ("contact_email", "EMAIL"), ("e_mail", "EMAIL"), ("mail_id", "EMAIL"),
    # PHONE
    ("phone", "PHONE"), ("phone_number", "PHONE"), ("mobile", "PHONE"), ("mobile_no", "PHONE"),
    ("contact_number", "PHONE"), ("telephone", "PHONE"), ("cell_phone", "PHONE"),
    # DATE
    ("hire_date", "DATE"), ("termination_date", "DATE"), ("birth_date", "DATE"), ("created_at", "DATE"),
    ("updated_at", "DATE"), ("order_date", "DATE"), ("start_date", "DATE"), ("end_date", "DATE"),
    ("joined_date", "DATE"), ("timestamp", "DATE"),
    # POSTCODE
    ("postcode", "POSTCODE"), ("postal_code", "POSTCODE"), ("zipcode", "POSTCODE"), ("zip_code", "POSTCODE"),
    ("pincode", "POSTCODE"), ("pin_code", "POSTCODE"), ("zip", "POSTCODE"),
    # NAME
    ("name", "NAME"), ("full_name", "NAME"), ("employee_name", "NAME"), ("first_name", "NAME"),
    ("last_name", "NAME"), ("customer_name", "NAME"), ("patient_name", "NAME"),
    # NUMERIC
    ("salary", "NUMERIC"), ("age", "NUMERIC"), ("price", "NUMERIC"), ("amount", "NUMERIC"),
    ("revenue", "NUMERIC"), ("performance_score", "NUMERIC"), ("absenteeism_days", "NUMERIC"),
    ("tenure_days", "NUMERIC"), ("is_active", "NUMERIC"), ("quantity", "NUMERIC"),
    ("score", "NUMERIC"), ("total_cost", "NUMERIC"), ("balance", "NUMERIC"), ("count", "NUMERIC"),
    # CATEGORICAL
    ("department", "CATEGORICAL"), ("job_title", "CATEGORICAL"), ("city", "CATEGORICAL"),
    ("country", "CATEGORICAL"), ("status", "CATEGORICAL"), ("category", "CATEGORICAL"),
    ("gender", "CATEGORICAL"), ("region", "CATEGORICAL"), ("grade", "CATEGORICAL"), ("tier", "CATEGORICAL"),
    # TEXT
    ("description", "TEXT"), ("comments", "TEXT"), ("notes", "TEXT"), ("review_text", "TEXT"),
    ("feedback", "TEXT"), ("summary", "TEXT"), ("remarks", "TEXT"),
]

# Compatible semantic type pairs (avoid false mislabel alarms on closely related families)
COMPATIBLE_FAMILIES = {
    frozenset({"CATEGORICAL", "TEXT"}),
    frozenset({"NAME", "TEXT"}),
    frozenset({"NAME", "CATEGORICAL"}),
    frozenset({"ID", "TEXT"}),
    frozenset({"ID", "CATEGORICAL"}),
    frozenset({"POSTCODE", "NUMERIC"}),
}


def infer_value_semantic_pure(series: pd.Series) -> Tuple[str, int]:
    """Infer semantic class purely from values (ignoring column name) + count semantic mismatches."""
    non_null = series.dropna()
    if non_null.empty:
        return "UNKNOWN", 0

    if pd.api.types.is_bool_dtype(series.dtype):
        return "NUMERIC", 0

    as_str = non_null.astype(str).str.strip()
    n = len(as_str)

    email_match = as_str.apply(lambda x: bool(EMAIL_RE.match(x)))
    if email_match.mean() >= 0.5:
        return "EMAIL", int((~email_match).sum())

    date_match = as_str.apply(lambda x: bool(DATE_RE.match(x)))
    if date_match.mean() >= 0.5:
        return "DATE", int((~date_match).sum())

    cleaned_digits = as_str.str.replace(r"\.0$", "", regex=True).str.lstrip("-")
    phone_match = cleaned_digits.apply(lambda x: bool(re.match(r"^[6-9]\d{9}$", x)))
    if phone_match.mean() >= 0.5:
        return "PHONE", int((~phone_match).sum())

    postcode_match = cleaned_digits.apply(lambda x: bool(POSTCODE_RE.match(x)))
    if postcode_match.mean() >= 0.5 and cleaned_digits.str.len().median() in {5, 6}:
        return "POSTCODE", int((~postcode_match).sum())

    if pd.api.types.is_numeric_dtype(series.dtype):
        return "NUMERIC", 0

    num_parsed = pd.to_numeric(as_str, errors="coerce")
    if num_parsed.notna().mean() >= 0.8:
        return "NUMERIC", int(num_parsed.isna().sum())

    id_match = as_str.apply(lambda x: bool(ID_RE.match(x)))
    if id_match.mean() >= 0.6 and as_str.nunique() / n > 0.5:
        return "ID", int((~id_match).sum())

    # Distinguish NAME (2-3 capitalized words) vs CATEGORICAL vs TEXT
    word_counts = as_str.str.split().str.len()
    unique_ratio = as_str.nunique() / n
    if as_str.nunique() <= 35 or unique_ratio <= 0.15:
        return "CATEGORICAL", 0
    if (word_counts >= 2).mean() >= 0.6 and (word_counts <= 4).mean() >= 0.8:
        return "NAME", 0
    return "TEXT", 0


class NLPColumnClassifier:
    """TF-IDF + LogisticRegression classifier for column semantic meaning & mislabel detection."""

    def __init__(self, mislabeled_confidence: float = 0.70):
        self.mislabeled_confidence = mislabeled_confidence
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)),
                ("clf", LogisticRegression(max_iter=500, C=3.0, random_state=42)),
            ]
        )
        texts = [t.replace("_", " ") for t, _ in TRAINING_PROTOTYPES]
        labels = [lbl for _, lbl in TRAINING_PROTOTYPES]
        self.pipeline.fit(texts, labels)
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)

    def classify_header(self, column_name: str) -> Tuple[str, float]:
        clean_name = column_name.replace("_", " ").strip().lower()
        probs = self.pipeline.predict_proba([clean_name])[0]
        best_idx = int(np.argmax(probs))
        return str(self.classes_[best_idx]), round(float(probs[best_idx]), 4)

    def analyze_dataframe(self, df: pd.DataFrame) -> List[NLPColumnClassification]:
        results: List[NLPColumnClassification] = []
        for col in df.columns:
            header_type, conf = self.classify_header(str(col))
            value_type, mismatch_cnt = infer_value_semantic_pure(df[col])

            is_mislabeled = False
            details = "Header and value semantics align."
            if value_type != "UNKNOWN" and header_type != value_type:
                pair = frozenset({header_type, value_type})
                if pair not in COMPATIBLE_FAMILIES and conf >= self.mislabeled_confidence:
                    is_mislabeled = True
                    details = (
                        f"Header '{col}' predicts '{header_type}' (conf={conf:.2f}), "
                        f"but values match '{value_type}'."
                    )
                else:
                    details = f"Header predicts '{header_type}' (conf={conf:.2f}); values appear '{value_type}'."

            results.append(
                NLPColumnClassification(
                    column=str(col),
                    header_predicted_type=header_type,
                    value_inferred_type=value_type,
                    confidence=conf,
                    is_mislabeled=is_mislabeled,
                    semantic_inconsistency_count=mismatch_cnt,
                    details=details,
                )
            )
        return results
