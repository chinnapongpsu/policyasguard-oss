"""Nemotron-PII (synthetic English documents, CC BY 4.0) mapped to the nine facts of the Thai study.
A request is one document. A group is one document description: the US and international versions of a document share it."""
import ast
from common import FACTS, HERE, np, one_per_group  # noqa: F401
import pyarrow.parquet as pq

MAP = {"name": ["first_name", "last_name"],
       "contact": ["email", "phone_number", "fax_number"],
       "address": ["street_address", "city", "county", "postcode", "coordinate"],
       "gov_id": ["ssn", "national_id", "tax_id", "certificate_license_number"],
       "financial": ["account_number", "credit_debit_card", "cvv", "bank_routing_number", "swift_bic"],
       "credential": ["password", "pin", "api_key", "http_cookie"],
       "health": ["medical_record_number", "health_plan_beneficiary_number", "blood_type"],
       "special": ["race_ethnicity", "religious_belief", "political_view", "sexuality", "biometric_identifier"],
       "other_id": ["date_of_birth", "customer_id", "employee_id", "user_name", "unique_id", "vehicle_identifier", "license_plate",
                    "device_identifier", "ipv4", "ipv6", "mac_address"]}
assert list(MAP) == FACTS
MAX_CHARS = 2000                         # eligibility: requests, not long documents
POOL_GROUPS, TEST_GROUPS = 4000, 2000    # groups drawn once, with a fixed seed
FIT, OPT, CAL = 2000, 170, 230           # groups per split; the other 1,600 are for evaluation


def _read(part, k, seed, skip=(), labels=True):
    cols = ["text", "document_description"] + (["spans"] if labels else [])
    R = [r for r in pq.read_table(HERE / f"data/nemotron/{part}.parquet", columns=cols).to_pylist() if len(r["text"]) <= MAX_CHARS]
    names = np.array(sorted({r["document_description"] for r in R} - set(skip)))
    keep = {g: i for i, g in enumerate(np.random.default_rng(seed).permutation(names)[:k])}
    R = [r for r in R if r["document_description"] in keep]
    Y = None
    if labels:
        L = [{x["label"] for x in (ast.literal_eval(r["spans"]) if isinstance(r["spans"], str) else r["spans"])} for r in R]
        Y = np.array([[bool(l & set(MAP[f])) for f in FACTS] for l in L])
    return [r["text"] for r in R], np.array([keep[r["document_description"]] for r in R]), Y


def corpus(test_labels=False):
    """(pool texts, groups, labels, test texts, groups, labels). Test groups never share a description with the training file."""
    seen = set(pq.read_table(HERE / "data/nemotron/train.parquet", columns=["document_description"])["document_description"].to_pylist())
    return *_read("train", POOL_GROUPS, 0), *_read("test", TEST_GROUPS, 1, seen, test_labels)


def split(group, seed):
    """Disjoint groups: detector training, optimisation, one row per calibration group, evaluation."""
    g = np.random.default_rng(seed).permutation(np.unique(group))
    a, b, c = FIT, FIT + OPT, FIT + OPT + CAL
    rows = lambda s: np.flatnonzero(np.isin(group, s))
    return rows(g[:a]), rows(g[a:b]), one_per_group(rows(g[b:c]), group, seed), rows(g[c:])
