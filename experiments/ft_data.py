"""Data for the before/after fine-tuning study. Nemotron-PII test sample B is new: no group of it was used before."""
import common, nemo_data
from common import FACTS, HERE, np, one_per_group  # noqa: F401
from nemo_data import MAX_CHARS, TEST_GROUPS
import pyarrow.parquet as pq

SEEDS = range(5, 10)


def _used():
    """Descriptions in the training file, and those of test sample A."""
    d = lambda part, cols: pq.read_table(HERE / f"data/nemotron/{part}.parquet", columns=cols).to_pylist()
    train = {r["document_description"] for r in d("train", ["document_description"])}
    names = np.array(sorted({r["document_description"] for r in d("test", ["text", "document_description"]) if len(r["text"]) <= MAX_CHARS} - train))
    return train | set(np.random.default_rng(1).permutation(names)[:TEST_GROUPS].tolist())


def load(corpus, test_labels=False):
    """(pool texts, groups, labels, test texts, groups, labels, split function)."""
    if corpus == "thai":
        t, g, y = common.read("train", "dev"); tt, tg, ty = common.read("test")
        return t, g, y, tt, tg, ty if test_labels else None, common.split
    return *nemo_data._read("train", nemo_data.POOL_GROUPS, 0), *nemo_data._read("test", TEST_GROUPS, 2, _used(), test_labels), nemo_data.split
