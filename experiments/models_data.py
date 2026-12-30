"""The Thai corpus for the additional detectors."""
from common import FACTS, HERE, np, one_per_group, read, split  # noqa: F401

CORPUS_FACTS = {"thai": FACTS}


def corpus(name, labels=False):
    """(pool texts, groups, labels, test texts, groups, labels). Test labels are returned only when labels=True."""
    t, g, y = read("train", "dev"); tt, tg, ty = read("test")
    return t, g, y, tt, tg, ty if labels else None
