"""Identify parent exposures directly in v1 training records with no raw-log index."""
from collections import Counter,defaultdict
from render import sha256_text,stable_id


def join(test,training):
    """Pass supervised examples and a stream of retained pretraining rows.

    Compare the URI screen with the exact key (collection, parent, URI, text
    digest). No URL normalization, same-file guessing, or lookup of missing IDs.
    Each iterator should contain the designated split only, after holds.
    """
    parents=defaultdict(Counter)
    for r in test:
        src=r["source"]
        parent=src.get("parent_record_id")
        if parent and src.get("uri"):
            parents[src["uri"]][parent]+=1
    urls,full=set(),set()
    out=Counter()
    for r in training:
        src=r["source"]
        collection=src["collection"]
        uri=src["uri"]
        if collection not in ("port_crawl","july_campaign") or uri not in parents:
            continue
        digest=sha256_text(r["text"])
        if digest!=r["content_hash"]:
            raise ValueError("Invalid pretraining payload digest")
        urls.add(uri)
        out["uri_docs"]+=1
        for parent in parents[uri]:
            if stable_id("cpt",collection,parent,uri,digest)==r["id"]:
                full.add((uri,parent))
                out["parent_docs"]+=1
                break
    out.update(test_uris=len(parents),train_uris=len(urls),parent_count=len(full),
               uri_test=sum(sum(parents[u].values())for u in urls),
               parent_test=sum(parents[u][p]for u,p in full))
    return out
