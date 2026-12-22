"""Proposed repair, not used for the historical splits: group connected lineages first."""
from collections import defaultdict
from render import stable_split


def partition(records):
    """Rows have id and lineage, a list of namespaced strings (e.g. design:alu).

    Run jointly over all views BEFORE fitting, selecting or generating tasks. Freeze the
    component registry per evaluation; adding a link can merge two prior components.
    In-memory example, not a resolver for missing or incorrect identifiers.
    """
    parent={}
    members={}
    rank=defaultdict(int)

    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x

    for row in records:
        key=row["id"]
        if not isinstance(key,str) or not key or key in members:
            raise ValueError("non-unique or empty record id")
        links=row.get("lineage",[])
        if not isinstance(links,list):
            raise ValueError("expected a list of lineage keys")
        for token in links:
            if not isinstance(token,str) or not token.partition(":")[0] or not token.partition(":")[2].strip():
                raise ValueError("expected type:identifier")
            parent.setdefault(token,token)
            a,b=root(links[0]),root(token)
            if a!=b:
                if rank[a]<rank[b]:
                    a,b=b,a
                parent[b]=a
                rank[a]+=int(rank[a]==rank[b])
        members[key]=links[0] if links else None
    canonical={}
    for token in parent:
        k=root(token)
        canonical[k]=min(token,canonical.get(k,token))
    answer={}
    for key,token in members.items():
        label=canonical[root(token)] if token else None
        answer[key]=(label,stable_split(label,9000,500) if label else "quarantine")
    return answer
