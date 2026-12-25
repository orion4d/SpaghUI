"""Resolve links, reject cycles and count the dependencies of workflow targets."""


def connection(reference):
    if isinstance(reference, str):
        return reference, "out"
    if isinstance(reference, dict):
        return reference.get("node"), reference.get("port")
    return None, None


def validate_acyclic(indexed):
    active, finished = set(), set()

    def visit(node_id, output=None):
        node = indexed[node_id]
        cluster = node["type"] == "cluster" and node["mode"] != "bypass"
        if cluster and output is None:
            for port in node["_outputs"]:
                visit(node_id, port)
            return
        key = (node_id, output if cluster else None)
        if key in active:
            raise ValueError("Le graphe contient une boucle.")
        if key in finished:
            return
        active.add(key)
        if cluster:
            inner = node["_outputs"].get(output)
            if inner is not None:
                visit(inner, "out")
        else:
            for port, _ in node["_definition"].ports:
                source, output = connection(node["inputs"].get(port))
                if isinstance(source, str) and source in indexed:
                    visit(source, output)
        active.remove(key)
        finished.add(key)

    for node_id in indexed:
        visit(node_id)


def planned_nodes(indexed, targets, output):
    seen, counted = set(), set()
    selected_port = output if isinstance(output, str) else None
    pending = [(target, selected_port) for target in targets if isinstance(target, str)]
    while pending:
        node_id, port = pending.pop()
        if (node_id, port) in seen or node_id not in indexed:
            continue
        seen.add((node_id, port))
        node = indexed[node_id]
        if node["mode"] == "mute":
            continue
        if node["mode"] != "bypass" and node["type"] == "cluster":
            internal = node["_outputs"]
            output = internal.get(port) if port else next(iter(internal.values()), None)
            if output is not None:
                pending.append((output, "out"))
            continue
        if node["mode"] != "bypass" and not (node["type"] == "cluster_input" and not node["inputs"].get("value")):
            counted.add(node_id)
        pending.extend(connection(link) for link in node["inputs"].values() if link)
    return len(counted)
