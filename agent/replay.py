"""按已保存的操作和对象来源重放。历史任务与输入保持不变。"""
from runtime.inputs import input_ids, map_references
from runtime.output import inplace_refs, planned_parameters
from storage.catalog import load_tools
from storage.database import connect
from storage.operations import create_operation


def origin(obj):
    props = obj["properties"]
    source = tuple(props.get("source") or ())
    if source:
        return props.get("modified_by", source[0]), source


def replay(root, context, task_id, chain, edits, *, resume=False):
    plans, objects, tools = context["plans"], context["objects"], context["tools"]
    history = [op for tid in chain for op in plans[tid]
               if tid == chain[-1] or op["status"] == "completed"]
    with connect(root) as db:
        tools.update(load_tools(db, {op["tool_id"] for op in history}))
    sources = {k: key for k, o in objects.items() if o["task_id"] in chain and (key := origin(o))}
    saved = {source: key for key, source in sources.items()}
    producers = {k: p for k, (p, _) in sources.items()}
    # 每次原地更新都是一个新版本。需要重建时只追到最近可用的完整版本。
    writers, inputs, changed = {}, {}, set()
    for op in history:
        oid = op["id"]
        edit = edits.get(oid, {})
        params = planned_parameters(tools[op["tool_id"]], op["parameters"], op.get("outputs", ()))
        for name in edit.get("omit", ()):
            params.pop(name, None)
        params.update(edit.get("set", {}))
        deps = {r: writers.get(r, producers.get(r)) for r in input_ids(params)}
        inputs[oid] = params, deps
        if (not edits and not resume or oid in edits or op["status"] in ("pending", "canceled")
                or not changed.isdisjoint(deps.values())):
            changed.add(oid)
        writers[oid] = oid
        for ref in inplace_refs({**op, "parameters": params}, tools[op["tool_id"]], objects, None, potential=True):
            writers[ref] = oid

    needed = changed.copy()
    for oid, (_, deps) in reversed(inputs.items()):
        if oid in needed:
            needed.update(p for ref, p in deps.items() if p and producers.get(ref) != p
                          and (p, (ref,)) not in saved)

    # 同批临时返回值用新操作 ID；跨批文件等登记后按来源替换为新对象 ID。
    groups = []
    batch = {}
    for old in history:
        oid = old["id"]
        if oid not in needed:
            continue
        params, deps = inputs[oid]
        if any(p in batch and producers.get(ref) == p for ref, p in deps.items()):
            groups.append(batch)
            batch = {}
        batch[oid] = old
    if batch:
        groups.append(batch)

    ids = {}
    for group in groups:
        batch = []
        with connect(root) as db:
            for oid, old in group.items():
                params, deps = inputs[oid]
                for ref, producer in deps.items():
                    if producer not in needed:
                        ids[ref] = saved.get((producer, (ref,)), ref)
                    elif producers.get(ref) == producer and ref not in ids:
                        _, source = sources[ref]
                        key = (ids[producer], (ids.get(source[0], source[0]), *source[1:]))
                        match = next((k for k, obj in objects.items() if origin(obj) == key), None)
                        if not match:
                            raise ValueError("新批次未生成所需的对应成果，已停止重跑")
                        ids[ref] = match
                mapped = map_references(params, lambda r: {**r, "ref": ids.get(r["ref"], r["ref"])})
                op = create_operation(db, task_id, old["tool_id"], mapped, save=old["save"],
                                      purpose=None if edits else old.get("purpose"),
                                      save_inputs=old.get("save_inputs"), outputs=old.get("outputs"))
                ids[oid] = op["id"]
                batch.append(op)
        plans[task_id].extend(batch)
        yield batch
