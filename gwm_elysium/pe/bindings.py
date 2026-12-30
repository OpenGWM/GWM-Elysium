"""Connect caller-supplied picture constraints to the subjects in a reply."""

from collections import defaultdict

TYPES = ("character", "animal", "object", "graphic asset", "environment")
ROLES = {
    "background": ("environment",),
    "environment": ("environment",),
    "subject": ("character", "animal", "object", "graphic asset"),
    "object": ("object", "graphic asset"),
    "character": ("character",),
    "animal": ("animal",),
}
EMPTY_TARGETS = {"", "placeholder", "unspecified", "n/a", "null"}


def binding_entities(binding):
    """When no entities are listed the whole picture represents one subject."""
    entities = binding.get("entities", [])
    if not isinstance(entities, list) or not all(isinstance(e, (dict, str)) for e in entities):
        raise ValueError("Binding entities must be a list of names or objects")
    for entity in entities or [{}]:
        spec = {**binding, **({"target": entity} if isinstance(entity, str) else entity)}
        for key in ("role", "target", "operation", "source_target"):
            if spec.get(key) is not None and not isinstance(spec[key], str):
                raise ValueError(f"Binding {key} must be text")
        yield spec


def index_bindings(bindings, num_pictures):
    """Index sparse bindings by picture label, preserving entity order."""
    if not isinstance(bindings, (list, tuple)) or not all(isinstance(item, dict) for item in bindings):
        raise ValueError("bindings must be an ordered list of objects")
    pictures = tuple(f"<Picture {i}>" for i in range(1, num_pictures + 1))
    result = {}
    for i, binding in enumerate(bindings, 1):
        picture = binding.get("picture", f"<Picture {i}>")
        if picture not in pictures or picture in result:
            raise ValueError("Each binding needs a distinct supplied picture index")
        result[picture] = list(binding_entities(binding))
    return result


def subject_claims(records, num_pictures, editing):
    """Each picture must occur at least once, and at most once per subject."""
    if not isinstance(records, list) or not records:
        raise ValueError("subjects must be a non-empty list")
    claims = defaultdict(list)
    for i, subject in enumerate(records, 1):
        sid = f"<Subject {i}>"
        match subject:
            case {"id": label, "type": kind, "operation": op, "references": [*refs], **other} if label == sid:
                target = other.pop("source_target", None)
            case _:
                raise ValueError(f"Expected {sid} with type, operation and picture references")

        if kind not in TYPES or other or editing != ("source_target" in subject):
            raise ValueError(f"Invalid subject fields for {sid}")
        if editing and op == "replacement":
            if not isinstance(target, str) or target.strip().casefold() in EMPTY_TARGETS:
                raise ValueError(f"Provide a source_target for {sid}")
        elif op not in ("identity_reference", "attribute_transfer"):
            raise ValueError(f"Use identity_reference or attribute_transfer for {sid}")
        elif target is not None:
            raise ValueError(
                f"Set source_target to null for {sid} with operation {op}. Only replacement names a target."
            )

        if not refs or not all(isinstance(ref, str) for ref in refs) or len(set(refs)) != len(refs):
            raise ValueError(f"Expected distinct picture labels for {sid}")
        for picture in refs:
            claims[picture].append(subject)
    if {f"<Picture {i}>" for i in range(1, num_pictures + 1)} != claims.keys():
        raise ValueError("Bind every supplied picture to a subject")
    return claims


def check_bindings(records, bindings, num_pictures, *, editing):
    """Resolve one target per subject, even when several pictures show it."""
    claims = subject_claims(records, num_pictures, editing)
    targets = {}
    for picture, entities in index_bindings(bindings, num_pictures).items():
        if len(claims[picture]) != len(entities):
            raise ValueError(f"Expected one subject per bound entity in {picture}")
        for subject, entity in zip(claims[picture], entities, strict=True):
            role, operation = entity.get("role"), entity.get("operation")
            if subject["type"] not in ROLES.get(role, TYPES):
                raise ValueError(f"{picture} type incompatible with role {role}")
            if operation and subject["operation"] != operation:
                raise ValueError(f"Preserve the operation bound to {picture}")
            locator = (entity.get("source_target") or "").strip()
            if locator and locator.casefold() != (subject.get("source_target") or "").strip().casefold():
                raise ValueError(f"Copy the requested source_target for {picture} exactly")
            target = (entity.get("target") or "").strip()
            if target and targets.setdefault(subject["id"], target).casefold() != target.casefold():
                raise ValueError("Distinct targets must remain separate subjects")

    # Free-form descriptions are valid unless they name a different bound target.
    named = {value.casefold() for value in targets.values()}
    for subject in records:
        locator = (subject.get("source_target") or "").strip().casefold()
        target = targets.get(subject["id"])
        if target and locator in named and locator != target.casefold():
            raise ValueError("Replacement locator names a different bound target")
    return targets
