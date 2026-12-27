"""Subject coverage and reference constraints for generation and editing."""

from dataclasses import replace

import pytest

from gwm_elysium.pe import CoreRequest
from gwm_elysium.pe.compiler import compile_response

from .prompt_cases import GEN, PICTURES, SOURCE, SUMMARY, checked, multi, rejected

EDIT_REQUEST = CoreRequest(
    "multiref_video_edit", "Change the objects on the counter.", pictures=PICTURES[:2], video=SOURCE
)
GEN_REQUEST = CoreRequest("multiref_video_gen", SUMMARY, pictures=PICTURES[:2])


@pytest.mark.parametrize("edit", [True, False])
@pytest.mark.parametrize("merged", [True, False])
@pytest.mark.parametrize("mode", ["none", "av"])
def test_multiref(edit, merged, mode):
    req = replace(EDIT_REQUEST if edit else GEN_REQUEST, audio_mode=mode)
    fields = multi(merged, edit)
    text = checked(compile_response(req, fields))
    assert ("<Video 1>" in text) == edit
    assert ("<Subject 2>" in text) == (not merged)
    assert "<Picture 1>" in text and "<Picture 2>" in text
    rejected(compile_response(replace(req, pictures=PICTURES), fields))
    rejected(compile_response(replace(req, pictures=PICTURES[:1]), fields))


@pytest.mark.parametrize("punct", ["", ".", ",", ";", ":", "!"])
def test_prefix_stripping(punct):
    fields = multi()
    marker = "The target video is an edited version of <Video 1>"
    fields["summary"] = ("[video editing] [video editing + reference generation] " + marker + punct + " ") * 2 + fields[
        "summary"
    ]
    text = checked(compile_response(EDIT_REQUEST, fields))
    assert text.count(marker) == 1 and text.count("[video editing") == 1


@pytest.mark.parametrize("field", ["summary", "detailed_description"])
def test_edit_vocabulary_and_labels(field):
    fields = multi()
    line = "Two editors replace the original captions with edited titles and added credits."
    fields[field] += " " + line
    assert line in checked(compile_response(EDIT_REQUEST, fields))
    for bad in ("<Video 1>", "<Picture 2>"):
        rejected(compile_response(EDIT_REQUEST, {**fields, field: fields[field] + " " + bad}))


def test_definition_closure():
    for key in ("summary", "detailed_description"):
        fields = multi(False)
        fields[key] = fields[key].replace("<Subject 2>", "")
        rejected(compile_response(EDIT_REQUEST, fields))
    fields = multi()
    fields["subjects"][0]["references"].pop()
    fields["summary"] += " <Picture 2>"
    rejected(compile_response(EDIT_REQUEST, fields))
    for bad in ["<Subject 2>", "<Picture 0>", "<picture 1>", "<Video 2>", "<Subject x>"]:
        rejected(compile_response(CoreRequest("t2v", SUMMARY), dict(GEN, summary=SUMMARY + bad)))
    fields = multi()
    fields["subjects"][0]["id"] = "<Subject 4>"
    rejected(compile_response(EDIT_REQUEST, fields))


def test_free_form_and_sparse_reference_constraints():
    fields = multi(merged=False)
    req = replace(EDIT_REQUEST, original="Use these two pictures to change the objects on the counter.")
    fields["subjects"][1]["source_target"] = "the small container next to the sphere"
    checked(compile_response(req, fields))
    binding = {"picture": "<Picture 2>", "role": "object", "target": "blue box", "operation": "replacement"}
    bound = replace(req, bindings=[binding])
    checked(compile_response(bound, fields))
    fields["subjects"][1].update(operation="identity_reference", source_target=None)
    checked(compile_response(req, fields))
    rejected(compile_response(bound, fields))


def test_structured_targets_are_distinct_without_retention_text():
    fields = multi(merged=True)
    req = replace(EDIT_REQUEST, original="Use both pictures.")
    bindings = [{"target": "first item"}, {"target": "second item"}]
    rejected(compile_response(replace(req, bindings=bindings), fields))
    checked(compile_response(req, fields))


def test_explicit_entities_require_exact_coverage():
    single = replace(EDIT_REQUEST, pictures=PICTURES[:1], bindings=[{"entities": []}])
    pair = replace(single, bindings=[{"entities": ["ball", "box"]}])
    fields = multi()
    fields["subjects"][0]["references"] = ["<Picture 1>"]
    checked(compile_response(single, fields))
    rejected(compile_response(pair, fields))
    fields = multi(False)
    fields["subjects"][1]["references"] = ["<Picture 1>"]
    checked(compile_response(pair, fields))
    rejected(compile_response(single, fields))


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize(
    "key,bad",
    [
        ("id", 1),
        ("type", {}),
        ("operation", []),
        ("references", ["<Picture 1>", 2]),
    ],
)
def test_subject_required_fields(editing, key, bad):
    req = EDIT_REQUEST if editing else GEN_REQUEST
    fields = multi(edit=editing)
    record = fields["subjects"][0]
    del record[key]
    rejected(compile_response(req, fields))
    record[key] = bad
    rejected(compile_response(req, fields))


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize("operation", ["identity_reference", "attribute_transfer"])
def test_nonreplacement_target_schema(editing, operation):
    req = EDIT_REQUEST if editing else GEN_REQUEST
    fields = multi(edit=False)
    record = fields["subjects"][0]
    record["operation"] = operation
    (rejected if editing else checked)(compile_response(req, fields))
    for bad in ("the ball", "", {}, 1):
        record["source_target"] = bad
        rejected(compile_response(req, fields))
    record["source_target"] = None
    (checked if editing else rejected)(compile_response(req, fields))
    record["unexpected"] = None
    rejected(compile_response(req, fields))


def test_replacement_requires_target_string():
    fields = multi()
    record = fields["subjects"][0]
    del record["source_target"]
    rejected(compile_response(EDIT_REQUEST, fields))
    for bad in (None, "  ", {}, 1, "N/A", "a\nb", "placeholder", "<Subject 1>"):
        record["source_target"] = bad
        rejected(compile_response(EDIT_REQUEST, fields))


def test_binding_uses_supplied_target_without_lexical_matching():
    fields = multi()
    binding = {"role": "object", "operation": "replacement", "target": "the red sphere"}
    text = checked(compile_response(replace(EDIT_REQUEST, bindings=[binding]), fields))
    assert "replace the red sphere in <Video 1>" in text
