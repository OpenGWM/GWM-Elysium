"""Shot continuity and reference slots in the portrait renderer."""

import json
from pathlib import Path

from gwm_elysium.avatar import direction
from gwm_elysium.avatar.direction import prop_action, render_prompt
from gwm_elysium.avatar.pe import Performance

CARDS = json.loads((Path(direction.__file__).parent / "web/avatars.json").read_text())
HOST = next(card for card in CARDS if card["id"] == "av-room")
JACKET = "a light-blue classic denim jacket"
APPLE = "one shiny red apple with a small leaf on the stem"


def test_speaking_starts_immediately_unless_an_outfit_change_leads():
    turn = Performance("今天过得怎么样？", "nod_smile", HOST["sound"])
    question = render_prompt(HOST, turn)
    assert (
        question.index("At 00:00.000")
        < question.index("<d>[Chinese] 今天过得怎么样？</d>")
        < question.index("She nods")
    )
    assert "No subtitles, captions or on-screen text." in question
    assert "Douyin vlog" not in question
    assert "retention_analysis:" not in question

    change = Performance("哇这件牛仔外套好清爽呀，", prop_action("wear", JACKET), HOST["sound"])
    dressed = render_prompt(HOST, change, wear=JACKET)
    assert HOST["outfit"] not in dressed
    assert "within the first second" in dressed
    assert dressed.index("magically transforms") < dressed.index("Then the girl") < dressed.index(change.line + "</d>")


def test_holding_keeps_an_existing_outfit_in_its_own_slot():
    apple = Performance("你看这个苹果红彤彤的，", prop_action("hold", APPLE, wearing=True))
    dressed = render_prompt(HOST, apple, wear=JACKET, hold=APPLE)
    assert "<Subject 2> is the outfit" in dressed
    assert "<Subject 3> is the one shiny red apple" in dressed
    assert "holds up the item shown in <Picture 4>" in dressed
    assert "within the first second" not in dressed
    assert "she is wearing this exact garment" in dressed
    plain = render_prompt(HOST, Performance(action=prop_action("hold", APPLE)), hold=APPLE)
    assert "holds up the item shown in <Picture 3>" in plain and "<Picture 4>" not in plain
    assert "no talking" in plain and "<d>" not in plain


def test_accessories_keep_the_last_outfit_and_do_not_change_spoken_pronouns():
    glasses = "a pair of glasses"
    host = dict(HOST, gender="male")
    line = "She said 你好。"
    prompt = render_prompt(
        host,
        Performance(line, prop_action("acc", glasses)),
        wear=glasses,
        accessory=True,
        kept_outfit=JACKET,
    )
    assert "the light-blue classic denim jacket he changed into earlier" in prompt
    assert "within the first second the exact accessory" in prompt
    assert "He touches it lightly" in prompt
    assert f"<d>[Chinese] {line}</d>" in prompt


def test_implicit_outfit_and_explicit_camera_move():
    host = dict(HOST)
    host.pop("outfit")
    shot = render_prompt(host, Performance(action="The camera zooms out."), wear=JACKET)
    assert HOST["outfit"] not in shot and "denim jacket" in shot
    assert HOST["camera"] not in shot
