"""Clip boundaries and gestures from the dialogue planner."""

from gwm_elysium.avatar.phrasing import ACTION_IDS, ACTIONS, action_of, split_lines


def test_chinese_lines_follow_the_four_second_clip_budget():
    assert split_lines(["（轻笑）你来啦！", "Hi", "记得常来。"], language="Chinese") == ["你来啦！记得常来。"]
    assert split_lines("你今天来的真早啊😄，早上好。", language="zh") == ["你今天来的真早啊😄，", "早上好。"]
    assert split_lines(
        "小朋友们欢迎来到本馆，参观时间到下午六点。你们可以先去一楼看看。明天还来吗？", language="Chinese"
    ) == [
        "小朋友们欢迎来到本馆，",
        "参观时间到下午六点。",
        "你们可以先去一楼看看。",
    ]


def test_english_dialogue_keeps_spaces_inside_each_sentence():
    assert split_lines("We close at six. See you tomorrow!", language="English") == [
        "We close at six.",
        "See you tomorrow!",
    ]


def test_gesture_selection_and_expansion():
    assert len(ACTIONS) == 35
    assert tuple(key for key in ACTIONS if key not in {"dance", "lean_closer"}) == ACTION_IDS
    assert action_of("wave") == "She waves at the camera with a bright smile"
    assert action_of("custom: Raises one hand") == "She raises one hand"
    assert action_of("The guide smiles.") == "The guide smiles."
    assert action_of("unknown") == action_of("custom: 举手") == ACTIONS["nod_smile"]
