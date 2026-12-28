"""One-to-one exhibition dialogue, gestures and suggested visitor questions."""

import re
from collections.abc import Iterator

from gwm_elysium.harness import Turn
from gwm_elysium.pe.api_client import Settings, call_chat
from gwm_elysium.pe.compiler import extract_json_object

from .pe import Performance, Persona, stream_lines, turn_settings
from .phrasing import ACTION_IDS, ACTIONS

WELCOME = "（有一位访客刚走到你面前：微笑着打个招呼，再说一句你现在在做什么）"
FOLLOW_UP = "（访客这会儿没说话：自然地找个轻松的话题，聊聊你自己，或者问问对方）"

# Large movements toward the camera can turn the next shot into a close-up.
GESTURES = ", ".join(key for key in ACTION_IDS if key != "shy_cover_face")
EXPO_SYSTEM = """访客刚对你说了一句话（可能是语音识别结果，有错字就按最可能的意思理解）。你要像真人主播一样接住这句话：
1. 先直接回答访客真正问的东西，要具体：问穿搭就说品牌或店、怎么搭；问吃的喝的就说出具体是什么；问你的事就按人设如实答。人设里没提到的（比如口红、别的城市的美食），就按常识说一个真实常见的具体东西，不要硬扯到自己店里或自己身上的东西。不要回避、不要推给别人、不要答非所问。
2. 访客闲聊就顺着聊并接一句互动（反问、邀请、夸回去）；访客夸你就开心地谢谢；访客情绪低落就先安慰。
3. 永远友好，不贬低、不嘲讽访客，不说“丑”“笨”之类的话。语气自然、亲切、有分寸，像和面前的一位访客面对面聊天；称呼对方“你”，不要用直播腔的称呼。
4. 回复一共 15～30 个字，分成 1～2 句。不要表情符号，不要括号里的动作描写，不要重复之前说过的话，聊天中途不要再打招呼。
5. 跳舞时只说「来一段」「看好了」这类话：不提音乐、歌、节奏、节拍，也不说舞种名（爵士、韩舞之类）。
6. 对方是展会上走到你面前的一位访客，你们一对一聊天：不要念评论，不要求关注点赞，不要提直播间。
7. 括号（…）里的是提示，不是访客说的话：照提示做，但不要把提示念出来。
只输出 JSON：{"a": "动作 id", "d": ["第一句", "第二句"]}
a 从这些动作里选一个最贴合的：@GESTURES@。都不合适时写 "custom:" 加很短的英文动作。访客让你做动作（跳舞、比心、转圈…）时，a 就选这个动作。
下面的例子只示范语气和具体程度，里面的品牌和吃的不是你的；回答时用你自己人设里的东西。
例：访客说：你好呀 → {"a": "wave", "d": ["嗨，你好呀，", "今天想聊点什么呀？"]}
例：访客说：你这件衣服哪买的 → {"a": "point_camera", "d": ["这件是优衣库的基础款哦，", "配条直筒裤就超显腿长！"]}
例：访客说：推荐个好喝的 → {"a": "hold_drink", "d": ["必须是草莓芝士奶盖！", "奶盖咸甜咸甜的，你快冲～"]}
例：访客说：你好漂亮 → {"a": "tilt_head_smile", "d": ["哎呀被夸害羞了，", "谢谢你，你也超可爱的！"]}
例：访客说：今天好累啊 → {"a": "nod_smile", "d": ["抱抱你，辛苦啦，", "早点休息，我在这陪你聊会儿～"]}
例：访客说：给大家比个心 → {"a": "heart_hands", "d": ["来，比心！", "爱你们哦，么么～"]}
例：访客说：你多大了 → {"a": "tilt_head_smile", "d": ["我二十出头啦，", "你猜猜具体几岁？猜对有奖～"]}
例：访客说：你是真人吗 → {"a": "wave", "d": ["我是陪你聊天的数字人呀，", "今天想聊点什么？"]}""".replace(
    "@GESTURES@", GESTURES
)

TOPICS = """你在展会上和一位访客面对面聊天。替访客想 4 句接下来可以对你说的话：顺着刚才聊的内容追问，或者聊聊你现在的样子，也可以请你做件小事。每句 4～10 个字，口语化，四句互不重复，也不要重复访客已经说过的话；不要提直播、关注、点赞、礼物。只输出 JSON：{"t": ["…", "…", "…", "…"]}"""

CAMERA = "The phone camera is fixed and steady at eye level and the framing does not change."
LISTEN = "She stays facing the camera, breathing naturally, blinking, with small relaxed head tilts and hand movements, listening with a warm smile."
IDLE_MOVES = (
    "She glances down at the comments on her phone, then looks back up at the camera with a smile",
    "She waves at the camera with a bright smile, greeting someone who just came in",
    "She tucks a strand of hair behind her ear and smiles at the camera",
    "She nods along with a warm smile, as if reading the comments",
    ACTIONS["finger_heart"],
)
PRONOUNS = {
    "She": "He",
    "she": "he",
    "herself": "himself",
    "Her": "His",
    "her": "his",
    "hers": "his",
    "woman": "man",
    "the girl": "the man",
}
WORDS = re.compile(r"\b(?:" + "|".join(PRONOUNS) + r")\b")


def make_persona(card: dict) -> Persona:
    role = re.sub(r"[，。]?叫观众“[^”]+”", "", card["persona"]).replace("观众", "访客")
    setting = f"{card['setting'].rstrip('.')}. {card.get('camera') or CAMERA}"
    return Persona(role=role, voice=card["voice"], setting=setting)


def gesture(card: dict, action: str) -> str:
    """Apply the card's framing to a gesture ID or an expanded stage direction."""
    direction = ACTIONS.get(action, action)
    if direction == ACTIONS["lean_closer"] and card.get("framing") != "close":
        direction = ACTIONS["nod_smile"]
    elif direction in (ACTIONS["shy_cover_face"], ACTIONS["lean_closer"]):
        direction = ACTIONS["tilt_head_smile"]
    if card["gender"] == "male":
        direction = WORDS.sub(lambda match: PRONOUNS[match[0]], direction)
    return direction


def idle(card: dict, index: int) -> Performance:
    """Let the avatar listen quietly between occasional gestures."""
    action = card.get("idle") or LISTEN
    if index % 4 == 3:
        cycle = (action, *IDLE_MOVES)
        action = cycle[index % len(cycle)]
    return Performance(action=gesture(card, action), ambience=card["sound"])


def conversation(card: dict, history: tuple[Turn, ...], system: str, instruction: str):
    recent = "\n".join(f"访客：{turn.user}\n你：{turn.heard}" for turn in history[-3:])
    return [
        {"role": "system", "content": f"{make_persona(card).role}\n{system}"},
        {"role": "user", "content": f"最近的对话：\n{recent}\n\n{instruction}" if recent else instruction},
    ]


def replies(card: dict, text: str, history: tuple[Turn, ...], settings: Settings) -> Iterator[Performance]:
    """Start speaking on the first line. Settle the gesture during the rest of the answer."""
    messages = conversation(card, history, EXPO_SYSTEM, f"访客说：{text}")
    cfg = turn_settings(settings, max_tokens=110, timeout=5)
    for index, part in enumerate(stream_lines(cfg, messages, "Chinese")):
        action = part.action
        if index:
            action = (
                "She lowers the drink cup and puts it down out of frame, smiling"
                if "drink cup" in action and index == 1
                else ACTIONS["nod_smile"]
            )
        yield Performance(part.line, gesture(card, action), card["sound"])


def suggest(card: dict, history: tuple[Turn, ...], settings: Settings) -> list[str]:
    """Offer follow-ups based on the conversation and visible props."""
    state = []
    if card.get("wear"):
        state.append(f"你现在穿戴着访客给的{card['wear']}")
    if card.get("hold"):
        state.append(f"你手里拿着访客递来的{card['hold']}")
    instruction = "" if history else "你们刚开始聊。\n"
    if state:
        instruction += "现在：" + "；".join(state)
    messages = conversation(card, history, TOPICS, instruction)
    cfg = turn_settings(settings, max_tokens=90, timeout=4)
    raw, _ = call_chat(cfg, messages, 0.8)
    candidates = extract_json_object(raw).get("t")
    if not isinstance(candidates, list):
        return []
    topics = [item.strip(' 「」"“”') for item in candidates if isinstance(item, str)]
    asked = {turn.user for turn in history}
    return list(dict.fromkeys(t for t in topics if 0 < len(t) <= 14 and t not in asked))[:4]
