"""Visual continuity for exhibition portraits, clothes and held objects."""

import base64
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from .direction import prop_action, render_prompt
from .pe import Performance

WEB = Path(__file__).with_name("web")
CARDS = {card["id"]: card for card in json.loads((WEB / "avatars.json").read_text(encoding="utf-8"))}
PROPS = {path.stem: path for path in (WEB / "props").glob("*.jpg")}


def prop_image(message):
    key = message["id"]
    if key == "upload":
        source = BytesIO(base64.b64decode(message["image"].split(",", 1)[1], validate=True))
    else:
        source = PROPS[key]
    with Image.open(source) as image:
        return image.convert("RGB")


class Stage:
    def __init__(self, avatar: str):
        self.card = CARDS[avatar].copy()
        with Image.open(WEB / "worlds" / f"{avatar}.jpg") as portrait:
            self.portrait = portrait.convert("RGB")
        self.frame = self.identity = self.portrait
        self.items = {}
        self.kept_outfit = ""
        self.accessory = False
        self.changing = False
        self.hold_clips = 0

    @property
    def references(self):
        return (self.identity, *(self.items[k][1] for k in ("wear", "hold") if k in self.items))

    def change(self, message):
        slot = message["type"]
        kind = "acc" if message["id"].startswith("acc-") else slot
        text = message["text"]
        image = prop_image(message)
        description = message.get("action") or ("the supplied outfit" if kind == "wear" else "the supplied item")
        if kind == "hold":
            self.hold_clips = 2
            line = "你已拿在手里，向访客展示并介绍一下它。"
        else:
            if kind == "acc":
                if "wear" in self.items and not self.accessory:
                    self.kept_outfit = self.items["wear"][0]
                line = "你已经戴上了新配饰，开心地说一句。"
            else:
                self.kept_outfit = ""
                line = "你已经换上了访客送来的新衣服，开心地夸一夸这身衣服。"
            self.accessory = kind == "acc"
            self.identity = self.portrait
            self.changing = True
        if message["id"] == "upload":
            line += "不要猜测颜色或款式。"
        self.items[slot] = description, image
        self.card[slot] = text
        action = prop_action(kind, description, wearing="wear" in self.items)
        return f"（访客给你发来图片，说：{text}。{line}）", action

    def advance(self, tail):
        # A completed outfit change anchors the appearance of subsequent clips.
        if self.changing and tail is not None:
            self.identity = tail
            self.changing = False
        if self.hold_clips:
            self.hold_clips -= 1
            if not self.hold_clips:
                del self.items["hold"], self.card["hold"]

    def prompt(self, part: Performance) -> str:
        descriptions = {key: value for key, (value, _) in self.items.items()}
        return render_prompt(self.card, part, accessory=self.accessory, kept_outfit=self.kept_outfit, **descriptions)
