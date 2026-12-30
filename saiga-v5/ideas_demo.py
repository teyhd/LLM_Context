"""Offline recommendation example. Fictional data; no model, network or file I/O."""
import json

from ideas_pack import prepare, shortlist


def demo():
    review = {
        "schema": 1,
        "chat_id": -1,
        "coverage": dict(complete=True, coverage_complete=True, scanned=3,
                         unavailable=0, unavailable_chats=0, continuation=None,
                         scope_chat_count=1, media=0),
        "entries": [
            dict(message_id=1, decision="dated_only", label="Разовая игра"),
            dict(message_id=2, decision="uncertain", label="Непроверенный сеанс"),
            dict(message_id=3, decision="format_only", review=dict(
                key="sounds", tags=["indoor", "games", "freeplan"], hint="Тест",
                activity="угадать предмет по звуку",
                who="Саша", turns=["Придумай игру на вечер.", "На улице или дома?",
                                   "Дома. Только без покупок.",
                                   "Закрой глаза, а я пошуршу чем-нибудь на кухне. Угадаешь чем?"])),
        ],
        "guards": [],
    }
    challenges = [dict(id="change", user_turns=["Передумали, пойдём гулять."],
                       criterion="Учитывает смену места")]
    formats, rows, summary = prepare(review, challenges)
    first = shortlist(formats, require_tags=["indoor", "freeplan"])
    changed = shortlist(formats, require_tags=["outdoor"])
    if len(rows) != 1 or len(first) != 1 or changed or summary["training_allowed"]:
        raise RuntimeError("unexpected selection or training permission")
    return dict(reviewed=len(review["entries"]), eligible=first, after_change=changed,
                synthetic_examples=len(rows), optimizer_steps=0)


if __name__ == "__main__":
    print(json.dumps(demo(), ensure_ascii=False))
