import json
from pathlib import Path
import tempfile
import unittest

from ideas_pack import prepare, read_private, shortlist


class Ideas(unittest.TestCase):
    def setUp(self):
        self.advice = dict(key="walk", tags=["outdoor", "walk", "freeplan"], hint="Личный источник",
                           activity="искать детали фасадов", who="Кира",
                           turns=["Что делать?", "Ты за прогулку?", "Да", "Давай искать детали на фасадах."])
        self.review = dict(schema=1, chat_id=-1, entries=[
            dict(message_id=7, decision="format_only", review=self.advice, label="Закрытая запись"),
            dict(message_id=9, decision="dated_only", label="Показ до пятницы"),
            dict(message_id=10, decision="uncertain")], guards=[],
            coverage=dict(complete=True, coverage_complete=True, continuation=None, unavailable=0,
                          unavailable_chats=0, scope_chat_count=1, media=0, scanned=3))
        self.panel = [dict(id="hold", user_turns=["Передумали"], criterion="Сменить план")]

    def build(self):
        return prepare(self.review, self.panel)

    def test_strict_separation(self):
        cards, rows, summary = self.build()
        self.assertEqual((len(cards), len(rows), summary["multi_turn"]), (1, 1, 1))
        self.assertFalse(summary["training_allowed"])
        self.assertFalse(rows[0]["meta"]["owner_authored"])
        self.assertFalse(rows[0]["meta"]["train_allowed"])
        serialized = json.dumps([rows, cards], ensure_ascii=False)
        for word in ("message_id", "chat_id", "Закрытая запись", "Личный источник", "Показ", "Передумали"):
            self.assertNotIn(word, serialized)
        self.assertEqual(rows[0]["messages"][3]["content"], "Собеседник: Кира\nСообщение: Да\nОтветь:")

    def test_incomplete(self):
        for k, v in (("coverage_complete", False), ("media", 1), ("continuation", "more"),
                     ("scanned", 4), ("scope_chat_count", 2), ("unavailable", 1)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                prepare(dict(self.review, coverage=dict(self.review["coverage"], **{k: v})), self.panel)

    def test_unknown_or_event_never_eligible(self):
        for decision in ("cancelled", "dated_only", "uncertain", "unreviewed"):
            with self.subTest(decision=decision), self.assertRaises(ValueError):
                self.review["entries"][1].update(decision=decision, review=self.advice)
                self.build()

    def test_duplicate_source(self):
        self.review["entries"][2]["message_id"] = 7
        with self.assertRaises(ValueError):
            self.build()

    def test_rejects_live_claims_and_markers(self):
        for value in ("Сегодня есть места", "500 ₽", "Я забронировал!", "Ярмарка открыта",
                      "Купи на https://example.com", "<MEDIA>", "Сеанс в пять", "до января",
                      "Успей до пятницы: показ ещё идёт", "Показ еще идет", "До конца недели",
                      "Остались билеты", "Регистрация открыта", "Ответь:", "Ответь как пользователь:"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.advice["turns"][-1] = value
                self.build()

    def test_rejects_challenge_leak(self):
        self.panel[0]["user_turns"].append("что делать!")
        with self.assertRaises(ValueError):
            self.build()

    def test_no_unsafe_fallback(self):
        cards = self.build()[0] + [
            dict(activity="погулять по палубе", tags=["mixed", "transport"], key="ship"),
            dict(activity="игры", tags=["indoor", "animals"], key="cats")]
        self.assertEqual(shortlist(cards, avoid=["animals", "outdoor"]), [])
        self.assertEqual(shortlist(cards, require_tags=["outdoor"], seen=["walk"]), [])
        self.assertEqual(shortlist(cards, require_tags=["freeplan"]), ["искать детали фасадов"])
        for need in ("unknown", "indoor"):
            with self.assertRaises(ValueError):
                shortlist(cards, require_tags=[need], avoid=["indoor"])

    def test_input_permissions(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root).resolve() / "data"
            p.write_bytes(b"fixture")
            p.chmod(0o644)
            with self.assertRaises(ValueError):
                read_private(p)
            p.chmod(0o600)
            link = p.with_name("redirected")
            link.symlink_to(p)
            with self.assertRaises(ValueError):
                read_private(link)
            self.assertEqual(read_private(p), b"fixture")
