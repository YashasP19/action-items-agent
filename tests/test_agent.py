from fastapi.testclient import TestClient

from main import ActionItem, app, extract, refine

client = TestClient(app)

NOTES = """Weekly sync
Alice will send the revised budget by Friday.
- [ ] Bob to book the venue before March 3
Action: review the security checklist by end of week
Carol: update the onboarding doc tomorrow
We talked about the roadmap for a while.
Please confirm the vendor contract by 2026-01-15.
"""


def test_extracts_owner_and_deadline():
    items = {i.task: i for i in extract(NOTES)}
    a = items["Send the revised budget"]
    assert a.owner == "Alice" and a.deadline.lower() == "friday"
    b = items["Book the venue"]
    assert b.owner == "Bob" and b.deadline.lower() == "march 3"


def test_unowned_item_and_chitchat_ignored():
    items = extract(NOTES)
    sec = next(i for i in items if "security checklist" in i.task)
    assert sec.owner is None and sec.deadline == "end of week"
    assert not any("roadmap" in i.task for i in items)


def test_iso_date():
    items = extract(NOTES)
    assert any(i.deadline == "2026-01-15" for i in items)


def test_empty_input():
    assert extract("") == []


def test_invoke_and_health():
    r = client.post("/invoke", json={"notes": NOTES}, headers={"X-Thread-Id": "t1"})
    body = r.json()
    assert r.status_code == 200
    assert body["thread_id"] == "t1" and body["count"] == len(body["items"]) >= 4
    assert client.get("/health").json()["status"] == "ok"


class FakeModel:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, prompt):
        return self.reply


def test_refine_adds_new_and_dedupes():
    found = extract(NOTES)
    reply = '{"items": [{"task": "Email legal", "owner": "Dan", "deadline": null},' \
            ' {"task": "send the revised budget", "owner": null, "deadline": null}]}'
    out = refine(NOTES, found, FakeModel(reply))
    assert len(out) == len(found) + 1
    assert out[-1] == ActionItem(task="Email legal", owner="Dan", deadline=None)


def test_refine_falls_back_on_garbage():
    found = extract(NOTES)
    assert refine(NOTES, found, FakeModel("not json")) == found
