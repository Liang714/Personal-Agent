import pytest

from agent.core.intent import COMPLETE, CREATE, DELETE, DRAFT, parse_intent


@pytest.mark.parametrize(
    ("message", "action"),
    [
        ("add dentist event today at 5pm", CREATE),
        ("cancel the gym session", DELETE),
        ("mark the groceries task as done", COMPLETE),
        ("draft a reply to Dr. Park", DRAFT),
        ("帮我加一个明天下午三点的牙医预约", CREATE),
        ("幫我取消今天的健身", DELETE),
        ("幫我回覆這封信", DRAFT),
        ("내일 오후 3시 치과 예약 추가해줘", CREATE),
        ("장보기 할 일 완료로 표시해줘", COMPLETE),
        ("이 메일에 답장 써줘", DRAFT),
        ("tolong tambah temujanji doktor gigi esok", CREATE),
        ("batalkan sesi gym hari ini", DELETE),
        ("tolong balas emel ni", DRAFT),
        ("tomorrow 3pm dentist, 幫我加進 calendar", CREATE),
        ("can you tolong jadualkan meeting with Ali", CREATE),
        ("tomorrow 3pm dentist 예약 좀 해줘", CREATE),
    ],
)
def test_action_cues_in_four_languages_and_code_switching(message, action):
    intent = parse_intent(message)
    assert intent.actionable
    assert intent.allows(action)


@pytest.mark.parametrize("message", ["hello, are you working?", "謝謝你！", "加油！", "고마워요", "terima kasih"])
def test_small_talk_is_not_actionable(message):
    assert not parse_intent(message).actionable


def test_english_only_ablation_reproduces_v1_blind_spot():
    assert not parse_intent("帮我加一个明天的牙医预约", languages=("en",)).actionable
    assert parse_intent("帮我加一个明天的牙医预约").actionable


def test_intent_lists_only_requested_classes():
    intent = parse_intent("reply to m_boss saying thanks")
    assert intent.actions == {DRAFT}
    assert not intent.allows(DELETE)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("add 2 events", True),
        ("add both events", True),
        ("明天加兩個讀書時段", True),
        ("내일 회의 두 개 추가해줘", True),
        ("tambah dua mesyuarat esok", True),
        ("tambah kedua-dua mesyuarat", True),
        ("add an event at a random time", False),
        ("帮我加一个牙医预约", False),  # "one" is not a count above one
        # Times and dates are not counts (before the review every one of these was True, so
        # the duplicate cap was off for almost every scheduling request).
        ("add a dentist appointment tomorrow at 3pm", False),
        ("schedule lunch on 2026-12-20 at 12:30", False),
        ("book a call on 12/24 at 9 a.m.", False),
        ("add the review on the 3rd", False),
        ("明天下午3点加一个会议", False),
        ("十二月三号加一个会议", False),
        ("내일 3시에 회의 추가해줘", False),
        ("네, 내일 회의 추가해줘", False),  # "네" = "yes"
        ("tambah mesyuarat esok jam 3", False),
        ("add 2 meetings tomorrow at 3pm and 5pm", True),
        ("세 개 추가해줘", True),
    ],
)
def test_explicit_count(message, expected):
    assert parse_intent(message).explicit_count is expected


def test_latin_cues_match_whole_words_only():
    # "address" contains "add", "bookshelf" contains "book": neither is an action request.
    assert not parse_intent("what's the address of the bookshelf shop?").actionable
