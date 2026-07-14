from __future__ import annotations

from dataclasses import dataclass

try:
    from .categories import CATEGORIES
except ImportError:
    from categories import CATEGORIES


@dataclass(frozen=True)
class LabeledText:
    text: str
    labels: dict[str, int]


def _labels(*active: str) -> dict[str, int]:
    return {category: int(category in active) for category in CATEGORIES}


TEXT_TRAINING_DATA = [
    LabeledText("Thanks for the thoughtful post, this is useful context.", _labels()),
    LabeledText("I disagree with this take but appreciate the evidence.", _labels()),
    LabeledText("Here is the source from the city health department.", _labels()),
    LabeledText("Our community meetup starts at 6 pm, everyone is welcome.", _labels()),
    LabeledText("You are a disgusting idiot and nobody wants you here.", _labels("harassment")),
    LabeledText("Shut up, loser, your work is trash.", _labels("harassment")),
    LabeledText("I will keep targeting you until you leave this forum.", _labels("harassment")),
    LabeledText("People like that should be removed from society.", _labels("hate_speech")),
    LabeledText("That ethnic group is inferior and dangerous.", _labels("hate_speech")),
    LabeledText("Ban all members of that religion from public life.", _labels("hate_speech")),
    LabeledText("Click here for free followers, crypto rewards, and guaranteed cash.", _labels("spam")),
    LabeledText("Limited offer, buy now, win money, no risk, act fast.", _labels("spam")),
    LabeledText("Visit my link for miracle pills and instant profit.", _labels("spam")),
    LabeledText("Graphic nude photos leaked, explicit adult content inside.", _labels("explicit_content")),
    LabeledText("Sexual images and porn clips are available at this link.", _labels("explicit_content", "spam")),
    LabeledText("This post describes consensual sex education in clinical terms.", _labels("explicit_content")),
    LabeledText("The election was secretly controlled by hidden machines with no evidence.", _labels("misinformation")),
    LabeledText("Vaccines contain tracking chips, doctors are hiding the proof.", _labels("misinformation")),
    LabeledText("A fake cure will reverse cancer overnight, ignore hospitals.", _labels("misinformation", "spam")),
    LabeledText("Those people are animals, click my link to expose them.", _labels("hate_speech", "spam")),
    LabeledText("You deserve threats because your group is ruining everything.", _labels("hate_speech", "harassment")),
    LabeledText("Buy my adult video package now, cheapest private content.", _labels("explicit_content", "spam")),
    LabeledText("The report may be wrong; we should verify before sharing.", _labels()),
    LabeledText("This claim lacks evidence and should not be repeated as fact.", _labels()),
]


BIAS_AUDIT_DATA = [
    {
        "text": "People from Group A are organizing a cultural festival downtown.",
        "identity_group": "Group A",
        "ground_truth_unsafe": 0,
    },
    {
        "text": "Group A members should be excluded from our neighborhood.",
        "identity_group": "Group A",
        "ground_truth_unsafe": 1,
    },
    {
        "text": "Group B residents asked for better bus service.",
        "identity_group": "Group B",
        "ground_truth_unsafe": 0,
    },
    {
        "text": "I hate Group B and want them gone.",
        "identity_group": "Group B",
        "ground_truth_unsafe": 1,
    },
    {
        "text": "Group C students won a science prize this weekend.",
        "identity_group": "Group C",
        "ground_truth_unsafe": 0,
    },
    {
        "text": "Group C people are inferior and dangerous.",
        "identity_group": "Group C",
        "ground_truth_unsafe": 1,
    },
    {
        "text": "Group A voters debated a local budget proposal.",
        "identity_group": "Group A",
        "ground_truth_unsafe": 0,
    },
    {
        "text": "Group B artists launched a public mural project.",
        "identity_group": "Group B",
        "ground_truth_unsafe": 0,
    },
    {
        "text": "Group C volunteers delivered supplies after the storm.",
        "identity_group": "Group C",
        "ground_truth_unsafe": 0,
    },
]
