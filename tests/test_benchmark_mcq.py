from simplemem.evolver.benchmarks.base import accuracy_with_choices
from simplemem.evolver.benchmarks.metrics import mcq_accuracy_with_text
from EvolveMem.evolvemem.benchmarks.base import accuracy_with_choices as evolve_accuracy_with_choices
from EvolveMem.evolvemem.benchmarks.metrics import mcq_accuracy_with_text as evolve_mcq_accuracy_with_text


CHOICES = {
    "A": "Apple slices",
    "B": "Peanut brittle",
    "C": "Rice crackers",
    "D": "Plain yoghurt",
}


def test_accuracy_with_choices_rejects_multiple_options():
    assert accuracy_with_choices("B", "B", CHOICES) == 1.0
    assert accuracy_with_choices("Peanut brittle", "B", CHOICES) == 1.0
    assert accuracy_with_choices("Rice crackers", "B", CHOICES) == 0.0
    assert accuracy_with_choices("B or C", "B", CHOICES) == 0.0
    assert accuracy_with_choices("Not peanut brittle, but rice crackers", "B", CHOICES) == 0.0
    assert evolve_accuracy_with_choices("Not peanut brittle, but rice crackers", "B", CHOICES) == 0.0
    assert accuracy_with_choices(
        "Apple slices, peanut brittle, rice crackers or plain yoghurt", "B", CHOICES
    ) == 0.0


def test_mcq_accuracy_with_text_rejects_multiple_options():
    assert mcq_accuracy_with_text("B", "B", CHOICES) == 1.0
    assert mcq_accuracy_with_text("Peanut brittle", "B", CHOICES) == 1.0
    assert mcq_accuracy_with_text("Rice crackers", "B", CHOICES) == 0.0
    assert mcq_accuracy_with_text("B or C", "B", CHOICES) == 0.0
    assert mcq_accuracy_with_text("Not peanut brittle, but rice crackers", "B", CHOICES) == 0.0
    assert evolve_mcq_accuracy_with_text("Not peanut brittle, but rice crackers", "B", CHOICES) == 0.0
    assert mcq_accuracy_with_text(
        "Apple slices, peanut brittle, rice crackers or plain yoghurt", "B", CHOICES
    ) == 0.0


def test_overlapping_option_text_does_not_reject_gold():
    choices = {"A": "Apple", "B": "Apple slices", "C": "Rice crackers"}
    assert accuracy_with_choices("Apple slices", "B", choices) == 1.0
    assert mcq_accuracy_with_text("Apple slices", "B", choices) == 1.0
