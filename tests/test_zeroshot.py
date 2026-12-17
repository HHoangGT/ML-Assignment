import torch

from zeroshot import build_prompts, class_weights, classify


def test_prompts_follow_the_label_order_and_the_given_spelling() -> None:
    prompts = build_prompts(
        ["Abyssinian", "American Bulldog", "Bengal"],
        ["a {}.", "the {}."],
        class_names=["Abyssinian", "Bengal", "american bulldog"],
    )
    assert prompts == [
        ["a Abyssinian.", "the Abyssinian."],
        ["a american bulldog.", "the american bulldog."],
        ["a Bengal.", "the Bengal."],
    ]


def test_a_class_can_have_its_own_prompt() -> None:
    prompts = build_prompts(["blast", "normal"], ["a leaf with {}."], class_prompts={"normal": "a healthy leaf."})
    assert prompts == [["a leaf with blast."], ["a healthy leaf."]]


def test_the_length_of_an_embedding_has_no_influence() -> None:
    first = torch.tensor([[100.0, 0.0], [0.0, 1.0]])  # without normalisation the mean follows the long one
    second = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    weights = class_weights([first, second])
    torch.testing.assert_close(weights, torch.tensor([[0.5**0.5, 0.5**0.5], [1.0, 0.0]]))
    assert classify(torch.tensor([[50.0, 40.0], [0.5, 0.1]]), weights).tolist() == [0, 1]
