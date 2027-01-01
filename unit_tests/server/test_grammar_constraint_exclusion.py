import pytest

from lightllm.server.core.objs.sampling_params import SamplingParams


@pytest.mark.parametrize(
    "first, second",
    [
        ("guided_grammar", "regular_constraint"),
        ("guided_grammar", "guided_json"),
        ("regular_constraint", "guided_json"),
    ],
)
def test_two_structured_output_constraints_are_rejected(first, second):
    values = {"guided_grammar": 'root ::= "a"', "regular_constraint": "a", "guided_json": '{"type": "object"}'}

    with pytest.raises(ValueError, match="can not be used in same time"):
        SamplingParams().init(tokenizer=None, **{first: values[first], second: values[second]})
