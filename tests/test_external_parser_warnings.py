"""The frozen upstream AST reader is independent of global warning configuration."""

import warnings

from proctor_forge.external import decode_calls

CALL_WITH_INVALID_ESCAPE = 'path_tool(path="C:\\data")'
EXPECTED = [{"tool": "path_tool", "args": {"path": "C:\\data"}}]


def test_invalid_escape_call_decodes_the_same_under_error_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        baseline = decode_calls(CALL_WITH_INVALID_ESCAPE)
    assert baseline == EXPECTED
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert decode_calls(CALL_WITH_INVALID_ESCAPE) == baseline


def test_invalid_escape_call_decodes_under_process_wide_error_warnings() -> None:
    # This is a no-op when pytest itself was not started with PYTHONWARNINGS=error;
    # the CI command for this lane runs the file both ways.
    assert decode_calls(CALL_WITH_INVALID_ESCAPE) == EXPECTED


def test_non_call_input_still_returns_none_under_error_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert decode_calls("not a call") is None
