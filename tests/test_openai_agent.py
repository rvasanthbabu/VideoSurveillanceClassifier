from video_surveillance_classifier.openai_agent import extract_response_text, parse_analysis_response


def test_parse_analysis_response_uses_output_text():
    class Response:
        output_text = '{"analysis_version":"test"}'

    assert parse_analysis_response(Response()) == {"analysis_version": "test"}


def test_extract_response_text_from_output_items():
    response = {
        "output": [
            {
                "content": [
                    {"text": "hello"},
                    {"text": " world"},
                ]
            }
        ]
    }

    assert extract_response_text(_DictResponse(response)) == "hello world"


class _DictResponse:
    def __init__(self, values):
        self.output = values["output"]
