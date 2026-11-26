from unittest.mock import MagicMock, patch

from local_rag.llm import stream_answer


def test_stream_answer_yields_chunks():
    fake_chunks = [
        {"response": "Hello"},
        {"response": " world"},
        {"response": "!"},
    ]

    with patch("local_rag.llm.ollama.Client") as MockClient:
        mock_client = MagicMock()
        mock_client.generate.return_value = iter(fake_chunks)
        MockClient.return_value = mock_client

        result = "".join(stream_answer("say hi"))

    assert result == "Hello world!"
    mock_client.generate.assert_called_once()
    # confirm we passed stream=True
    assert mock_client.generate.call_args.kwargs["stream"] is True