from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast


@pytest.fixture
def chunk_tokenizer(monkeypatch):
    # An offline WordPiece tokenizer with a deliberately small model context.
    backend = Tokenizer(WordPiece({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "astro": 3,
                                   "##physics": 4, "tail": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = BertPreTokenizer()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    model = SimpleNamespace(tokenizer=tokenizer, max_seq_length=16)
    monkeypatch.setattr("src.processing.chunker.load_model", lambda: model)
    return tokenizer
