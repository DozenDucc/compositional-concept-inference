"""Frozen T5 text encoder used by the language-conditioned FTL-IGM baseline (loaded on first use)."""
import torch

_T5 = {}


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _t5():
    if not _T5:
        from transformers import T5EncoderModel, T5Tokenizer
        _T5['tokenizer'] = T5Tokenizer.from_pretrained("google/flan-t5-base")
        _T5['model'] = T5EncoderModel.from_pretrained("google/flan-t5-base").to(_device()).eval()
    return _T5['tokenizer'], _T5['model']


@torch.no_grad()
def t5_embedding(text):
    """Mean-pooled T5 embedding of a text, shape [1, 768]."""
    tokenizer, model = _t5()
    tokens = tokenizer(text, return_tensors="pt").input_ids.to(_device())
    return model(tokens).last_hidden_state.mean(axis=1).reshape(1, -1)


def t5_dummy_embedding():
    """Embedding of the empty string, the unconditional input for classifier-free guidance."""
    return t5_embedding('')
