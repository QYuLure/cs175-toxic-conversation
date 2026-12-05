"""Identical, original-character prefix truncation for both final classifiers."""
MAX_TOKENS = 128


def retain_text(text, tokenizer, max_tokens=MAX_TOKENS):
    """Keep the earliest WordPieces within budget, including two special tokens.

    Use offsets rather than decoding, so baseline punctuation/case remain intact.
    Re-tokenize the substring to guard against cutting inside a word changing tokens.
    """
    if max_tokens < 4 or max_tokens > 512:
        raise ValueError('Token budget must be between 4 and 512')
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False)
    budget = max_tokens - tokenizer.num_special_tokens_to_add(pair=False)
    if len(encoded['input_ids']) <= budget:
        return text
    end = encoded['offset_mapping'][budget - 1][1]
    kept = text[:end]
    while len(tokenizer(kept, add_special_tokens=True)['input_ids']) > max_tokens:
        kept = kept[:-1]
    return kept
