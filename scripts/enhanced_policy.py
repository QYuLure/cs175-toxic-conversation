"""Turn-balanced original-text truncation, independent of labels."""
MAX_TOKENS=256


def clip(text,tokenizer,budget):
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
    if len(encoded['input_ids'])<=budget:return text
    kept=text[:encoded['offset_mapping'][budget-1][1]]
    while len(tokenizer(kept,add_special_tokens=False,verbose=False)['input_ids'])>budget:
        kept=kept[:-1]
    return kept


def retain_balanced(text,tokenizer,max_tokens=MAX_TOKENS):
    turns=text.split('\n[TURN]\n')
    if len(turns)!=2:raise ValueError('Enhanced forecast expects exactly two turns')
    if not 32<=max_tokens<=512:raise ValueError('Invalid token budget')
    lengths=[len(tokenizer(t,add_special_tokens=False,verbose=False)['input_ids']) for t in turns]
    separator=len(tokenizer('[TURN]',add_special_tokens=False)['input_ids'])
    budget=max_tokens-tokenizer.num_special_tokens_to_add(pair=False)-separator
    allocation=[min(length,budget//2) for length in lengths]
    remaining=budget-sum(allocation)
    for i in (0,1):
        addition=min(remaining,lengths[i]-allocation[i]);allocation[i]+=addition;remaining-=addition
    kept=[clip(t,tokenizer,b) for t,b in zip(turns,allocation)]
    result='\n[TURN]\n'.join(kept)
    if len(tokenizer(result,verbose=False)['input_ids'])>max_tokens:
        raise ValueError('Balanced text exceeds token budget')
    return result
