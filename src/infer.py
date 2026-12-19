"""
Prompting + batched generation, shared by the baseline, checkpoint selection and the
final evaluation so every model is queried in exactly the same way.

Inference runs in plain transformers + PEFT (no Unsloth) in float32: the T4 has no
bf16, and Gemma 3 activations can overflow in fp16. A 1B model in fp32 is ~4 GB, so it
fits easily, and reviewers can reproduce the scores from the published adapter alone.
"""
import json
import time

import torch

BASE_MODEL = "google/gemma-3-1b-it"

# One instruction for every setting (zero-shot, few-shot, fine-tuning).
# Built with str.replace, not .format, because the JSON example contains braces.
INSTRUCTION = (
    "Extract all named entities from the Hindi sentence below.\n"
    "Entity types: PER (person), ORG (organisation), LOC (location).\n"
    "Copy each entity's text exactly as it appears in the sentence.\n"
    'Return only JSON in this format: {"entities": [{"text": "...", "type": "PER"}]}\n'
    'If there are no entities, return {"entities": []}\n\n'
    "Sentence: <SENTENCE>"
)

# Few-shot examples for the baseline. Sentences are taken from the TRAIN split
# (asserted not to be in test in 02_baseline), with labels checked by hand.
FEWSHOT = [
    ("श्री अहमद पटेल कांग्रेस पार्टी के स्तंभ थे .",
     [{"text": "अहमद पटेल", "type": "PER"}, {"text": "कांग्रेस", "type": "ORG"}]),
    ("पाक के विज्ञान और प्रौद्योगिकी मंत्री चौधरी फवाद .",
     [{"text": "पाक", "type": "LOC"}, {"text": "चौधरी फवाद", "type": "PER"}]),
    ("SBI ने ट्वीट कर इसकी जानकारी दी है .",
     [{"text": "SBI", "type": "ORG"}]),
    ("हमें ठगा गया है .", []),
]

EMPTY = '{"entities": []}'


def user_prompt(sentence):
    return INSTRUCTION.replace("<SENTENCE>", sentence)


def answer(entities):
    return json.dumps({"entities": entities}, ensure_ascii=False)


def build_messages(sentence, fewshot=False):
    msgs = []
    if fewshot:
        for s, ents in FEWSHOT:
            msgs.append({"role": "user", "content": user_prompt(s)})
            msgs.append({"role": "assistant", "content": answer(ents)})
    msgs.append({"role": "user", "content": user_prompt(sentence)})
    return msgs


def load_tokenizer(base=BASE_MODEL, token=None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, token=token)
    tok.padding_side = "left"          # left-pad for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base(base=BASE_MODEL, token=None, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=dtype, device_map="cuda", attn_implementation="eager", token=token)
    model.eval()
    return model


def attach_adapter(base_model, adapter, token=None):
    """Wrap the base model with a LoRA adapter (local path or Hub repo id)."""
    from peft import PeftModel
    m = PeftModel.from_pretrained(base_model, adapter, token=token)
    m.eval()
    return m


def detach_adapter(peft_model):
    """Remove the LoRA layers and return the untouched base model."""
    return peft_model.unload()


@torch.inference_mode()
def generate(model, tok, sentences, fewshot=False, batch_size=16, max_new_tokens=192):
    """Greedy decoding. Empty sentences are answered with {"entities": []} without
    calling the model. Returns (outputs in input order, seconds spent)."""
    stop_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")]
    outputs = [None] * len(sentences)
    todo = []
    for i, s in enumerate(sentences):
        if not s.strip():
            outputs[i] = EMPTY
        else:
            todo.append(i)
    # sort by length so each batch has similar padding
    todo.sort(key=lambda i: len(sentences[i]))
    torch.cuda.synchronize()
    t0 = time.time()
    for b in range(0, len(todo), batch_size):
        idx = todo[b:b + batch_size]
        prompts = [tok.apply_chat_template(build_messages(sentences[i], fewshot),
                                           tokenize=False, add_generation_prompt=True)
                   for i in idx]
        enc = tok(prompts, return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)   # template already has <bos>
        out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                             eos_token_id=stop_ids, pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        for i, seq in zip(idx, new):
            outputs[i] = tok.decode(seq, skip_special_tokens=True).strip()
    torch.cuda.synchronize()
    return outputs, time.time() - t0


def to_prediction_line(raw):
    """Canonical line for predictions.jsonl: the parsed JSON if valid, else empty entities."""
    from scorer import _extract_json, TYPES
    obj = _extract_json(raw)
    ok = (isinstance(obj, dict) and isinstance(obj.get("entities"), list) and
          all(isinstance(e, dict) and isinstance(e.get("text"), str) and e.get("type") in TYPES
              for e in obj["entities"]))
    if not ok:
        return EMPTY, False
    clean = {"entities": [{"text": e["text"], "type": e["type"]} for e in obj["entities"]]}
    return json.dumps(clean, ensure_ascii=False), True
