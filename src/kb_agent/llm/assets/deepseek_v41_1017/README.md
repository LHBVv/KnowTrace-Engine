# Fixed public input tokenizer

`tokenizer.json` is the unmodified public DeepSeek-V4.1-Flash-1017 tokenizer,
distributed with its upstream MIT `LICENSE`. It contains vocabulary, not model
weights or a local user corpus.

- Upstream revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`.
- Source: [tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/1bae0e1088993b9b82de08f59de5be5a34e42170/tokenizer.json).
- Bytes: `6367257`.
- SHA-256: `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`.
- Template reference: upstream [text encoding](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/encoding/encoding.py)
  and [DeepSeek Recipe tokenizer](https://github.com/deepseek-ai/deepseek-recipe/blob/main/docs/tokenizer.md), reviewed on 2026-10-23.

`llm/input_tokens.py` loads only these bounded, hash-verified package bytes. It
removes all added vocabulary before encoding ordinary text, including tokens
whose upstream `special` flag is false. Only the five explicit controls in the
supported two-message, non-thinking JSON template count as controls. The JSON
format instruction joins the system text as one continuous plain-text region.
The final reservation is `ceil(raw_tokens * 1.10) + 128`, labelled
`profile_tokenizer_with_margin`.

This is an explicitly selected local profile, not a server count or a universal
upper bound. The gateway defaults to its original UTF-8 estimate. Unsupported
requests and unavailable or invalid assets use that estimate; there is no
runtime download. Four self-authored live requests on 2026-10-23 matched the raw
template count, including literal control-like strings. They do not establish
future alias stability, tool/multimessage compatibility, or answer quality.

An update requires a new reviewed revision and source/license check, matching
runtime and repository-guard hashes, golden counts, and public live calibration.
Keep the exact `.gitattributes` byte-preservation rule. Do not broaden the
repository's general size, model-file, or credential exceptions.
