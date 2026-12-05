"""Latin words of a question in the library's own spelling, for retrieval only (#3).

Embedding and reranking models tell AIoT from aiot; the keyword index does not. Asked
in another letter case (aiot, esg), a question is rewritten for retrieval to the spelling
the library uses most for each word (AIoT, ESG). The answer still sees the question as
typed. Single letters stay as they are: an I may be a Roman numeral or the i of i茅台.
"""

import re
from collections import Counter, defaultdict

WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")


def spellings(texts):
    """Casefolded word -> the spelling used most in ``texts``; a tie keeps the first seen."""
    counts = defaultdict(Counter)
    for text in texts:
        for word in WORD.findall(text):
            if len(word) > 1:
                counts[word.casefold()][word] += 1
    return {key: forms.most_common(1)[0][0] for key, forms in counts.items()}


def canonical(question, table):
    """The question with each Latin word of two or more letters in the library's spelling."""

    def spelled(match):
        word = match.group(0)
        return table.get(word.casefold(), word) if len(word) > 1 else word

    return WORD.sub(spelled, question)
