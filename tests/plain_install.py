"""Check the installed package without PyTorch or pytest: the tokenizer calls and the command."""

import subprocess
import sys

from tokenizers import Tokenizer, models, pre_tokenizers

from recap_punct.encoding import word_pieces

tokenizer = Tokenizer(models.WordPiece({"[UNK]": 0, "tea": 1, "##s": 2}, unk_token="[UNK]"))
tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
again = Tokenizer.from_str(tokenizer.to_str())
assert word_pieces(again, ["teas", "x", ""], 8) == [[1, 2], [0], [0]]

result = subprocess.run(
    [sys.executable, "-m", "recap_punct", "restore", "hello", "--model", "nowhere"],
    capture_output=True,
    text=True,
)
assert result.returncode == 1 and "not a RECAP model" in result.stderr, result.stderr
print("plain install works")
