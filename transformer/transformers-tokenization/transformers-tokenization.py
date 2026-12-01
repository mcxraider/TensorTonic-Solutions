class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        special_token_mapping = {
            "unknown"
        }
        special_tokens = {self.pad_token: 0,
                          self.unk_token: 1,
                          self.bos_token: 2,
                          self.eos_token: 3}
        words = []
        for sentence in texts:
            ls = sentence.split()
            for word in ls:
                if word not in words:
                    words.append(word)
        words.sort()

        for token, id in special_tokens.items():
            self.word_to_id[token] = id
            self.id_to_word[id] = token

        self.vocab_size = len(words) + 4

        num_special_tokens = len(special_tokens)
        for i in range(len(words)):
            id = num_special_tokens + i
            self.word_to_id[words[i]] = id
            self.id_to_word[id] = words[i]

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        res = []
        for word in text.lower().split():
            if word not in self.word_to_id:
                res.append(self.word_to_id["<UNK>"])
            else:
                res.append(self.word_to_id[word])
        return res

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        return " ".join([
            self.id_to_word[id] if id in self.id_to_word else self.id_to_word[1]
            for id in ids
        ])