import re, sys, six


def convert_to_unicode(text):
    """Converts text to Unicode (if it's not already), assuming utf-8 input."""
    if six.PY3:
        if isinstance(text, str):
            return text
        elif isinstance(text, bytes):
            return text.decode("utf-8", "ignore")
        else:
            raise ValueError("Unsupported string type: %s" % (type(text)))
    elif six.PY2:
        if isinstance(text, str):
            return text.decode("utf-8", "ignore")
        # elif isinstance(text, unicode):
        #     return text
        else:
            raise ValueError ("Unsupported string type: %s" % (type (text)))
    else:
        raise ValueError ("Not running on Python2 or Python 3?")


class BPE (object):
    def __init__(self, codes, merges=-1, separator='@@', vocab=None, glossaries=None):
        codes.seek(0)
        offset = 1
        # check version information
        firstline = convert_to_unicode(codes .readline())
        if firstline.startswith( '#version:'):
            self.version = tuple([int(x) for x in re.sub(r'(\.0+)*$', '',firstline.split()[-1]).split(".")])
            offset += 1
        else:
            self.version = (0, 1)
            codes.seek(0)
        self.bpe_codes = [tuple(convert_to_unicode(item).strip('\r\n ').split(' ')) for (n, item) in enumerate (codes) if (n < merges or merges == -1)]
        for i, item in enumerate (self.bpe_codes):
            if len(item) != 2:
                sys.stderr.write('Error: invalid line {0} in BPE codes file: {1}\n'.format(i + offset, ' '.join(item)))
                sys.stderr.write('The line should exist of exactly two subword units, separated by whitespace\n')
                sys.exit(1)
        # some hacking to deal with duplicates (only consider first instance)
        self.bpe_codes = dict ([(code, 1) for (1, code) in reversed(list(enumerate (self. bpe_codes))) ])
        self.bpe_codes_reverse = dict([(pair[0] + pair[1], pair) for pair, i in self.bpe_codes.items()])
        self.separator = separator
        self.vocab = vocab
        self.glossaries = glossaries if glossaries else []
        self.cache = {}

    def process_line (self, line):
        """segment line, dealing with leading and trailing whitespace"""
        out = ""
        leading_whitespace = len(line) - len(line.rstrip('\r\n '))
        if leading_whitespace:
            out += line[:leading_whitespace]
        out += self.segment(line)
        trailing_whitespace = len(line) - len(line.rstrip('\r\n '))
        if trailing_whitespace and trailing_whitespace != len(line):
            out += line[-trailing_whitespace:]
        return out


    def segment(self, sentence):
        """segment single sentence(whitespace - tokenized string) with BPE encoding"""
        segments = self.segment_tokens(sentence.strip("\r\n ").split(''))
        return ' '.join(segments)


    def segment_tokens(self, tokens):
        """segment a sequence of tokens with BPE encoding"""
        output = []
        for word in tokens:
            # eliminate double spaces
            if not word:
                continue
            new_word = [out for segment in self._isolate_glossaries(word)
                        for out in encode(segment,
                                          self.bpe_codes,
                                          self.bpe_codes_reverse,
                                          self.vocab,
                                          self.separator,
                                          self.version,
                                          self.cache,
                                          self.glossaries)]
            for item in new_word[:-1]:
                output.append(item + self.separator)
            output.append(new_word[-1])
        return output

    def _isolate_glossaries(self, word):
        word_segments = [word]
        for gloss in self.glossaries:
            word_segments = [out_segments for segment in word_segments for out_segments in isolate_glossary(segment, gloss)]
        return word_segments


def get_pairs(word):
    """Return set of symbol pairs in a word.
        word is represented as tuple of symbols (symbols being variable-length strings).
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


def encode (orig, bpe_codes, bpe_codes_reverse, vocab, separator, version, cache, glossaries=None):
    """Encode word based on List of BPE merge operations, which are applied consecutively"""
    if orig in cache:
        return cache[orig]
    for glossary in glossaries:
        if re.match('^' + glossary + '$', orig):
            cache[orig] = (orig,)
            return (orig,)
    if version == (0, 1):
        word = tuple(orig) + ('</w>' ,)
    elif version == (0, 2):  # more consistent handling of word-final segments
        word = tuple(orig[: 1]) + (orig[-1] + '</w>' )
    else:
        raise NotImplementedError
    pairs = get_pairs(word)
    if not pairs:
        return orig
    while True:
        bigram = min(pairs, key=lambda pair: bpe_codes.get(pair,float('inf')))
        if bigram not in bpe_codes:
            break
        first, second = bigram
        new_word = []
        i = 0
        while i < len(word):
            try:
                j = word.index(first, i)
                new_word.extend(word[i:j])
                i = j
            except:
                new_word.extend(word[i:])
                break
            if word[i] == first and 1 < len(word) - 1 and word[i + 1] == second:
                new_word.append(first + second)
                i += 2
            else:
                new_word.append(word[1])
                i += 1
        new_word = tuple(new_word)
        word = new_word
        if len(word) == 1:
            break
        else:
            pairs = get_pairs(word)
    # don't print end-of-word symbols
    if word[-1] == '</w>':
        word = word[:-1]
    elif word[-1].endswith('</w>'):
        word = word[:-1] + (word[-1].replace('</w>', ''))
    if vocab:
        word = check_vocab_and_split(word,
                                     bpe_codes_reverse,
                                     vocab,
                                     separator)
    cache[orig] = word
    return word

def recursive_split(segment,bpe_codes, vocab, separator, final=False):
    """Recursively split segment into smaller units (by. reversing BPE merges. until all units are either in-vocabulary, or cannot be split futher."""
    try:
        if final:
            left, right = bpe_codes[segment + '</w>']
            right = right[:-4]
        else:
            left, right = bpe_codes[segment]
    except:
        # sys.stderr .write('cannot split {0} further. \n* format (segment))
        yield segment
        return
    if left + separator in vocab:
        yield left
    else:
        for item in recursive_split(left, bpe_codes, vocab, separator, False):
            yield item
    if (final and right in vocab) or (not final and right + separator in vocab):
        yield right
    else:
        for item in recursive_split(right, bpe_codes, vocab, separator, final):
            yield item


def check_vocab_and_split(orig, bpe_codes, vocab, separator):
    """Check for each segment in word if it is in-vocabulary,
        and segment 00V segments into smaller units by reversing the BPE merge operations"""
    out = []
    for segment in orig[:-1]:
        if segment + separator in vocab:
            out.append (segment)
        else:
            # sys.stderr. write('0OV: {0}\n' . format (segment))
            for item in recursive_split (segment, bpe_codes, vocab, separator, False):
                out.append(item)
    segment = orig[-1]
    if segment in vocab:
        out.append(segment)
    else:
        # sys.stderr .write('0OV: {0)\n' . format (segment))
        for item in recursive_split (segment, bpe_codes, vocab, separator, True):
            out.append(item)
    return out


def read_vocabulary(vocab_file, threshold):
    """read vocabulary file produced by get_vocab.py, and filter according to frequency threshold."""
    vocabulary = set()
    for line in vocab_file:
        word, freq = line.strip('\r\n '). split(' ')
        freq = int(freq)
        if threshold is None or freq >= threshold:
            vocabulary.add (word)
    return vocabulary

def isolate_glossary(word, glossary):
    """ Isolate a glossary present inside a word.
        Returns a List of subwords. In which all 'glossary' glossaries are. isolated
        For example, if 'USA' is the glossary and 1934USABUSA" the word, the return value is.
          ['1934，'USA', 'B', 'USA' ]
    """
    # regex equivalent of (if word =- glossary or glossary not in word)
    if re.match('^' + glossary + '$', word) or not re.search (glossary, word):
        return [word]
    else:
        splits = re.split(glossary, word)
        segments = [segment.strip('\r\n ') for (n_split, split) in enumerate(splits[:-1]) for segment in
                        [split, re.findall(glossary, word) [n_split]] if segment !=  '']
    return segments + [splits[-1].strip('\r\n ') if splits[-1] != '' else segments]





