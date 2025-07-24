# sumy and nltk need to be installed
# pip install sumy nltk

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.text_rank import TextRankSummarizer

def summarize_text(text, sentence_count=3):
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = TextRankSummarizer()
    summary = summarizer(parser.document, sentence_count)
    return " ".join(str(sentence) for sentence in summary)

if __name__ == "__main__":
    print("Enter/Paste the article text below (end with an empty line):")
    lines = []
    while True:
        line = input()
        if line.strip() == "":
            break
        lines.append(line)
    article = "\n".join(lines)
    num_sentences = int(input("How many summary sentences do you want? [default=3]: ") or 3)
    print("\n--- Summary ---")
    print(summarize_text(article, num_sentences))
