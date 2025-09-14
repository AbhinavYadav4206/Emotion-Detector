import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punk_tab')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def to_lower_case(txt):
    return txt.lower()

def remove_punc(txt):
  return txt.translate(str.maketrans('','',string.punctuation))

def remove_numbers(txt):
    new_text = ""
    for i in txt:
        if not i.isdigit():
            new_text = new_text + i
    return new_text

def remove_emojis(txt):
    new_text = ""
    for i in txt:
        if i.isascii():
            new_text += i
    return new_text

def remove_stop_words(txt):
  words = word_tokenize(txt)
  cleaned = []
  for i in words:
    if not i in stop_words:
      cleaned.append(i)

  return ' '.join(cleaned)