import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.

def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    """
    Appends a sentiment-incongruent sentence about the theater experience 
    to the review to test the model's ability to distinguish context.
    """
    
    label = example['label']
    text = example['text']
    
    # Positive sentiments about non-movie aspects
    pos_distractors = [
        "On the bright side, the popcorn was absolutely delicious.",
        "I have to say, the theater seats were incredibly comfortable.",
        "The screen resolution at this cinema was crystal clear.",
        "At least the sound system in the hall was amazing.",
        "The staff at the cinema were very polite and helpful."
    ]
    
    # Negative sentiments about non-movie aspects
    neg_distractors = [
        "However, the air conditioning was broken and it was freezing.",
        "The ticket prices were way too expensive for this experience.",
        "The person sitting next to me was talking loudly the whole time.",
        "Finding parking at the theater was a complete nightmare.",
        "The floor in the cinema was sticky and gross."
    ]
    
    # Inject the opposite sentiment to confuse the model
    if label == 0: 
        distractor = random.choice(pos_distractors)
    else:
        distractor = random.choice(neg_distractors)
        
    # Append the distractor to the end of the text
    example['text'] = text + " " + distractor
    
    return example
