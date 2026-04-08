
import json
import sys
import numpy as np
import pandas as pd
import stanza
import os
import csv
import pandas as pd
import glob
import os.path
import random
from itertools import combinations
from sklearn.metrics import cohen_kappa_score, confusion_matrix

# 1. we use this following code to split our result (en-id) into 3 different terms.
# the result of this process is going to be 3 empty annotation sheets in each language.

#removing user name#

language = "en"
article_file = "../result/twitter_search_results/tweet_vaccine_en.csv"
content = pd.read_csv(article_file, sep="\t", header = 0, keep_default_na=False)

stanza.download(language)
nlp = stanza.Pipeline(language)

current_article = content["Text"][0]
processed_article = nlp(current_article)
# print(processed_article)

#splitting data into 3 terms#

language = 'en'
article_file = "../result/twitter_search_results/tweet_vaccine_en.csv"
content = pd.read_csv(article_file, sep="\t", header=0, keep_default_na=False)

stanza.download(language)
nlp = stanza.Pipeline(language,  processors='tokenize,pos,lemma')

terms = ["covid", "booster", "sick"]

annotation_instances = {}
for article in content["Text"]:
    if len(article.strip())>0:
        processed_article = nlp(article)
        for sentence in processed_article.sentences:
            for term in terms:
                if term in sentence.text:
                    annotation_instances[term] = annotation_instances.get(term, []) + [sentence.text.strip()]


# print(annotation_instances)

#saving the annotator sheets
num_annotators = 2
for i in range(1, num_annotators + 1):
    for term in terms:
        with open("../data/annotations/annotations_en/annotationsheet_" + term +"_a" + str(i) + 'empty_annot' + ".tsv", "w",encoding="utf-8") as outfile:
            outfile.write("Term\tInstance\tAnnotation\n")
            for instance in annotation_instances[term]:
                outfile.write(term +"\t" + instance + "\t\n")

# following code is to do the same thing but with indonesian language

#removing user name#
language = "id"
article_file = "../result/twitter_search_results/tweet_vaccine_id.csv"
content = pd.read_csv(article_file, sep="\t", header = 0, keep_default_na=False)

stanza.download(language)
nlp = stanza.Pipeline(language)

current_article = content["Text"][0]
processed_article = nlp(current_article)
# print(processed_article)

#splitting data into 3 terms#
language = 'id'
article_file = "../result/twitter_search_results/tweet_vaccine_id.csv"
content = pd.read_csv(article_file, sep="\t", header=0, keep_default_na=False)

stanza.download(language)
nlp = stanza.Pipeline(language,  processors='tokenize,pos,lemma')

terms = ["covid", "booster", "sakit"]

annotation_instances = {}
for article in content["Text"]:
    if len(article.strip())>0:
        processed_article = nlp(article)
        for sentence in processed_article.sentences:
            for term in terms:
                if term in sentence.text:
                    annotation_instances[term] = annotation_instances.get(term, []) + [sentence.text.strip()]


# print(annotation_instances)

#saving the annotator sheets
num_annotators = 2
for i in range(1, num_annotators + 1):
    for term in terms:
        with open("../data/annotations/annotations_id/annotationsheet_" + term +"_a" + str(i) + 'empty_annot' + ".tsv", "w",encoding="utf-8") as outfile:
            outfile.write("Term\tInstance\tAnnotation\n")
            for instance in annotation_instances[term]:
                outfile.write(term +"\t" + instance + "\t\n")

# 2. Evaluate annotation in english tweets

terms = ["booster","covid","sick"]
categories = ["positive", "negative", "neutral"]

random.seed(733)
np.seterr(divide='ignore', invalid='ignore')

for term in terms:
    print(term)
    annotations = {}

    # Read in the data
    for sheet in glob.glob("../data/annotations/annotations_en/annotated_en/annotationsheet_" + term +"*.tsv"):
        filename, extension = os.path.basename(sheet).split(".")
        prefix, term, annotator = filename.split("_")

        # Read in annotations
        annotation_data = pd.read_csv(sheet, sep="\t", header=0, keep_default_na=False)
        annotations[annotator] = annotation_data["Annotation"]
      
    annotators = annotations.keys()
    
    for annotator_a, annotator_b in combinations(annotators, 2):
        agreement = [anno1 == anno2 for anno1, anno2 in  zip(annotations[annotator_a], annotations[annotator_b])]
        percentage = sum(agreement)/len(agreement)
        print(annotator_a, annotator_b)
        print("Percentage Agreement: %.2f" %percentage)
        kappa = cohen_kappa_score(annotations[annotator_a], annotations[annotator_b], labels=categories)
        print("Cohen's Kappa: %.2f" %kappa)
        confusions = confusion_matrix(annotations[annotator_a], annotations[annotator_b], labels=categories)
        print(confusions)


# 3. Evaluate annotation in indonesian tweets

terms = ["booster","covid","sakit"]
categories = ["positive", "negative", "neutral"]

random.seed(733)
np.seterr(divide='ignore', invalid='ignore')

for term in terms:
    print(term)
    annotations = {}

    # Read in the data
    for sheet in glob.glob("../data/annotations/annotations_id/annotated_id/annotationsheet_" + term +"*.tsv"):
        filename, extension = os.path.basename(sheet).split(".")
        prefix, term, annotator = filename.split("_")

        # Read in annotations
        annotation_data = pd.read_csv(sheet, sep="\t", header=0, keep_default_na=False)
        annotations[annotator] = annotation_data["Annotation"]
      
    annotators = annotations.keys()

    for annotator_a, annotator_b in combinations(annotators, 2):
        agreement = [anno1 == anno2 for anno1, anno2 in  zip(annotations[annotator_a], annotations[annotator_b])]
        percentage = sum(agreement)/len(agreement)
        print(annotator_a, annotator_b)
        print("Percentage Agreement: %.2f" %percentage)
        kappa = cohen_kappa_score(annotations[annotator_a], annotations[annotator_b], labels=categories)
        print("Cohen's Kappa: %.2f" %kappa)
        confusions = confusion_matrix(annotations[annotator_a], annotations[annotator_b], labels=categories)
        print(confusions)

