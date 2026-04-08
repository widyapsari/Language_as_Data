import requests
import string
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import pandas as pd
import stanza
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from wordcloud import WordCloud
from gensim.models import KeyedVectors
from sklearn.cluster import KMeans
from sklearn.cluster import KMeans
import statistics
from spellchecker import SpellChecker
import csv
import nltk
import nltk.data
from nltk.tokenize import word_tokenize

nltk.download('stopwords')
nltk.download('punkt')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# 1. Word 'vaccine' analysis using Babelnet #

# Parameters for requests
word = "vaccine"
language = "EN"
babelnet_key = "312361a5-dba7-4f8a-be50-f65bfd52289f"
wordurl = "https://babelnet.io/v5/getSynsetIds?"
params = dict(lemma=word, searchLang=language, key=babelnet_key)

# Request
resp = requests.get(url=wordurl, params=params)
word_data = resp.json()
print(word_data)

# Obtain 'vaccine' synsets
synseturl = "https://babelnet.io/v5/getSynset?"
languages = "EN"
synsets = {}

for synset in word_data:
    id = synset["id"]
    pos = synset["pos"]
    synset_params = dict(id=id, key=babelnet_key, targetLang=languages)

    resp = requests.get(url=synseturl, params=synset_params)
    synsetdata = resp.json()

    # Output the definitions for each synset
    print("Synset: ", str(id), str(pos))
    for definition in synsetdata["glosses"]:
        print("\t", definition["source"], definition["language"], definition["gloss"])
        print()
    print("-----------")

    synsets[id] = synsetdata

# Obtain best 'vaccine' synsets and definitions
language = "EN"
context = "The vaccine in no way prevents you from getting Covid, it's supposed to train your body to react to infection better so you don't get as sick as bad"
context_tokens = context.split(" ")

max_overlap = 0
best_synset = ""
best_definition = ""
for synset_id, properties in synsets.items():

    for definition in properties["glosses"]:
        if definition["language"] == language:

            gloss = definition["gloss"]
            for c in string.punctuation:
                gloss = gloss.replace(c, "")
            gloss_tokens = gloss.split(" ")

            overlap = set(gloss_tokens).intersection(context_tokens)
            print(gloss_tokens)
            print(overlap)
            print()

            if (len(overlap) > max_overlap):
                max_overlap = len(overlap)
                best_synset = synset_id
                best_definition = gloss

print("best synset: ", best_synset)
print("best definition:", best_definition)

# Find semantic relations
example_id = "bn:00079447n"
print(synsets[example_id].keys())

relations_url = 'https://babelnet.io/v5/getOutgoingEdges?'
relations_params = dict(id=example_id, key=babelnet_key)
resp = requests.get(url=relations_url, params=relations_params)

relations_data = resp.json()
for relation in relations_data:
    print(relation["pointer"]["name"], relation["target"])
    print()


def get_lemma(id):
    synset_params = dict(id=id, key=babelnet_key, targetLang=languages)
    resp = requests.get(url=synseturl, params=synset_params)
    synsetdata = resp.json()
    # We simply take the first sense
    try:
        lemma = synsetdata["senses"][0]["properties"]["simpleLemma"]
    except IndexError:

        lemma = ""
    return lemma


relations_graph = nx.Graph()
relations_graph.add_node(word)

for relation in relations_data[0:10]:
    target = get_lemma(relation["target"])
    if (len(target)) > 0:
        relations_graph.add_edge(word, target, title=relation["pointer"]["name"])

print(relations_graph.nodes)
print(relations_graph.edges)

# Obtain and show figure of 'vaccine' semantic relations
fig, ax = plt.subplots(1, 1, figsize=(15, 10))
pos = nx.spring_layout(relations_graph)

nx.draw_networkx_nodes(relations_graph, pos, node_size=3000, ax=ax)
nx.draw_networkx_labels(relations_graph, pos, ax=ax)

edge_labels = nx.get_edge_attributes(relations_graph, 'title')

nx.draw_networkx_edges(relations_graph, pos, arrows=True, ax=ax)
nx.draw_networkx_edge_labels(relations_graph, pos, edge_labels=edge_labels)

fig.show()


# 2. Word analysis WORDCLOUD #

def preprocess(tweet, stopwords):
    processed_tweet = nlp.process(tweet)
    tweet_lemmas = []
    for s in processed_tweet.sentences:
        lemmas = [word.lemma.lower() for word in s.words if not word.text.lower() in stopwords]
        clean_lemmas = [lemma for lemma in lemmas if not lemma in string.punctuation]
        tweet_lemmas.extend(clean_lemmas)
    return tweet_lemmas


# Import indonesian stopwords
with open('../data/stopwords_id.txt', 'r', encoding='utf-8') as f:
    stopwords = f.readlines()
stopwords_id = []
for w in stopwords:
    stopwords_id.append(w.strip('\n'))

# Get ID lemmas
tsv_file = "../data/annotationsheet_a1_id.tsv"
df_id = pd.read_csv(tsv_file, sep="\t")
tweets_id = df_id["Instance"].tolist()
nlp = stanza.Pipeline('id', processors='tokenize,pos,lemma')

all_lemmas_id = []
for tweet in tweets_id:
    all_lemmas_id.extend(preprocess(tweet, stopwords_id))

# English stopwords
stopwords_en = ["i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself",
                "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself",
                "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
                "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
                "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as",
                "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through",
                "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
                "over", "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", "how",
                "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
                "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should",
                "now"]

# Get EN lemmas
tsv_file = "../data/annotationsheet_a1_en.tsv"
df_en = pd.read_csv(tsv_file, sep="\t")
tweets_en = df_en["Instance"].tolist()
nlp = stanza.Pipeline('en', processors='tokenize,pos,lemma')

all_lemmas_en = []
for tweet in tweets_en:
    all_lemmas_en.extend(preprocess(tweet, stopwords_en))

counter_id = Counter(all_lemmas_id)
counter_en = Counter(all_lemmas_en)


def preprocess_en(tweet):
    processed_tweet = nlp.process(tweet)
    tweet_lemmas = []
    stopwords = ["i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", "yourself",
                 "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself", "it", "its", "itself",
                 "they", "them", "their", "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
                 "these", "those", "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
                 "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as",
                 "until", "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", "through",
                 "during", "before", "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
                 "over", "under", "again", "further", "then", "once", "here", "there", "when", "where", "why", "how",
                 "all", "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
                 "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should",
                 "now"]
    for s in processed_tweet.sentences:
        lemmas = [word.lemma.lower() for word in s.words if not word.text.lower() in stopwords]
        for punct in string.punctuation:
            lemmas = [lemma for lemma in lemmas if punct not in lemma]
        clean_lemmas = [lemma for lemma in lemmas if not lemma in string.punctuation]
        tweet_lemmas.extend(clean_lemmas)
    return tweet_lemmas


# You can play around with the ngram range
vectorizer_en = TfidfVectorizer(use_idf=True, tokenizer=preprocess_en)
tf_idf_en = vectorizer_en.fit_transform(tweets_en)
all_terms_en = vectorizer_en.get_feature_names_out()

# Randomly look at some terms
print(all_terms_en[0:50])

# Select a document
i = 5
print(tf_idf_en[i])
num_clusters = 4
km_en = KMeans(n_clusters=num_clusters)
km_en.fit(tf_idf_en)

# Output the clusters
clusters_en = km_en.labels_.tolist()
clustered_tweets_en = {'Term': df_en["Term"], 'Instance': df_en["Instance"], 'Annotation': df_en["Annotation"],
                       'Cluster': clusters_en}
overview_en = pd.DataFrame(clustered_tweets_en, columns=['Term', 'Instance', 'Annotation', 'Cluster'])
overview_en

# We extract the keywords
num_keywords = 10


def get_top_tfidf_features(row, terms, top_n=25):
    top_ids = np.argsort(row)[::-1][:top_n]
    top_features = [terms[i] for i in top_ids]
    return top_features, top_ids


keywords = []
keyword_ids = []
for i in range(0, tf_idf_en.shape[0]):
    row = np.squeeze(tf_idf_en[i].toarray())
    top_terms, top_ids = get_top_tfidf_features(row, all_terms_en, top_n=num_keywords)
    keywords.append(top_terms)
    keyword_ids.append(top_ids)

# Show a few keywords
for x in range(8):
    print("Keywords for tweet " + str(x))
    print(keywords[x])

print("loading")
fasttext_model = KeyedVectors.load_word2vec_format("../data/wiki-news-300d-1M.vec")
print("done loading")

all_doc_representations = []
for doc_keywords in keywords:
    doc_representation = []
    for keyword in doc_keywords:
        try:
            word_representation = fasttext_model[keyword]
            doc_representation.append(word_representation)
        except KeyError as e:
            # We simply ignore unknown words
            print(e)
    # Take the mean over the keywords
    mean_keywords = np.mean(doc_representation, axis=0)
    all_doc_representations.append(mean_keywords)

# Now, let's cluster on the mean keyword vector
num_clusters = 4
km = KMeans(n_clusters=num_clusters)
km.fit(all_doc_representations)
# Output the clusters
clusters = km.labels_.tolist()
clustered_tweets_en = {'Term': df_en["Term"], 'Instance': df_en["Instance"], 'Annotation': df_en["Annotation"],
                       'Cluster': clusters_en}
overview_en = pd.DataFrame(clustered_tweets_en, columns=['Term', 'Instance', 'Annotation', 'Cluster'])
overview_en


# Wordcloud generation and export
def wordcloud_cluster_byIds(clusterId, clusters, keywords):
    words = []
    for i in range(0, len(clusters)):
        if clusters[i] == clusterId:
            for word in keywords[i]:
                words.append(word)
    print(words)
    print(len(words))
    # Generate a word cloud based on the frequency of the terms in the cluster
    wordcloud = WordCloud(max_font_size=40, relative_scaling=.8, background_color='white').generate(' '.join(words))

    plt.figure()
    plt.imshow(wordcloud)
    plt.axis("off")
    plt.savefig(str(clusterId) + "_en.png", dpi=1000)


wordcloud_cluster_byIds(0, clusters, keywords)

nlp_id = stanza.Pipeline('id', processors='tokenize,pos,lemma')


def preprocess_id(tweet):
    processed_tweet = nlp_id.process(tweet)
    tweet_lemmas = []
    # Import id stopwords
    with open('../data/stopwords_id.txt', 'r', encoding='utf-8') as f:
        stopw = f.readlines()
    stopwords = []
    for w in stopw:
        stopwords.append(w.strip('\n'))
    # Obtain and clean lemmas
    for s in processed_tweet.sentences:
        lemmas = [word.lemma.lower() for word in s.words if not word.text.lower() in stopwords]
        for punct in string.punctuation:
            lemmas = [lemma for lemma in lemmas if punct not in lemma]
        clean_lemmas = [lemma for lemma in lemmas if not lemma in string.punctuation]
        tweet_lemmas.extend(clean_lemmas)
    return tweet_lemmas


vectorizer_id = TfidfVectorizer(use_idf=True, tokenizer=preprocess_id)
tf_idf_id = vectorizer_id.fit_transform(tweets_id)
all_terms_id = vectorizer_id.get_feature_names_out()

# Randomly look at some terms
print(all_terms_id[0:50])

# Select a document
i = 5
print(tf_idf_id[i])

num_clusters = 4
km_id = KMeans(n_clusters=num_clusters)
km_id.fit(tf_idf_id)

# Output the clusters
clusters_id = km_id.labels_.tolist()
clustered_tweets_id = {'Term': df_id["Term"], 'Instance': df_id["Instance"], 'Annotation': df_id["Annotation"],
                       'Cluster': clusters_id}
overview_id = pd.DataFrame(clustered_tweets_id, columns=['Term', 'Instance', 'Annotation', 'Cluster'])
overview_id

import numpy as np

# We extract the keywords
num_keywords = 10


def get_top_tfidf_features(row, terms, top_n=25):
    top_ids = np.argsort(row)[::-1][:top_n]
    top_features = [terms[i] for i in top_ids]
    return top_features, top_ids


keywords_id = []
keyword_ids_id = []
for i in range(0, tf_idf_id.shape[0]):
    row = np.squeeze(tf_idf_id[i].toarray())
    top_terms_id, top_ids_id = get_top_tfidf_features(row, all_terms_id, top_n=num_keywords)
    keywords_id.append(top_terms_id)
    keyword_ids_id.append(top_ids_id)
# Show a few keywords
for x in range(8):
    print("Keywords for tweet " + str(x))
    print(keywords_id[x])

all_doc_representations_id = []

for doc_keywords in keywords_id:
    doc_representation_id = []
    for keyword in doc_keywords:
        try:
            word_representation = fasttext_model[keyword]
            doc_representation_id.append(word_representation)
        except KeyError as e:
            # We simply ignore unknown words
            print(e)

    # Take the mean over the keywords
    mean_keywords_id = np.mean(doc_representation_id, axis=0)
    all_doc_representations_id.append(mean_keywords_id)

# Now, let's cluster on the mean keyword vector
from sklearn.cluster import KMeans

num_clusters = 4
km_id2 = KMeans(n_clusters=num_clusters)
km_id2.fit(all_doc_representations_id)
# Output the clusters
clusters_id = km_id2.labels_.tolist()
clustered_tweets_id = {'Term': df_id["Term"], 'Instance': df_id["Instance"], 'Annotation': df_id["Annotation"],
                       'Cluster': clusters_id}
overview_id = pd.DataFrame(clustered_tweets_id, columns=['Term', 'Instance', 'Annotation', 'Cluster'])
overview_id

from wordcloud import WordCloud
import matplotlib.pyplot as plt


def wordcloud_cluster_byIds(clusterId, clusters, keywords):
    words = []
    for i in range(0, len(clusters)):
        if clusters[i] == clusterId:
            for word in keywords[i]:
                words.append(word)
    #     print(words)
    #     print(len(words))
    # Generate a word cloud based on the frequency of the terms in the cluster
    wordcloud = WordCloud(max_font_size=40, relative_scaling=.8, background_color='white', max_words=120).generate(
        ' '.join(words))

    plt.figure()
    plt.imshow(wordcloud)
    plt.axis("off")
    plt.savefig(str(clusterId) + "_id.png", dpi=1000)


wordcloud_cluster_byIds(3, clusters_id, keywords_id)


# 3. Generate sentiment pie charts #
def generate_pie(filepath, title):
    df = pd.read_csv(filepath, delimiter='\t')
    counts = df["Annotation"].value_counts().plot(kind='pie', title=title, autopct='%1.0f%%')
    counts_fig = counts.get_figure()
    return counts_fig


fig1 = generate_pie('../data/annotationsheet_a1_en.tsv', 'Annotator 1 - English')
fig1.savefig('./figures/a1_english.pdf')
fig2 = generate_pie('../data/annotationsheet_a1_id.tsv', 'Annotator 1 - Indonesian')
fig2.savefig('./figures/a1_indonesian.pdf')
fig3 = generate_pie('../data/annotationsheet_a2_en.tsv', 'Annotator 2 - English')
fig3.savefig('./figures/a2_english.pdf')
fig4 = generate_pie('../data/annotationsheet_a2_id.tsv', 'Annotator 2 - Indonesian')
fig4.savefig('./figures/a2_indonesian.pdf')

# 4. Stylistic features #

drive.mount('/content/drive')
# Read in TSV
tsv_file = "../data/annotationsheet_a2_id.tsv"
tweet_content = pd.read_csv(tsv_file, sep="\t", keep_default_na=False, header=0)
nlp = stanza.Pipeline('id', processors='tokenize,pos,lemma')

# We filter out empty articles
tweet_content = tweet_content[tweet_content["Instance"].str.len() > 0]
tweets = tweet_content["Instance"]

# Process the articles
processed_tweets = []
for tweet in tweets:
    processed_tweets.append(nlp.process(tweet))


def load_mrc():
    words = {}
    print("Start loading...")
    for line in open('../data/mrc/mrc2.dct', 'r'):
        # This code is from https://github.com/samzhang111/mrc-psycholinguistics/blob/master/extract.py
        word, phon, dphon, stress = line[51:].split('|')

        nlet = int(line[0:2])
        nphon = int(line[2:4])
        nsyl = int(line[4])
        kf_freq = int(line[5:10])
        kf_ncats = int(line[10:12])
        kf_nsamp = int(line[12:15])
        tl_freq = int(line[15:21])
        brown_freq = int(line[21:25])
        fam = int(line[25:28])
        conc = int(line[28:31])
        imag = int(line[31:34])
        meanc = int(line[34:37])
        meanp = int(line[37:40])
        aoa = int(line[40:43])
        tq2 = line[43]
        wtype = line[44]
        pdwtype = line[45]
        alphasyl = line[46]
        status = line[47]
        var = line[48]
        cap = line[49]
        irreg = line[50]

        # For this example, we only extract the concreteness rating, but you might try other features
        # In this case, you could save a tuple as value for each word in the dictionary
        words[word.lower()] = int(conc)
    print("Done.")
    return words


mrc = load_mrc()


def calculate_concreteness(tokens, mrc_concreteness):
    concreteness = []
    for token in tokens:

        # For words that are not in the database, we assign the rating 0
        concreteness_rating = mrc_concreteness.get(token, 0)

        # We only consider words that have a concreteness rating in the database when calculating the mean concreteness.
        # This might be problematic.
        # It could be good to additionally keep track of the number of unrated words.
        if concreteness_rating > 0:
            concreteness.append(concreteness_rating)

    if len(concreteness) > 0:
        return statistics.mean(concreteness)
    else:
        return 0.0


# pip install pyspellchecker==0.5.6

all_docs = []

for tweet in processed_tweets:
    doc_representation = []

    # Calculate TTR
    token_frequencies = Counter()
    for sentence in tweet.sentences:
        all_tokens = [token.text for token in sentence.tokens]
        token_frequencies.update(all_tokens)
    num_types = len(token_frequencies.keys())
    num_tokens = sum(token_frequencies.values())
    tt_ratio = num_types / float(num_tokens)
    doc_representation.append(tt_ratio)

    # Calculate average sentence length
    sentence_lengths = [len(sentence.tokens) for sentence in tweet.sentences]
    doc_representation.append(statistics.mean(sentence_lengths))

    # Calculate concreteness
    tokens = [word.lemma for word in sentence.words]
    concreteness = [calculate_concreteness(tokens, mrc) for sentence in tweet.sentences]
    doc_representation.append(statistics.mean(concreteness))

    # Calculate average number of typos using all_tokens that being generated
    spell = SpellChecker()
    amount_miss = len(list(spell.unknown(all_tokens)))
    doc_representation.append(amount_miss)

    # Calculate number of emojis
    # num_emoji = split_count(token_frequencies)

    all_docs.append(doc_representation)
    # print(all_tokens)
print(type(all_docs))

# printing the dataframe

df = pd.DataFrame(all_docs,
                  columns=['type-token ratio', 'average sentence length', 'average concreteness', 'average typo'])
df

# Downloading the results into google drive
# Make sure the path is correct and you've mounted your drive
from google.colab import drive

drive.mount('/content/drive')
path = '../data/stylistic/indonesian_stylistic.csv'
with open(path, 'w', encoding='utf-8-sig') as f:
    df.to_csv(f)

# get the news_content data frame

tsv_en = "../data/annotationsheet_a1_en.tsv"
tsv_id = "../data/annotationsheet_a1_id.tsv"

# the separator (sep) is a tabulator, and the first line should be interpreted as the header
tweets_content_en = pd.read_csv(tsv_en, sep="\t", header=0)
tweets_content_id = pd.read_csv(tsv_id, sep="\t", header=0)
tweets_content_en


# get the length of tweets

def mean_lengths(tweets_content_col):
    tweets_content_col = tweets_content_col.fillna("")
    lengths = []
    for c in tweets_content_col:
        lengths.append(len(c))
    mean_length = sum(lengths) / len(lengths)
    return mean_length


mean_en_text = mean_lengths(tweets_content_en["Instance"])
mean_id_text = mean_lengths(tweets_content_id["Instance"])
mean_en_text, mean_id_text

# Get the distribution of variable in indonesian tweets
lengths = []
for title in tweets_content_id["Instance"]:
    lengths.append(len(title))

print(lengths)

# Generate plot
title_ids = [i for i in range(len(tweets_content_id["Instance"]))]
title_plot = plt.plot(title_ids, lengths, 'o')
title_plot

# Get the distribution of variable in english tweets

lengths = []
for title in tweets_content_en["Instance"]:
    lengths.append(len(title))

print(lengths)

# Plot
title_ids = [i for i in range(len(tweets_content_en["Instance"]))]
title_plot = plt.plot(title_ids, lengths, 'o')
title_plot


# Remove punctuation
def remove_punctuation(from_text):
    table = str.maketrans('', '', string.punctuation)
    stripped = [w.translate(table) for w in from_text]
    return stripped


# Get the most common token in indonesian tweets

all_text = [text for text in tweets_content_id['Instance'][1:] if type(text) == str]
strings_id = ''.join(all_text)

# Using the remove_punctuation function to remove punctuation
cleaned_string_id = remove_punctuation(all_text)
# print(cleaned_string_id)
strings_id = ''.join(cleaned_string_id)
# print(strings_id)

# Get the most common token in english tweets
all_text_en = [text for text in tweets_content_en['Instance'][1:] if type(text) == str]
strings_en = ''.join(all_text)

# Using the remove_punctuation function to remove punctuation
cleaned_string_en = remove_punctuation(all_text_en)
# print(type(cleaned_string_en))
strings_en = ''.join(cleaned_string_en)
# print(type(strings_en))

# stopwords for indonesian
stop_words = set(stopwords.words('indonesian'))

word_tokens = word_tokenize(strings_id)
# converts the words in word_tokens to lower case and then checks whether
# they are present in stop_words or not
# with no lower case conversion
filtered_sentence = [w for w in word_tokens if not w.lower() in stop_words]
filtered_sentence_id = []

# loop over the filtered_sentence to use stopwords and appending it
for word in filtered_sentence:
    if word not in stop_words:
        filtered_sentence_id.append(word)

token_frequencies_text_id = Counter()
token_frequencies_text_id.update(filtered_sentence_id)

# print the most common tokens
print("Most common token:", token_frequencies_text_id.most_common(1))

# stopwords en
stop_words = set(stopwords.words('english'))

word_tokens = word_tokenize(strings_en)
# converts the words in word_tokens to lower case and then checks whether
# they are present in stop_words or not
# with no lower case conversion
filtered_sentence = [w for w in word_tokens if not w.lower() in stop_words]
filtered_sentence_en = []

# loop over the filtered_sentence to use stopwords and appending it
for word in filtered_sentence:
    if word not in stop_words:
        filtered_sentence_en.append(word)
# print(word_tokens)
# print(filtered_sentence_en)

token_frequencies_text_en = Counter()
token_frequencies_text_en.update(filtered_sentence_en)

# print the most common tokens
print("Most common token:", token_frequencies_text_en.most_common(1))

# type token ratio for indonesian tweets

num_types = len(token_frequencies_text_id.keys())
num_tokens = sum(token_frequencies_text_id.values())

tt_ratio = num_types / num_tokens

print(num_types, num_tokens)

print("%.4f" % tt_ratio)

# Type-token ratio for english tweets
num_types = len(token_frequencies_text_en.keys())
num_tokens = sum(token_frequencies_text_en.values())

tt_ratio = num_types / num_tokens

print(num_types, num_tokens)

print("%.4f" % tt_ratio)

statistics = []
data = []

# calculating mean length of tweets:
statistics.append('Mean text length')
mean_id_text = mean_lengths(tweets_content_id["Instance"])
mean_en_text = mean_lengths(tweets_content_en["Instance"])
data.append({'Statistics': 'Mean text length', 'Indonesian': mean_id_text, 'English': mean_en_text})

# most common token
statistics.append("Most common token")
most_token_id = token_frequencies_text_id.most_common(1)
most_token_en = token_frequencies_text_en.most_common(1)
data.append({'Statistics': 'Most common token', 'Indonesian': most_token_id, 'English': most_token_en})

# type of token
statistics.append("Number of token types")
num_types_id = len(token_frequencies_text_id.keys())
num_types_en = len(token_frequencies_text_en.keys())
data.append({'Statistics': "Number of token types", 'Indonesian': num_types_id, 'English': num_types_en})

# numbers of token
statistics.append("Number of tokens")
num_tokens_id = sum(token_frequencies_text_id.values())
num_tokens_en = sum(token_frequencies_text_en.values())
data.append({'Statistics': "Number of tokens", 'Indonesian': num_tokens_id, 'English': num_tokens_en})

# ratio
statistics.append("Type:token ratio")
tt_ratio_id = num_types_id / num_tokens_id
tt_ratio_en = num_types_en / num_tokens_en
data.append({'Statistics': 'Type:token ratio', 'Indonesian': tt_ratio_id, 'English': tt_ratio_en})

# adding more column of typo, the results were taken from different code in different notebook
# the average typo is based on the overall tweets from both languages
statistics.append("Average typo")
typo_id = 10, 17
typo_en = 1.59
data.append({'Statistics': 'Average typo', 'Indonesian': typo_id, 'English': typo_en})

df_basicstat = pd.DataFrame(data, index=statistics)
df_basicstat
