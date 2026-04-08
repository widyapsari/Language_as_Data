import tweepy
import json
import csv

# This is the code to pull tweet data from API Developer. 
# to minimize the error, i provide already the result sheet. it is not necessary to run this following code. 

# Prepare the acess key twitter.

ACCESS_TOKEN = '1595874300468264960-MW2f01pzBgTbxgOpknQkiG9uKpAZrV'
ACCESS_SECRET = 'd5mvoFDwa7o2Ax9Iu9GUyprCIwzsLqYR6fbNQ1iR3Y7x9'
API_KEY = 'VjSIV3C3C3Rx4j5OMv5pbd4F7'
API_SECRET = 'sHzikX9fzCVrTFxGIeS3WFDfPrlnGW79gqMZVt2OXEkzk4Nm2e'

# Setup the authentication with your Twitter credentials:
auth = tweepy.OAuthHandler(API_KEY, API_SECRET)
auth.set_access_token(ACCESS_TOKEN, ACCESS_SECRET)

# Create the api to connect to Twitter using your authentication 
api = tweepy.API(auth, wait_on_rate_limit=True)

# Retrieve tweets

def retrieve_tweets(keyword,filt,lang,n):
    
    query = keyword + filt
    retrieved_tweets = []
    for tweet in tweepy.Cursor(api.search_tweets,
                                lang=lang,q=query,count=100,tweet_mode='extended').items(n):
        retrieved_tweets.append(tweet)
    return retrieved_tweets

# Retrieve indonesian tweets
id1 = retrieve_tweets('(vaksin AND covid)','-filter:retweets', 'id', 50)
id2 = retrieve_tweets('(vaksin AND booster)','-filter:retweets', 'id', 50)
id3 = retrieve_tweets('(vaksin AND sakit)','-filter:retweets', 'id', 50)
id4 = retrieve_tweets('vaksin','-filter:retweets', 'id', 150)
extracted_tweets_id = id1+id2+id3+id4

# Retrieve english tweets 
en1 = retrieve_tweets('(vaccine AND covid)','-filter:retweets', 'en', 50)
en2 = retrieve_tweets('(vaccine AND booster)','-filter:retweets', 'en', 50)
en3 = retrieve_tweets('(vaccine AND sick)','-filter:retweets', 'en', 50)
en4 = retrieve_tweets('vaccine','-filter:retweets', 'en', 150)
extracted_tweets_en = en1+en2+en3+en4

# Collect indonesian tweets and save as csv and json files
tweets_as_json =[]
tweets_as_text =[]

for tweet in extracted_tweets_id: 
    
    text = tweet.full_text.replace("\n", " ")
    keep = str(tweet.created_at) + "\t" + tweet.user.screen_name + "\t" + text
    tweets_as_text.append(keep)  
    
    tweets_as_json.append(tweet._json)
    
csv_file = "../result/twitter_search_results/tweet_vaccine_id.csv"
json_file = "../result/twitter_search_results/tweet_vaccine_id.json"

with open(csv_file, 'w',encoding="utf-8") as outfile:
    csv_header = "Created at\tUser\tText\n"
    outfile.write(csv_header)
    outfile.write("\n".join(tweets_as_text))
with open(json_file, 'w') as outfile:
    json.dump(tweets_as_json, outfile)

# Collect english tweets and save as csv and json files
tweets_as_json =[]
tweets_as_text =[]

for tweet in extracted_tweets_en: 
    
    text = tweet.full_text.replace("\n", " ")
    keep = str(tweet.created_at) + "\t" + tweet.user.screen_name + "\t" + text
    tweets_as_text.append(keep)  
    
    tweets_as_json.append(tweet._json)
    
csv_file = "../result/twitter_search_results/tweet_vaccine_en.csv"
json_file = "../result/twitter_search_results/tweet_vaccine_en.json"

with open(csv_file, 'w',encoding="utf-8") as outfile:
    csv_header = "Created at\tUser\tText\n"
    outfile.write(csv_header)
    outfile.write("\n".join(tweets_as_text))
with open(json_file, 'w') as outfile:
    json.dump(tweets_as_json, outfile)

# The following code reads the csv result in english and indonesian you may run this.

# Read csv english#
csv_file = "../result/twitter_search_results/tweet_vaccine_en.csv"
with open(csv_file, 'r',encoding="utf-8") as infile:
    content = infile.readlines()
# print(content)

#read csv indonesian#
csv_file = "../result/twitter_search_results/tweet_vaccine_id.csv"
with open(csv_file, 'r',encoding="utf-8") as infile:
    content = infile.readlines()
# print(content)

